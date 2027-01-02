"""Exercise the actual training loop at checkpoint boundaries using a tiny CPU model."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from omegaconf import OmegaConf

from aligndit.model.trainer_vt import Trainer_VT
from f5_tts.model.utils import default


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.ones(()))

    def forward(self, x, **kwargs):
        return self.value.square(), {}, None, None


class TinyDataset:
    def __len__(self):
        return 2

    def __getitem__(self, index):
        return index

    @staticmethod
    def collate_fn(items):
        return dict(mel=torch.ones(1, 1, 2), text=["a"], mel_lengths=torch.tensor([2]),
                    text_lengths=torch.tensor([1]), video=torch.zeros(1, 2, 1), video_lengths=torch.tensor([2]))


def run_boundary(cfg, start, folder):
    trainer = Trainer_VT.__new__(Trainer_VT)
    trainer.accelerator = Mock(num_processes=1, is_main_process=True, is_local_main_process=False,
                               sync_gradients=True)
    trainer.accelerator.prepare.side_effect = lambda *args: args
    trainer.accelerator.unwrap_model.side_effect = lambda model: model
    trainer.accelerator.accumulate.side_effect = lambda model: nullcontext()
    trainer.accelerator.backward.side_effect = lambda loss: loss.backward()
    # The loop may continue to 50,001. Compare the reload to the model at the save boundary.
    def capture_save(checkpoint, path):
        trainer.value_at_save = trainer.model.value.detach().clone()
        torch.save(checkpoint, path)

    trainer.accelerator.save.side_effect = capture_save
    trainer.model = TinyModel()
    trainer.ema_model = Mock()
    trainer.ema_model.state_dict.return_value = {"step": torch.tensor(start)}
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01, momentum=0.9)
    trainer.checkpoint_path = folder
    trainer.logger = None
    trainer.log_samples = False
    trainer.noise_scheduler = None
    trainer.max_grad_norm = 0
    trainer.num_warmup_updates = 1
    trainer.epochs = 1
    trainer.grad_accumulation_steps = 1
    trainer.batch_size_per_gpu = 1
    trainer.batch_size_type = "sample"
    trainer.run_until_update = cfg.optim.run_until_update
    trainer.save_per_updates = cfg.ckpts.save_per_updates
    trainer.last_per_updates = default(cfg.ckpts.last_per_updates, trainer.save_per_updates)
    trainer.keep_last_n_checkpoints = cfg.ckpts.keep_last_n_checkpoints
    with patch.object(trainer, "load_checkpoint", return_value=start):
        trainer.train(TinyDataset(), num_workers=0)
    assert trainer.ema_model.update.call_count == min(2, max(0, 100000 - start))
    return trainer


if __name__ == "__main__":
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "src/aligndit/config/finetune_voxdub_repa.yaml")
    assert cfg.optim.run_until_update == 100000 and cfg.ckpts.save_per_updates == 50000
    assert cfg.ckpts.last_per_updates == 0 and cfg.ckpts.keep_last_n_checkpoints == -1
    for start, expected_updates in (
        (0, []),
        (4999, []),
        (49999, [50000]),
        (50000, []),
        (99999, [100000]),
        (100000, []),
    ):
        with TemporaryDirectory() as folder:
            trainer = run_boundary(cfg, start, folder)
            updates = [call.args[0]["update"] for call in trainer.accelerator.save.call_args_list]
            assert updates == expected_updates, (start, updates)
            expected_files = {f"model_{step}.pt" for step in expected_updates}
            assert {p.name for p in Path(folder).iterdir()} == expected_files
            print("start", start, "writes", updates, "files", sorted(expected_files))
            if not updates:
                continue
            saved_value = trainer.value_at_save
            trainer.model.value.detach().zero_()
            # A failed write must not truncate the complete checkpoint.
            trainer.accelerator.save.side_effect = OSError("interrupted final save")
            try:
                trainer.save_checkpoint(updates[-1])
            except OSError as error:
                assert str(error) == "interrupted final save"
            else:
                raise AssertionError("Expected the simulated write failure")
            assert {p.name for p in Path(folder).iterdir()} == expected_files
            trainer.optimizer.state.clear()
            trainer.scheduler.last_epoch = -1
            assert trainer.load_checkpoint() == updates[-1]
            assert torch.equal(trainer.model.value, saved_value)
            assert trainer.optimizer.state and trainer.scheduler.last_epoch > 0
            trainer.ema_model.load_state_dict.assert_called_once_with({"step": torch.tensor(start)})

    with TemporaryDirectory() as folder:
        run_boundary(cfg, 49999, folder)
        trainer = run_boundary(cfg, 99999, folder)
        names = {p.name for p in Path(folder).iterdir()}
        assert names == {"model_50000.pt", "model_100000.pt"}
        assert trainer.load_checkpoint() == 100000
        print("Retained", sorted(names), "and restored update 100000")
