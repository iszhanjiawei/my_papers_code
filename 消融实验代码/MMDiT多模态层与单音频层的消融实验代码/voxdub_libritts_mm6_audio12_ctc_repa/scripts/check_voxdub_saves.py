"""Exercise the 150k-only save policy on CPU without serializing any weights."""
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


def run_boundary(cfg, start, folder, *, interrupt=False):
    def mock_save(payload, path):
        assert payload["update"] == 150_000
        assert {"model_state_dict", "ema_model_state_dict", "optimizer_state_dict",
                "scheduler_state_dict"}.issubset(payload)
        temporary = Path(path)
        assert temporary.parent == Path(folder) and temporary.name != "model_150000.pt"
        # A marker exercises real atomic publication and cleanup without writing tensors.
        temporary.write_bytes(b"partial" if interrupt else b"complete")
        if interrupt:
            raise OSError("simulated interrupted save")

    trainer = Trainer_VT.__new__(Trainer_VT)
    trainer.accelerator = Mock(num_processes=1, is_main_process=True, is_local_main_process=False,
                               sync_gradients=True)
    trainer.accelerator.prepare.side_effect = lambda *args: args
    trainer.accelerator.unwrap_model.side_effect = lambda model: model
    trainer.accelerator.accumulate.side_effect = lambda model: nullcontext()
    trainer.accelerator.backward.side_effect = lambda loss: loss.backward()
    trainer.accelerator.save.side_effect = mock_save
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
    assert trainer.ema_model.update.call_count == min(2, max(0, 150000 - start))
    return trainer


if __name__ == "__main__":
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "src/aligndit/config/finetune_voxdub_repa.yaml")
    assert cfg.optim.run_until_update == cfg.ckpts.save_per_updates == 150000
    assert cfg.ckpts.last_per_updates == 0
    assert cfg.ckpts.keep_last_n_checkpoints == -1
    for start, expected_updates in (
        (0, []),
        (4999, []),
        (49998, []),
        (99998, []),
        (149997, []),
        (149998, [150000]),
        (149999, [150000]),
        (150000, []),
    ):
        with TemporaryDirectory() as folder:
            trainer = run_boundary(cfg, start, folder)
            updates = [call.args[0]["update"] for call in trainer.accelerator.save.call_args_list]
            assert updates == expected_updates, (start, updates)
            expected_files = {"model_150000.pt"} if updates else set()
            assert {p.name for p in Path(folder).iterdir()} == expected_files
            if updates:
                assert (Path(folder) / "model_150000.pt").read_bytes() == b"complete"
            print("start", start, "writes", updates, "files", sorted(expected_files))

    with TemporaryDirectory() as folder:
        try:
            run_boundary(cfg, 149999, folder, interrupt=True)
        except OSError as exc:
            assert str(exc) == "simulated interrupted save"
        else:
            raise AssertionError("Expected the interrupted save to fail")
        assert not list(Path(folder).iterdir()), "Failed save left a partial file"
        print("Interrupted 150k save left no files")
