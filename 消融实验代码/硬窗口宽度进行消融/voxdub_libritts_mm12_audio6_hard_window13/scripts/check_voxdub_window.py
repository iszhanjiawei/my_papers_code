"""Two real BF16 updates and one EMA sample in an isolated VoxDub test run."""

import json
import math
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir

from aligndit.model.backbone.dit_vt_mm import DiTBlock, MMDiTBlock_AVT
from aligndit.model.fixed_temporal_band_contract import (
    VOXDUB_WINDOW_FRAMES,
    validate_fixed_band_contract,
)
from aligndit.script.train import finetune_semantic_vae_c2_direct_speaker as entry


TRAINER_NAME = "SemanticVaeDirectC2SpeakerTrainer" if VOXDUB_WINDOW_FRAMES is None else "SemanticVaeFixedBandTrainer"
# Visit both CTC regimes without advancing optimizer state beyond two real steps.
CTC_SCHEDULE = (1, 30_000)


class WindowSmokeTrainer(getattr(entry, TRAINER_NAME)):
    def _check_bias(self, block, args, kwargs):
        bias = kwargs["temporal_band_bias"]
        if VOXDUB_WINDOW_FRAMES is None:
            assert bias is None
        else:
            assert bias is not None
            radius = (VOXDUB_WINDOW_FRAMES - 1) // 2
            # Inspect the first audio query's diagonal, sigma and soft tail.
            row = bias[0, 0, [0, radius, 2 * radius]]
            torch.testing.assert_close(row, row.new_tensor([0.0, -0.5, -2.0]))
        self.seen.add(block)

    def _before_update(self, global_update):
        self.seen.clear()
        super()._before_update(CTC_SCHEDULE[global_update] - 1)
        self.completed_updates = global_update

    def _forward_diagnostics(self, loss, loss_components):
        diagnostics = super()._forward_diagnostics(loss, loss_components)
        assert len(self.seen) == 12
        ctc = self.current_ctc_lambda
        assert math.isclose(ctc, (0.0, 0.03)[self.completed_updates])
        assert ("ctc_loss" in loss_components) == (ctc > 0)
        expected = loss_components["diff_loss"] + ctc * loss_components.get("ctc_loss", 0.0)
        expected += 0.1 * loss_components["repa_loss"]
        assert math.isclose(loss.item(), expected, rel_tol=1e-5)
        self.results.append(dict(loss=loss.item(), ctc_weight=ctc, **loss_components))
        return diagnostics

    def _clip_gradients(self):
        norm = super()._clip_gradients()
        assert math.isfinite(norm) and norm > 0
        self.results[-1]["gradient_norm"] = norm
        return norm

    def train(self, train_dataset, num_workers=0, resumable_with_seed=None):
        assert self.accelerator.num_processes == 1 and self.accelerator.mixed_precision == "bf16"
        device = self.accelerator.device
        assert device.type == "cuda" and len(train_dataset) == 51_994
        assert self.run_until_update == self.save_per_updates == 150_000 and self.last_per_updates == 0
        assert self.ema_model.step.item() == 50_000 and not self.optimizer.state
        model = self.accelerator.unwrap_model(self.model)
        blocks = model.transformer.transformer_blocks
        assert [type(b) for b in blocks] == [MMDiTBlock_AVT] * 12 + [DiTBlock] * 6
        self.seen = set()
        self.results = []
        handles = [b.register_forward_pre_hook(self._check_bias, with_kwargs=True) for b in blocks[:12]]
        self.run_until_update = len(CTC_SCHEDULE)
        initial = model.transformer.proj_out.weight.detach().clone()
        try:
            super().train(train_dataset, num_workers=0, resumable_with_seed=resumable_with_seed)
        finally:
            for handle in handles:
                handle.remove()
        assert len(self.results) == len(CTC_SCHEDULE)
        assert self.ema_model.step.item() == 50_000 + len(CTC_SCHEDULE)
        assert not torch.equal(initial, model.transformer.proj_out.weight)
        directory = Path(self.checkpoint_path)
        assert not list(directory.glob("*.pt"))
        migration = json.loads((directory / "parent_migration.json").read_text())
        assert migration["loaded_key_count"] == 802 and migration["new_target_key_count"] == 6
        sample = train_dataset[0]
        frames = sample["video"].shape[0]
        prompt = max(1, frames // 4)
        cond = sample["mel_spec"].T[None, :prompt].to(device)
        probe = self.ema_model.ema_model.eval()
        generated, _ = probe.sample(
            cond=cond, text=[sample["text"]], duration=frames, video=sample["video"][None].to(device),
            speaker_embedding=sample["speaker_embedding"][None].to(device),
            steps=32, cfg_strength=5, cfg_strength_v=2, seed=0, sway_sampling_coef=-1, use_epss=True,
        )
        assert generated.shape == (1, frames, 64) and torch.isfinite(generated).all()
        assert torch.equal(generated[:, :prompt], cond) and generated[:, prompt:].std().item() > 0
        report = dict(window=VOXDUB_WINDOW_FRAMES, updates=self.results, ema_step=self.ema_model.step.item(),
                      sampling_shape=list(generated.shape), checked_avt_blocks=len(self.seen))
        (directory / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Window smoke PASS", json.dumps(report), flush=True)


if __name__ == "__main__":
    with initialize_config_dir(version_base="1.3", config_dir=str(Path("src/aligndit/config").resolve())):
        cfg = compose(config_name="finetune_voxdub_repa")
    logs = Path("logs").resolve()
    logs.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="smoke_", dir=logs))
    cfg.model.name = f"{output.name}_{cfg.model.name}"
    cfg.ckpts.save_dir = str(output / cfg.model.name)
    print("Smoke output", cfg.ckpts.save_dir, flush=True)
    with patch.object(entry, TRAINER_NAME, WindowSmokeTrainer):
        entry.main.__wrapped__(cfg)
    # Inference reads the sidecar beside the checkpoint, independently of tensor shapes.
    validate_fixed_band_contract(cfg, Path(cfg.ckpts.save_dir) / "model_150000.pt")
    print("Inference contract PASS", flush=True)
