"""Exercise four real updates, both CTC schedule boundaries and the EMA inference path."""

from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir

from aligndit.model.backbone.dit_vt_mm import DiTBlock, MMDiTBlock_AVT
from aligndit.model.depth_allocation import CTC_INDICES, MM_LAYERS, REPA_LAYER
from aligndit.model.fixed_temporal_band_contract import SIGMA_SECONDS, WINDOW_FRAMES
from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import build_model
from aligndit.script.train import finetune_semantic_vae_c2_direct_speaker as entry


# Only the CTC schedule visits these positions. The optimizer takes four actual steps.
SCHEDULE = (1, 10_000, 10_001, 30_000)
CONFIG = Path("src/aligndit/config/finetune_voxdub_repa.yaml").resolve()


class SmokeTrainer(entry.SemanticVaeFixedBandTrainer):
    def train(self, train_dataset, num_workers=0, resumable_with_seed=None):
        device = self.accelerator.device
        assert device.type == "cuda" and self.accelerator.mixed_precision == "bf16"
        assert self.accelerator.num_processes == 1
        model = self.accelerator.unwrap_model(self.model)
        backbone = model.transformer
        assert len(train_dataset) == 51_994 and self.ema_model.step.item() == 50_000
        assert not self.optimizer.state
        blocks = backbone.transformer_blocks
        assert [type(b) for b in blocks] == [MMDiTBlock_AVT] * MM_LAYERS + [DiTBlock] * (18 - MM_LAYERS)
        assert backbone.speaker_condition_start_layer == MM_LAYERS
        assert len(backbone.projectors_ctc) == 2 and model.repa_lambda == 0.1
        self.heads = [*backbone.projectors_ctc, backbone.repa_projector]
        self.results = []
        handles = [block.register_forward_hook(self.block_hook) for block in blocks]
        handles.extend(head.register_forward_hook(self.tap_hook) for head in self.heads)
        self.run_until_update = self.last_per_updates = len(SCHEDULE)
        initial = backbone.proj_out.weight.detach().clone()
        try:
            super().train(train_dataset, num_workers=0, resumable_with_seed=resumable_with_seed)
        finally:
            for handle in handles:
                handle.remove()
        assert len(self.results) == len(SCHEDULE)
        assert torch.all(backbone.last_temporal_band_sigma_seconds == SIGMA_SECONDS)
        assert torch.all(backbone.last_temporal_band_offset_seconds == 0)
        assert self.ema_model.step.item() == 50_000 + len(SCHEDULE)
        assert not torch.equal(initial, backbone.proj_out.weight)
        directory = Path(self.checkpoint_path)
        migration = json.loads((directory / "parent_migration.json").read_text())
        assert migration["ignored_source_key_count"] == 32 * (12 - MM_LAYERS)
        assert migration["loaded_key_count"] == 802 - migration["ignored_source_key_count"]
        assert migration["new_target_key_count"] == 6 and len(migration["row_remappings"]) == 5
        checkpoint = directory / "model_last.pt"
        # This file lives only inside the unique smoke directory. Keep the report, not a multi-GB test checkpoint.
        probe = build_model(CONFIG, checkpoint, len(SCHEDULE), device)
        assert torch.equal(probe.transformer.proj_out.weight, self.ema_model.ema_model.transformer.proj_out.weight)
        sample = train_dataset[0]
        frames = sample["video"].shape[0]
        prompt = max(1, frames // 4)
        cond = sample["mel_spec"].T[None, :prompt].to(device)
        generated, _ = probe.sample(
            cond=cond, text=[sample["text"]], duration=frames, video=sample["video"][None].to(device),
            speaker_embedding=sample["speaker_embedding"][None].to(device),
            steps=32, cfg_strength=5, cfg_strength_v=2, seed=0, sway_sampling_coef=-1, use_epss=True,
        )
        assert torch.all(probe.transformer.last_temporal_band_sigma_seconds == SIGMA_SECONDS)
        assert torch.all(probe.transformer.last_temporal_band_offset_seconds == 0)
        assert generated.shape == (1, frames, 64) and torch.isfinite(generated).all()
        assert torch.equal(generated[:, :prompt], cond)
        assert generated[:, prompt:].std().item() > 0
        report = {
            "window_frames": WINDOW_FRAMES, "sigma_seconds": backbone.temporal_band.sigma_seconds,
            "mm_layers": MM_LAYERS, "audio_layers": 18 - MM_LAYERS,
            "parameters": sum(p.numel() for p in model.parameters()),
            "optimizer_steps": len(self.results), "ema_step": self.ema_model.step.item(),
            "sampling_shape": list(generated.shape), "updates": self.results,
        }
        (directory / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")
        checkpoint.unlink()
        print("Depth smoke PASS", json.dumps(report), flush=True)

    def block_hook(self, module, inputs, outputs):
        self.last_block += 1

    def tap_hook(self, module, inputs, outputs):
        self.taps[self.heads.index(module)].append(self.last_block)

    def _before_update(self, global_update):
        super()._before_update(SCHEDULE[global_update] - 1)
        self.completed_updates = global_update
        expected = (0.0, 0.0, 0.03 / 20_000, 0.03)[global_update]
        assert math.isclose(self.current_ctc_lambda, expected)
        self.taps = [[], [], []]
        self.last_block = -1

    def _forward_diagnostics(self, loss, loss_components):
        diagnostics = super()._forward_diagnostics(loss, loss_components)
        assert self.last_block == 17 and self.taps == [[i] for i in (*CTC_INDICES, REPA_LAYER)]
        ctc = self.current_ctc_lambda
        assert ("ctc_loss" in loss_components) == (ctc > 0)
        expected = (loss_components["diff_loss"] + ctc * loss_components.get("ctc_loss", 0.0)
                    + 0.1 * loss_components["repa_loss"])
        assert math.isclose(loss.item(), expected, rel_tol=1e-5)
        self.results.append(dict(ctc_schedule_update=SCHEDULE[self.completed_updates], loss=loss.item(),
                                 ctc_weight=ctc, taps_zero_based=self.taps, **loss_components))
        return diagnostics

    def _clip_gradients(self):
        norms = []
        for i, head in enumerate(self.heads):
            grads = [p.grad.detach() for p in head.parameters() if p.grad is not None]
            norm = sum(g.float().square().sum() for g in grads).item() ** 0.5 if grads else 0.0
            assert math.isfinite(norm) and (norm > 0) == (i == 2 or self.current_ctc_lambda > 0)
            norms.append(norm)
        self.results[-1]["head_gradient_norms"] = norms
        return super()._clip_gradients()


if __name__ == "__main__":
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG.parent)):
        cfg = compose(config_name=CONFIG.stem)
    logs = Path("logs").resolve()
    logs.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="smoke_", dir=logs))
    cfg.model.name = f"{output.name}_{cfg.model.name}"
    cfg.ckpts.save_dir = str(output / cfg.model.name)
    print("Smoke output", cfg.ckpts.save_dir, flush=True)
    with patch.object(entry, "SemanticVaeFixedBandTrainer", SmokeTrainer):
        entry.main.__wrapped__(cfg)
