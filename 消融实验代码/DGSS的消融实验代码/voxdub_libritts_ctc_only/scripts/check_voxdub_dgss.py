"""Exercise four full BF16 updates with the production data, transfer and loss paths."""

from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir

from aligndit.script.train import finetune_semantic_vae_c2_direct_speaker as entry


# Only the CTC schedule visits these positions. The optimizer takes four real steps.
UPDATES = (1, 10_000, 10_001, 30_000)


class SmokeTrainer(entry.SemanticVaeFixedBandTrainer):
    def train(self, train_dataset, num_workers=0, resumable_with_seed=None):
        if self.accelerator.device.type != "cuda" or self.accelerator.mixed_precision != "bf16":
            raise RuntimeError("Run this test with one visible CUDA device and ACCELERATE_MIXED_PRECISION=bf16")
        model = self.accelerator.unwrap_model(self.model)
        backbone = model.transformer
        assert len(train_dataset) == 51_994 and self.ema_model.step.item() == 50_000
        assert not self.optimizer.state
        assert (train_dataset.repa_feature_cache_dir is not None) == (model.repa_lambda > 0)
        assert len(backbone.projectors_ctc) == 2
        self.heads = [*backbone.projectors_ctc, backbone.repa_projector]
        self.calls = [0, 0, 0]
        self.results = []
        handles = []
        for i, head in enumerate(self.heads):
            enabled = self.ctc_target_lambda > 0 if i < 2 else model.repa_lambda > 0
            assert all(p.requires_grad == enabled for p in head.parameters())
            handles.append(head.register_forward_hook(self.count_calls(i)))
        self.run_until_update = len(UPDATES)
        self.last_per_updates = 0
        initial = backbone.proj_out.weight.detach().clone()
        try:
            super().train(train_dataset, num_workers=0, resumable_with_seed=resumable_with_seed)
        finally:
            for handle in handles:
                handle.remove()
        assert len(self.results) == len(UPDATES)
        assert self.ema_model.step.item() == 50_000 + len(UPDATES)
        assert not torch.equal(initial, backbone.proj_out.weight)
        assert not list(Path(self.checkpoint_path).glob("*.pt"))
        report = {"updates": self.results, "ema_step": int(self.ema_model.step.item())}
        (Path(self.checkpoint_path) / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")
        print("DGSS smoke PASS", json.dumps(report), flush=True)

    def count_calls(self, index):
        def count(module, inputs, outputs):
            self.calls[index] += 1

        return count

    def _before_update(self, global_update):
        super()._before_update(UPDATES[global_update] - 1)
        self.completed_updates = global_update
        target = self.ctc_target_lambda
        expected = (0.0, 0.0, target / 20_000, target)[global_update]
        assert math.isclose(self.current_ctc_lambda, expected)
        self.calls[:] = [0, 0, 0]

    def _forward_diagnostics(self, loss, loss_components):
        diagnostics = super()._forward_diagnostics(loss, loss_components)
        repa = self.accelerator.unwrap_model(self.model).repa_lambda
        ctc = self.current_ctc_lambda
        expected = {"diff_loss"}
        if ctc:
            expected.add("ctc_loss")
        if repa:
            expected.add("repa_loss")
        assert set(loss_components) == expected
        total = (loss_components["diff_loss"] + ctc * loss_components.get("ctc_loss", 0.0)
                 + repa * loss_components.get("repa_loss", 0.0))
        assert math.isclose(loss.item(), total, rel_tol=1e-5)
        assert self.calls == [int(ctc > 0), int(ctc > 0), int(repa > 0)]
        self.results.append(dict(update=UPDATES[self.completed_updates], loss=loss.item(),
                                 ctc_weight=ctc, repa_weight=repa, calls=self.calls.copy(), **loss_components))
        return diagnostics

    def _clip_gradients(self):
        norms = []
        for head, calls in zip(self.heads, self.calls):
            gradients = [p.grad for p in head.parameters() if p.grad is not None]
            assert bool(gradients) == bool(calls)
            norm = sum(g.detach().float().square().sum() for g in gradients).item() ** 0.5 if gradients else 0.0
            assert math.isfinite(norm) and (norm > 0) == bool(calls)
            norms.append(norm)
        self.results[-1]["head_gradient_norms"] = norms
        return super()._clip_gradients()


if __name__ == "__main__":
    with initialize_config_dir(version_base="1.3", config_dir=str(Path("src/aligndit/config").resolve())):
        cfg = compose(config_name="finetune_voxdub_repa")
    logs = Path("logs").resolve()
    logs.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="smoke_", dir=logs))
    cfg.model.name = f"{output.name}_{cfg.model.name}"
    cfg.ckpts.save_dir = str(output / cfg.model.name)
    print("Smoke output", cfg.ckpts.save_dir, flush=True)
    with patch.object(entry, "SemanticVaeFixedBandTrainer", SmokeTrainer):
        entry.main.__wrapped__(cfg)
