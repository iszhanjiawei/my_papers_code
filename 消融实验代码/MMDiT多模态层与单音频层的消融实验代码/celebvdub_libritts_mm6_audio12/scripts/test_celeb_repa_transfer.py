"""CPU checks for the CelebV-Dub 6 AVT + 12 audio experiment.

Run with ``PYTHONPATH=src python scripts/test_celeb_repa_transfer.py``.
``--real-parent`` additionally verifies every online/EMA tensor against the
real LibriTTS 50k checkpoint. No GPU operations or optimizer updates occur.
The separate preflight audit covers the complete teacher cache; these tests
check actual representative batches, masks, gradients and migration semantics.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import copy
import gc
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hydra
from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import torch
import torch.nn.functional as F

from aligndit.model import libritts_pretrained_migration as migration
from aligndit.model.backbone.dit_vt_mm import DiTBlock, DiT_VT_MMDiT, MMDiTBlock_AVT
from aligndit.model.cfm_vt import CFM_VT
from aligndit.model.depth_allocation import validate_depth_allocation
from aligndit.model.fixed_temporal_band_contract import make_fixed_band_contract, validate_fixed_band_contract
from aligndit.model.modules import PrecomputedAudioRepresentation
from aligndit.model.repa import masked_repa_cosine_loss
from aligndit.model.trainer_semantic_vae_direct import SemanticVaeDirectC2Trainer
from aligndit.model.trainer_semantic_vae_direct_ctc_warmup import ctc_lambda_for_update
from aligndit.script.train.finetune_semantic_vae_c2_direct_speaker import dataset_from_config
from f5_tts.model.trainer import Trainer
from f5_tts.model.utils import get_tokenizer


PROJECT = Path(__file__).resolve().parents[1]
REAL_PARENT = False
BASELINE_CONFIG = "finetune_celebvdub_mm_c2_svae_speaker_avt_joint_fixed_band_window13_av_va_libritts_pretrained"
REPA_KEYS = {
    f"transformer.repa_projector.{layer}.{kind}"
    for layer in (0, 2, 4) for kind in ("weight", "bias")
}


def config(name="finetune_celebvdub_repa"):
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT / "src/aligndit/config")):
        return compose(config_name=name)


def changes(left, right, prefix=""):
    if isinstance(left, dict) and isinstance(right, dict):
        changed = set()
        for key in left.keys() | right.keys():
            name = f"{prefix}.{key}" if prefix else key
            changed.update({name} if key not in left or key not in right else changes(left[key], right[key], name))
        return changed
    return set() if left == right else {prefix}


def miniature(*, repa=True, checkpoint=False):
    """Keep all 6 AVT + 12 audio blocks at reduced width for CPU checks."""
    torch.manual_seed(712)
    model = DiT_VT_MMDiT(
        dim=32, depth=18, heads=4, dim_head=8, ff_mult=2, mel_dim=64,
        text_num_embeds=16, text_dim=16, text_mask_padding=False,
        qk_norm="rms_norm", conv_layers=1, pe_attn_head=1,
        attn_mask_enabled=True, checkpoint_activations=checkpoint,
        use_conformer=False, layer_indices_ctc=[3, 6], ctc_sampling_ratios=[1, 1],
        n_mm_layers=6, n_text_layers=6, prompt_isolated_ca=False,
        audio_video_ratio=1, video_dim=16, video_rope_scaled=False,
        text_joint_attention=True, speaker_dim=192, speaker_condition_start_layer=6,
        temporal_band_enabled=True, temporal_band_mode="fixed",
        temporal_band_fixed_sigma_seconds=0.15, temporal_band_fixed_offset_seconds=0.0,
        temporal_band_audio_fps=40.0, temporal_band_video_fps=40.0,
        temporal_band_bidirectional=True,
        **({"repa_layer": 4, "repa_target_dim": 24, "repa_projector_dim": 48} if repa else {}),
    )
    # Deterministic nonzero inherited weights avoid vacuous zero-output tests;
    # a separate RNG makes these independent of projector initialization.
    generator = torch.Generator().manual_seed(918)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "repa_projector" not in name and (
                "attn_norm.linear" in name or "norm_out.linear" in name
                or "proj_out" in name or "speaker_proj" in name
            ):
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.03)
    return model


def inputs():
    torch.manual_seed(103)
    mask = torch.arange(12)[None] < torch.tensor([12, 10])[:, None]
    text_mask = torch.arange(4)[None] < torch.tensor([4, 3])[:, None]
    generated = mask.clone()
    generated[:, :3] = False
    return dict(
        x=torch.randn(2, 12, 64), cond=torch.randn(2, 12, 64),
        text=torch.randint(0, 16, (2, 4)).masked_fill(~text_mask, -1),
        video=torch.randn(2, 12, 16), time=torch.tensor([0.2, 0.8]),
        mask=mask, text_mask=text_mask, video_mask=mask.clone(),
        complementary_mask=mask & ~generated, generation_mask=generated,
        speaker_embedding=torch.randn(2, 192), cache=False,
    )


class MechanicsTests(unittest.TestCase):
    def test_inference_contract_rejects_stale_depth_and_taps(self):
        cfg = config()
        arch = OmegaConf.to_container(cfg.model.arch, resolve=True)
        validate_depth_allocation(arch)
        band = make_fixed_band_contract(cfg.model.arch, miniature().temporal_band)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "speaker_training_contract.json"
            checkpoint = path.parent / "model_150000.pt"  # Only its parent directory is needed.
            for key, stale in ((None, None), ("n_mm_layers", 12), ("n_text_layers", 12),
                               ("speaker_condition_start_layer", 12), ("repa_layer", 9),
                               ("layer_indices_ctc", [6, 12])):
                recorded = dict(arch) if key is None else {**arch, key: stale}
                path.write_text(json.dumps({"config": {"model": {"arch": recorded}}, "temporal_band": band}))
                if key is None:
                    validate_fixed_band_contract(cfg, checkpoint)
                else:
                    with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                        validate_fixed_band_contract(cfg, checkpoint)

    def test_interpolation_masks_padding_and_teacher_detachment(self):
        torch.manual_seed(99)
        student = torch.randn(2, 6, 7, requires_grad=True)
        teacher = torch.randn(2, 8, 7, requires_grad=True)
        student_lens, teacher_lens = torch.tensor([6, 4]), torch.tensor([8, 5])
        generated = torch.tensor([[False, False, True, True, True, True],
                                  [False, True, True, True, True, True]])
        active = generated & (torch.arange(6)[None] < student_lens[:, None])
        expected_sum = torch.tensor(0.)
        for index, (slen, tlen) in enumerate(zip(student_lens, teacher_lens)):
            target = F.interpolate(teacher[index, :tlen].detach().T[None], size=int(slen),
                                   mode="linear", align_corners=False)[0].T
            chosen = active[index, :slen]
            expected_sum += F.cosine_similarity(student[index, :slen][chosen], target[chosen], dim=-1).sum()
        expected = 1 - expected_sum / active.sum()
        actual = masked_repa_cosine_loss(student, teacher, teacher_lens, student_lens, generated)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7, rtol=0))
        altered_student, altered_teacher = student.detach().clone(), teacher.detach().clone()
        altered_student[~active] = 1e6
        altered_teacher[1, 5:] = -1e6
        self.assertTrue(torch.equal(actual.detach(), masked_repa_cosine_loss(
            altered_student, altered_teacher, teacher_lens, student_lens, generated)))
        actual.backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(torch.count_nonzero(student.grad[~active]).item(), 0)
        self.assertTrue(torch.isfinite(student.grad[active]).all())
        self.assertGreater(torch.count_nonzero(student.grad[active]).item(), 0)
        with self.assertRaisesRegex(RuntimeError, "no valid frames"):
            masked_repa_cosine_loss(student, teacher, teacher_lens, student_lens, torch.zeros_like(generated))

    def test_speaker_boundary_and_supervision_taps(self):
        model = miniature().eval()
        self.assertEqual([type(block) for block in model.transformer_blocks], [MMDiTBlock_AVT] * 6 + [DiTBlock] * 12)
        batch, audio, conditions, taps = inputs(), [], [], []

        def capture_block(module, args, output):
            joint = isinstance(module, MMDiTBlock_AVT)
            audio.append(output[0] if joint else output)
            conditions.append(args[2] if joint else args[1])

        def capture_tap(module, args):
            self.assertIs(args[0], audio[-1])
            taps.append((module, len(audio) - 1))

        with torch.inference_mode(), ExitStack() as stack:
            for block in model.transformer_blocks:
                stack.enter_context(block.register_forward_hook(capture_block))
            for head in [*model.projectors_ctc, model.repa_projector]:
                stack.enter_context(head.register_forward_pre_hook(capture_tap))
            _, ctc, _ = model(**batch, return_repa=True)
            self.assertEqual(list(ctc), [3, 6])
            self.assertEqual(taps, [(model.projectors_ctc[0], 3), (model.repa_projector, 4), (model.projectors_ctc[1], 6)])
            time = model.time_embed(batch["time"])
            conditioned = time + model.speaker_proj(F.normalize(batch["speaker_embedding"], dim=-1))
            self.assertFalse(torch.equal(time, conditioned))
            self.assertEqual(len(conditions), 18)
            for index, value in enumerate(conditions):
                torch.testing.assert_close(value, time if index < 6 else conditioned)

    def test_avt_fifth_block_tap_and_inference_neutrality(self):
        baseline, augmented = miniature(repa=False).eval(), miniature().eval()
        common = baseline.state_dict()
        self.assertEqual(set(augmented.state_dict()) - set(common), {key.removeprefix("transformer.") for key in REPA_KEYS})
        self.assertTrue(all(torch.equal(value, augmented.state_dict()[key]) for key, value in common.items()))
        batch, captured = inputs(), {}
        handle = augmented.transformer_blocks[4].register_forward_hook(
            lambda _module, _args, result: captured.update(audio=result[0].detach(), streams=len(result)))
        try:
            with torch.inference_mode():
                expected, expected_ctc = baseline(**batch)
                actual, actual_ctc, projection = augmented(**batch, return_repa=True)
        finally:
            handle.remove()
        self.assertGreater(torch.count_nonzero(expected).item(), 0)
        self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(captured["streams"], 3)
        with torch.inference_mode():
            self.assertTrue(torch.equal(projection, augmented.repa_projector(captured["audio"])))
        for layer in expected_ctc:
            for key in ("z_tilde", "z_lens"):
                self.assertTrue(torch.equal(expected_ctc[layer][key], actual_ctc[layer][key]))
        self.assertFalse(list(augmented.temporal_band.parameters()))
        self.assertFalse(augmented.temporal_band.state_dict())
        self.assertTrue(torch.all(augmented.last_temporal_band_sigma_seconds == 0.15))
        # Sampling has no teacher dependency or projector forward at either CFG setting.
        plain = CFM_VT(transformer=baseline, num_channels=64, audio_video_ratio=1, ctc_lambda=0.03)
        with_repa = CFM_VT(transformer=augmented, num_channels=64, audio_video_ratio=1,
                           ctc_lambda=0.03, repa_lambda=0.1)
        sample = dict(cond=batch["cond"][:, :3], text=batch["text"], video=batch["video"],
                      duration=torch.tensor([12, 10]), lens=torch.tensor([3, 3]),
                      speaker_embedding=batch["speaker_embedding"], steps=1, use_epss=False, seed=0)
        with patch.object(augmented.repa_projector, "forward", side_effect=AssertionError("sampling used REPA head")):
            for guidance in (0.0, 1.0):
                expected, _ = plain.sample(**sample, cfg_strength=guidance, cfg_strength_v=guidance)
                actual, _ = with_repa.sample(**sample, cfg_strength=guidance, cfg_strength_v=guidance)
                self.assertTrue(torch.equal(expected, actual))

    def test_repa_gradients_reach_projector_and_backbone_with_checkpointing(self):
        for checkpoint in (False, True):
            with self.subTest(checkpoint=checkpoint):
                backbone = miniature(checkpoint=checkpoint)
                model = CFM_VT(transformer=backbone, num_channels=64, audio_video_ratio=1,
                               ctc_lambda=0.03, repa_lambda=0.1,
                               audio_drop_prob=0., cond_drop_prob=0., text_drop_prob=0., video_drop_prob=0.)
                batch = inputs()
                teacher = torch.randn(2, 15, 24, requires_grad=True)
                with patch("aligndit.model.cfm_vt.random", return_value=0.5):
                    loss, components, _, _ = model(
                        inp=batch["x"], text=batch["text"], video=batch["video"],
                        lens=torch.tensor([12, 10]), text_lens=torch.tensor([4, 3]),
                        video_lens=torch.tensor([12, 10]), speaker_embedding=batch["speaker_embedding"],
                        repa_features=teacher, repa_feature_lens=torch.tensor([15, 12]))
                self.assertEqual(set(components), {"diff_loss", "ctc_loss", "repa_loss"})
                self.assertTrue(torch.isfinite(loss))
                expected_loss = components["diff_loss"] + .03 * components["ctc_loss"] + .1 * components["repa_loss"]
                self.assertAlmostEqual(loss.item(), expected_loss, places=5)
                loss.backward()
                self.assertIsNone(teacher.grad)
                for name, parameter in backbone.repa_projector.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0, name)
                # REPA alone must supervise upstream audio representations, independently of flow/CTC.
                backbone.zero_grad(set_to_none=True)
                _, _, prediction = backbone(**batch, return_repa=True)
                auxiliary = masked_repa_cosine_loss(prediction, teacher, torch.tensor([15, 12]),
                                                   torch.tensor([12, 10]), batch["generation_mask"])
                auxiliary.backward()
                upstream = backbone.input_embed.proj.weight.grad
                self.assertIsNotNone(upstream)
                self.assertTrue(torch.isfinite(upstream).all())
                self.assertGreater(torch.count_nonzero(upstream).item(), 0)

    def test_transfer_allowlist_rejects_missing_extra_and_malformed_parameters(self):
        self.assertEqual(len(migration.REMOVED_BRANCH_KEYS), 192)
        retained = {f"original.{index}": torch.empty(0, device="meta") for index in range(610)}
        source = {**retained, **dict.fromkeys(migration.REMOVED_BRANCH_KEYS, torch.empty(0, device="meta"))}
        new = {key: torch.empty(shape, device="meta") for key, shape in migration.REPA_PROJECTOR_SHAPES.items()}
        target = {**retained, **new}
        self.assertEqual(set(migration.validate_repa_transfer_keys(source, target)), REPA_KEYS)
        malformed = [
            {**target, "unexpected.weight": torch.empty(0)},
            {**target, next(iter(migration.REMOVED_BRANCH_KEYS)): torch.empty(0, device="meta")},
            {key: value for key, value in target.items() if key != "original.0"},
            {**target, "transformer.repa_projector.0.weight": torch.empty(1, device="meta")},
        ]
        for candidate in malformed:
            with self.assertRaises(ValueError):
                migration.validate_repa_transfer_keys(source, candidate)


class ExperimentContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = config()
        cls.dataset = dataset_from_config(cls.config)

    def test_architecture_and_training_recipe_against_local_libritts_baseline(self):
        baseline = OmegaConf.to_container(config(BASELINE_CONFIG), resolve=True)
        actual = OmegaConf.to_container(self.config, resolve=True)
        allowed = {"model.name", "ckpts.save_dir", "model.repa_lambda", "optim.run_until_update",
                   "ckpts.save_per_updates", "ckpts.last_per_updates", "ckpts.keep_last_n_checkpoints",
                   "model.arch.n_mm_layers", "model.arch.n_text_layers",
                   "model.arch.speaker_condition_start_layer", "model.arch.layer_indices_ctc",
                   "model.arch.repa_layer", "model.arch.repa_target_dim", "model.arch.repa_projector_dim"}
        allowed.update(f"datasets.{key}" for key in (
            "repa_feature_cache_dir", "repa_feature_dim", "repa_model_id", "repa_model_revision",
            "repa_checkpoint_sha256", "repa_teacher_layer"))
        changed = changes(baseline, actual)
        self.assertFalse(changed - allowed, sorted(changed - allowed))
        self.assertEqual(actual["datasets"]["name"], "CelebVDub")
        self.assertEqual(actual["datasets"]["repa_teacher_layer"], 12)
        self.assertEqual(actual["datasets"]["repa_model_id"], "microsoft/wavlm-base-plus")
        self.assertEqual(actual["datasets"]["repa_feature_dim"], 768)
        self.assertEqual(actual["optim"]["run_until_update"], 150000)
        self.assertEqual(actual["ckpts"]["save_per_updates"], 150000)
        self.assertEqual(actual["ckpts"]["last_per_updates"], 0)
        self.assertNotEqual(actual["ckpts"]["keep_last_n_checkpoints"], 0)
        self.assertEqual(actual["optim"]["epochs"], 200)
        self.assertEqual(actual["ema"], baseline["ema"])
        self.assertEqual(actual["ckpts"]["pretrained_path"], baseline["ckpts"]["pretrained_path"])
        self.assertEqual(actual["model"]["repa_lambda"], .1)
        for key, value in {"repa_layer": 4, "repa_target_dim": 768, "repa_projector_dim": 2048,
                           "depth": 18, "n_mm_layers": 6, "n_text_layers": 6,
                           "speaker_condition_start_layer": 6, "layer_indices_ctc": [3, 6],
                           "text_joint_attention": True, "temporal_band_fixed_sigma_seconds": .15,
                           "temporal_band_bidirectional": True, "text_mask_padding": False}.items():
            self.assertEqual(actual["model"]["arch"][key], value, key)
        self.assertNotEqual(actual["ckpts"]["save_dir"], baseline["ckpts"]["save_dir"])
        self.assertNotEqual(actual["model"]["name"], baseline["model"]["name"])
        self.assertIn("mm6_audio12", actual["model"]["name"])
        self.assertIn("mm6_audio12", Path(actual["ckpts"]["save_dir"]).name)

    def test_ctc_schedule(self):
        model = self.config.model
        for step, expected in ((1, 0), (10000, 0), (10001, 0.03 / 20000), (30000, 0.03), (150000, 0.03)):
            actual = ctc_lambda_for_update(step - 1, target=model.ctc_lambda,
                                           warmup_start=model.ctc_warmup_start, warmup_end=model.ctc_warmup_end)
            self.assertAlmostEqual(actual, expected)

    def test_training_split_and_real_batch_repa_binding(self):
        dataset = self.dataset
        self.assertEqual(len(dataset), 79613)
        self.assertTrue(all(row["split"] == "train" for row in dataset.records))
        self.assertEqual(dataset.ctc_feasible_count, 79508)
        self.assertEqual(dataset.ctc_infeasible_count, 105)
        self.assertEqual(dataset.repa_feature_contract["train_count"], 79613)
        self.assertEqual(dataset.repa_feature_contract["dimension"], 768)
        # Cover nonuniform utterance lengths and the intentionally retained
        # CTC-infeasible examples, whose diffusion/REPA terms stay active.
        shortest = min(range(len(dataset)), key=dataset.get_frame_len)
        longest = max(range(len(dataset)), key=dataset.get_frame_len)
        infeasible = next(index for index, row in enumerate(dataset.records) if not row["ctc_feasible_40hz"])
        indices = (shortest, longest, infeasible, len(dataset) // 2)
        samples = [dataset[index] for index in indices]
        batch = dataset.collate_fn(samples)
        self.assertEqual(batch["repa_features"].shape[0], len(indices))
        self.assertEqual(batch["repa_features"].shape[-1], 768)
        self.assertEqual(batch["repa_features"].dtype, torch.float16)
        self.assertTrue(torch.isfinite(batch["repa_features"]).all())
        self.assertFalse(batch["ctc_feasible"][2].item())
        self.assertTrue(torch.equal(batch["mel_lengths"], batch["video_lengths"]))
        for index, original in enumerate(indices):
            row = dataset.records[original]
            raw = np.load(dataset.repa_feature_cache_dir / Path(row["audio_relative_path"]).with_suffix(".npy"), allow_pickle=False)
            self.assertEqual(batch["repa_feature_lengths"][index].item(), len(raw))
            np.testing.assert_array_equal(batch["repa_features"][index, :len(raw)].numpy(), raw)
            self.assertEqual(torch.count_nonzero(batch["repa_features"][index, len(raw):]).item(), 0)
        with self.assertRaisesRegex(RuntimeError, "repa_feature must be present"):
            dataset.collate_fn([samples[0], {key: value for key, value in samples[1].items() if key != "repa_feature"}])

    def test_vocabulary_mapping_keeps_original_character_ids(self):
        mapping = migration.build_vocabulary_mapping(self.config.datasets.vocab_path)
        self.assertEqual(list(mapping["embedding_source_rows"]), list(range(160)))
        self.assertEqual(list(mapping["ctc_source_rows"]), list(range(159)) + [171, 172])
        with tempfile.TemporaryDirectory() as directory:
            wrong = Path(directory) / "vocab.txt"
            wrong.write_text(" \na\nb\n")
            with self.assertRaises((RuntimeError, ValueError)):
                migration.build_vocabulary_mapping(wrong)


class RealParentTests(unittest.TestCase):
    def test_real_parent_retained_branches_fresh_head_and_ema_carry(self):
        if not REAL_PARENT:
            self.skipTest("Pass --real-parent to verify the real LibriTTS checkpoint and online/EMA tensors")
        cfg = config()
        torch.manual_seed(int(cfg.seed))
        token_map, token_count = get_tokenizer(cfg.datasets.vocab_path, "custom")
        backbone = hydra.utils.get_class(f"aligndit.model.{cfg.model.backbone}")
        audio = cfg.model.audio_representation
        online = CFM_VT(
            transformer=backbone(**cfg.model.arch, text_num_embeds=token_count, mel_dim=audio.channels),
            mel_spec_module=PrecomputedAudioRepresentation(audio.channels, audio.sample_rate, audio.hop_length),
            num_channels=audio.channels, vocab_char_map=token_map,
            audio_video_ratio=cfg.model.arch.audio_video_ratio,
            ctc_lambda=cfg.model.ctc_lambda, repa_lambda=cfg.model.repa_lambda,
        )
        fresh_head = {key: value.clone() for key, value in online.state_dict().items() if key in REPA_KEYS}
        ema = SimpleNamespace(ema_model=copy.deepcopy(online), initted=torch.tensor(False), step=torch.tensor(0))
        optimizer = torch.optim.AdamW(online.parameters(), lr=float(cfg.optim.learning_rate))
        accelerator = SimpleNamespace(unwrap_model=lambda model: model, wait_for_everyone=lambda: None)
        with tempfile.TemporaryDirectory(prefix="celeb_repa_parent_") as directory:
            holder = SimpleNamespace(is_main=True, accelerator=accelerator, model=online, ema_model=ema,
                                     parent_model_cfg=cfg, checkpoint_path=directory)
            self.assertEqual(Trainer.load_checkpoint(holder), 0)
            SemanticVaeDirectC2Trainer._load_libritts_pretrained(holder, cfg.ckpts.pretrained_path)
            report = json.loads((Path(directory) / "parent_migration.json").read_text())
        self.assertEqual(report["source_key_count"], 802)
        self.assertEqual(report["loaded_key_count"], 610)
        self.assertEqual(report["ignored_source_key_count"], 192)
        self.assertEqual(report["target_key_count"], 616)
        self.assertEqual(set(report["new_target_keys"]), REPA_KEYS)
        self.assertEqual(report["shape_identical_key_count"], 605)
        self.assertEqual(len(report["row_remappings"]), 5)
        self.assertEqual(report["downstream_initial_update"], 0)
        self.assertEqual(report["parent_ema_step"], 50000)
        self.assertFalse(report["optimizer_restored"])
        self.assertEqual(optimizer.state, {})
        self.assertTrue(ema.initted.item())
        self.assertEqual(ema.step.item(), 50000)
        checkpoint = torch.load(cfg.ckpts.pretrained_path, map_location="cpu", weights_only=True, mmap=True)
        source = {key.removeprefix("ema_model."): value for key, value in checkpoint["ema_model_state_dict"].items()
                  if key.startswith("ema_model.")}
        online_state, ema_state = online.state_dict(), ema.ema_model.state_dict()
        removed_prefixes = tuple(
            f"transformer.transformer_blocks.{i}.{stream}_" for i in range(6, 12) for stream in ("t", "v")
        )
        removed = {key for key in source if key.startswith(removed_prefixes)}
        self.assertEqual(len(removed), 192)
        self.assertEqual(set(report["ignored_source_keys"]), removed)
        self.assertEqual(set(online_state), (set(source) - removed) | REPA_KEYS)
        self.assertEqual(set(ema_state), set(online_state))
        for key, actual in online_state.items():
            if key in REPA_KEYS:
                expected = fresh_head[key]
            elif key == migration.EMBEDDING_KEY:
                expected = source[key][:160]
            elif key in migration.CTC_ROW_KEYS:
                expected = source[key][torch.tensor(list(range(159)) + [171, 172])]
            else:
                expected = source[key]
            self.assertTrue(torch.equal(actual, expected), f"Online mismatch: {key}")
            self.assertTrue(torch.equal(ema_state[key], expected), f"EMA mismatch: {key}")
        self.assertFalse(list(online.transformer.temporal_band.parameters()))
        self.assertFalse(online.transformer.temporal_band.state_dict())
        print(json.dumps({"result": "PASS", "loaded_parent_tensors": 610, "unchanged_fresh_projector_tensors": 6,
                          "removed_text_video_tensors": 192, "online_ema_exact_tensors": 616,
                          "optimizer_state_entries": 0, "initial_update": 0,
                          "ema_step": 50000, "parent_sha256": report["parent_sha256"]}, indent=2), flush=True)
        del online, ema, optimizer, checkpoint, source, online_state, ema_state
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-parent", action="store_true")
    arguments, remaining = parser.parse_known_args()
    REAL_PARENT = arguments.real_parent
    torch.set_num_threads(4)
    unittest.main(argv=[__file__, *remaining], verbosity=2)
