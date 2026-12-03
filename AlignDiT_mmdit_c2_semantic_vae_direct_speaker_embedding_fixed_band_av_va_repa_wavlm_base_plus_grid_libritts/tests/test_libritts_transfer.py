"""Regression coverage for transfer of trained text tensors and optional CTC vocabulary rows."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from aligndit.model.backbone.dit_vt_mm import DiT_VT_MMDiT
from aligndit.model.libritts_pretrained_migration import load_libritts_ema_into_model
from aligndit.model.semantic_vae_direct_migration import sha256_file
from aligndit.model.text_audio_checkpoint import contract_sha256
from aligndit.script.misc.smoke_test_adaptive_temporal_band import BASE_ARCH


class LibriTTSTransferTest(unittest.TestCase):
    def test_character_rows_and_fresh_heads_with_and_without_trained_ctc(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src_vocab, dst_vocab = root / "src.txt", root / "dst.txt"
            src_vocab.write_text("a\nb\nc\n")
            dst_vocab.write_text("c\na\n")
            spec = root / "state/latents/spec.json"
            spec.parent.mkdir(parents=True)
            spec.write_text(json.dumps({"checkpoint": {"ema_sha256": "codec"},
                                        "extraction": {"protocol": "posterior"}}))
            src_arch = {**BASE_ARCH, "text_num_embeds": 3, "text_audio_only": True}
            dst_arch = {**BASE_ARCH, "text_num_embeds": 2, "temporal_band_enabled": True,
                        "temporal_band_bidirectional": True, "temporal_band_mode": "fixed",
                        "repa_layer": 1, "repa_projector_dim": 48, "repa_target_dim": 24}
            parent = nn.Module()
            parent.transformer = DiT_VT_MMDiT(**src_arch)
            weights = parent.state_dict()
            checkpoint = root / "parent.pt"
            for ctc, step, learned in [(0.0, 3, False), (0.03, 2, False), (0.03, 3, True)]:
                with self.subTest(ctc=ctc, step=step):
                    child = nn.Module()
                    child.transformer = DiT_VT_MMDiT(**dst_arch)
                    contract = {"stage": "libritts_text_audio",
                                "model": {"name": "test", "arch": src_arch, "audio_representation": {},
                                          "ctc_lambda": ctc, "ctc_warmup_start": 1},
                                "initialization": {"type": "s2c_ema", "parent_sha256": "s2c", "parent_update": 70000},
                                "data": {"normalization_sha256": "norm", "speaker_checkpoint_sha256": "speaker",
                                         "posterior_protocol": "posterior", "codec_sha256": "codec",
                                         "vocab_sha256": sha256_file(src_vocab)}}
                    ema = {"ema_model." + k: v for k, v in weights.items()}
                    torch.save({"stage": "libritts_text_audio", "checkpoint_schema_version": 1, "update": step,
                                "training_contract": contract, "training_contract_sha256": contract_sha256(contract),
                                "ema_model_state_dict": {**ema, "step": step, "initted": True}}, checkpoint)
                    config = {"ckpts": {"libritts_run_name": "test", "expected_parent_update": step,
                                        "s2c_sha256": "s2c", "libritts_vocab_path": src_vocab},
                              "datasets": {"cache_root": root, "expected_normalization_sha256": "norm",
                                           "speaker_embedding_checkpoint_sha256": "speaker", "vocab_path": dst_vocab,
                                           "expected_vocab_sha256": sha256_file(dst_vocab)},
                              "model": {"arch": dst_arch, "audio_representation": {}}}
                    original = {k: v.clone() for k, v in child.state_dict().items()}
                    report = load_libritts_ema_into_model(child, checkpoint, config)
                    state = child.state_dict()
                    for key in report["new_target_keys"]:
                        self.assertTrue(torch.equal(original[key], state[key]), key)
                    self.assertIn("transformer.repa_projector.0.weight", report["new_target_keys"])
                    self.assertIn("transformer.transformer_blocks.0.v_attn.to_v.weight", report["new_target_keys"])
                    text_v = "transformer.transformer_blocks.0.cross_attn.v_proj_weight"
                    self.assertTrue(torch.equal(state[text_v], weights[text_v]))
                    emb = "transformer.text_embed.text_embed.weight"
                    self.assertTrue(torch.equal(state[emb], weights[emb][[0, 3, 1]]))
                    head = child.transformer.projectors_ctc[0]
                    key = f"transformer.projectors_ctc.0.model.{len(head.model)-1}.weight"
                    self.assertEqual(key in report["loaded_keys"], learned)
                    if learned:
                        self.assertTrue(torch.equal(state[key], weights[key][[2, 0, 3, 4]]))
