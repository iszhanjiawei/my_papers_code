"""Transfer the LibriTTS audio/text EMA into the fixed AV/VA REPA backbone."""

import json
from pathlib import Path

import torch

from aligndit.model.semantic_vae_direct_migration import sha256_file
from aligndit.model.text_audio_checkpoint import contract_sha256


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def verify_parent_file(checkpoint_path, ckpts):
    path = Path(checkpoint_path).resolve(strict=True)
    identity = _identity(path)
    if ckpts.get("expected_parent_size") not in (None, identity[2]):
        raise ValueError("LibriTTS parent checkpoint size mismatch")
    digest = sha256_file(path)
    if ckpts.get("expected_parent_sha256") not in (None, digest) or identity != _identity(path):
        raise ValueError("LibriTTS parent file changed or its SHA256 differs from the configuration")
    return {"path": str(path), "identity": identity, "sha256": digest}


def read_vocabulary(path, expected_digest):
    if sha256_file(path) != expected_digest:
        raise ValueError(f"Vocabulary hash differs from training contract: {path}")
    tokens = Path(path).read_text(encoding="utf-8").splitlines()
    if len(tokens) != len(set(tokens)) or any(len(token) != 1 for token in tokens):
        raise ValueError(f"Expected unique characters in {path}")
    return tokens


def load_libritts_ema_into_model(model, checkpoint_path, config, *, verified_artifact=None):
    path = Path(checkpoint_path).resolve(strict=True)
    ckpts, data = config["ckpts"], config["datasets"]
    artifact = verified_artifact or verify_parent_file(path, ckpts)
    if artifact["path"] != str(path) or tuple(artifact["identity"]) != _identity(path):
        raise ValueError("LibriTTS parent changed after verification")
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    step = ckpts["expected_parent_update"]
    if (payload.get("checkpoint_schema_version") != 1 or payload.get("stage") != "libritts_text_audio"
            or payload.get("update") != step or step <= 0):
        raise ValueError("Unexpected LibriTTS checkpoint stage or update")
    source = payload["training_contract"]
    digest = contract_sha256(source)
    if ckpts.get("expected_parent_contract_sha256") not in (None, digest):
        raise ValueError("LibriTTS parent training contract SHA256 mismatch")
    if (digest != payload["training_contract_sha256"] or source.get("stage") != "libritts_text_audio"
            or source["model"]["name"] != ckpts["libritts_run_name"]
            or source["initialization"]["type"] != "s2c_ema"
            or source["initialization"]["parent_update"] != 70000
            or source["initialization"]["parent_sha256"] != ckpts["s2c_sha256"]):
        raise ValueError("LibriTTS run identity or S2c initialization differs")
    arch = source["model"]["arch"]
    if (arch.get("text_audio_only") is not True or arch.get("joint_av_text_ca")
            or arch.get("text_joint_attention") or arch.get("temporal_band_enabled")):
        raise ValueError("Expected LibriTTS pretraining with native audio-to-text cross-attention")
    if not (model.transformer.temporal_band_bidirectional and model.transformer.repa_projector is not None):
        raise ValueError("Expected downstream fixed AV/VA attention and WavLM REPA")
    target_model = config["model"]
    for key in ("depth", "dim", "heads", "text_dim", "ff_mult", "n_mm_layers", "n_text_layers",
                "ctc_sampling_ratios", "layer_indices_ctc", "qk_norm", "pe_attn_head", "conv_layers",
                "prompt_isolated_ca", "speaker_dim", "speaker_condition_start_layer"):
        if arch[key] != target_model["arch"][key]:
            raise ValueError(f"Incompatible text/audio architecture: {key}")
    if source["model"]["audio_representation"] != target_model["audio_representation"]:
        raise ValueError("Incompatible Semantic-VAE audio representation")
    spec = json.loads((Path(data["cache_root"]) / "state/latents/spec.json").read_text())
    required = {"normalization_sha256": data["expected_normalization_sha256"],
                "speaker_checkpoint_sha256": data["speaker_embedding_checkpoint_sha256"],
                "posterior_protocol": spec["extraction"]["protocol"],
                "codec_sha256": spec["checkpoint"]["ema_sha256"]}
    for key, expected in required.items():
        if source["data"].get(key) != expected:
            raise ValueError(f"Incompatible text/audio feature contract: {key}")
    source_tokens = read_vocabulary(ckpts["libritts_vocab_path"], source["data"]["vocab_sha256"])
    target_tokens = read_vocabulary(data["vocab_path"], data["expected_vocab_sha256"])
    source_index = {ch: index for index, ch in enumerate(source_tokens)}
    if not set(target_tokens).issubset(source_index):
        raise ValueError("LibriTTS vocabulary does not cover the downstream characters")
    token_rows = [source_index[ch] for ch in target_tokens]
    embedding_rows = [0] + [i + 1 for i in token_rows]  # row zero is filler
    ctc_rows = token_rows + [len(source_tokens), len(source_tokens) + 1]  # unused and blank
    remaps = {"transformer.text_embed.text_embed.weight": embedding_rows}
    trained_ctc = source["model"]["ctc_lambda"] > 0 and step - 1 > source["model"]["ctc_warmup_start"]
    for index, projector in enumerate(model.transformer.projectors_ctc if trained_ctc else []):
        output_index = len(projector.model) - 1
        for suffix in ("weight", "bias"):
            remaps[f"transformer.projectors_ctc.{index}.model.{output_index}.{suffix}"] = ctc_rows

    ema = payload["ema_model_state_dict"]
    if not bool(ema.get("initted")) or int(ema["step"]) != step:
        raise ValueError("LibriTTS EMA is not initialized at the requested update")
    if any(not k.startswith("ema_model.") for k in set(ema) - {"step", "initted"}):
        raise ValueError("Unexpected LibriTTS EMA parameter names")
    weights = {k.removeprefix("ema_model."): v for k, v in ema.items() if k.startswith("ema_model.")}
    target = model.state_dict()
    repa_keys = {f"transformer.repa_projector.{i}.{suffix}" for i in (0, 2, 4) for suffix in ("weight", "bias")}
    expected = set(target) - repa_keys
    if set(weights) != expected or not repa_keys <= target.keys():
        raise ValueError(f"Incompatible LibriTTS state: missing={sorted(expected - weights.keys())}, "
                         f"unexpected={sorted(weights.keys() - expected)}")
    # Text/audio training freezes the entire visual stream. Keep this run's seeded
    # initialization for that stream and for CTC heads when the parent never used CTC.
    ignored = sorted(key for key in weights if (
        key.startswith("transformer.video_embed.")
        or (key.startswith("transformer.transformer_blocks.") and key.split(".", 4)[3].startswith("v_"))
        or (not trained_ctc and key.startswith("transformer.projectors_ctc."))
    ))
    fresh = sorted(repa_keys.union(ignored))
    if not remaps.keys() <= weights.keys():
        raise ValueError("Missing LibriTTS vocabulary tensors")
    for key in ignored:
        del weights[key]
    for key, rows in remaps.items():
        source_rows = len(source_tokens) + (1 if key.endswith("text_embed.weight") else 2)
        if weights[key].shape[0] != source_rows:
            raise ValueError(f"Wrong number of LibriTTS vocabulary rows in {key}")
        weights[key] = weights[key].index_select(0, torch.tensor(rows, dtype=torch.long))
    for key, value in weights.items():
        if value.shape != target[key].shape:
            raise ValueError(f"Incompatible LibriTTS EMA tensor shape for {key}")
    if tuple(artifact["identity"]) != _identity(path):
        raise RuntimeError("LibriTTS parent changed during migration")
    model.load_state_dict({**weights, **{key: target[key] for key in fresh}}, strict=True)
    return {"parent_path": str(path.resolve()), "parent_stage": source["stage"], "parent_update": step,
            "parent_ema_step": step, "parent_contract_sha256": digest, "loaded_key_count": len(weights),
            "new_target_keys": fresh, "new_target_key_count": len(fresh), "ignored_source_keys": ignored,
            "loaded_keys": sorted(weights), "source_key_count": len(weights) + len(ignored),
            "target_key_count": len(target), "row_remappings": remaps,
            "parent_sha256": artifact["sha256"], "parent_run_name": ckpts["libritts_run_name"],
            "visual_weights_pretrained": False, "source_ctc_lambda": source["model"]["ctc_lambda"],
            "optimizer_restored": False}
