"""Load LibriTTS audio/text EMA into Foley with character-aware vocabulary transfer."""

import json
from pathlib import Path

import torch

from aligndit.model.semantic_vae_direct_migration import sha256_file
from aligndit.model.text_audio_checkpoint import contract_sha256


JOINT_TEXT_RUN = "AlignDiT_LibriTTS_text_audio_12AT6A_svae_speaker_a40_smallbatch_50k"
JOINT_TEXT_PINS = {
    "expected_parent_sha256": "4ee7dd9e1377728a042e75ebbbe70c2a12cd830c9b078afe13ebca289d03503c",
    "expected_parent_size": 5048750348,
    "expected_parent_contract_sha256": "88e16bfe6a0c393bd4236e70a1bebd824713cc00c06bbb709e3a530d433f236f",
    "expected_parent_update": 50000,
}


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def verify_parent_file(checkpoint_path, ckpts):
    path = Path(checkpoint_path).resolve(strict=True)
    if ckpts["libritts_run_name"] == JOINT_TEXT_RUN:
        if any(ckpts.get(key) != value for key, value in JOINT_TEXT_PINS.items()):
            raise ValueError("Unexpected identity pins for the 12AT LibriTTS parent")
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


def _expected_unshared_keys():
    # The parent updates text as a third stream through twelve joint blocks.
    # None of those projections has an equivalent in the new static text KV path.
    ignored = {"transformer.text_joint_proj.weight", "transformer.text_joint_proj.bias"}
    fresh = set()
    for layer in range(12):
        block = f"transformer.transformer_blocks.{layer}."
        for module in ("t_attn_norm.linear", "t_attn.to_q", "t_attn.to_k", "t_attn.to_v", "t_attn.to_out.0",
                       "t_ff.ff.0.0", "t_ff.ff.2"):
            ignored.update(block + module + "." + suffix for suffix in ("weight", "bias"))
        ignored.update(block + "t_attn." + norm + ".weight" for norm in ("q_norm", "k_norm"))
        for module in ("cross_attn_ada", "v_cross_attn_ada", "cross_attn.audio_cross_q", "cross_attn.v_cond_cross_q",
                       "cross_attn.text_cross_kv", "cross_attn.audio_cross_proj", "cross_attn.v_cond_cross_proj"):
            fresh.update(block + module + "." + suffix for suffix in ("weight", "bias"))
        for norm in ("audio_cross_q_norm", "v_cond_cross_q_norm", "text_cross_k_norm"):
            fresh.add(block + "cross_attn." + norm + ".weight")
    return ignored, fresh


def validate_transfer_keys(source, target):
    ignored, fresh = _expected_unshared_keys()
    source_keys, target_keys = set(source), set(target)
    if len(source_keys) != 802:
        raise ValueError("Expected the 802 original LibriTTS EMA tensors")
    for label, actual, expected in (
        ("parent-only", source_keys - target_keys, ignored), ("target-only", target_keys - source_keys, fresh),
    ):
        if actual != expected:
            raise ValueError(f"Unexpected {label} tensors: missing={sorted(expected - actual)}, "
                             f"extra={sorted(actual - expected)}")
    return sorted(ignored), sorted(fresh)


def load_libritts_ema_into_model(model, checkpoint_path, config, *, verified_artifact=None):
    path = Path(checkpoint_path).resolve(strict=True)
    ckpts, data = config["ckpts"], config["datasets"]
    artifact = verified_artifact or verify_parent_file(path, ckpts)
    if artifact["path"] != str(path) or tuple(artifact["identity"]) != _identity(path):
        raise ValueError("LibriTTS parent changed after verification")
    joint_text = ckpts["libritts_run_name"] == JOINT_TEXT_RUN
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
            or source["initialization"]["parent_sha256"] != ckpts["s2c_sha256"]):
        raise ValueError("LibriTTS run identity or S2c initialization differs")
    arch = source["model"]["arch"]
    parent_mode = "text_joint_attention" if joint_text else "joint_av_text_ca"
    if not (arch.get("text_audio_only") and arch.get(parent_mode)) or arch.get("temporal_band_enabled"):
        raise ValueError(f"Expected text/audio pretraining with {parent_mode}")
    if not config["model"]["arch"].get("joint_av_text_ca") or not model.transformer.joint_av_text_ca:
        raise ValueError("Downstream model requires Foley audio/video text cross-attention")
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
    for index, projector in enumerate(model.transformer.projectors_ctc):
        output_index = len(projector.model) - 1
        for suffix in ("weight", "bias"):
            remaps[f"transformer.projectors_ctc.{index}.model.{output_index}.{suffix}"] = ctc_rows

    ema = payload["ema_model_state_dict"]
    if not bool(ema.get("initted")) or int(ema["step"]) != step:
        raise ValueError("LibriTTS EMA is not initialized at the requested update")
    weights = {k.removeprefix("ema_model."): v for k, v in ema.items() if k not in {"step", "initted"}}
    target = model.state_dict()
    if joint_text:
        ignored, fresh = validate_transfer_keys(weights, target)
    elif set(weights) == set(target):
        ignored, fresh = [], []
    else:
        raise ValueError("LibriTTS Foley EMA and downstream model must have the same parameter names")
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
