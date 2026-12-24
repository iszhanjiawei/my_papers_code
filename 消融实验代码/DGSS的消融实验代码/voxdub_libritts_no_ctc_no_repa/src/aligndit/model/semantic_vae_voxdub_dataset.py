"""Verified VoxDub training inventory for the existing Semantic-VAE REPA model."""

from pathlib import Path

import numpy as np

from aligndit.model.repa import validate_repa_cache_metadata
from aligndit.model.semantic_vae_dataset import (
    CELEBVDUB_VIDEO_DIM,
    SEMANTIC_VAE_FEATURE,
    SEMANTIC_VAE_LATENT_DIM,
    VIDEO_40HZ_FEATURE,
    SemanticVaeCelebVDubDataset,
    _ctc_lengths,
    _load_vocab,
    _read_json,
    _read_jsonl,
    _regular_file,
    sha256_file,
)
from aligndit.model.speaker_embedding import (
    DEFAULT_SPEAKER_EMBEDDING_DIM,
    validate_speaker_cache_metadata,
)

VOXDUB_DATASET_NAME = "VoxDub80h"
LATENT_SPEC = {
    "dimension": SEMANTIC_VAE_LATENT_DIM,
    "dtype": "float32",
    "frame_rate_hz": 40.0,
    "hop_length_samples": 400,
    "mode": "fixed_posterior_sample",
    "sample_rate": 16_000,
}


def validate_voxdub_ready(cache_root, *, inventory_sha256, train_sha256):
    marker = _regular_file(Path(cache_root) / "state/ready.json", label="VoxDub training-ready marker")
    readiness = _read_json(marker, label="VoxDub training-ready marker")
    expected = {
        "status": "ready",
        "inventory_sha256": inventory_sha256,
        "train_sha256": train_sha256,
    }
    if any(readiness.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"VoxDub readiness does not match the configured inventory: {marker}")
    return readiness


class SemanticVaeVoxDubDataset(SemanticVaeCelebVDubDataset):
    """Read the v1 VoxDub train split while reusing the original feature IO and collation."""

    def __init__(
        self,
        *,
        manifest_path,
        cache_root,
        normalization_path,
        vocab_path,
        expected_manifest_sha256,
        expected_inventory_sha256,
        expected_normalization_sha256,
        expected_vocab_sha256,
        expected_record_count,
        expected_split_counts,
        expected_ctc_infeasible_count,
        speaker_embedding_cache_dir,
        speaker_embedding_dim,
        speaker_embedding_model_id,
        speaker_embedding_checkpoint_sha256,
        repa_feature_cache_dir,
        repa_feature_dim,
        repa_model_id,
        repa_model_revision,
        repa_checkpoint_sha256,
        repa_teacher_layer,
    ):
        self.cache_root = Path(cache_root).expanduser().resolve(strict=True)
        validate_voxdub_ready(self.cache_root, inventory_sha256=expected_inventory_sha256,
                              train_sha256=expected_manifest_sha256)
        manifest_dir = self.cache_root / "manifests"
        self.manifest_path = _regular_file(manifest_path, label="VoxDub train manifest")
        if self.manifest_path != manifest_dir / "train.jsonl":
            raise ValueError("VoxDub training requires the finalized VoxDub train.jsonl under its cache root")
        self._check_manifest(self.manifest_path, expected_manifest_sha256)
        inventory_path = _regular_file(manifest_dir / "inventory.jsonl", label="VoxDub full inventory")
        self._check_manifest(inventory_path, expected_inventory_sha256)
        if (set(expected_split_counts) != {"train", "val", "test"}
                or any(type(count) is not int or count <= 0 for count in expected_split_counts.values())
                or expected_split_counts["train"] != expected_record_count):
            raise ValueError("VoxDub requires positive train, val and test counts matching the experiment")
        inventory_count = sum(expected_split_counts.values())
        metadata = _read_json(_regular_file(manifest_dir / "inventory_meta.json", label="VoxDub inventory metadata"),
                              label="VoxDub inventory metadata")
        if metadata.get("dataset") != VOXDUB_DATASET_NAME or metadata.get("latent_spec") != LATENT_SPEC:
            raise RuntimeError("Unexpected VoxDub inventory identity or Semantic-VAE latent specification")
        for path, count, expected_hash in (
            (self.manifest_path, expected_record_count, expected_manifest_sha256),
            (inventory_path, inventory_count, expected_inventory_sha256),
        ):
            entry = metadata["manifests"][path.name]
            if (entry.get("count"), entry.get("sha256"), entry.get("size_bytes")) != (
                count, expected_hash, path.stat().st_size
            ):
                raise RuntimeError(f"VoxDub manifest and inventory metadata disagree: {path}")
        total_frames = 0
        for split, count in expected_split_counts.items():
            stats = metadata["splits"][split]
            if stats.get("count") != count or metadata["manifests"][f"{split}.jsonl"].get("count") != count:
                raise RuntimeError(f"VoxDub {split} inventory count mismatch")
            total_frames += stats["latent_frames"]
        for stage, feature, frames_key in (
            ("latents", SEMANTIC_VAE_FEATURE, "total_latent_frames"),
            ("video_40hz", VIDEO_40HZ_FEATURE, "total_target_frames"),
        ):
            folder = self.cache_root / "state" / stage
            write_guard = folder / "WRITE_ACTIVE.json"
            if write_guard.exists() or write_guard.is_symlink():
                raise RuntimeError(f"VoxDub {stage} writer is still active: {write_guard}")
            marker = _regular_file(folder / "complete.json", label=f"VoxDub {stage} completion")
            complete = _read_json(marker, label=f"VoxDub {stage} completion")
            expected = {
                "cache_schema_version": 1,
                "feature": feature,
                "selection": {"mode": "full"},
                "count": inventory_count,
                "manifest_sha256": expected_inventory_sha256,
                frames_key: total_frames,
            }
            if any(complete.get(k) != v for k, v in expected.items()):
                raise RuntimeError(f"Invalid VoxDub {stage} completion metadata: {marker}")

        norm_path = _regular_file(normalization_path, label="LibriSpeech latent normalization")
        self._check_manifest(norm_path, expected_normalization_sha256)
        if metadata.get("normalization_sha256") != expected_normalization_sha256:
            raise RuntimeError("VoxDub inventory was built with a different latent normalization")
        norm = _read_json(norm_path, label="LibriSpeech latent normalization")
        if (norm.get("channel_count") != SEMANTIC_VAE_LATENT_DIM or norm.get("feature") != SEMANTIC_VAE_FEATURE
                or norm.get("method") != "per_channel_population_mean_std_float64_welford_v1"
                or norm.get("scope") != "train"):
            raise RuntimeError("VoxDub requires the original LibriSpeech-train latent normalization")
        self.latent_mean = np.asarray(norm["mean"], dtype=np.float32)
        self.latent_std = np.asarray(norm["std"], dtype=np.float32)
        for values in (self.latent_mean, self.latent_std):
            if values.shape != (SEMANTIC_VAE_LATENT_DIM,) or not np.isfinite(values).all():
                raise ValueError("Invalid Semantic-VAE normalization statistics")
        if np.any(self.latent_std <= 0):
            raise ValueError("Invalid Semantic-VAE normalization deviation")
        vocab, vocab_hash = _load_vocab(_regular_file(vocab_path, label="VoxDub vocabulary"))
        if vocab_hash != expected_vocab_sha256 or metadata.get("vocab_sha256") != vocab_hash:
            raise RuntimeError("VoxDub inventory vocabulary hash mismatch")
        records = _read_jsonl(self.manifest_path)
        if len(records) != expected_record_count:
            raise RuntimeError(f"Expected {expected_record_count} VoxDub training samples, got {len(records)}")
        seen = set()
        ctc_infeasible = 0
        for row in records:
            key, text = row["utterance_key"], row["text"]
            samples, frames = row["num_samples"], row["latent_frames"]
            if (row["split"] != "train" or key != f"train/{row['video_id']}/{row['segment_id']}"
                    or key in seen or key != row["key"] or row["audio_relative_path"] != key + ".wav"):
                raise ValueError(f"Invalid or duplicate VoxDub train sample key: {key!r}")
            if not text or any(character not in vocab for character in text):
                raise ValueError(f"Empty transcript or character outside the vocabulary for {key}")
            if (type(samples) is not int or samples <= 0 or type(frames) is not int
                    or frames != (samples + 399) // 400 or row["padded_num_samples"] != frames * 400
                    or row["latent_dim"] != SEMANTIC_VAE_LATENT_DIM or row["video_dim"] != CELEBVDUB_VIDEO_DIM
                    or row["latent_relative_path"] != f"latents/{key}.npy"
                    or row["video_40hz_relative_path"] != f"video_40hz/{key}.npy"):
                raise ValueError(f"Invalid VoxDub waveform, latent or video metadata for {key}")
            target, repeats, minimum = _ctc_lengths(text, vocab)
            feasible = frames >= minimum
            if (row["ctc_target_length"], row["ctc_adjacent_repeats"], row["ctc_min_input_frames"]) != (
                target, repeats, minimum
            ) or row["ctc_feasible_40hz"] is not feasible:
                raise ValueError(f"Invalid VoxDub 40-Hz CTC metadata for {key}")
            seen.add(key)
            ctc_infeasible += int(not feasible)
        if ctc_infeasible != expected_ctc_infeasible_count:
            raise RuntimeError(f"Unexpected VoxDub CTC-infeasible count: {ctc_infeasible}")
        self.records = records
        self.ctc_infeasible_count = ctc_infeasible
        self.ctc_feasible_count = len(records) - ctc_infeasible

        if speaker_embedding_dim != DEFAULT_SPEAKER_EMBEDDING_DIM:
            raise ValueError("VoxDub requires frozen 192-D CAM++ speaker vectors")
        self.speaker_embedding_dim = speaker_embedding_dim
        self.speaker_embedding_cache_dir = Path(speaker_embedding_cache_dir).resolve(strict=True)
        cam_metadata = validate_speaker_cache_metadata(
            self.speaker_embedding_cache_dir, expected_dim=speaker_embedding_dim,
            model_id=speaker_embedding_model_id, checkpoint_sha256=speaker_embedding_checkpoint_sha256,
        )
        self.speaker_embedding_contract = self._receipt(self.speaker_embedding_cache_dir, cam_metadata)
        speaker_coverage = _read_json(self.speaker_embedding_cache_dir / "coverage_report.json",
                                      label="VoxDub CAM++ coverage")
        if (cam_metadata.get("expected_count") != inventory_count
                or speaker_coverage.get("split_counts") != expected_split_counts):
            raise RuntimeError("VoxDub CAM++ coverage must include its complete train/val/test inventory")

        self.repa_feature_dim = repa_feature_dim
        if repa_feature_cache_dir is None:
            self.repa_feature_cache_dir = None
            self.repa_feature_contract = None
            return
        self.repa_feature_cache_dir = Path(repa_feature_cache_dir).resolve(strict=True)
        repa_metadata = validate_repa_cache_metadata(
            self.repa_feature_cache_dir, expected_manifest_sha256=expected_manifest_sha256,
            expected_count=expected_record_count, expected_dim=repa_feature_dim, model_id=repa_model_id,
            model_revision=repa_model_revision, checkpoint_sha256=repa_checkpoint_sha256,
            teacher_layer=repa_teacher_layer,
        )
        self.repa_feature_contract = self._receipt(self.repa_feature_cache_dir, repa_metadata)

    @staticmethod
    def _check_manifest(path, expected_sha256):
        if sha256_file(path) != expected_sha256:
            raise RuntimeError(f"VoxDub artifact SHA256 mismatch: {path}")

    @staticmethod
    def _receipt(directory, metadata):
        return {
            **metadata,
            "cache_dir": str(directory),
            "metadata_sha256": sha256_file(directory / "metadata.json"),
            "coverage_report_sha256": sha256_file(directory / "coverage_report.json"),
        }
