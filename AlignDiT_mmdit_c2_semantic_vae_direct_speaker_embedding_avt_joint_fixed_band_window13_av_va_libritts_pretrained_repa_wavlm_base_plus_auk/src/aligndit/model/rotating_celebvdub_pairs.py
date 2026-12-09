"""Deterministic speaker-quality reference rotation for the full-coverage epoch."""

import json
from pathlib import Path

import numpy as np
import torch

from aligndit.celebvdub_quality_sampling import DUAL_THRESHOLD, MAX_SCORE_GAP, select_quality_epoch
from aligndit.model.semantic_vae_dataset import CrossUtteranceDataset, sha256_file


class RotatingCelebVDubPairs(CrossUtteranceDataset):
    def __init__(self, source, pair_manifest):
        super().__init__(source, pair_manifest)
        bundle = Path(pair_manifest).parent
        summary = json.loads((bundle / "summary.json").read_text())
        if (summary["source_manifest_sha256"] != sha256_file(source.manifest_path)
                or summary["epoch"]["sha256"] != sha256_file(pair_manifest)
                or summary["pool"]["sha256"] != sha256_file(bundle / "pairs.jsonl")):
            raise ValueError("CelebV-Dub source, epoch or rotation pool differs from the audited bundle")
        self.pair_contract = {
            "epoch_sha256": summary["epoch"]["sha256"], "pool_sha256": summary["pool"]["sha256"],
            "seed": summary["seed"], "pairs_per_epoch": len(self.pairs), "mode": "retain_coverage_rotation",
        }
        self._seed = int(summary["seed"])
        records = source.records
        self._seconds = [r["duration_seconds"] for r in records]
        self._frames = np.asarray([r["latent_frames"] for r in records], dtype=np.int64)
        indices = {r["utterance_key"]: i for i, r in enumerate(records)}
        self._refs = [[] for _ in records]
        with (bundle / "pairs.jsonl").open() as stream:
            for row in map(json.loads, stream):
                i, j = indices[row["target_key"]], indices[row["reference_key"]]
                self._refs[i].append((j, row["cam_cosine"], row["wavlm_cosine"]))
        self._targets = [i for i, refs in enumerate(self._refs) if refs]
        self._epoch_zero = np.asarray(self.pairs, dtype=np.int32)
        self.pairs = torch.tensor(self._epoch_zero, dtype=torch.int32).share_memory_()
        self._epoch = 0

        # Sort each epoch by A+B length and map ranks back into epoch-zero slots.
        # This upper envelope lets the static distributed sampler keep identical
        # batch counts and a valid frame budget at every rotation and on resume.
        self._slots = np.argsort(self._frames[self._epoch_zero].sum(axis=1), kind="stable")
        primary_bounds, extra_bounds = [], []
        for i in self._targets:
            refs = self._refs[i]
            best = max(min(c, w) for _, c, w in refs)
            floor = best - MAX_SCORE_GAP
            if best >= DUAL_THRESHOLD:
                floor = max(floor, DUAL_THRESHOLD)
            primary_bounds.append(self._frames[i] + max(
                self._frames[j] for j, c, w in refs if min(c, w) >= floor))
            extra_bounds.extend(self._frames[i] + self._frames[j] for j, c, w in refs if min(c, w) >= DUAL_THRESHOLD)
        extras = len(self) - len(primary_bounds)
        if extras:
            primary_bounds.extend(sorted(extra_bounds)[-extras:])
        self._budget_frames = np.empty(len(self), dtype=np.int64)
        self._budget_frames[self._slots] = sorted(primary_bounds)
        if np.any(self._frames[self._epoch_zero].sum(axis=1) > self._budget_frames):
            raise ValueError("Initial pairs exceed the computed combined frame bounds")

    def set_epoch(self, epoch):
        if epoch == self._epoch:
            return
        if epoch == 0:
            pairs = self._epoch_zero
        else:
            selected = select_quality_epoch(self._targets, self._refs, self._seconds, self._seed, epoch)
            chosen = np.asarray([(i, edge[0]) for i, edge in selected], dtype=np.int32)
            lengths = self._frames[chosen].sum(axis=1)
            order = np.argsort(lengths, kind="stable")
            if len(chosen) != len(self) or np.any(lengths[order] > self._budget_frames[self._slots]):
                raise RuntimeError(f"Invalid CelebV-Dub epoch size or frame budget at epoch {epoch}")
            pairs = np.empty_like(chosen)
            pairs[self._slots] = chosen[order]
        # Persistent DataLoader workers share this table. Only update between epochs.
        self.pairs.copy_(torch.from_numpy(pairs))
        self._epoch = epoch

    def get_frame_len(self, index):
        return int(self._budget_frames[index])
