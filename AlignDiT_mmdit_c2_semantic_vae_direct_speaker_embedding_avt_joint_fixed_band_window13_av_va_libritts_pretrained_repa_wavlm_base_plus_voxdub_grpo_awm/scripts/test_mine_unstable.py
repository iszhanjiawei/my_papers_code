"""Offline checks for selection semantics, deterministic batched noise and safe resume."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from mine_unstable import GROUP, candidates, grade, resume, rollout_group, select


class FakeSource:
    device = torch.device("cpu")

    def __init__(self):
        self.model = SimpleNamespace(sample=self.sample)

    @staticmethod
    def sample(cond, duration, **kwargs):
        assert kwargs.get("seed") is None
        draws = torch.stack([torch.randn(duration, 3) for _ in range(len(cond))])
        return None, [draws]

    @staticmethod
    def rollout(condition, seed, nfe):
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(1, condition.video.shape[1], 3, generator=generator), None

    @staticmethod
    def decode(endpoint, cond):
        return endpoint.flatten()


class MiningTests(unittest.TestCase):
    def test_gating(self):
        self.assertEqual(grade(1, [], 10), "gt_error")
        self.assertEqual(grade(0, [0, 0, 1, 0], 10), "A")
        self.assertEqual(grade(0, [0, 1, 2, 3], 10), "B")
        self.assertEqual(grade(0, [1, 2, 3, 2], 10), "C")
        self.assertEqual(grade(0, [1, 1, 1, 1], 10), "tie")
        self.assertEqual(grade(0, [0, 1, 2, 10], 10), "outlier")
        with self.assertRaises(ValueError):
            grade(0, [0, 1], 10)

    def test_unique_refs_and_fallback(self):
        rows = [{"reference_key": k, "tier": t} for k, t in [("a", "C"), ("a", "A"), ("b", "C"), ("c", "B")]]
        self.assertEqual(select(rows, 3, False), [rows[1], rows[3]])
        self.assertEqual(select(rows, 3, True), [rows[1], rows[3], rows[2]])
        self.assertEqual(select(rows, 1, True), [rows[1]])

    def test_batched_fresh_noise(self):
        cond = SimpleNamespace(
            prompt=torch.zeros(1, 2, 3),
            video=torch.zeros(1, 10, 3),
            tokens=torch.zeros(1, 6),
            speaker=torch.zeros(1, 12),
            prompt_frames=2,
            target_frames=8,
        )
        before = torch.random.get_rng_state()
        a, b, c = [rollout_group(FakeSource(), cond, seed, verify=True) for seed in (33, 33, 34)]
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(len(a), GROUP)
        self.assertTrue(torch.equal(torch.stack(a), torch.stack(b)))
        self.assertFalse(torch.equal(torch.stack(a), torch.stack(c)))
        self.assertFalse(torch.equal(a[0], a[1]))

    def test_train_boundary_and_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:

            def row(video, text, seconds):
                return {
                    "split": "train",
                    "video_id": video,
                    "utterance_key": f"train/{video}/s",
                    "text": text,
                    "text_norm": text,
                    "num_samples": seconds * 16000,
                    "latent_frames": seconds * 40,
                    "mouth_frames": seconds * 25,
                }

            t, r = row("t", "we know we know it", 7), row("r", "another sentence", 2)
            records = {q["utterance_key"]: q for q in [t, r]}
            p = {
                "target_key": t["utterance_key"],
                "reference_key": r["utterance_key"],
                "cosine": 0.0,
                "wavlm_cosine": 0.0,
            }
            self.assertEqual(candidates([p], records, Path(tmp)), [])
            t["text_norm"] = t["text"] = "we know it"
            self.assertEqual(candidates([p], records, Path(tmp)), [p])
            t["split"] = r["split"] = "val"
            with self.assertRaises(ValueError):
                candidates([p], records, Path(tmp))

    def test_partial_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.jsonl"
            pair = {"target_key": "train/t/s"}
            row = dict(pair, gt_edits=0, edits=[0, 1, 0, 0], words=10, tier="A")
            path.write_text(json.dumps(row) + "\n{")
            self.assertEqual(resume(path, [pair]), [row])
            self.assertTrue(path.read_text().endswith("\n"))
            with self.assertRaises(ValueError):
                resume(path, [{"target_key": "other"}])


if __name__ == "__main__":
    unittest.main()
