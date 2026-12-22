"""Offline checks for selection semantics, deterministic batched noise and safe resume."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from mine_unstable import (
    GROUP,
    candidates,
    grade,
    next_pass,
    ordered_jobs,
    resume,
    rollout_group,
    rollout_seed,
    save_status,
    select,
    verify_contract,
)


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

    def test_no_fallback_to_wrong_groups(self):
        rows = [
            {"reference_key": k, "target_key": k + t, "tier": t}
            for k, t in [("a", "C"), ("a", "A"), ("b", "C"), ("c", "B")]
        ]
        self.assertEqual(select(rows, 3, False), [rows[1], rows[3]])
        self.assertEqual(select(rows, 3, True), [rows[1], rows[3]])
        self.assertEqual(select(rows, 1, True), [rows[1]])

    def test_migrate_quota_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "protocol.json"
            old = {"quota": 800, "seed": 666}
            verify_contract(path, old)
            with self.assertRaises(ValueError):
                verify_contract(path, {"quota": 1600, "seed": 667})
            updated = dict(old, quota=1600)
            verify_contract(path, updated)
            self.assertEqual(json.loads(path.read_bytes()), updated)
            self.assertEqual(json.loads(path.with_name("protocol.800.json").read_bytes()), old)

    def test_resume_repeat_only_eligible_without_counting_duplicates(self):
        pairs = [{"target_key": str(i), "reference_key": str(i + 10)} for i in range(4)]
        rows = [
            dict(
                p, seed=rollout_seed(p), words=10, gt_edits=int(i == 3), edits=edits, tier=grade(int(i == 3), edits, 10)
            )
            for i, (p, edits) in enumerate(zip(pairs, ([0, 1, 0, 1], [0] * 4, [1, 1, 1, 2], []), strict=True))
        ]
        used = {"10"}
        self.assertEqual(next_pass(pairs, rows[:1], used), [(p, 0, None) for p in pairs[1:]])
        self.assertEqual(next_pass(pairs, rows, used), [(p, 1, 10) for p in pairs[1:3]])
        retried = dict(rows[1], attempt=1, seed=rollout_seed(pairs[1], 1), edits=[1, 0, 0, 0], tier="A")
        self.assertNotEqual(retried["seed"], rows[1]["seed"])
        rows.append(retried)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            path = out / "scores.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(resume(path, pairs), rows)
            save_status(out, rows, 3, len(pairs))
            status = json.loads((out / "summary.json").read_bytes())
            self.assertEqual((status["unique_processed"], status["retry_groups"], status["selected"]), (4, 1, 2))
            self.assertFalse(status["finished"])
            path.write_text(path.read_text() + json.dumps(retried) + "\n")
            with self.assertRaises(ValueError):
                resume(path, pairs)

    def test_two_workers_do_not_claim_same_reference(self):
        def submit(fn, p, attempt, words):
            return SimpleNamespace(result=lambda: dict(p, tier="A"))

        workers = [SimpleNamespace(submit=submit) for _ in range(2)]
        tasks = [
            ({"target_key": str(i), "reference_key": k}, 0, None) for i, k in enumerate(["a", "b", "a", "c", "b", "d"])
        ]
        used = set()
        records = list(ordered_jobs(tasks, workers, used))
        self.assertEqual([r["tier"] for r in records], ["A", "A", "used_reference", "A", "used_reference", "A"])
        self.assertEqual(used, set("abcd"))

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
            pair = {"target_key": "train/t/s", "reference_key": "train/r/s"}
            row = dict(pair, seed=rollout_seed(pair), gt_edits=0, edits=[0, 1, 0, 0], words=10, tier="A")
            path.write_text(json.dumps(row) + "\n{")
            self.assertEqual(resume(path, [pair]), [row])
            self.assertTrue(path.read_text().endswith("\n"))
            with self.assertRaises(ValueError):
                resume(path, [{"target_key": "other"}])


if __name__ == "__main__":
    unittest.main()
