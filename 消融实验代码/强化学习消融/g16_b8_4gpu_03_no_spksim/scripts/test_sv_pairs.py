import unittest
from collections import Counter

import numpy as np

from sv_pairs import plan, safe_text


class PairPlanTest(unittest.TestCase):
    def test_overlap(self):
        self.assertFalse(safe_text("They live in the small village", "in the city"))
        self.assertTrue(safe_text("Rain is falling", "It takes time"))

    def test_balanced_without_repeating_edges(self):
        targets = [dict(key=f"speakervid/train/t{i}/clip", video_id=f"t{i}", channel_id=f"ct{i}",
                        text="They are standing together.", num_samples=112000, frames=175,
                        head_ms=20, tail_ms=0, audio="a", video_40hz="b", mouth_video="c") for i in range(489)]
        refs = [dict(key=f"speakervid/train/r{i}/clip", video_id=f"r{i}", channel_id=f"cr{i}",
                     text="It's sunny.", num_samples=27200 if i % 2 else 43840,
                     ref_regime="short" if i % 2 else "standard", audio="a",
                     head_ms=30, tail_ms=120, reference_latent="l", reference_speaker_embedding="s")
                for i in range(64)]
        score = np.zeros((len(targets), len(refs)))
        sim = {"camp": score.copy(), "wavlm": score.copy()}
        sim["camp"][:, 0] = .16
        sim["wavlm"][:, 1] = .16
        pairs = list(plan(targets, refs, sim))
        self.assertEqual(len({(p["target_key"], p["reference_key"]) for p in pairs}), 4000)
        self.assertEqual(set(Counter(p["target_key"] for p in pairs).values()), {8, 9})
        for i in range(0, len(pairs), 4):
            batch = pairs[i:i+4]
            self.assertEqual(len({p["target_key"] for p in batch}), 4)
            self.assertEqual(len({p["reference_key"] for p in batch}), 4)
            self.assertEqual([p["ref_regime"] for p in batch], ["short"]*2 + ["standard"]*2)
            for p in batch:
                self.assertNotIn(p["reference_key"], (refs[0]["key"], refs[1]["key"]))
                self.assertEqual(p["target_text"], "they are standing together.")
