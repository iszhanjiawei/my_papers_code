import itertools
import unittest
from unittest.mock import patch

from aligndit.rl.cross_equal import balanced_batches, split_of, validate
from aligndit.rl.train_awm import main


def row(video, seconds, text):
    return dict(
        video_id=video,
        original_num_samples=int(seconds * 16000),
        video_frames_25hz=int(seconds * 25),
        latent_frames=int(seconds * 40),
        utterance_key=f"celebvdub/train/{video}/one",
        text=text,
    )


class CrossEqual(unittest.TestCase):
    def setUp(self):
        self.t = row("a", 6, "what do you think of the garden")
        other = next(str(i) for i in range(100) if split_of(str(i)) == split_of("a"))
        self.r = row(other, 2, "time for lunch")
        self.p = dict(
            target_key=self.t["utterance_key"],
            reference_key=self.r["utterance_key"],
            protocol="s2",
            ref_regime="short",
            cosine=0.15,
            wavlm_cosine=0.15,
        )

    def test_both_speakers_and_text(self):
        validate(self.t, self.r, self.p)
        for key, value in [("cosine", 0.151), ("wavlm_cosine", 0.151), ("protocol", "s1")]:
            with self.assertRaises(ValueError):
                validate(self.t, self.r, dict(self.p, **{key: value}))
        for change in (dict(video_id="a"), dict(text="the garden")):
            with self.assertRaises(ValueError):
                validate(self.t, dict(self.r, **change), self.p)

    def test_duration_on_every_clock(self):
        for key in ("original_num_samples", "video_frames_25hz", "latent_frames"):
            with self.assertRaises(ValueError):
                validate(dict(self.t, **{key: self.t[key] - 1}), self.r, self.p)
        ref = row(self.r["video_id"], 3, self.r["text"])
        with self.assertRaises(ValueError):
            validate(self.t, ref, dict(self.p, ref_regime="standard"))
        validate(row("a", 9, self.t["text"]), ref, dict(self.p, ref_regime="standard"))

    def test_balanced(self):
        pairs = [dict(target_key=f"{tag}/{i}", ref_regime=tag) for tag in ("short", "standard") for i in range(40)]
        batches = list(itertools.islice(balanced_batches(pairs, 666), 10))
        self.assertEqual(len({x["target_key"] for batch in batches for x in batch}), 80)
        for b in batches:
            self.assertEqual([p["ref_regime"] for p in b], ["short"] * 4 + ["standard"] * 4)
            self.assertEqual({p["protocol"] for p in b}, {"s2"})

    def test_new_cli(self):
        import tempfile

        with tempfile.TemporaryDirectory() as out:
            with (
                patch("sys.argv", ["train", "--cross-equal", "--output", out]),
                patch("aligndit.rl.train_awm.run") as run,
            ):
                main()
            a = run.call_args.args[0]
            self.assertEqual((a.weights, a.same_conditions, a.steps, a.dev_conditions), ([1] * 4, 0, 1000, 256))
