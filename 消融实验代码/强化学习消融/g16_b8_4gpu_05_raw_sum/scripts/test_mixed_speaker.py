import unittest

from aligndit.rl.mixed_speaker import mixed_batches


def native(i):
    return [dict(target_key=f"train/{i}/{j}", reference_key=f"train/ref/{j}", protocol="s2",
                 ref_regime="short" if j < 4 else "standard") for j in range(8)]


def extra(i):
    return [dict(target_key=f"speakervid/train/t{j}/clip", reference_key=f"speakervid/train/r{j}/c{i}",
                 ref_regime="short" if j < 2 else "standard", target_samples_16khz=112000,
                 reference_samples_16khz=28800 if j < 2 else 38400, cosine=0., wavlm_cosine=0.,
                 protocol="s2") for j in range(4)]


class ScheduleTest(unittest.TestCase):
    def test_order_and_resume(self):
        targets = extra(0) + extra(1)
        a, b = mixed_batches([native(0), native(1)], targets)
        self.assertEqual(a[:2], native(0)[:2])
        self.assertEqual(a[2:4], extra(0)[:2])
        self.assertEqual(a[4:6], native(0)[4:6])
        self.assertEqual(b[6:], extra(1)[2:])
        self.assertEqual(b, list(mixed_batches([native(1)], targets[4:]))[0])

    def test_reject_invalid(self):
        for invalid in (extra(0) * 2, extra(1)[::-1], extra(1)[:3], extra(0)[:1] * 2 + extra(0)[2:]):
            with self.assertRaises(ValueError):
                list(mixed_batches([native(0), native(1)], invalid))
        with self.assertRaises(ValueError):
            list(mixed_batches([native(0)] * 2, extra(0) + extra(1)))
