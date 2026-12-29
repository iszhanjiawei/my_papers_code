"""Regression tests for abrupt face motion during CelebV-Dub mouth extraction."""
import unittest

import numpy as np

from aligndit.script.misc import crop_mouth_celebvdub as crop


class TestMouthAlignment(unittest.TestCase):
    def setUp(self):
        self.mean = np.tile([128., 160.], (68, 1))
        self.mean[crop.STABLE_PNTS_IDS] = [[125, 118], [87, 100], [103, 102], [145, 102], [165, 100]]
        # Shift by a multiple of the 12-frame window to avoid subpixel resampling in the control frames.
        self.pixels = np.random.default_rng(666).integers(0, 256, (256, 600, 3), dtype=np.uint8)

    def check_track(self, shifts):
        frames = [np.roll(self.pixels, i * 5, axis=0) for i in range(len(shifts))]
        points = [self.mean + [x, 0] for x in shifts]
        patches = crop.crop_patch(frames, points, self.mean, crop.STABLE_PNTS_IDS, (256, 256), 12, 48, 68, 96, 96)
        self.assertEqual(patches.shape, (len(frames), 96, 96, 3))
        for p, img, x in zip(patches, frames, shifts):
            np.testing.assert_array_equal(p, img[112:208, 80+x:176+x])

    def test_normal_track_unchanged(self):
        self.check_track([5] * 20)

    def test_abrupt_first_and_last_frames_realign_independently(self):
        self.check_track([312] + [0] * 19 + [312])

    def test_negative_out_of_bounds_does_not_wrap(self):
        self.check_track([0] + [312]*19 + [0])

    def test_unusable_patch_fails_before_resize(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            crop.cut_patch(self.pixels, self.mean[48:68] + [0, 200], 48, 48)


if __name__ == "__main__":
    unittest.main()
