"""Run with the project training environment and CUDA_VISIBLE_DEVICES=''."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from aligndit.rl.awm_model import AWMSource
from aligndit.rl.reward_worker import CorpusEvaluators
from aligndit.rl.rewards import RewardScorer
from aligndit.rl.speakervid_condition import cache_key, validate


class SpeakerVidConditionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.pair = dict(
            target_key="speakervid/train/target/clip.a",
            reference_key="speakervid/train/ref/clip.b",
            protocol="s2",
            ref_regime="short",
            cosine=0.15,
            wavlm_cosine=0.15,
            target_samples_16khz=96000,
            reference_samples_16khz=32000,
            target_text="Hello.",
            reference_text="Good morning.",
            target_audio=str(root / "target.wav"),
            reference_audio=str(root / "ref.wav"),
            mouth_video=str(root / "mouth.mp4"),
            video_40hz=str(root / "video.npy"),
            reference_latent=str(root / "latent.npy"),
            reference_speaker_embedding=str(root / "speaker.npy"),
        )
        self.source = SimpleNamespace(
            device="cpu",
            mean=np.zeros(64, np.float32),
            std=np.ones(64, np.float32),
            model=SimpleNamespace(vocab_char_map={}),
            records={},
        )

    def test_validate(self):
        validate(self.pair)
        validate(dict(self.pair, ref_regime="standard", target_samples_16khz=144000, reference_samples_16khz=48000))
        for change in (
            dict(reference_key="speakervid/train/target/other"),
            dict(reference_key="speakervid/train/../ref"),
            dict(target_key="speakervid/test/target/other"),
            dict(protocol="s1"),
            dict(cosine=0.151),
            dict(wavlm_cosine=float("nan")),
            dict(target_samples_16khz=80000),
            dict(ref_regime="standard", reference_samples_16khz=48000),
            dict(reference_samples_16khz=25599),
            dict(target_samples_16khz=144001),
            dict(num_frames=102),
            dict(target_samples_16khz=80000, reference_samples_16khz=26600),  # too long at 25 Hz
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(dict(self.pair, **change))

    def make_condition(self):
        pair = self.pair
        np.save(pair["reference_speaker_embedding"], np.eye(1, 192, dtype=np.float32)[0])
        np.save(pair["reference_latent"], np.ones((80, 64), np.float32))
        np.save(pair["video_40hz"], np.ones((240, 1024), np.float32))
        return AWMSource.condition(self.source, pair)

    def test_policy_only_uses_reference_features_and_target_video(self):
        condition = self.make_condition()
        self.assertEqual((condition.prompt_frames, condition.target_frames), (80, 240))
        self.assertEqual(condition.target_samples, 96000)
        self.assertEqual(condition.prompt.shape, (1, 80, 64))
        self.assertEqual(condition.video.shape, (1, 320, 1024))
        self.assertTrue((condition.video[:, :80] == 0).all())
        self.assertTrue((condition.video[:, 80:] == 1).all())
        self.assertEqual(condition.speaker.shape, (1, 192))
        np.save(self.pair["video_40hz"], np.ones((150, 1024), np.float32))
        with self.assertRaises(ValueError):
            AWMSource.condition(self.source, self.pair)

    @patch("torchaudio.save")
    def test_scorer_and_worker(self, save):
        condition = self.make_condition()
        pair = self.pair
        # Fake the subprocess. All tensors and operations are on CPU.
        scorer = RewardScorer(self.root, self.root, torch.device("cuda:0"))
        scorer.worker = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO('{"rewards": {}, "wer_counts": {}}\n'))
        scorer.score(pair if hasattr(scorer, "training_texts") else condition, torch.ones(96000))
        save.assert_called_once()
        request = json.loads(scorer.worker.stdin.getvalue())
        for name in ("target_audio", "reference_audio", "target_key", "reference_key"):
            self.assertEqual(request[name], pair[name])
        self.assertEqual(request["mouth"], pair["mouth_video"])
        self.assertEqual(request["text"], pair["target_text"])
        worker = CorpusEvaluators.__new__(CorpusEvaluators)
        worker.cache = self.root / "cache"
        worker.transcribe = Mock(return_value=(1.0, {"edits": 0, "words": 1}))
        worker.speaker = Mock(return_value=torch.ones(1, 2))
        worker.emotion = Mock(return_value=torch.ones(1, 2))
        worker.av = SimpleNamespace(get_feats=Mock(return_value=torch.ones(150, 2)))
        result = worker.score(request)
        for key in ("text", "sync", "spk", "emo"):
            self.assertAlmostEqual(result["rewards"][key], 1.0, places=5)
        self.assertEqual(str(worker.speaker.call_args_list[0].args[0]), pair["reference_audio"])
        self.assertEqual(str(worker.emotion.call_args_list[0].args[0]), pair["target_audio"])
        self.assertEqual(worker.av.get_feats.call_args_list[0].args[0], (pair["mouth_video"], pair["target_audio"]))
        self.assertTrue((worker.cache / "speaker" / cache_key(pair["reference_key"])).is_file())
        self.assertTrue((worker.cache / "avhubert" / "speakervid/train/target/clip.a.npy").is_file())
        # Other prompts can use the same target. Changing a dotted stem must miss the reference cache.
        worker.score(dict(request, reference_key="speakervid/train/ref/clip.c", reference_audio="other.wav"))
        self.assertEqual(worker.speaker.call_count, 4)
        self.assertEqual(worker.emotion.call_count, 3)
        self.assertEqual(worker.av.get_feats.call_count, 3)


if __name__ == "__main__":
    unittest.main()
