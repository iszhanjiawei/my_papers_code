"""Persistent inference worker for the CelebV-Dub ASR, AV, SV and emotion evaluators."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import string
import sys
import tempfile
import traceback

import numpy as np
import torch
import torch.nn.functional as F


@lru_cache(maxsize=1)
def _punctuation_table():
    from zhon.hanzi import punctuation

    return str.maketrans("", "", punctuation + string.punctuation)


def _normalized_text(text):
    return text.translate(_punctuation_table()).replace("  ", " ").lower()


def normalized_word_count(text):
    from jiwer import compute_measures

    normalized = _normalized_text(text)
    return compute_measures(normalized, "")["deletions"]


def corpus_path(key):
    parts = Path(key).parts
    if len(parts) != 4 or parts[0] != "celebvdub" or parts[1] not in {"train", "test"} or ".." in parts:
        raise ValueError(f"Invalid CelebV-Dub utterance key {key!r}")
    return Path(*parts[1:])


def cached_feature(path, compute):
    if path.exists():
        return torch.from_numpy(np.load(path, allow_pickle=False))
    value = compute().detach().float().cpu().contiguous()
    if not value.numel() or not torch.isfinite(value).all():
        raise ValueError(f"Nonfinite or empty reference feature for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            np.save(handle, value.numpy(), allow_pickle=False)
            handle.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return value


def load_av_reader(data_root):
    import fairseq
    from aligndit.script.misc import avhubert_utils
    from aligndit.script.misc.extract_avhubert import AVHubertFeatureReader

    user_dir = str(data_root / "av_hubert/avhubert/avhubert")
    fairseq.utils.import_user_module(argparse.Namespace(user_dir=user_dir))
    return AVHubertFeatureReader(str(data_root / "large_vox_iter5.pt"), custom_utils=avhubert_utils)


def joint_av_cosine(reference, generated):
    if reference.shape != generated.shape or generated.ndim != 2 or not generated.shape[0]:
        raise ValueError(f"Joint AV-HuBERT feature mismatch: {reference.shape} vs {generated.shape}")
    value = F.cosine_similarity(reference, generated, dim=1).mean().item()
    if not math.isfinite(value):
        raise ValueError("Nonfinite joint AV-HuBERT cosine")
    return value


class CorpusEvaluators:
    def __init__(self, data_root, cache_root, cuda_index):
        from faster_whisper import WhisperModel
        from funasr import AutoModel
        from f5_tts.eval.ecapa_tdnn import ECAPA_TDNN_SMALL

        self.corpus = data_root / "CelebVDub"
        self.cache = cache_root / "reward_features_v1"
        self.device = torch.device("cuda", cuda_index)
        torch.cuda.set_device(self.device)
        self.asr = WhisperModel(str(data_root / "faster-whisper-large-v3"), device="cuda",
                                device_index=cuda_index, compute_type="float16", local_files_only=True)
        self.emo = AutoModel(model=str(data_root / "emotion2vec_plus_large"),
                             disable_update=True, device=str(self.device), disable_pbar=True)
        self.spk = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", config_path=None,
                                    wavlm_ckpt_path=str(data_root / "wavlm_large_s3prl.pt"))
        state = torch.load(data_root / "wavlm_large_finetune.pth", weights_only=True, map_location="cpu")["model"]
        del state["loss_calculator.projection.weight"]
        self.spk.load_state_dict(state, strict=True)
        del state
        self.spk = self.spk.to(self.device).eval()
        self.av = load_av_reader(data_root)

    def transcribe(self, path, target_text):
        from jiwer import compute_measures

        segments, _ = self.asr.transcribe(str(path), beam_size=5, language="en")
        hypothesis = "".join(" " + segment.text for segment in segments)
        truth, decoded = map(_normalized_text, (target_text, hypothesis))
        metrics = compute_measures(truth, decoded)
        edits = sum(metrics[k] for k in ("substitutions", "deletions", "insertions"))
        words = sum(metrics[k] for k in ("substitutions", "deletions", "hits"))
        return 1.0 - metrics["wer"], {"edits": edits, "words": words}

    def speaker(self, path):
        import torchaudio

        wave, sr = torchaudio.load(str(path))
        wave = wave.mean(dim=0, keepdim=True)
        if sr != 16000:
            wave = torchaudio.functional.resample(wave, sr, 16000)
        return self.spk(wave.to(self.device)).cpu()

    def emotion(self, path):
        result = self.emo.generate(str(path), output_dir=None, granularity="utterance",
                                   extract_embedding=True, disable_pbar=True)
        return torch.as_tensor(result[0]["scores"], dtype=torch.float32).reshape(1, -1)

    @torch.inference_mode()
    def score(self, request):
        gen = Path(request["wave"])
        mouth = str(request["mouth"])
        if request["target_key"].startswith("speakervid/"):
            from aligndit.rl.speakervid_condition import cache_key

            target, ref = cache_key(request["target_key"]), cache_key(request["reference_key"])
            gt = Path(request["target_audio"])
            ref_wav = Path(request["reference_audio"])
            existing = None
        else:
            target = corpus_path(request["target_key"])
            ref = corpus_path(request["reference_key"])
            gt = self.corpus / "audio" / target.with_suffix(".wav")
            ref_wav = self.corpus / "audio" / ref.with_suffix(".wav")
            existing = self.corpus / "avhubert_feat" / target.with_suffix(".npy")
        r_text, counts = self.transcribe(gen, request["text"])
        spk_ref = cached_feature(self.cache / "speaker" / ref.with_suffix(".npy"),
                                 lambda: self.speaker(ref_wav))
        r_spk = F.cosine_similarity(spk_ref, self.speaker(gen)).item()
        emotion_gt = cached_feature(self.cache / "emotion" / target.with_suffix(".npy"),
                                    lambda: self.emotion(gt))
        r_emo = F.cosine_similarity(emotion_gt, self.emotion(gen)).item()

        if existing is not None and existing.is_file():
            joint_gt = torch.from_numpy(np.load(existing, allow_pickle=False))
        else:
            joint_gt = cached_feature(self.cache / "avhubert" / target.with_suffix(".npy"),
                                      lambda: self.av.get_feats((mouth, str(gt))))
        joint_gen = self.av.get_feats((mouth, str(gen))).cpu()
        r_sync = joint_av_cosine(joint_gt, joint_gen)
        values = {"text": r_text, "sync": r_sync, "spk": r_spk, "emo": r_emo}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError(f"Nonfinite reward in {values}")
        return {"rewards": values, "wer_counts": counts}


def main():
    # Third-party libraries print both Python and native logs. Keep the JSON stream independent.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    data, cache, device = sys.argv[1:]
    torch.set_num_threads(1)
    models = CorpusEvaluators(Path(data), Path(cache), int(device))
    for line in sys.stdin:
        try:
            result = models.score(json.loads(line))
        except Exception:
            result = {"error": traceback.format_exc()}
        print(json.dumps(result, allow_nan=False), file=output, flush=True)


if __name__ == "__main__":
    main()

