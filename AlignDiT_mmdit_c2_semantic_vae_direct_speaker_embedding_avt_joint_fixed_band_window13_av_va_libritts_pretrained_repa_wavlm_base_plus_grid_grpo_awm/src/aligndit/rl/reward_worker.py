"""Persistent inference worker for the GRID ASR, AV, SV and emotion evaluators."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback

import numpy as np
import torch
import torch.nn.functional as F


from aligndit.script.eval.grid_eval_inputs import artifact_path, validate_receipt, word_edit_counts
from aligndit.script.eval.grid_s1_common import normalize_text
from aligndit.script.misc.grid_sources import _mouth_digest, load_mouth_frames, mouth_frame_paths


def normalized_word_count(text):
    return word_edit_counts(normalize_text(text), "")[1]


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
    class MouthReader(AVHubertFeatureReader):
        def load_image(self, path):
            return self.images

    return MouthReader(str(data_root / "large_vox_iter5.pt"), custom_utils=avhubert_utils)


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

        self.corpus = data_root / "GRID_svae1000k_sample_seed666_fp32"
        self.extraction = json.loads((self.corpus / "complete.json").read_text())["extraction_sha256"]
        with (self.corpus / "manifests/train.jsonl").open() as handle:
            self.rows = {r["utterance_key"]: r for r in map(json.loads, handle)}
        pretrain = Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/alignDiT_pretrain_models")
        self.cache = cache_root / "grid_reward_features_v1" / self.extraction
        self.device = torch.device("cuda", cuda_index)
        torch.cuda.set_device(self.device)
        self.asr = WhisperModel(str(data_root / "faster-whisper-large-v3"), device="cuda",
                                device_index=cuda_index, compute_type="float16", local_files_only=True)
        self.emo = AutoModel(model=str(data_root / "emotion2vec_plus_large"),
                             disable_update=True, device=str(self.device), disable_pbar=True)
        self.spk = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", config_path=None,
                                    wavlm_ckpt_path=str(pretrain / "wavlm_large_s3prl.pt"))
        state = torch.load(pretrain / "wavlm_large_finetune.pth", weights_only=True, map_location="cpu")["model"]
        del state["loss_calculator.projection.weight"]
        self.spk.load_state_dict(state, strict=True)
        del state
        self.spk = self.spk.to(self.device).eval()
        self.av = load_av_reader(data_root)

    def transcribe(self, path, target_text):
        segments, _ = self.asr.transcribe(str(path), beam_size=5, language="en")
        hypothesis = " ".join(segment.text.strip() for segment in segments)
        edits, words = word_edit_counts(normalize_text(target_text), normalize_text(hypothesis))
        return 1.0 - edits / words, {"edits": edits, "words": words}

    @lru_cache(maxsize=4)
    def audio(self, key):
        row = self.rows[key]
        if not validate_receipt(self.corpus, row, "audio", self.extraction):
            raise ValueError(f"Missing canonical GRID audio for {key}")
        return artifact_path(self.corpus, row, "audio")

    @lru_cache(maxsize=1)
    def mouth(self, key):
        row = self.rows[key]
        source = row["source"]
        paths = mouth_frame_paths(source["mouth_dir"])
        if ([path.name for path in paths] != source["mouth_frame_names"]
                or _mouth_digest(paths) != source["mouth_sha256"]):
            raise ValueError(f"GRID mouth frames differ from training inventory for {key}")
        return self.av.transform(load_mouth_frames(source))[..., None]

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
        target_key, ref_key = request["target_key"], request["reference_key"]
        target, ref = self.rows[target_key], self.rows[ref_key]
        if request["text"] != target["text"] or target["speaker"] != ref["speaker"]:
            raise ValueError(f"Invalid GRID reward pairing: {target_key} and {ref_key}")
        gen = Path(request["wave"])
        gt, ref_wav = self.audio(target_key), self.audio(ref_key)
        target_file = Path(target["audio_relative_path"]).with_suffix(".npy")
        ref_file = Path(ref["audio_relative_path"]).with_suffix(".npy")
        r_text, counts = self.transcribe(gen, target["text"])
        spk_ref = cached_feature(self.cache / "speaker" / ref_file, lambda: self.speaker(ref_wav))
        r_spk = F.cosine_similarity(spk_ref, self.speaker(gen)).item()
        emotion_gt = cached_feature(self.cache / "emotion" / target_file, lambda: self.emotion(gt))
        r_emo = F.cosine_similarity(emotion_gt, self.emotion(gen)).item()
        mouth = target["source"]["mouth_dir"]
        self.av.images = self.mouth(target_key)
        joint_gt = cached_feature(self.cache / "avhubert" / target_file, lambda: self.av.get_feats((mouth, str(gt))))
        joint_gen = self.av.get_feats((mouth, str(gen))).cpu()
        if joint_gen.shape != (target["source_video_frames"], 1024):
            raise ValueError(f"Invalid joint GRID features for {target_key}: {tuple(joint_gen.shape)}")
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

