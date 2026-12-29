"""SpeakerVid training-only conditions with an independent reward-cache namespace."""

from pathlib import Path

import numpy as np
import torch


def cache_key(key):
    """Retain the complete source/clip key, including any dots in the stem."""
    parts = key.split("/")
    if len(parts) != 4 or parts[:2] != ["speakervid", "train"] or any(p in {"", ".", ".."} for p in parts):
        raise ValueError(f"Invalid SpeakerVid training key: {key!r}")
    return Path(key + ".npy")


def validate(pair):
    t, r = (cache_key(pair[k]) for k in ("target_key", "reference_key"))
    if (
        pair["protocol"] != "s2"
        or t.parent == r.parent
        or pair["ref_regime"] not in ("short", "standard")
        or not all(-1 <= pair[k] <= 0.15 for k in ("cosine", "wavlm_cosine"))
    ):
        raise ValueError(f"Invalid SpeakerVid speaker pair: {t} {r}")
    samples, ref = pair["target_samples_16khz"], pair["reference_samples_16khz"]
    short = pair["ref_regime"] == "short"
    if (
        type(samples) is not int
        or type(ref) is not int
        or not 80000 <= samples <= 144000
        or not (25600 <= ref <= 32000 if short else 32000 < ref <= 48000)
    ):
        raise ValueError(f"Invalid SpeakerVid sample counts: {samples} {ref}")
    frames = pair.get("num_frames", (samples + 320) // 640)
    if type(frames) is not int or abs(samples - frames * 640) > 640:
        raise ValueError(f"Mismatched SpeakerVid video duration: {t}")
    for a, b, hz in (
        (samples, ref, 16000),
        (frames, (ref + 639) // 640, 25),
        ((samples + 399) // 400, (ref + 399) // 400, 40),
    ):
        if a + b > 12 * hz or b * 100 > (25 if short else 30) * (a + b):
            raise ValueError(f"Invalid SpeakerVid duration or reference share at {hz} Hz: {t} {r}")


def condition(source, pair):
    """Only reference audio features and the silent target video can enter the policy."""
    from aligndit.model.speaker_embedding import validate_speaker_embedding_array
    from aligndit.rl.awm_model import DubbingCondition
    from aligndit.script.eval.infer_setting2_dubbing import geometry, model_text
    from f5_tts.model.utils import list_str_to_idx

    validate(pair)
    voice = np.load(pair["reference_speaker_embedding"], allow_pickle=False)
    validate_speaker_embedding_array(voice, source=pair["reference_speaker_embedding"])
    latent = np.load(pair["reference_latent"], allow_pickle=False)
    video = np.load(pair["video_40hz"], allow_pickle=False)
    samples = pair["target_samples_16khz"]
    if (
        latent.shape != ((pair["reference_samples_16khz"] + 399) // 400, 64)
        or video.shape != ((samples + 399) // 400, 1024)
        or latent.dtype != np.float32
        or video.dtype != np.float32
        or not np.isfinite(latent).all()
        or not np.isfinite(video).all()
    ):
        raise ValueError(f"Invalid SpeakerVid inputs for {pair['target_key']} and {pair['reference_key']}")
    text = model_text(pair["reference_text"], pair["target_text"])
    prompt, full_video, p, t, total = geometry(latent, video, text, source.mean, source.std)
    if total > 480:
        raise ValueError("SpeakerVid text extension exceeds the 12 s policy context")
    return DubbingCondition(
        target_key=pair["target_key"],
        reference_key=pair["reference_key"],
        target_text=pair["target_text"],
        target_audio=Path(pair["target_audio"]),
        reference_audio=Path(pair["reference_audio"]),
        mouth=Path(pair["mouth_video"]),
        prompt=torch.from_numpy(prompt)[None].to(source.device),
        video=torch.from_numpy(full_video)[None].to(source.device),
        speaker=torch.from_numpy(voice)[None].to(source.device),
        tokens=list_str_to_idx([text], source.model.vocab_char_map).to(source.device),
        prompt_frames=p,
        target_frames=t,
        target_samples=samples,
    )
