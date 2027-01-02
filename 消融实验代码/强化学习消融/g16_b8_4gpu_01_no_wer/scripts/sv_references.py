"""Build prompts by slicing SpeakerVid PCM between CTC-aligned words.

Source scripts/dual_v4_env.sh first. Run verify --rank 0 and --rank 1 on
separate GPUs. After both finish, run extract --kind for each of svae, camp,
and wavlm. Then run publish. The bank matches the JSONL order exactly.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np
import soundfile as sf

import extract_dual_v4 as stage
from voxdub_prep.common import DIR, VOCAB, lines, sha, write

BASE = Path("/zjw524/datasets/speakervid_grpo_v1")
MAN = BASE / "manifests"
EXCLUDE = MAN / "excluded_ids.txt"
WORK = BASE / "references"
WORDS = stage.WORKSPACE / "crossdub_eval/design_v2/words"
WHISPER = "/zjw524/projects/data/faster-whisper-large-v3"
ALLOWED = set(VOCAB.read_text().splitlines())
STEPS = {"short": (160, 200), "standard": (201, 300)}
SHARDS = 2


def encoded(rows):
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()


def normalize(text):
    return re.findall("[a-z0-9]+", text.lower().replace("'", "").replace("’", ""))


def select(r):
    """Optimize both cuts within CTC inter-word gaps. Slice raw samples only."""
    raw = Path(r["wav"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != r["audio_sha256"]:
        raise ValueError(r["wav"])
    pcm, rate = sf.read(io.BytesIO(raw), dtype="int16")
    if rate != 16000 or pcm.shape != (r["samples"],):
        raise ValueError(r["wav"])
    n = len(pcm) // 160
    power = np.square(pcm[:160*n].astype(float).reshape(n, 160) / 32768).mean(1)
    db = 10 * np.log10(power + 1e-10)
    # Quiet on both sides of an interior edge. Original outer boundaries are
    # permitted intact. The length of natural quiet is also recorded below.
    quiet = db < np.percentile(db, 75) - 15
    sites = np.flatnonzero(quiet[1:] & quiet[:-1]) + 1
    w = r["words"]
    bounds = [[0]]
    for left, right in zip(w, w[1:]):
        lo, hi = round(left[1]*100)+4, round(right[0]*100)-4
        choices = sites[(sites >= lo) & (sites <= hi)]
        if len(choices) > 7:
            choices = choices[np.linspace(0, len(choices)-1, 7).round().astype(int)]
        bounds.append(choices.tolist())
    bounds.append([n])
    picked = {}
    # Dynamic range, CTC, and intact word/clip boundaries are a first pass.
    # Every accepted slice must independently pass ASR after cutting.
    for i, aa in enumerate(bounds):
        if not aa:
            continue
        for j in range(i+2, len(bounds)):
            bb = bounds[j]
            if not bb or bb[-1]-aa[0] < 160:
                continue
            if bb[0]-aa[-1] > 300:
                break
            text = " ".join(x[2] for x in w[i:j]).lower()
            if not set(text) <= ALLOWED or re.search("[0-9]", text) or len(normalize(text)) < 2:
                continue
            if np.mean(r["word_conf"][i:j]) < .48:
                continue
            first, last = round(100*w[i][0]), round(100*w[j-1][1])
            for a in aa:
                for b in bb:
                    d = b-a
                    if d < 160 or d > 300 or (last-first) < .43*d:
                        continue
                    tag = "short" if d <= 200 else "standard"
                    head = int(quiet[a:b].argmin())
                    tail = int(quiet[a:b][::-1].argmin())
                    whole = not a and b == n
                    score = (400*whole + 5*min(head,tail,12) + min(head,15) + min(tail,15)
                             + min(first-a,12) + min(b-last,12) + 4*(i==0) + 4*(j==len(w))
                             + 8*text.endswith((".", "?", "!")) + (8 if d <= STEPS[tag][0]+6 else 0))
                    token = (score, -abs(d-sum(STEPS[tag])//2), i, j, a, b)
                    if tag not in picked or token > picked[tag][0]:
                        picked[tag] = (token, text, head, tail)
    results = []
    for tag, ((score, _, i, j, a, b), text, head, tail) in picked.items():
        start, end = 160*a, 160*b
        code = r["id"].split("/")[-1]
        clip = f"ref_{code}_{start:06d}_{end:06d}"
        key = f"speakervid/train/{r['video_id']}/{clip}"
        if not re.fullmatch(r"speakervid/train/[a-zA-Z0-9_-]{11}/ref_[a-zA-Z0-9_-]+", key):
            raise ValueError(key)
        row = dict(key=key, video_id=r["video_id"], channel_id=r["channel_id"], text=text,
                   num_samples=end-start, source_key=r["stem"], source_wav=r["wav"],
                   source_sha256=r["audio_sha256"], start_sample=start, end_sample=end,
                   whole=start==0 and end==len(pcm), head_ms=10*head, tail_ms=10*tail,
                   word_interval=[i,j], ref_regime=tag, audio=str(WORK/"audio"/(key+".wav")),
                   reference_latent=str(WORK/DIR["svae"]/(key+".npy")),
                   reference_speaker_embedding=str(WORK/DIR["camp"]/(key+".npy")))
        results.append((row, pcm[start:end].copy()))
    return results


def verify(rank):
    from faster_whisper import WhisperModel

    digest = sha(EXCLUDE)
    blocked = set(EXCLUDE.read_text().splitlines())
    parents = [r for f in ("align.jsonl", "extra.jsonl") for r in lines(WORDS/f)
               if r["source"] == "SpeakerVid-5M" and r["video_id"] not in blocked]
    assert blocked and parents and len({r["video_id"] for r in parents}) == len(parents)
    rows = parents[rank::SHARDS]
    print("parents", len(parents), "shard", rank, len(rows), digest)
    with ThreadPoolExecutor(10) as pool:
        tasks = [pool.submit(select, r) for r in rows]
        model = WhisperModel(WHISPER, device="cuda", device_index=0, compute_type="float16",
                             num_workers=4, cpu_threads=1, local_files_only=True)
        candidates = [pair for task in tasks for pair in task.result()]
    print("candidates", Counter(r["ref_regime"] for r, _ in candidates))

    def check(pair):
        row, pcm = pair
        segments, _ = model.transcribe(pcm.astype(np.float32)/32768, language="en",
                                       beam_size=5, temperature=0, condition_on_previous_text=False)
        row["whisper"] = " ".join(s.text.strip() for s in segments).strip()
        if normalize(row["text"]) != normalize(row["whisper"]):
            return row
        buf = io.BytesIO()
        sf.write(buf, pcm, 16000, format="WAV", subtype="PCM_16")
        write(Path(row["audio"]), buf.getvalue())
        row["audio_sha256"] = hashlib.sha256(buf.getvalue()).hexdigest()
        return row

    good, bad = [], []
    with ThreadPoolExecutor(4) as pool:
        for k, row in enumerate(pool.map(check, candidates), 1):
            (good if "audio_sha256" in row else bad).append(row)
            if k % 100 == 0 or k == len(candidates):
                print(f"asr {k}/{len(candidates)} accepted", Counter(r["ref_regime"] for r in good))
    assert sha(EXCLUDE) == digest and good
    write(WORK/f"rejected{rank}.jsonl", encoded(bad))
    write(WORK/f"verified{rank}.jsonl", encoded(good))


def checked_rows():
    rows = [r for i in range(SHARDS) for r in lines(WORK/f"verified{i}.jsonl")]
    rows.sort(key=lambda r: r["key"])
    assert rows and len(rows) == len({r["key"] for r in rows})
    blocked = set(EXCLUDE.read_text().splitlines())
    if not blocked or any(r["video_id"] in blocked for r in rows):
        raise ValueError("SpeakerVid prompt in excluded sets")

    def check(r):
        a, b = STEPS[r["ref_regime"]]
        n = r["num_samples"]
        if not (160*a <= n <= 160*b and n == r["end_sample"] - r["start_sample"]):
            raise ValueError(r["key"])
        if not normalize(r["text"]) or normalize(r["text"]) != normalize(r["whisper"]):
            raise ValueError(r["key"])
        path = Path(r["audio"])
        raw = path.read_bytes()
        if not path.is_absolute() or hashlib.sha256(raw).hexdigest() != r["audio_sha256"]:
            raise ValueError(path)
        # Re-measure on the final cut with the identical criterion as sv_targets.
        x, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if sr != 16000 or x.shape != (n,) or not np.any(x):
            raise ValueError(path)
        energy = 10 * np.log10(1e-10 + np.square(x.reshape(-1, 160)).mean(axis=1))
        low = energy < np.quantile(energy, 0.75) - 18
        r.update(head_ms=int(low.argmin()) * 10, tail_ms=int(low[::-1].argmin()) * 10)
        return dict(r, utterance_key=r["key"], media_audio=str(path), audio_path=str(path),
                    latent_frames=(n + 399)//400)

    with ThreadPoolExecutor(12) as pool:
        inputs = list(pool.map(check, rows))
    return rows, inputs, hashlib.sha256(encoded(rows)).hexdigest()


def extract(kind):
    stage.ROOT = WORK
    rows, inputs, digest = checked_rows()
    print(kind, len(rows), digest)
    stamp = WORK / f"{kind}.inputs"
    if stamp.exists() and stamp.read_text() != digest:
        raise ValueError(f"Changed manifest for {kind}")
    write(stamp, digest.encode())
    outputs = (stage.extract_speaker_bank(inputs) if kind == "wavlm"
               else stage.extract_arrays(kind, inputs))
    stage.jsonfile(WORK / f"{kind}.outputs.json", dict(sha256=digest, files=outputs))


def publish():
    rows, inputs, digest = checked_rows()
    records = {}
    for kind in ("camp", "svae", "wavlm"):
        meta = json.loads((WORK / f"{kind}.outputs.json").read_bytes())
        if meta["sha256"] != digest:
            raise ValueError(f"{kind} outputs with wrong input digest")
        records.update(meta["files"])

    def validate(r):
        raw = Path(r["source_wav"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != r["source_sha256"]:
            raise ValueError("Source WAV has changed")
        pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
        original = pcm[r["start_sample"]:r["end_sample"]]
        actual, rate = sf.read(r["audio"], dtype="int16")
        if sr != 16000 or rate != sr or not np.array_equal(original, actual):
            raise ValueError(f"Prompt is not an exact source slice: {r['key']}")
        features = {}
        for kind in ("svae", "camp"):
            relative = f"{DIR[kind]}/{r['key']}.npy"
            if sha(WORK / relative) != records[relative]:
                raise ValueError(relative)
            feature = np.load(WORK / relative, allow_pickle=False)
            stage.validate(kind, r, feature)
            features[kind] = feature
        return features["camp"]

    if sha(WORK / "wavlm.npz") != records["wavlm.npz"]:
        raise ValueError("Changed WavLM speaker bank")
    keys = [r["key"] for r in rows]
    with np.load(WORK / "wavlm.npz", allow_pickle=False) as bank:
        match = dict(zip(bank["keys"].tolist(), bank["vectors"], strict=True))
        wavlm = np.stack([match[k] for k in keys])
        wavlm /= np.linalg.norm(wavlm, axis=1, keepdims=True)
    with ThreadPoolExecutor(12) as pool:
        camp = np.stack(list(pool.map(validate, inputs)))
    for vectors, dim in ((camp, 192), (wavlm, 256)):
        assert vectors.shape == (len(rows), dim)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    buf = io.BytesIO()
    np.savez(buf, keys=keys, camp=camp, wavlm=wavlm)
    write(MAN / "refs.npz", buf.getvalue())
    write(MAN / "refs.jsonl", encoded(rows))
    stage.jsonfile(MAN / "refs.verified.json", {
        "refs.jsonl": digest, "refs.npz": sha(MAN / "refs.npz"),
        "excluded_ids.txt": sha(EXCLUDE), "count": len(rows),
        "videos": len({r["video_id"] for r in rows}), "channels": len({r["channel_id"] for r in rows}),
        "natural100": sum(min(r["head_ms"], r["tail_ms"]) >= 100 for r in rows),
        "whole": sum(r["whole"] for r in rows),
        "asr_check": "faster-whisper-large-v3/beam5/en, normalize() exact",
        "regimes": Counter(r["ref_regime"] for r in rows),
    })
    print("verified and published", Counter(r["ref_regime"] for r in rows), digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "extract", "publish"])
    parser.add_argument("--rank", type=int, choices=range(SHARDS))
    parser.add_argument("--kind", choices=["svae", "camp", "wavlm"])
    args = parser.parse_args()
    if args.action == "verify":
        if args.rank is None:
            parser.error("verify requires --rank")
        verify(args.rank)
    elif args.action == "extract":
        if not args.kind:
            parser.error("extract requires --kind")
        extract(args.kind)
    else:
        publish()
