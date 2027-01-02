"""Build one frozen sequence of 4,000 SpeakerVid edges shared by the two GRPO runs."""
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aligndit.rl.experiment_data import _words, overlapping_text
from aligndit.rl.speakervid_condition import validate

ROOT = Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/datasets/speakervid_grpo_v1/manifests")
SEED = 666
MODELS = {"camp": 192, "wavlm": 256}


def sha(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def freeze(name, data):
    path = ROOT / name
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen dataset would change: {path}")
        return
    temp = path.with_suffix(".partial")
    temp.write_bytes(data)
    temp.replace(path)


def load(name, n, rows=None):
    with np.load(ROOT / f"{name}.npz", allow_pickle=False) as data:
        if rows is not None and "keys" in data and list(data["keys"]) != [r["key"] for r in rows]:
            raise ValueError("Inconsistent speaker vector order")
        vectors = {k: data[k] for k in MODELS}
        for k, dim in MODELS.items():
            v = vectors[k]
            if v.shape != (n, dim) or not np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5):
                raise ValueError(f"Invalid {k} vectors for {name}")
        return vectors


def screen(name, bank, rejected):
    proof = json.loads((ROOT / f"{name}.verified.json").read_bytes())
    for item in (f"{name}.jsonl", f"{name}.npz", "excluded_ids.txt"):
        if sha(item) != proof[item]:
            raise ValueError(f"Unverified input: {item}")
    rows = list(map(json.loads, (ROOT / f"{name}.jsonl").read_bytes().splitlines()))
    if len(rows) != proof["count"] or len({r["key"] for r in rows}) != len(rows):
        raise ValueError(name)
    vec = load(name, len(rows), rows)
    # Both models must flag the SAME held-out utterance. Exclude the entire source video.
    hits = np.logical_and.reduce([vec[k] @ bank[k].T >= 0.50 for k in MODELS]).any(axis=1)
    rejected.update(r["video_id"] for r, hit in zip(rows, hits) if hit)
    print(name, "input", len(rows), "voice hits", hits.sum())
    return rows, vec


def subset(data, rejected):
    rows, vec = data
    keep = [i for i, r in enumerate(rows) if r["video_id"] not in rejected and r.get("wer", 0) <= 0.20]
    return [rows[i] for i in keep], {k: v[keep] for k, v in vec.items()}


def safe_text(a, b):
    x, y = _words(a), _words(b)
    return (not overlapping_text(x, y) and not set(zip(x, x[1:])).intersection(zip(y, y[1:])))


def pair(t, r, camp, wav):
    p = dict(protocol="s2", selection="speakervid", target_key=t["key"], reference_key=r["key"],
             target_text=t["text"].strip().lower(), reference_text=r["text"].strip().lower(), target_audio=t["audio"], reference_audio=r["audio"],
             mouth_video=t["mouth_video"], video_40hz=t["video_40hz"], reference_latent=r["reference_latent"],
             reference_speaker_embedding=r["reference_speaker_embedding"], num_frames=t["frames"],
             target_samples_16khz=t["num_samples"], reference_samples_16khz=r["num_samples"],
             ref_regime=r["ref_regime"], cosine=float(camp), wavlm_cosine=float(wav),
             target_channel=t["channel_id"], reference_channel=r["channel_id"],
             target_edges_ms=[t["head_ms"], t["tail_ms"]], reference_edges_ms=[r["head_ms"], r["tail_ms"]])
    validate(p)
    return p


def plan(targets, refs, cos):
    rng = np.random.default_rng(SEED)
    n = len(targets)
    if n < 8:
        raise ValueError("Insufficient target coverage")
    # Each complete pass visits all targets exactly once. Keep batches distinct at pass boundaries.
    schedule = []
    while len(schedule) < 4000:
        order = rng.permutation(n).tolist()
        if len(schedule) % 4:
            tail = set(schedule[-(len(schedule) % 4):])
            order.sort(key=lambda i: i in tail)
        schedule.extend(order)
    uses = np.zeros(len(refs), dtype=int)
    duration = np.array([r["num_samples"] for r in refs])
    is_short = np.array([r["ref_regime"] == "short" for r in refs])
    natural = np.array([min(r["head_ms"], r["tail_ms"]) >= 100 for r in refs])
    eligible = (cos["camp"] <= 0.15) & (cos["wavlm"] <= 0.15)
    previous = defaultdict(set)
    for step in range(1000):
        slots = schedule[step * 4:step * 4 + 4]
        used = {targets[i]["video_id"] for i in slots}
        for pos, i in enumerate(slots):
            t = targets[i]
            short = pos < 2
            ok = eligible[i] & (is_short == short)
            for unit in (1, 400, 640):
                a = (t["num_samples"] + unit - 1) // unit
                b = (duration + unit - 1) // unit
                ok &= ((a + b) * unit <= 192000) & (100 * b <= (25 if short else 30) * (a + b))
            options = np.flatnonzero(ok)
            # Prefer natural 100 ms margins while spreading usage across prompts.
            cost = uses[options] / np.where(natural[options], 2., 1.) + rng.random(len(options)) * .45
            for j in options[np.argsort(cost)]:
                r = refs[j]
                if (r["video_id"] in used or r["video_id"] in previous[i] or t["channel_id"] == r["channel_id"]
                        or len(t["text"]) + len(r["text"]) + 3 >
                        (t["num_samples"] + 399) // 400 + (r["num_samples"] + 399) // 400
                        or not safe_text(t["text"], r["text"])):
                    continue
                used.add(r["video_id"])
                previous[i].add(r["video_id"])
                uses[j] += 1
                yield pair(t, r, cos["camp"][i, j], cos["wavlm"][i, j])
                break
            else:
                raise ValueError(f"No prompt for {t['key']} at {step} / {pos}, {len(options)} candidates")


def main():
    excluded = set((ROOT / "excluded_ids.txt").read_text().splitlines())
    bank = load("holdout", 2412)
    rejected = set()
    t = screen("targets", bank, rejected)
    r = screen("refs", bank, rejected)
    if any(row["video_id"] in excluded for row in t[0] + r[0]):
        raise ValueError("Excluded source video")
    targets, a = subset(t, rejected)
    refs, b = subset(r, rejected)
    print("eligible targets", len(targets), "prompts", Counter(x["ref_regime"] for x in refs))
    cos = {k: a[k] @ b[k].T for k in MODELS}
    pairs = list(plan(targets, refs, cos))
    if len({(p["target_key"], p["reference_key"]) for p in pairs}) != 4000:
        raise ValueError("Repeated pair")
    raw = b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in pairs)
    report = dict(seed=SEED, count=len(pairs), pairs_sha256=hashlib.sha256(raw).hexdigest(),
                  holdout_count=2412, excluded_ids=len(excluded), overlap=0,
                  voice_excluded_videos=len(rejected), voice_rule="same held-out row CAM++ and WavLM >= 0.5",
                  target_gt_max_wer=0.2, regimes=Counter(p["ref_regime"] for p in pairs),
                  inputs={name: sha(name) for name in ["targets.verified.json", "refs.verified.json",
                                                       "holdout.npz", "excluded_ids.txt"]},
                  max_pair_cosine={k: max(p[k] for p in pairs) for k in ("cosine", "wavlm_cosine")})
    for role in ("target", "reference"):
        counts = Counter(p[role + "_key"] for p in pairs)
        report[role] = dict(distinct=len(counts), videos=len({k.split("/")[2] for k in counts}),
                            channels=len({p[role + "_channel"] for p in pairs}),
                            natural100_unique=len({p[role + "_key"] for p in pairs if min(p[role + "_edges_ms"]) >= 100}),
                            natural100_uses=sum(min(p[role + "_edges_ms"]) >= 100 for p in pairs),
                            repeats=dict(Counter(counts.values())))
    vocab = set((ROOT.parents[2] / "projects/data/CelebVDub_char/vocab.txt").read_text().splitlines())
    unknown = set("".join(p[k] for p in pairs for k in ("target_text", "reference_text"))) - vocab
    if unknown:
        raise ValueError(f"Unsupported token(s) {unknown}")
    old = ROOT.parents[1] / "CrossDub-Bench/v2_vad/setting2/inference.jsonl"
    if old.exists():
        legacy = {r[k].split("/")[1] for r in map(json.loads, old.read_bytes().splitlines())
                  for k in ("id", "reference_id")}
        ids = {p[k].split("/")[2] for p in pairs for k in ("target_key", "reference_key")}
        report["legacy_v2_shared_videos"] = len(legacy & ids)
    freeze("pairs.jsonl", raw)
    freeze("pairs.verified.json", (json.dumps(report, sort_keys=True, indent=2) + "\n").encode())
    print(json.dumps(report))


if __name__ == "__main__":
    main()
