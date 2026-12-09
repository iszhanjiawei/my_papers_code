"""Find corroborated cross-video references for targets without a jointly strong reference."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from prepare_celebvdub_auk_pairs import (
    CAM_ROOT, MANIFEST, MANIFEST_SHA, RAW_ROOT, different_content, embeddings,
    screen_waveform_overlap, words,
)


THRESHOLD = .70


def scan_pool(path, index):
    covered, strong, cross = set(), set(), set()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            i = index[row["target_key"]]
            covered.add(i)
            if min(row["cam_cosine"], row["wavlm_cosine"]) >= THRESHOLD:
                strong.add(i)
            if row["tier"].startswith("cross_video"):
                j = index[row["reference_key"]]
                cross.add((min(i, j), max(i, j)))
    return covered, strong, cross, digest.hexdigest()


def witness(i, j, peers, cam, wavlm, tokens, faces):
    """A third different utterance must agree with both sides in both voice models."""
    if not len(peers):
        return None
    joint = np.minimum.reduce([vectors[peers] @ vectors[k] for vectors in (cam, wavlm) for k in (i, j)])
    for pos in np.flatnonzero(joint >= .62):
        k = int(peers[pos])
        if k in (i, j):
            continue
        if k in faces and any(q in faces and faces[q] @ faces[k] < .25 for q in (i, j)):
            continue
        if different_content(tokens[i], tokens[k]) and different_content(tokens[j], tokens[k]):
            return k
    return None


def search(rows, cam, wavlm, faces, weak, existing, device):
    tokens = [words(row["text"]) for row in rows]
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["video_id"]].append(i)
    groups = {key: np.array(value) for key, value in groups.items()}
    videos = [row["video_id"] for row in rows]
    torch.set_float32_matmul_precision("highest")
    cv, wv = (torch.from_numpy(x).to(device) for x in (cam, wavlm))
    if torch.device(device).type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    seen = set()
    candidates = []
    witnesses = {}
    stats = Counter()
    for start in range(0, len(weak), 128):
        batch = weak[start:start + 128]
        c, w = cv[batch] @ cv.T, wv[batch] @ wv.T
        for pos, j in ((c >= THRESHOLD - 1e-5) & (w >= THRESHOLD - 1e-5)).nonzero().cpu().tolist():
            i = batch[pos]
            if videos[i] == videos[j]:
                continue
            edge = (min(i, j), max(i, j))
            if edge in seen or edge in existing:
                continue
            seen.add(edge)
            a, b = edge
            ca, wa = float(cam[a] @ cam[b]), float(wavlm[a] @ wavlm[b])
            if min(ca, wa) < THRESHOLD or max(ca, wa) >= .9999:
                continue
            stats["cross_video_dual_threshold"] += 1
            if not different_content(tokens[a], tokens[b]):
                continue
            f = float(faces[a] @ faces[b]) if a in faces and b in faces else None
            if f is not None and f < .25:
                continue
            if f is not None and f >= .75:
                tier = "cross_video_face_voice"
            else:
                # Follow the source corpus's stronger audio-only cross-video
                # threshold. Even very high scores here require corroboration.
                if min(ca, wa) < .72:
                    continue
                k = witness(a, b, groups[videos[a]], cam, wavlm, tokens, faces)
                if k is None:
                    k = witness(a, b, groups[videos[b]], cam, wavlm, tokens, faces)
                if k is None:
                    continue
                witnesses[edge] = k
                tier = "cross_video_voice"
            candidates.append((a, b, ca, wa, tier, f))
    return candidates, witnesses, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path, help="Previously verified cross-utterance pool")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the additional edges")
    parser.add_argument("--packed-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = MANIFEST.read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA:
        raise ValueError("Expected canonical CelebV-Dub training inventory")
    rows = list(map(json.loads, manifest.splitlines()))
    index = {r["utterance_key"]: i for i, r in enumerate(rows)}
    base_report = json.loads((args.bundle / "summary.json").read_text())
    covered, strong, existing, pool_hash = scan_pool(args.bundle / "pairs.jsonl", index)
    if base_report["pool"]["sha256"] != pool_hash:
        raise ValueError("Source pair inventory checksum mismatch")
    weak = sorted(set(range(len(rows))) - strong)
    face_path = args.bundle / "face_evidence.npz"
    face_hash = hashlib.sha256(face_path.read_bytes()).hexdigest()
    if face_hash != base_report["source"]["face_cache_sha256"]:
        raise ValueError("Source face cache checksum mismatch")
    with np.load(face_path, allow_pickle=False) as face_data:
        faces = dict(zip(face_data["indices"], face_data["embeddings"]))
    cam = embeddings(rows, CAM_ROOT, args.packed_dir, "cam.npy", 192)
    wavlm = embeddings(rows, RAW_ROOT, args.packed_dir, "secondary.npy", 256)
    candidates, witnesses, stats = search(rows, cam, wavlm, faces, weak, existing, args.device)
    print(f"{len(candidates)} independently supported unordered candidates for waveform checks", flush=True)
    verified = screen_waveform_overlap(rows, candidates, RAW_ROOT)
    promoted = {k for i, j, *_ in verified for k in (i, j)} - strong
    recovered = promoted - covered
    records = []
    for a, b, c, w, tier, f in verified:
        for i, j in ((a, b), (b, a)):
            row = dict(target_key=rows[i]["utterance_key"], reference_key=rows[j]["utterance_key"],
                       target_seconds=rows[i]["duration_seconds"], reference_seconds=rows[j]["duration_seconds"],
                       cam_cosine=c, wavlm_cosine=w, tier=tier)
            if f is not None:
                row["face_cosine"] = f
            if (a, b) in witnesses:
                row["witness_key"] = rows[witnesses[(a, b)]]["utterance_key"]
            records.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        out = Path(staging) / "data"
        out.mkdir()
        path = out / "additional_pairs.jsonl"
        with path.open("w") as stream:
            for row in sorted(records, key=lambda r: (r["target_key"], r["reference_key"])):
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
        report = dict(source_pool_sha256=pool_hash, source_manifest_sha256=MANIFEST_SHA,
                      source_faces_sha256=face_hash, directed_pairs_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      dual_threshold=THRESHOLD, prior_strong_targets=len(strong), searched_targets=len(weak),
                      **stats, supported_unordered=len(candidates), waveform_rejected=len(candidates)-len(verified),
                      new_unordered_by_tier=dict(Counter(x[4] for x in verified)), new_directed=len(records),
                      promoted_targets=len(promoted), promoted_target_hours=sum(rows[i]["duration_seconds"] for i in promoted)/3600,
                      previously_uncovered_targets=len(recovered),
                      previously_uncovered_hours=sum(rows[i]["duration_seconds"] for i in recovered)/3600)
        (out / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        out.rename(args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
