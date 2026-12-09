"""Build an AuK-style cross-utterance pair inventory from the CelebV-Dub train split."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import shutil
import tempfile
import unicodedata

import numpy as np

from celebvdub_pair_epoch import write_pair_bundle


DATA = Path("/zjw524/projects/data")
MANIFEST = DATA / "CelebVDub_svae1000k_sample_seed666_fp32/manifests/train.jsonl"
CAM_ROOT = DATA / "CelebVDub/campplus_spk_emb_zh_en_16k"
RAW_ROOT = Path("/zjw524/datasets/CelebV-Dub")
MANIFEST_SHA = "0d16d5c8f00eb25ee51c7de604299a37cace1bc0e65b7127a45420c433b4d395"
WAVLM_SHA = "c1bdb0fe6f9da2f84f7aba229b2531df1123277feefe7ef266735a7adec3e857"
CAM_KEYED_SHA = "ce20b383d9d5376133e5e7bf77f8bef713a75f9066c9f1630344decce5355446"


def words(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "").replace("'", "")
    return tuple(re.findall(r"[^\W_]+", text))


def different_content(first, second):
    if not first or not second:
        return False
    shorter, longer = sorted((first, second), key=lambda seq: (len(seq), seq))
    if set(shorter).isdisjoint(longer):
        return True
    match = SequenceMatcher(None, shorter, longer, autojunk=False)
    run = match.find_longest_match().size
    return (run < len(shorter) and not (run >= 3 and run >= .8 * len(shorter))
            and match.ratio() < .8)


def embeddings(rows, root, cache, name, dim):
    if cache and (cache / name).exists():
        matrix = np.load(cache / name, allow_pickle=False)
    else:
        def read(row):
            return np.load(root / Path(row["audio_relative_path"]).with_suffix(".npy"), allow_pickle=False)

        with ThreadPoolExecutor(max_workers=16) as executor:
            matrix = np.stack(list(executor.map(read, rows)))
    if matrix.shape != (len(rows), dim) or matrix.dtype != np.float32:
        raise ValueError(f"Invalid shape or dtype for {name}")
    if dim == 256:
        checksum = hashlib.sha256(matrix.astype("<f4", copy=False).tobytes()).hexdigest()
        expected = WAVLM_SHA
    else:
        digest = hashlib.sha256()
        for i in sorted(range(len(rows)), key=lambda i: rows[i]["utterance_key"]):
            digest.update(rows[i]["utterance_key"].encode() + b"\0")
            digest.update(matrix[i].astype("<f4", copy=False).tobytes())
        checksum, expected = digest.hexdigest(), CAM_KEYED_SHA
    if checksum != expected:
        raise ValueError(f"{name} checksum mismatch; verify train order and input files")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError(f"Invalid embeddings in {name}")
    return matrix / norms


def local_candidates(rows, cam, wavlm, tokens, face_vectors):
    videos = defaultdict(list)
    for i, row in enumerate(rows):
        videos[row["video_id"]].append(i)
    prefix = np.array([row["utterance_key"].rsplit("_", 1)[0] for row in rows])
    duration = np.array([row["duration_seconds"] for row in rows])
    edges = []
    for members in videos.values():
        indices = np.asarray(members)
        cam_scores = cam[indices] @ cam[indices].T
        wav_scores = wavlm[indices] @ wavlm[indices].T
        same_prefix = prefix[indices, None] == prefix[indices]
        short = np.minimum(duration[indices, None], duration[indices]) < 2.0
        official = same_prefix & ((cam_scores >= .65) |
                                  ((cam_scores >= .30) & (wav_scores >= .36)) |
                                  ((cam_scores >= .20) & (wav_scores >= .60)))
        same_video = (cam_scores >= .40) & (wav_scores >= .45)
        # Use the author's pairing key as additional evidence when the voice
        # extractors see fewer than two seconds. Keep this route auditable.
        prefix_short = same_prefix & short & (cam_scores >= .20) & (wav_scores >= .20)
        visual = np.zeros_like(same_video)
        face_scores = np.full(cam_scores.shape, np.nan, dtype=np.float32)
        if face_vectors:
            valid = np.array([k for k, i in enumerate(indices) if i in face_vectors], dtype=int)
            if len(valid) > 1:
                vectors = np.stack([face_vectors[indices[k]] for k in valid])
                face_scores[np.ix_(valid, valid)] = vectors @ vectors.T
            # The original CAM++/prefix pairs also have an independent route.
            # Veto conflicting visible identities when extending beyond those pairs.
            conflict = face_scores < .25
            official &= ~conflict | (cam_scores >= .65)
            prefix_short &= ~conflict
            same_video &= ~conflict
            visual = ((face_scores >= .75) & (cam_scores >= .25) & (wav_scores >= .30))
            # Allow shorter clips to rely on the author's group and a strong
            # multi-frame face match as long as both voices still support it.
            visual |= (same_prefix & (face_scores >= .75) & (cam_scores >= .15) & (wav_scores >= .15))
            visual |= (short & (face_scores >= .80) & (np.maximum(cam_scores, wav_scores) >= .20)
                       & (np.minimum(cam_scores, wav_scores) >= .05))
        eligible = np.triu((official | same_video | visual | prefix_short)
                           & (cam_scores < .9999) & (wav_scores < .9999), k=1)
        for u, v in zip(*np.nonzero(eligible)):
            i, j = int(indices[u]), int(indices[v])
            if different_content(tokens[i], tokens[j]):
                tier = ("official_prefix" if official[u, v] else
                        "same_video_voice" if same_video[u, v] else
                        "same_video_face_voice" if visual[u, v] else "official_prefix_short")
                face = float(face_scores[u, v]) if np.isfinite(face_scores[u, v]) else None
                edges.append((i, j, cam_scores[u, v], wav_scores[u, v], tier, face))
    return edges


def cross_video_candidates(rows, cam, wavlm, tokens, missing, device, face_vectors):
    """Only search across source videos for targets still without a reference."""
    import torch

    cuda = torch.device(device)
    if cuda.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.set_float32_matmul_precision("highest")
    cv, wv = (torch.from_numpy(x).to(cuda) for x in (cam, wavlm))
    fv = None
    if face_vectors:
        matrix = np.zeros((len(rows), 128), dtype=np.float32)
        for i, vector in face_vectors.items():
            matrix[i] = vector
        fv = torch.from_numpy(matrix).to(cuda)
    source = np.array([r["video_id"] for r in rows])
    by_video = defaultdict(list)
    for i, video in enumerate(source):
        by_video[video].append(i)
    edges = {}
    for start in range(0, len(missing), 128):
        batch = missing[start:start + 128]
        a = cv[batch] @ cv.T
        b = wv[batch] @ wv.T
        strong_voice = (a >= .72) & (b >= .72)
        valid = strong_voice
        if fv is not None:
            face = fv[batch] @ fv.T
            valid = valid | ((face >= .75) & (a >= .45) & (b >= .50))
        candidates = (valid & (a < .9999) & (b < .9999)).nonzero().cpu().numpy()
        for k, j in candidates:
            i, j = batch[k], int(j)
            if source[i] == source[j] or not different_content(tokens[i], tokens[j]):
                continue
            edge = (min(i, j), max(i, j))
            if edge in edges:
                continue
            c, w = float(cam[i] @ cam[j]), float(wavlm[i] @ wavlm[j])
            f = float(face_vectors[i] @ face_vectors[j]) if i in face_vectors and j in face_vectors else None
            if f is not None and f < .25:
                continue
            if f is not None and f >= .75 and c >= .45 and w >= .50:
                tier = "cross_video_face_voice"
            elif min(c, w) >= .78:
                tier = "cross_video_voice"
            else:
                # Ask for a separate corroborating utterance in the other source.
                # Check its identity against both endpoints and reject duplicate content.
                def support(target, ref):
                    peers = np.array([q for q in by_video[source[ref]] if q != ref], dtype=int)
                    if not len(peers):
                        return False
                    ok = ((cam[peers] @ cam[target] >= .62) & (wavlm[peers] @ wavlm[target] >= .62)
                          & (cam[peers] @ cam[ref] >= .62) & (wavlm[peers] @ wavlm[ref] >= .62))
                    return any(different_content(tokens[q], tokens[ref])
                               and different_content(tokens[q], tokens[target]) for q in peers[ok])

                if not (support(i, j) or support(j, i)):
                    continue
                tier = "cross_video_voice"
            edges[edge] = (*edge, c, w, tier, f)
    return list(edges.values())


def screen_waveform_overlap(rows, edges, audio_root):
    """Check for shared waveform segments in pairs at increased risk of duplicate audio."""
    import soundfile as sf
    from scipy.signal import resample_poly

    reference = (Path(__file__).resolve().parents[3] / "Video-to-Speech-benchmark/scripts"
                 / "build_celebvdub_setting2.py")
    overlap = runpy.run_path(str(reference))["overlap_correlation"]

    @lru_cache(maxsize=512)
    def signal(i):
        audio, rate = sf.read(audio_root / rows[i]["audio_relative_path"], dtype="float32", always_2d=True)
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"Invalid source audio: {rows[i]['utterance_key']}")
        divisor = math.gcd(4000, rate)
        return resample_poly(audio.mean(axis=1), 4000 // divisor, rate // divisor).astype(np.float64)

    def keep(edge):
        i, j = edge[:2]
        a, b = signal(i), signal(j)
        window = min(0.5, min(len(a), len(b)) / 4000)
        return overlap(a, b, min_seconds=window) < .90

    with ThreadPoolExecutor(max_workers=8) as executor:
        return [edge for edge, passed in zip(edges, executor.map(keep, edges)) if passed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--cam-root", type=Path, default=CAM_ROOT)
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--packed-dir", type=Path, help="Optional cache of canonical-order cam.npy and secondary.npy")
    parser.add_argument("--face-cache", type=Path, help="Optional same-source multi-frame face verification cache")
    parser.add_argument("--write-face-plan", action="store_true",
                        help="Write indices for offline face verification and exit before creating pairs")
    parser.add_argument("--device", default="cpu", help="Device for batched cross-video retrieval")
    parser.add_argument("--seed", default=666, type=int)
    args = parser.parse_args()

    manifest = args.manifest.read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA:
        raise ValueError("Expected the full canonical CelebV-Dub training split")
    rows = list(map(json.loads, manifest.splitlines()))
    cam = embeddings(rows, args.cam_root, args.packed_dir, "cam.npy", 192)
    wavlm = embeddings(rows, args.raw_root, args.packed_dir, "secondary.npy", 256)
    tokens = [words(row["text"]) for row in rows]
    faces = {}
    if args.face_cache:
        with np.load(args.face_cache, allow_pickle=False) as data:
            ids, values = data["indices"], data["embeddings"]
            contract = json.loads(str(data["contract"]))
            if (contract["manifest_sha256"] != MANIFEST_SHA or len(data["processed"]) != contract["count"]
                or values.shape[1:] != (128,)):
                raise ValueError("Expected complete face verification on this train split")
            if (values.ndim != 2 or len(ids) != len(values) or len(set(ids.tolist())) != len(ids)
                or not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids >= len(rows)))
                or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-4)):
                raise ValueError("Invalid canonical-order face verification cache")
            faces = dict(zip(ids, values))

    edges = local_candidates(rows, cam, wavlm, tokens, faces)
    if args.write_face_plan:
        if args.face_cache:
            raise ValueError("The face plan uses voice evidence alone")
        covered = {i for u, v, *_ in edges for i in (u, v)}
        missing = sorted(set(range(len(rows))) - covered)
        videos = {rows[i]["video_id"] for i in missing}
        indices = [i for i, r in enumerate(rows) if r["video_id"] in videos]
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, values in (("face_indices", indices), ("missing_local", missing)):
            (args.output_dir / f"{name}.json").write_text(json.dumps(values))
        return
    high_similarity = [edge for edge in edges if min(edge[2:4]) >= .93]
    verified_local = screen_waveform_overlap(rows, high_similarity, args.raw_root)
    rejected = {e[:2] for e in high_similarity} - {e[:2] for e in verified_local}
    edges = [edge for edge in edges if edge[:2] not in rejected]
    covered = {i for u, v, *_ in edges for i in (u, v)}
    missing = sorted(set(range(len(rows))) - covered)
    across = cross_video_candidates(rows, cam, wavlm, tokens, missing, args.device, faces)
    verified_across = screen_waveform_overlap(rows, across, args.raw_root)
    edges.extend(verified_across)
    # Stage the verified pair files and build inputs together prior to publication.
    out = args.output_dir
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.") as staging:
        bundle = Path(staging) / "data"
        summary = write_pair_bundle(bundle, rows, edges, args.seed)
        summary["source"] = {"manifest": str(args.manifest), "train_manifest_sha256": MANIFEST_SHA,
                             "keyed_cam_sha256": CAM_KEYED_SHA, "wavlm_sha256": WAVLM_SHA,
                             "face_cache_sha256": hashlib.sha256(args.face_cache.read_bytes()).hexdigest()
                             if args.face_cache else None, "verified_face_clips": len(faces)}
        if args.face_cache:
            shutil.copyfile(args.face_cache, bundle / "face_evidence.npz")
            summary["source"]["face_extraction"] = contract
        summary["source"]["same_speaker_evidence"] = (
            "Dataset-author pairing prefix and/or direct agreement of train-only identity scores. "
            "Scores are automatic evidence; stable person IDs and human identity labels are unavailable."
        )
        summary["source"]["build_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        summary["cross_video_waveform_screen"] = {"unordered_candidates": len(across),
                                                   "discarded_for_shared_audio": len(across) - len(verified_across),
                                                   "window_seconds": .5, "maximum_correlation_exclusive": .90}
        summary["same_video_waveform_screen"] = {"minimum_both_voice_cosines": .93,
                                                  "unordered_candidates": len(high_similarity),
                                                  "discarded_for_shared_audio": len(rejected)}
        (bundle / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        bundle.rename(out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
