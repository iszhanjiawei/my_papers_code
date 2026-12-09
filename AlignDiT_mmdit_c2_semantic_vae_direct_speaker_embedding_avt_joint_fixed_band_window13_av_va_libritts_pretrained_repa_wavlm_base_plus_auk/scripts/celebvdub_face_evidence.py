"""Extract corroborating two-frame face evidence for candidate CelebV-Dub train clips."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np


YUNET = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SFACE = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
MODEL_BASE = "https://github.com/opencv/opencv_zoo/tree/main/models/"
SAMPLE_FRACTIONS = (0.2, 0.8)
INTRA_CLIP_COSINE = 0.55
local = threading.local()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure(detector_path, recognizer_path):
    local.detector = cv2.FaceDetectorYN.create(str(detector_path), "", (256, 256), 0.75)
    local.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")


def detect(frame):
    height, width = frame.shape[:2]
    scale = 256 / max(height, width)
    resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
    input_image = np.zeros((256, 256, 3), np.uint8)
    h, w = resized.shape[:2]
    input_image[:h, :w] = resized
    _, detections = local.detector.detect(input_image)
    if detections is None or len(detections) != 1:
        return None
    face = detections[0].copy()
    if face[-1] < 0.85 or min(face[2:4]) < 30 or face[2] * face[3] < 0.04 * h * w:
        return None
    face[:14] /= scale
    aligned = local.recognizer.alignCrop(frame, face)
    vec = local.recognizer.feature(aligned).reshape(-1).copy()
    length = np.linalg.norm(vec)
    if vec.shape != (128,) or not np.isfinite(length) or length <= 0:
        return None
    return vec / length


def process(item):
    index, path = item
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened():
            return index, "decode", None
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 3:
            return index, "too_short", None
        vectors = []
        for fraction in SAMPLE_FRACTIONS:
            target = int((count - 1) * fraction)
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, target):
                return index, "decode", None
            ok, frame = cap.read()
            if not ok:
                return index, "decode", None
            vector = detect(frame)
            if vector is None:
                return index, "ambiguous_or_no_face", None
            vectors.append(vector)
        if vectors[0] @ vectors[1] < INTRA_CLIP_COSINE:
            return index, "inconsistent_face", None
        pooled = vectors[0] + vectors[1]
        return index, "accepted", pooled / np.linalg.norm(pooled)
    except cv2.error:
        return index, "opencv_error", None
    finally:
        cap.release()


def write_checkpoint(output, indices, accepted, reasons, meta):
    statuses = [reasons[i] for i in indices]
    valid_indices = sorted(accepted)
    vectors = np.stack([accepted[idx] for idx in valid_indices]) if valid_indices else np.empty((0, 128), np.float32)
    temp = output.with_suffix(".npz.partial")
    with temp.open("wb") as handle:
        np.savez(handle, indices=np.array(valid_indices, np.int64), embeddings=vectors,
                 processed=np.array(indices, np.int64), statuses=np.array(statuses, "U24"),
                 contract=np.array(json.dumps(meta, sort_keys=True)))
    temp.replace(output)
    summary = {**meta, "processed":len(indices), "statuses":dict(Counter(statuses))}
    summary_file = output.with_suffix(".json")
    temp = summary_file.with_suffix(".json.partial")
    temp.write_text(json.dumps(summary, indent=2) + "\n")
    temp.replace(summary_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "indices", "priority", "video-root", "detector", "recognizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if sha(args.detector) != YUNET or sha(args.recognizer) != SFACE:
        raise ValueError("OpenCV Zoo YuNet or SFace official model SHA256 mismatch")
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    chosen = json.loads(args.indices.read_text())
    priority = json.loads(args.priority.read_text())
    for i in [*chosen, *priority]:
        if type(i) is not int or not 0 <= i < len(rows) or rows[i]["split"] != "train":
            raise ValueError(f"Invalid train index {i}")
    if len(set(chosen)) != len(chosen):
        raise ValueError("Duplicate requested index")
    # Longest uncovered target first; gather its source-video peers alongside it.
    priority_by_video = {}
    for i in priority:
        key = rows[i]["video_id"]
        priority_by_video[key] = max(priority_by_video.get(key, 0), rows[i]["duration_seconds"])
    chosen.sort(key=lambda i: (-priority_by_video.get(rows[i]["video_id"], 0), rows[i]["video_id"], i))
    meta = {"manifest_sha256":sha(args.manifest), "indices_sha256":sha(args.indices),
            "count":len(chosen), "detector":{"sha256":YUNET,"source":MODEL_BASE+"face_detection_yunet"},
            "recognizer":{"sha256":SFACE,"source":MODEL_BASE+"face_recognition_sface"},
            "sample_fractions":SAMPLE_FRACTIONS,"minimum_frame_pair_cosine":INTRA_CLIP_COSINE,
            "single_face_detector_confidence":0.85,"competing_face_detection_floor":0.75,
            "minimum_face_size_px_at_256":30,"minimum_face_image_area_fraction":0.04,
            "extractor_sha256":sha(Path(__file__)), "opencv_version":cv2.__version__}
    processed, reasons, accepted = [], {}, {}
    if args.output.exists():
        with np.load(args.output, allow_pickle=False) as cache:
            if str(cache["contract"]) != json.dumps(meta, sort_keys=True):
                raise ValueError("Existing cache describes different inputs or extraction settings")
            processed = list(map(int,cache["processed"]))
            reasons = dict(zip(processed, map(str,cache["statuses"])))
            accepted = dict(zip(map(int,cache["indices"]), cache["embeddings"]))
    tasks = []
    for i in chosen:
        if i in reasons:
            continue
        rel = Path(rows[i]["audio_relative_path"])
        if rel.parts != ("train", rows[i]["video_id"], rel.name) or rel.suffix != ".wav":
            raise ValueError(f"Unexpected train audio path {rel}")
        tasks.append((i,args.video_root/rel.with_suffix(".mp4")))
    cv2.setNumThreads(1)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers, initializer=configure,
                            initargs=(args.detector,args.recognizer)) as pool:
        for pos, (idx, status, vector) in enumerate(pool.map(process, tasks), 1):
            processed.append(idx)
            reasons[idx] = status
            if vector is not None:
                accepted[idx] = vector
            if pos == 100 or pos % 1000 == 0:
                write_checkpoint(args.output, processed, accepted, reasons, meta)
                print(f"{len(processed)}/{len(chosen)} clips, {len(accepted)} accepted, "
                      f"{pos / (time.monotonic() - start):.1f} clips/s", flush=True)
    write_checkpoint(args.output, processed, accepted, reasons, meta)
    print(f"Finished {len(processed)} clips, accepted {len(accepted)}", flush=True)


if __name__ == "__main__":
    main()
