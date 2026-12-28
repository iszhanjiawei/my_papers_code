"""Generate or reuse the 96×96 CelebV-Dub mouth ROI consumed by AV-HuBERT."""

from __future__ import annotations

import fcntl
import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def _video_info(path: Path) -> tuple[int, int, int]:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or frames < 1 or not math.isclose(fps, 25.0, abs_tol=0.01):
            raise ValueError(f"Expected a readable 25 fps CelebV-Dub video: {path} ({frames} frames, {fps} fps)")
        return frames, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()


def _verify_mouth(path: Path, frames: int) -> None:
    observed = _video_info(path)
    if observed != (frames, 96, 96):
        raise ValueError(f"Invalid mouth crop {path}: expected {(frames, 96, 96)}, found {observed}")
    cap = cv2.VideoCapture(str(path))
    try:
        decoded = 0
        while cap.grab():
            decoded += 1
        if decoded != frames:
            raise ValueError(f"Truncated mouth crop {path}: decoded {decoded}/{frames} frames")
    finally:
        cap.release()


@lru_cache(maxsize=1)
def _load_detector(device: str):
    import face_alignment
    import torch
    from face_alignment.models import FAN

    # The local offline bundle contains the exact weights used by face_alignment.
    workspace = Path(__file__).resolve().parents[5]
    assets = Path(os.environ.get("AWM_MOUTH_ASSETS", workspace / "papers_codes/StyleDubber_CeleVDub"))
    weights = assets / "pretrained/face_detection"
    fan_path = weights / "2DFAN4-11f355bf06.pth.tar"
    sfd_path = weights / "s3fd-619a316812.pth"
    mean_path = assets / "third_party/lipreading_tcn/preprocessing/20words_mean_face.npy"
    for path in (fan_path, sfd_path, mean_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing mouth crop asset {path}. Set AWM_MOUTH_ASSETS to the local asset bundle.")

    # face_alignment 1.5 accepts a detector path, but its FAN loader uses torch.hub.
    class LocalFaceAlignment(face_alignment.FaceAlignment):
        def _load_native(self, network_name, network_size, device, dtype):
            network = FAN(network_size)
            network.load_state_dict(torch.load(fan_path, map_location="cpu", weights_only=True))
            return network.to(device=device, dtype=dtype).eval()

    # FAN initialization consumes CPU RNG and the upstream constructor enables
    # cuDNN benchmarking globally. Preserve the training process's settings.
    benchmark = torch.backends.cudnn.benchmark
    try:
        with torch.random.fork_rng(devices=[]):
            detector = LocalFaceAlignment(
                face_alignment.LandmarksType.TWO_D,
                flip_input=False,
                device=device,
                compile=False,
                face_detector_kwargs={"path_to_detector": str(sfd_path)},
            )
    finally:
        torch.backends.cudnn.benchmark = benchmark
    mean_face = np.load(mean_path, allow_pickle=False)
    if mean_face.shape != (68, 2) or not np.isfinite(mean_face).all():
        raise ValueError(f"Invalid 68-point mean face: {mean_path}")
    return detector, mean_face


def _crop(source: Path, output: Path, expected_frames: int) -> None:
    from aligndit.script.misc import crop_mouth_celebvdub as crop

    device = os.environ.get("AWM_MOUTH_DEVICE", "cpu")
    detector, mean_face = _load_detector(device)
    frames = crop.read_video_frames(str(source))
    if len(frames) != expected_frames:
        raise ValueError(f"Truncated source {source}: decoded {len(frames)}/{expected_frames} frames")
    frames_rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]
    landmarks = crop.landmarks_interpolate(crop.detect_landmarks_video(detector, frames_rgb, device))
    del frames_rgb
    if landmarks is None or not np.isfinite(landmarks).all():
        raise ValueError(f"No usable facial landmarks for mouth crop: {source}")
    patches = crop.crop_patch(
        frames, landmarks, mean_face, crop.STABLE_PNTS_IDS, crop.STD_SIZE,
        crop.WINDOW_MARGIN, crop.START_IDX, crop.STOP_IDX, crop.CROP_HEIGHT, crop.CROP_WIDTH,
    )
    if patches is None or len(patches) != expected_frames:
        raise ValueError(f"Incomplete mouth ROI sequence for {source}")
    gray = [cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) for patch in patches]
    crop.write_video_mp4(gray, str(output), fps=25)


def ensure_mouth(data_root: Path, cache_root: Path, target_key: str) -> Path:
    """Return a synchronized mouth video for the complete target utterance key.

    data_root may be the data collection or its CelebVDub dataset directory.
    cache_root is writable; the original dataset is always opened read-only.
    AWM_MOUTH_DEVICE selects CPU (default) or a job-local CUDA device.
    """
    parts = target_key.split("/")
    if parts[0] == "celebvdub":
        parts = parts[1:]
    if (len(parts) != 3 or parts[0] not in {"train", "test"}
            or any(part in {"", ".", ".."} for part in parts) or Path(parts[-1]).suffix):
        raise ValueError(f"Expected complete CelebV-Dub split/video/clip key: {target_key!r}")
    relative = Path(*parts).with_suffix(".mp4")
    root = Path(data_root)
    if (root / "CelebVDub").is_dir():
        root = root / "CelebVDub"
    source = root / "video" / relative
    if not source.is_file():
        raise FileNotFoundError(f"Missing raw target video: {source}")
    frames, _, _ = _video_info(source)
    # Historical evaluation caches include an extra split directory.
    for prepared in (root / "video_mouth" / relative, root / "video_mouth" / parts[0] / relative):
        if prepared.is_file():
            _verify_mouth(prepared, frames)
            return prepared

    destination = Path(cache_root) / "mouth_fan_v1" / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.is_file() and destination.stat().st_mtime_ns >= source.stat().st_mtime_ns:
            try:
                _verify_mouth(destination, frames)
                return destination
            except ValueError:
                pass  # Replace an incomplete result with a freshly validated crop.
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".mp4", delete=False) as temporary:
            output = Path(temporary.name)
        try:
            _crop(source, output, frames)
            _verify_mouth(output, frames)
            os.replace(output, destination)
        finally:
            output.unlink(missing_ok=True)
    return destination

