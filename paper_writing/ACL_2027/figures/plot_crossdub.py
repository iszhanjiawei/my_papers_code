"""Rebuild the CrossDub-Bench figure from the reviewed release.

Run with Python, Matplotlib, NumPy and OpenCV. Pass the release directory
as the only argument. Its sibling production/analysis contains pose.jsonl.
The PDF is a manuscript asset. Checks, numerical data and previews go to build/.
"""
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "build" / "crossdub"
OUT.mkdir(exist_ok=True, parents=True)
for name in ("TMPDIR", "TMP", "TEMP", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
    folder = OUT / ("cache" if name in ("MPLCONFIGDIR", "XDG_CACHE_HOME") else "tmp")
    folder.mkdir(exist_ok=True)
    os.environ[name] = str(folder)

import cv2
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

# Fixed illustrative frames from both collections. Counts use the entire release.
EXAMPLES = {
    "Podcast": "zCtpQjjtFf8",
    "Interview": "lKzB_vEPurM",
    "Entertainment": "TFbLHQZHf2Q",
    "News": "oDQiT90SC_E",
    "Speech": "r2_VWdjxchY",
    "Discussion": "3UrYdgniNck",
    "Education": "R6wZsNLOORI",
    "Vlog": "QVJrbOehTSE",
    "Other": "X3b4tTY9bss",
}
INK, GRAY, GRID = "#162F44", "#465F6F", "#DDE6EB"
TEAL, BLUE, ORANGE = "#007E76", "#2C589A", "#B34E0E"
# One ACL column: (210 mm page - 2 × 25 mm margins - 6 mm gutter) / 2.
WIDTH_MM = 77
WIDTH, HEIGHT = WIDTH_MM * 72 / 25.4, 128
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 6, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": GRAY,
    "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "xtick.major.width": .5, "ytick.major.width": .5,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .55,
    "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    "svg.hashsalt": "CrossDub-Bench", "image.composite_image": False,
})


def read(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def load(release):
    audits = {a["key"]: a for a in read(release / "audit.jsonl")}
    labels = {a["key"]: a for a in read(release / "approvals.jsonl")}
    hashes = {a["id"]: a["files"] for a in read(release / "features.sha256.jsonl")}
    scores = {a["target"]: a for a in read(release / "pair_audit.jsonl")}
    pose = release.parent / "production/analysis/auto_v1/pose.jsonl"
    faces = {a["key"]: a["face_height"] for a in read(pose)}
    pairs = read(release / "setting2/evaluation.jsonl")
    assert len(pairs) == len(scores) == len(faces) == 1000
    assert {x["id"] for x in pairs} == scores.keys() == faces.keys()
    assert audits.keys() == labels.keys()
    values, examples = [], {}
    for pair in pairs:
        k, r = pair["id"], pair["reference_id"]
        target, ref, score = audits[k], audits[r], scores[k]
        assert score["reference"] == r and target["channel_id"] != ref["channel_id"]
        assert target["video_id"] != ref["video_id"]
        assert target["audio_sha256"] == pair["target_audio_sha256"]
        assert ref["audio_sha256"] == pair["reference_audio_sha256"]
        assert labels[k]["role"] == "target" and labels[r]["role"] == "reference"
        t, a = pair["target_samples_16khz"], pair["reference_samples_16khz"]
        assert 80000 <= t <= 144000 and 32000 <= a <= 48000
        assert t + a <= 192000 and 10 * a <= 3 * (a + t)
        assert 0 < faces[k] <= 1
        assert all(-1 <= score[x] <= .15 for x in ("camp_cosine", "wavlm_cosine"))
        name = labels[k]["scene"]
        if target["video_id"] == EXAMPLES[name]:
            assert target["media_video"] == pair["video"]
            examples[name] = dict(target, video_hash=hashes[k]["media_video"])
        values.append(dict(target=k, reference=r, source=target["source"],
                           format=name, label_source=labels[k]["scene_source"],
                           channel=target["channel_id"], cluster=target["broad_group"],
                           target_s=t / 16000, reference_s=a / 16000,
                           share_pct=100 * a / (a + t), face_pct=100 * faces[k],
                           camp=score["camp_cosine"], wavlm=score["wavlm_cosine"]))
    assert len({audits[d["target"]]["video_id"] for d in values}) == 1000
    assert len({d["channel"] for d in values}) == 196
    assert len({d["cluster"] for d in values}) == 694
    assert Counter(d["source"] for d in values) == {"SpeakerVid-5M": 848, "VoxDub": 152}
    assert Counter(int(d["target_s"]) for d in values) == dict.fromkeys(range(5, 9), 250)
    refs = Counter(d["reference"] for d in values)
    assert len(refs) == 729 and max(refs.values()) == 2
    assert sum(labels[d["target"]]["status"] == "pass" for d in values) == 604
    assert examples.keys() == EXAMPLES.keys()
    with (OUT / "crossdub.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    with (OUT / "frames.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["format", "clip", "frame_0_based", "video_sha256"])
        for name in EXAMPLES:
            ex = examples[name]
            writer.writerow([name, ex["key"], ex["frames_25hz"] // 2, ex["video_hash"]])
    return values, examples


def midpoint(entry):
    path = Path(entry["media_video"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["video_hash"]
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        index = entry["frames_25hz"] // 2
        assert video.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = video.read()
        assert ok and image.shape[:2] == (720, 1280)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    finally:
        video.release()


def draw(values, examples):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=300, facecolor="white")

    def box(x, y, w, h):
        return fig.add_axes((x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT))

    def label(x, y, text, *, size=7, weight="bold", align="left", color=INK):
        fig.text(x / WIDTH, 1 - y / HEIGHT, text, fontsize=size, weight=weight,
                 va="center", ha=align, color=color)

    def column(key):
        return np.array([d[key] for d in values])

    # A shared row links each example frame to its prevalence and framing.
    names = column("format")
    counts = Counter(names)
    formats = sorted(EXAMPLES, key=lambda k: -counts[k])
    top, pitch = 12, 11.4
    height = pitch * len(formats)
    label(1, 5, "(a) Format")
    label(89, 5, "Share", align="right")
    label(94, 5, "(b) Framing")
    # The background bars start at zero. Direct labels preserve small shares.
    share = box(67, top, 23, height)
    share.set_xlim(0, 35)
    share.set_ylim(len(formats) - .5, -.5)
    share.set_axis_off()
    ax = box(96, top, 44, height)
    ax.set_ylim(len(formats) - .5, -.5)
    ax.set_yticks([])
    ax.set_xlim(0, 85)
    ax.set_xticks([0, 40, 80], ["0%", "40%", "80%"])
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.5)
    faces = column("face_pct")
    assert 0 < faces.min() and faces.max() < ax.get_xlim()[1]

    for i, name in enumerate(formats):
        y = top + pitch * (i + .5)
        h = pitch - 1.4
        frame = box(1, y - h / 2, h * 16 / 9, h)
        frame.imshow(midpoint(examples[name]), interpolation="lanczos")
        frame.set_axis_off()
        label(21, y, name, size=6.1, weight="normal")
        pct = 100 * counts[name] / len(values)
        share.barh(i, pct, height=.74, color="#D6E6F6", linewidth=0)
        label(89, y, f"{pct:.1f}%", size=6.1, align="right", color=BLUE)

        data = faces[names == name]
        lo, med, hi = np.percentile(data, [25, 50, 75])
        print(name, len(data), np.round([lo, med, hi], 2))
        if len(data) > 1:
            # Deterministic vertical jitter leaves each measured ratio unchanged.
            jitter = ((np.arange(len(data)) * .618033989) % 1 - .5) * .69
            ax.scatter(data, i + jitter, s=1.2, c="#72B7B3", alpha=.44, linewidth=0)
            ax.plot([lo, hi], [i, i], color=TEAL, lw=2.2, solid_capstyle="butt")
        ax.scatter(med, i, s=8, c=INK, edgecolor="white", linewidth=.45, zorder=3)

    # The pair-level panels share the right column.
    label(146, 5, "(c) Speaker pairs")
    label(146, 72, "(d) Durations")
    ax = box(166, 22, 48, 27)
    edges = np.linspace(-.33, .15, 25)
    for key, name, color, ls in [("camp", "CAM++", BLUE, "-"),
                                 ("wavlm", "WavLM", TEAL, "--")]:
        freq, _ = np.histogram(column(key), bins=edges)
        assert sum(freq) == len(values) and freq.max() <= 121
        ax.stairs(freq, edges, color=color, lw=.85, ls=ls, label=name)
    ax.axvline(.15, color=ORANGE, ls=":", lw=1.1)
    ax.set_xlim(-.335, .182)
    ax.set_xticks([-.3, 0, .15], ["−0.3", "0", "0.15"])
    ax.set_ylim(0, 121)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Pairs", labelpad=0)
    ax.legend(loc="lower right", bbox_to_anchor=(1.05, 1.13), ncol=2, handlelength=1.5,
              handletextpad=.35, columnspacing=.8, borderpad=0, borderaxespad=0, fontsize=6)
    ax.set_xlabel("Cosine similarity", labelpad=0)

    ax = box(166, 81, 48, 29)
    ax.scatter(column("target_s"), column("reference_s"), s=1, color=BLUE,
               linewidths=0, alpha=.35)
    # r / (t + r) = 0.30 gives r = 3t / 7, up to the 3 s reference cap.
    ax.plot([5, 7], [15 / 7, 3], color=ORANGE, lw=1.1)
    ax.text(5.04, 2.97, "30%", color=ORANGE, va="top", fontsize=6, weight="bold")
    ax.set(xlim=(4.95, 9.05), ylim=(1.97, 3.04), xticks=[5, 6, 7, 8, 9], yticks=[2, 2.5, 3])
    ax.set_ylabel("Ref. (s)", labelpad=1)
    ax.set_xlabel("Target (s)", labelpad=1)

    print("Means", {k: column(k).mean() for k in ("target_s", "reference_s", "share_pct")})
    print("Target hours", column("target_s").sum() / 3600)
    fig.savefig(HERE / "CrossDub-Bench.pdf", dpi=600, metadata={"CreationDate": None})
    fig.savefig(OUT / "CrossDub-Bench.svg", dpi=600, metadata={"Date": None})
    fig.savefig(OUT / "CrossDub-Bench.png", dpi=300)
    fig.savefig(OUT / "CrossDub-Bench.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    draw(*load(Path(sys.argv[1]).resolve()))
