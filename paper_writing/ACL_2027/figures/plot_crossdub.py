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
WIDTH_MM = 160
WIDTH, HEIGHT = WIDTH_MM * 72 / 25.4, 186
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 7, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": GRAY,
    "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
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

    def title(x, y, text):
        fig.text(x / WIDTH, 1 - y / HEIGHT, text, fontsize=8.5, weight="bold", va="top")

    def column(key):
        return np.array([d[key] for d in values])

    # Align the example, prevalence and shot scale of each format on one row.
    counts = Counter(column("format"))
    formats = sorted(EXAMPLES, key=lambda k: -counts[k])
    top, bottom = 15, HEIGHT - 21
    pitch = (bottom - top) / len(formats)
    title(0, 1.8, "(a) Program formats")
    title(211, 1.8, "(b) Face height")
    share = box(90, top, 108, bottom - top)
    ax = box(211, top, 101, bottom - top)
    for panel in (share, ax):
        panel.set_ylim(len(formats) - .5, -.5)
        panel.set_yticks([])
        panel.spines["left"].set_visible(False)
        panel.set_axisbelow(True)
        panel.grid(axis="x", color=GRID, lw=.5)

    share.set_xlim(0, 45)
    share.set_xticks([0, 10, 20, 30, 40])
    share.set_xlabel("Share of targets (%)", labelpad=1.6)
    ax.set_xlim(0, 88)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Frame height (%)", labelpad=1.6)
    for i, name in enumerate(formats):
        # The unmodified midpoint is an illustration, independent of the bar width.
        y = top + pitch * (i + .5)
        h = pitch - 1.5
        frame = box(0, y - h / 2, h * 16 / 9, h)
        frame.imshow(midpoint(examples[name]), interpolation="lanczos")
        frame.set_axis_off()
        fig.text(31.5 / WIDTH, 1 - y / HEIGHT, name, fontsize=7.4, va="center")
        pct = 100 * counts[name] / len(values)
        share.barh(i, pct, height=.50, color=BLUE, linewidth=0)
        share.annotate(f"{pct:.1f}%", (pct, i), xytext=(3, 0), textcoords="offset points",
                       ha="left", va="center", color=INK, fontsize=7.1, weight="bold",
                       bbox=dict(facecolor="white", edgecolor="none", pad=.25))

        data = column("face_pct")[column("format") == name]
        lo, med, hi = np.percentile(data, [25, 50, 75])
        print(name, len(data), np.round([lo, med, hi], 2))
        if len(data) > 1:
            # Deterministic vertical jitter separates coincident marks within a row.
            jitter = ((np.arange(len(data)) * .618033989) % 1 - .5) * .64
            ax.scatter(data, i + jitter, s=2.2,
                       c="#96C9C6", alpha=.55, linewidth=0, zorder=2)
            ax.plot([lo, hi], [i, i], color=TEAL, lw=2.6, solid_capstyle="butt")
        ax.scatter(med, i, s=12, c=INK, edgecolor="white", linewidth=.45, zorder=3)

    title(326, 1.8, "(c) Speaker similarity")
    ax = box(347, 15, 103, 56)
    edges = np.linspace(-.33, .15, 25)
    for key, label, color, ls in [("camp", "CAM++", BLUE, "-"),
                                  ("wavlm", "WavLM", TEAL, "--")]:
        counts, _ = np.histogram(column(key), bins=edges)
        assert sum(counts) == len(values)
        ax.stairs(counts, edges, color=color, lw=1.2, ls=ls, label=label)
    ax.axvline(.15, color=ORANGE, ls=":", lw=1.2)
    ax.set_xlim(-.335, .18)
    ax.set_xticks([-.3, -.15, 0, .15], ["−0.30", "−0.15", "0", "0.15"])
    ax.set_ylim(0, 121)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Pairs", labelpad=1)
    ax.legend(loc="upper left", handlelength=1.35, handletextpad=.45,
              borderaxespad=.22, labelspacing=.24, fontsize=6.5)
    ax.set_xlabel("Cosine similarity", labelpad=1.6)

    title(326, 98, "(d) Paired durations")
    ax = box(347, 113, 103, bottom - 113)
    ax.scatter(column("target_s"), column("reference_s"), s=2.1, color=BLUE,
               linewidths=0, alpha=.42)
    ax.plot([5, 7], [15 / 7, 3], color=ORANGE, lw=1.1)
    ax.text(5.03, 2.92, "30% limit", color=ORANGE, va="top", fontsize=6.6)
    ax.set(xlim=(4.95, 9.05), ylim=(1.97, 3.04), xticks=[5, 6, 7, 8, 9], yticks=[2, 2.5, 3])
    ax.set_ylabel("Ref. (s)", labelpad=1)
    ax.set_xlabel("Target (s)", labelpad=1.6)

    print("Means", {k: column(k).mean() for k in ("target_s", "reference_s", "share_pct")})
    print("Target hours", column("target_s").sum() / 3600)
    fig.savefig(HERE / "CrossDub-Bench.pdf", dpi=420, metadata={"CreationDate": None})
    fig.savefig(OUT / "CrossDub-Bench.svg", dpi=420, metadata={"Date": None})
    fig.savefig(OUT / "CrossDub-Bench.png", dpi=300)
    fig.savefig(OUT / "CrossDub-Bench.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    draw(*load(Path(sys.argv[1]).resolve()))
