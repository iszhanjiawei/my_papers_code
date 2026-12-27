"""Compare two VoxDub-EN-80h excerpts across both ACL columns."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "JointDub-VoxDub",
    "text.color": "#182434", "figure.facecolor": "white",
})
WIDTH_MM = 160
WIDTH = WIDTH_MM / 25.4 * 72
STEM = "Mel-Spectrogram"
SCALE = dict(cmap="viridis", vmin=-65, vmax=0, aspect="auto", interpolation="none")
# Zero-based manifest index, full ID, first 10 ms bin, last bin (exclusive).
EXCERPTS = ((158, "test/ankijBUHM1A/S00037", 500, 650),
            (2, "test/BwhDdXFnUho/S00012", 220, 370))
HARMONICS = (540, 602, 38)  # Time bins [start, stop), number of low bands
PAUSE = (270, 315)
PAUSE_COLOR = "#ff528b"
MUTED = "#45556a"


def video_indices(start, stop):
    """Sample the midpoint of each quarter of a 100 Hz excerpt at 25 fps."""
    times = start + (np.arange(4)+0.5)/4 * (stop-start)
    return np.floor(times * 25 / 100).astype(int)


def extract(source, manifest, records, out):
    import cv2
    inputs = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert [r["id"] for r in inputs] == [r["id"] for r in records]
    result = {}
    with np.load(source / "maps.npz") as maps:
        for i, key, start, stop in EXCERPTS:
            row = inputs[i]
            assert row["id"] == key
            cap = cv2.VideoCapture(row["video"])
            assert cap.get(cv2.CAP_PROP_FPS) == row["fps"] == 25
            indices = video_indices(start, stop)
            frames = []
            for index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = cap.read()
                assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == index+1
                h, w = frame.shape[:2]
                assert h*16 == w*9
                image = cv2.resize(frame, (384, 216), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            cap.release()
            for feature in ("mel", "energy"):
                name = f"{feature}_{i:03}"
                result[name] = maps[name]
            result[f"images_{i:03}"] = frames
            result[f"indices_{i:03}"] = indices
            result[f"id_{i:03}"] = key
    np.savez_compressed(out / "examples.npz", **result)


def panel(fig, x, y, w, h):
    """Place an axis with its bottom left corner measured in PDF points."""
    width, height = fig.get_size_inches()*72
    ax = fig.add_axes((x/width, y/height, w/width, h/height))
    ax.set_axis_off()
    return ax


def label(fig, x, y, text, size=8, align="right", bold=False, color="#182434"):
    w, h = fig.get_size_inches()*72
    fig.text(x/w, y/h, text, ha=align, va="center", color=color,
             fontsize=size, fontweight="bold" if bold else "normal")


def outline(fig, x, y, w, h, color, lw, pattern):
    width, height = fig.get_size_inches()*72
    rect = Rectangle((x/width, y/height), w/width, h/height,
                     transform=fig.transFigure, fill=False, edgecolor=color,
                     linewidth=lw, linestyle=(0, pattern), zorder=10)
    rect.set_path_effects([effects.Stroke(linewidth=lw+0.5, foreground="#14121e",
                                          alpha=0.75), effects.Normal()])
    fig.add_artist(rect)


def row_labels(fig, names, anchor, top, height, gap, size):
    for j, name in enumerate(names):
        label(fig, anchor, top-height/2-j*(height+gap),
              name + (" (ours)" if j == 6 else ""), size=size, bold=j in (0, 6))


# Keep GT and the two implicit alignment systems adjacent for comparison.
COLUMNS = (0, 6, 5, 4, 3, 2, 1)


def draw(data, names):
    """One row per excerpt, with all seven recordings on the same time grid."""
    left, gutter, right = 63, 3.7, 1.5
    w = (WIDTH-left-6*gutter-right)/7
    height, gap, top_margin, bottom = 49, 6, 14, 1.8
    total = 2*height + top_margin + gap + bottom
    fig = plt.figure(figsize=(WIDTH/72, total/72))
    video_x, video_w = 2, left-2-gutter-1
    center = video_x+video_w/2
    label(fig, center, total-6, "Video", size=7, align="center", bold=True)
    for col, j in enumerate(COLUMNS):
        name = names[j] + (" (ours)" if j == 6 else "")
        label(fig, left+col*(w+gutter)+w/2, total-6, name,
              size=6.4, align="center", bold=j in (0, 6))

    for row, (i, key, start, stop) in enumerate(EXCERPTS):
        assert str(data[f"id_{i:03}"]) == key
        y = total-top_margin-height-row*(height+gap)
        if not np.array_equal(data[f"indices_{i:03}"], video_indices(start, stop)):
            raise ValueError("Video frames do not match the excerpt. Re-extract with --manifest.")
        frames = data[f"images_{i:03}"]
        assert len(frames) == 4
        fw = (video_w-1)/2
        fh = fw*9/16
        for j, image in enumerate(frames):
            px = video_x + (j%2)*(fw+1)
            py = y+height-fh-(j//2)*(fh+1)
            panel(fig, px, py, fw, fh).imshow(image, aspect="auto", interpolation="none")
        title = ("(a) Harmonics", "(b) Pause timing")[row]
        label(fig, center, y+11.6, title, size=6.4, align="center", bold=True)
        label(fig, center, y+3.5, f"{start/100:.1f}–{stop/100:.1f} s",
              size=6.4, align="center", color=MUTED)

        spec = data[f"mel_{i:03}"][:, :, start:stop]
        assert spec.shape == (7, 80, 150)
        dx = w / (stop-start)
        for col, j in enumerate(COLUMNS):
            x = left+col*(w+gutter)
            panel(fig, x, y, w, height).imshow(spec[j], origin="lower", **SCALE)
            if row == 0:
                l, r, bands = HARMONICS
                outline(fig, x+(l-start)*dx, y, (r-l)*dx, height*bands/80,
                        "white", 0.8, (3.1, 1.8))
            else:
                l, r = PAUSE
                outline(fig, x+(l-start)*dx, y-0.4, (r-l)*dx, height+0.8,
                        PAUSE_COLOR, 1.0, (3.4, 1.9))
    return fig


def atlas(source, out, records, names):
    """Uncropped, unmarked comparisons in manifest order, one target per page."""
    metadata = {"Title": "VoxDub-EN-80h | GT and six dubbing systems", "CreationDate": None}
    with np.load(source / "maps.npz") as maps, PdfPages(
            out / "VoxDub-EN-80h-Mel-atlas.pdf", metadata=metadata) as pdf:
        for i, row in enumerate(records):
            assert i == int(row["index"])
            spec = maps[f"mel_{i:03}"]
            n = spec.shape[-1]
            assert n*160 == int(row["common_samples"])
            fig = plt.figure(figsize=(7.5, 7.5))
            label(fig, 8, 520, f"VoxDub-EN-80h    /    {i:03}     {row['id']}",
                  size=12, align="left", bold=True)
            label(fig, 524, 520, f"{n/100:.2f} s", size=10, color=MUTED)
            row_labels(fig, names, 90, 500, 64, 4, 9.6)
            for j, m in enumerate(spec):
                panel(fig, 96, 436-68*j, 426, 64).imshow(m, origin="lower", **SCALE)
            label(fig, 90, 15, "Time (s)", size=9, color=MUTED)
            for t in range(0, n+1, 100):
                label(fig, 96+426*t/n, 15, str(t//100), size=9, align="center", color=MUTED)
            pdf.savefig(fig)
            plt.close(fig)
            if (i+1) % 25 == 0:
                print("Atlas pages written", i+1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, help="Extract the examples from maps and video")
    parser.add_argument("--atlas", action="store_true", help="Also render all 200 full clips")
    args = parser.parse_args()
    source, out = args.source, args.out
    out.mkdir(parents=True, exist_ok=True)
    names = json.loads((source / "summary.json").read_text())["order"]
    with (source / "clips.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(records) == 200 and len(names) == 7
    if args.manifest:
        extract(source, args.manifest, records, out)
    with np.load((out if args.manifest else source) / "examples.npz") as data:
        fig = draw(data, names)
        fig.savefig(out / (STEM+".pdf"), metadata={"CreationDate": None}, dpi=600)
        fig.savefig(out / (STEM+".svg"), metadata={"Date": None}, dpi=600)
        fig.savefig(out / (STEM+".png"), dpi=600)
        plt.close(fig)
    if args.atlas:
        atlas(source, out, records, names)


if __name__ == "__main__":
    main()
