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
SCALE = dict(cmap="inferno", vmin=-65, vmax=0, aspect="auto", interpolation="none")
# Zero-based manifest index, full ID, first 10 ms bin, last bin (exclusive).
EXCERPTS = ((158, "test/ankijBUHM1A/S00037", 500, 800),
            (2, "test/BwhDdXFnUho/S00012", 150, 450))
HARMONICS = (540, 602, 38)  # Time bins [start, stop), number of low bands
PAUSE = (270, 315)
GREEN = "#67f475"
MUTED = "#45556a"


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
            # The midpoint of each quarter of the displayed time range.
            times = start + (np.arange(4)+0.5)/4 * (stop-start)
            indices = np.floor(times * row["fps"] / 100).astype(int)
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


def draw(data, names):
    left, gutter, right = 76, 10, 2
    w = (WIDTH-left-gutter-right)/2
    fw = (w-3)/4
    fh = fw*9/16
    height, gap, bottom = 33.4, 2.3, 15
    top = bottom + 7*height + 6*gap
    total = top + 4 + fh + 17
    fig = plt.figure(figsize=(WIDTH/72, total/72))
    row_labels(fig, names, left-5, top, height, gap, 8)
    label(fig, left-5, top+4+fh/2, "Video", bold=True)
    label(fig, left-5, 5.5, "Time (s)", size=7.5, color=MUTED)
    titles = ("(a)  Harmonic structure", "(b)  Pause timing")
    for col, (i, key, start, stop) in enumerate(EXCERPTS):
        assert str(data[f"id_{i:03}"]) == key
        x = left + col*(w+gutter)
        dx = w/(stop-start)
        label(fig, x+w/2, total-7, titles[col], size=9.4, align="center", bold=True)
        for j, image in enumerate(data[f"images_{i:03}"]):
            ax = panel(fig, x+j*(fw+1), top+4, fw, fh)
            ax.imshow(image, aspect="auto", interpolation="none")
        spec = data[f"mel_{i:03}"][:, :, start:stop]
        assert spec.shape == (7, 80, 300)
        for j, m in enumerate(spec):
            y = top-height-j*(height+gap)
            panel(fig, x, y, w, height).imshow(m, origin="lower", **SCALE)
            if col == 0:
                l, r, bands = HARMONICS
                outline(fig, x+(l-start)*dx, y, (r-l)*dx, height*bands/80,
                        "white", 0.95, (3.2, 1.8))
        if col == 1:
            l, r = PAUSE
            outline(fig, x+(l-start)*dx, bottom-0.6, (r-l)*dx, top-bottom+1.2,
                    GREEN, 1.25, (4.0, 2.0))
        for tick in range(start, stop+1, 50):
            pos = x+(tick-start)*dx
            side = "left" if tick == start else "right" if tick == stop else "center"
            label(fig, pos, 5.5, f"{tick/100:.1f}", size=7.3, align=side, color=MUTED)
            fig.add_artist(mpl.lines.Line2D([pos/WIDTH]*2, [(bottom-2)/total, bottom/total],
                           color=MUTED, linewidth=0.55, transform=fig.transFigure))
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
