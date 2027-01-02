"""Compare the joint duration support of three cross-speaker test protocols."""

import argparse
import csv
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from manifests import DATA, OUT

WIDTH_MM = 160
INK, GREY, GRID = "#152F44", "#475F71", "#DEE6EB"
TEAL, BLUE, TINT = "#00786F", "#3464A3", "#D9F3EE"
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "svg.fonttype": "none",
        "svg.hashsalt": "CrossDub-Bench-duration-support",
        "pdf.fonttype": 42,
        "legend.frameon": False,
    }
)


def draw(out):
    with (out / "durations.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(records) == 1413
    fig, axes = plt.subplots(
        1, 3, figsize=(WIDTH_MM / 25.4, 45 / 25.4), dpi=400, facecolor="white"
    )
    fig.subplots_adjust(left=0.073, right=0.989, top=0.836, bottom=0.225, wspace=0.16)
    for i, (name, ax) in enumerate(zip(DATA, axes)):
        subset = [r for r in records if r["dataset"] == name]
        assert len(subset) == DATA[name][1]
        t = np.asarray([float(r["target_s"]) for r in subset])
        r = np.asarray([float(r["ref_s"]) for r in subset])
        inside = (t >= 5) & (t <= 9) & (r <= 2)
        assert np.array_equal(inside, [int(a["joint"]) for a in subset])
        assert (t > 0).all() and t.max() <= 14 and (r > 0).all() and r.max() <= 3
        ax.set_xlim(0, 14.4)
        ax.set_ylim(0, 3.1)
        ax.set_xticks([0, 2, 5, 7, 9, 12, 14])
        ax.set_yticks([0, 1, 2, 3])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.55)
        ax.add_patch(Rectangle((5, 0), 4, 2, facecolor=TINT, edgecolor="none", zorder=0))
        ax.plot(
            [5, 5, 9, 9], [0, 2, 2, 0], lw=0.85, color=TEAL, linestyle=(0, (3, 1.6)), zorder=2
        )
        for mask, c in [(~inside, BLUE), (inside, TEAL)]:
            if mask.any():
                ax.scatter(
                    t[mask],
                    r[mask],
                    s=4.4 if mask.sum() < 300 else 2.7,
                    alpha=0.6 if mask.sum() < 300 else 0.28,
                    color=c,
                    linewidths=0,
                    zorder=3,
                )
        ax.text(
            7,
            0.47,
            f"{inside.mean():.0%}",
            ha="center",
            va="center",
            color=TEAL,
            weight="bold",
            fontsize=7.6,
            zorder=4,
        )
        ax.set_title(f"({chr(97+i)}) {name}", fontsize=7.7, weight="bold", pad=6.4, loc="left")
        ax.set_title(f"n = {len(subset):,}", fontsize=7, color=GREY, pad=6.4, loc="right")
        ax.set_xlabel("Target duration (s)", labelpad=2.5)
        if not i:
            ax.set_ylabel("Reference duration (s)", labelpad=3)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axes:
        gap = (
            ax._right_title.get_window_extent(renderer).x0
            - ax._left_title.get_window_extent(renderer).x1
        )
        assert gap >= fig.dpi * 3 / 72, gap
    for artist in fig.findobj(mpl.text.Text):
        if artist.get_visible() and artist.get_text():
            bounds = artist.get_window_extent(renderer)
            assert (
                bounds.x0 >= 0
                and bounds.y0 >= 0
                and bounds.x1 <= fig.bbox.width
                and bounds.y1 <= fig.bbox.height
            ), artist
    base = out / "Benchmark-Coverage"
    fig.savefig(
        base.with_suffix(".pdf"),
        metadata={"CreationDate": None, "Title": "Target and reference durations by test set"},
    )
    fig.savefig(base.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(base.with_suffix(".png"), dpi=400)
    fig.savefig(base.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    draw(parser.parse_args().out)
