"""Draw the ACL attention figure from the outputs of summarize.py."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import PowerNorm
from matplotlib.ticker import FixedLocator, ScalarFormatter

INK, GRAY, GRID = "#162F44", "#465F6F", "#DDE6EB"
BLUE, TEAL = "#2C589A", "#00776F"
WIDTH_MM = 160  # two ACL columns
W = WIDTH_MM
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 7, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": GRAY,
    "xtick.major.size": 2, "ytick.major.size": 2, "axes.linewidth": .5,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
    "xtick.major.width": .5, "ytick.major.width": .5,
    "axes.spines.right": False, "axes.spines.top": False,
    "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    "svg.hashsalt": "JointDub-Attention", "image.composite_image": False,
})


def box(fig, x, y, w, h):
    """Axes positioned in mm from top left."""
    H = fig.get_figheight() * 25.4
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def label(fig, x, y, s, size=7, align="left", weight="normal", **kw):
    H = fig.get_figheight() * 25.4
    fig.text(x / W, 1 - y / H, s, ha=align, va="center", fontsize=size,
             weight=weight, **kw)


def heading(fig, x, letter, name):
    label(fig, x, 2.4, letter, 8.5, weight="bold")
    label(fig, x + 5, 2.4, name, 8, weight="bold")


def guides(ax, cut):
    for draw, pos in [(ax.axvline, 0), (ax.axhline, cut)]:
        draw(pos, lw=.7, ls=(0, (2.7, 2.1)), color="white")


def word_boundary(data, stats):
    """Full transcript and the adjoining words on the native frame grids."""
    fig = plt.figure(figsize=(W/25.4, 100/25.4))
    width = 68
    cut = int(data["reference_chars"])
    letters = str(data["boundary_text"])
    assert letters == "havemark" and int(data["index"]) == stats["example"]
    norm = PowerNorm(.5, vmin=0, vmax=25)
    for j, (key, x, title) in enumerate([("aligndit", 10, "AlignDiT"), ("ours", 88, "JointDub")]):
        a = data[key]
        p, hz = (int(data[key + "_" + suffix]) for suffix in ("prefix", "hz"))
        frames, chars = a.shape
        np.testing.assert_allclose(a.sum(1), 1)
        assert a.min() >= 0 and a.max() * 100 <= norm.vmax
        # Each ring is a maximum over time for a single letter, computed
        # before cropping. No monotonic path or smoothing is imposed.
        peaks = a[:, cut:cut+4].argmax(0)
        times = (peaks - p + .5) * 1000 / hz
        np.testing.assert_allclose(times, stats["letter_peaks_ms"][key])
        assert np.all(np.abs(times) < 500)
        label(fig, x, 2.8, "ab"[j], 8.8, weight="bold")
        label(fig, x+width/2, 2.8, title, 8.8, "center", "bold")
        for pos, text in [(p/frames/2, "Reference"), ((1+p/frames)/2, "Target")]:
            label(fig, x+pos*width, 7.2, text, 6.8, "center", color=GRAY)
        ax = box(fig, x, 9.5, width, 31.5)
        im = ax.imshow(100*a.T, origin="lower", interpolation="nearest", cmap="viridis",
                       aspect="auto", norm=norm, extent=[-p/hz, (frames-p)/hz, 0, chars])
        ax.set_xticks([-.5, 0, .5, 1, 1.5, 2], ["−0.5", "0", "0.5", "1", "1.5", "2"])
        ticks = np.arange(10, chars, 10)
        ax.set_yticks(ticks-.5, ticks)
        ax.spines[["left", "bottom"]].set_visible(False)
        guides(ax, cut)
        if not j:
            label(fig, 1.9, 25.25, "Character index", 7.1, "center", rotation=90)
        label(fig, x, 51.7, "Target word   “mark”", 7.2, weight="bold")
        label(fig, x+width, 51.7, f"{(times < 0).sum()} of 4 peaks before onset",
              7.1, "right", color=GRAY)
        ax = box(fig, x, 54.6, width, 27.5)
        k = hz // 2
        field = a[p-k:p+k, cut-4:cut+4]
        ax.imshow(100*field.T, origin="lower", interpolation="nearest", cmap="viridis",
                  aspect="auto", norm=norm, extent=[-500, 500, -4, 4])
        ax.set_xticks([-400, -200, 0, 200, 400])
        ax.set_yticks(np.arange(8)-3.5, list(letters))
        ax.tick_params(axis="y", length=0, labelsize=7.6, pad=3)
        ax.spines[["left", "bottom"]].set_visible(False)
        for tick in ax.get_yticklabels()[4:]:
            tick.set_weight("bold")
            tick.set_color(INK)
        guides(ax, 0)
        ax.plot(times, np.arange(4)+.5, "o", mfc="none", mec="white", mew=1, ms=6.4,
                path_effects=[patheffects.Stroke(linewidth=1.8, foreground=INK), patheffects.Normal()])
        if not j:
            label(fig, 1.9, 61.5, "Target", 6.6, "center", rotation=90)
            label(fig, 1.9, 75.3, "Reference", 6.6, "center", rotation=90)
    label(fig, 83, 46.9, "Time from target onset (s)", 7.2, "center")
    label(fig, 83, 88.3, "Time from target onset (ms)", 7.2, "center")
    label(fig, 10, 94.1, "○   Peak time of each target letter", 7.1)
    label(fig, 106.5, 94.1, "Text attention per character (%)", 6.8, "right")
    cb = fig.colorbar(im, cax=box(fig, 109.5, 92.5, 45.4, 2.0), orientation="horizontal",
                      ticks=FixedLocator([0, 1, 4, 9, 16, 25]), format=ScalarFormatter())
    cb.ax.tick_params(labelsize=6.6, pad=1.5, length=1.5)
    cb.outline.set_visible(False)
    return fig


def colorbar(fig, im, x):
    label(fig, x, 71.3, "Text attention per character (%)", 6.9)
    cb = fig.colorbar(im, cax=box(fig, x+41.3, 69.5, 54, 1.95), orientation="horizontal",
                      ticks=FixedLocator([0, 1, 4, 9, 16, 25, 36, 55]), format=ScalarFormatter())
    cb.ax.tick_params(labelsize=6.3, length=1.5, pad=1)
    cb.outline.set_visible(False)


def additional_examples(source, stats, norm):
    """Clips at the empirical 10th, 50th and 90th percentiles of the paired gap."""
    fig = plt.figure(figsize=(W/25.4, 75.8/25.4))
    for col, case in enumerate(stats["percentiles"]):
        pct = case["percentile"]
        x = 11 + col * 52
        w = 43
        heading(fig, x, "abc"[col], f"{pct}th percentile")
        gap = f"{100*case['gap']:+.2f} pp".replace("-", "−")
        label(fig, x+w, 2.4, gap, 7, "right", color=GRAY)
        with np.load(source / f"p{pct}.npz") as z:
            assert case["index"] == int(z["index"])
            for j, (method, name) in enumerate([("aligndit", "AlignDiT"), ("ours", "JointDub")]):
                a = z[method]
                np.testing.assert_allclose(a.sum(1), 1)
                assert a.min() >= 0 and a.max() * 100 <= norm.vmax
                p, hz, r = (int(z[k]) for k in (method+"_prefix", method+"_hz", "reference_chars"))
                value = a[p:p+hz//5, :r].sum(1).mean()
                np.testing.assert_allclose(value, case["shares"][j])
                y = 10 + j * 28.4
                label(fig, x, y-2.4, name, 7.2, weight="bold", color=[BLUE, TEAL][j])
                label(fig, x+w, y-2.4, f"{100*value:.2f}%", 7.2, "right")
                ax = box(fig, x, y, w, 22.4)
                n, c = a.shape
                im = ax.imshow(100*a.T, origin="lower", interpolation="nearest",
                               aspect="auto", cmap="viridis", norm=norm,
                               extent=(-p/hz, (n-p)/hz, 0, c))
                guides(ax, r)
                ticks = np.arange(10, c, 10) if col < 2 else np.arange(4, c+1, 4)
                ax.set_yticks(ticks-.5, labels=ticks)
                ax.set_xticks([-1, 0, 1, 2] if col < 2 else [-.2, 0, .2, .4, .6])
                ax.tick_params(labelsize=6.5)
                if not j:
                    ax.tick_params(axis="x", bottom=False, labelbottom=False)
                if not col:
                    label(fig, 1.8, y+11.2, "Character index", 6.8, "center", rotation=90)
                ax.spines[["bottom", "left"]].set_visible(False)
    label(fig, 84.5, 66.9, "Time from target onset (s)", 6.8, "center")
    colorbar(fig, im, 36.9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    stats = json.loads((args.source / "summary.json").read_text())
    assert stats["models"] == ["aligndit", "ours"] and stats["identical_wav"] == [213, 213]
    with np.load(args.source / "example.npz") as data:
        fig = word_boundary(data, stats)
    args.out.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.out / "Attention.pdf", dpi=600, metadata={"CreationDate": None})
    fig.savefig(args.out / "Attention.svg", dpi=600, metadata={"Date": None})
    fig.savefig(args.out / "Attention.png", dpi=600)
    plt.close(fig)
    fig = additional_examples(args.source, stats, PowerNorm(.5, vmin=0, vmax=55))
    fig.savefig(args.out / "Attention-Examples.pdf", dpi=600, metadata={"CreationDate": None})
    fig.savefig(args.out / "Attention-Examples.svg", dpi=600, metadata={"Date": None})
    fig.savefig(args.out / "Attention-Examples.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
