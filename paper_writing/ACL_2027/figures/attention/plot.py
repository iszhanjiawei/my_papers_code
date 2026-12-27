"""Draw the ACL attention figure from the outputs of summarize.py."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import FixedLocator, ScalarFormatter

INK, GRAY, GRID = "#162F44", "#465F6F", "#DDE6EB"
BLUE, TEAL = "#2C589A", "#00776F"
WIDTH_MM = 160  # two ACL columns
W, H = WIDTH_MM, 75.8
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
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def label(fig, x, y, s, size=7, align="left", weight="normal", **kw):
    fig.text(x / W, 1 - y / H, s, ha=align, va="center", fontsize=size,
             weight=weight, **kw)


def heading(fig, x, letter, name):
    label(fig, x, 2.4, letter, 8.5, weight="bold")
    label(fig, x + 5, 2.4, name, 8, weight="bold")


def heatmaps(fig, x, data, method, first, norm):
    a = data[method]
    p, hz, r = (int(data[k]) for k in (method + "_prefix", method + "_hz", "reference_chars"))
    np.testing.assert_allclose(a.sum(1), 1)
    assert a.min() >= 0 and a.max() * 100 <= norm.vmax
    # Both panels use actual frame durations. A character occupies [j, j+1).
    n, c = a.shape
    assert r == 28 and c == 106 and np.all(data["spaces"][[5, 9, 19]])
    extent = [-p / hz, (n - p) / hz, 0, c]
    width = 39.8
    frac = p / n
    for loc, text in [(frac / 2, "Reference"), ((1 + frac) / 2, "Target")]:
        label(fig, x + loc * width, 7.0, text, 6.6, "center", color=GRAY)

    for zoom, (y, height) in enumerate([(9.3, 25.6), (43, 17.8)]):
        ax = box(fig, x, y, width, height)
        k = hz // 5
        if zoom:
            # Same data and colors as the full view. No local contrast changes.
            field = a[p-k:p+k, :40]
            bounds = [-200, 200, 0, 40]
            ticks = [10, 20, 30, 40]
            ax.set_xticks([-200, -100, 0, 100, 200])
            ax.tick_params(axis="x", labelsize=6.1)
        else:
            field, bounds = a, extent
            ticks = [20, 40, 60, 80, 100]
            ax.set_xticks([-1, 0, 1, 2, 3, 4])
        im = ax.imshow(field.T * 100, origin="lower", interpolation="nearest",
                       aspect="auto", cmap="magma", norm=norm, extent=bounds)
        ax.set_yticks(np.array(ticks) - .5, labels=ticks)
        for draw, coord in [(ax.axvline, 0), (ax.axhline, r)]:
            draw(coord, color="white", lw=.65, ls=(0, (2.3, 1.8)))
        if zoom:
            # Mark the actual maximum over ALL characters, without forcing a path.
            peaks = a[p-k:p+k].argmax(1)
            assert peaks.max() < field.shape[1]
            times = (np.arange(-k, k) + .5) * 1000 / hz
            ax.plot(times, peaks + .5, "o", ms=1.5, mfc="white", mec=INK, mew=.33)
            ax.tick_params(axis="y", labelsize=6.4)
        else:
            ax.tick_params(labelsize=6.4)
        ax.spines[["bottom", "left"]].set_visible(False)
        if first:
            label(fig, 1.8, y + height/2, "Character index", 6.8, "center", rotation=90)
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
    return im


def comparison(fig, stats):
    """Clip-weighted means. Show both directions and a spaces-excluded control."""
    heading(fig, 104.7, "c", "Across 213 clips")
    label(fig, 111, 8.3, "AlignDiT", color=BLUE)
    label(fig, 136.3, 8.3, "JointDub", color=TEAL)
    ax = box(fig, 119.8, 12, 37.2, 48.8)
    ax.set_xlim(0, 60)
    ax.set_ylim(60.8, 12)
    ax.set_yticks([])
    ax.set_xticks([0, 20, 40, 60])
    ax.spines["left"].set_visible(False)
    for x, color, marker in [(107.5, BLUE, "o"), (132.7, TEAL, "D")]:
        ax.plot((x-119.8)/37.2, (60.8-8.3)/48.8, marker=marker, ms=4.2,
                color=color, transform=ax.transAxes, clip_on=False)
    for group, (key, caption) in enumerate([
            ("target_to_ref", "Target frames → reference text"),
            ("ref_to_target", "Reference frames → target text")]):
        y0 = 14 + 24.5 * group
        label(fig, 104.7, y0, caption, 7.2, weight="bold")
        for x in ax.get_xticks():
            ax.plot([x, x], [y0+3.3, y0+21.4], lw=.55, color=GRID, zorder=0, clip_on=False)
        for j, (suffix, text) in enumerate([("200", "All"), ("nonspace", "No spaces")]):
            y = y0 + 7.6 + j * 9.3
            a, b = np.array(stats[key+"_"+suffix]["means"]) * 100
            label(fig, 118.2, y, text, 6.6, "right", color=GRAY)
            ax.plot([a, b], [y, y], color="#859BA7", lw=1.1)
            for value, color, mark, dy in [(a, BLUE, "o", -2.6), (b, TEAL, "D", 2.65)]:
                ax.plot(value, y, marker=mark, ms=4, color=color, mec="white", mew=.5)
                ax.text(value, y+dy, f"{value:.2f}", fontsize=6.7, color=color,
                        weight="bold", ha="center", va="center")
    label(fig, 131.4, 69.3, "Cross-boundary share (%)", 7, "center")


def colorbar(fig, im, x):
    label(fig, x, 71.3, "Text attention per character (%)", 6.9)
    cb = fig.colorbar(im, cax=box(fig, x+41.3, 69.5, 54, 1.95), orientation="horizontal",
                      ticks=FixedLocator([0, 1, 4, 9, 16, 25, 36, 55]), format=ScalarFormatter())
    cb.ax.tick_params(labelsize=6.3, length=1.5, pad=1)
    cb.outline.set_visible(False)


def additional_examples(source, stats, norm):
    """Clips at the empirical 10th, 50th and 90th percentiles of the paired gap."""
    fig = plt.figure(figsize=(W/25.4, H/25.4))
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
                               aspect="auto", cmap="magma", norm=norm,
                               extent=(-p/hz, (n-p)/hz, 0, c))
                for draw, coord in [(ax.axvline, 0), (ax.axhline, r)]:
                    draw(coord, color="white", lw=.65, ls=(0, (2.3, 1.8)))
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
    fig = plt.figure(figsize=(W/25.4, H/25.4))
    norm = PowerNorm(.5, vmin=0, vmax=55)
    with np.load(args.source / "example.npz") as data:
        for i, (x, key, name) in enumerate([(11, "aligndit", "AlignDiT"), (57.9, "ours", "JointDub")]):
            heading(fig, x, "ab"[i], name)
            im = heatmaps(fig, x, data, key, i == 0, norm)
    label(fig, 54.3, 40.8, "Time from target onset (s)", 6.8, "center")
    label(fig, 54.3, 66.9, "Time from target onset (ms)", 6.8, "center")
    colorbar(fig, im, 1.0)
    comparison(fig, stats)
    args.out.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.out / "Attention.pdf", dpi=600, metadata={"CreationDate": None})
    fig.savefig(args.out / "Attention.svg", dpi=600, metadata={"Date": None})
    fig.savefig(args.out / "Attention.png", dpi=600)
    plt.close(fig)
    fig = additional_examples(args.source, stats, norm)
    fig.savefig(args.out / "Attention-Examples.pdf", dpi=600, metadata={"CreationDate": None})
    fig.savefig(args.out / "Attention-Examples.svg", dpi=600, metadata={"Date": None})
    fig.savefig(args.out / "Attention-Examples.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
