"""Draw the ACL attention figure from the outputs of summarize.py and paths.py."""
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
COLUMN_MM = 77  # Main text
W = 160  # Appendix text width in mm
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


def path_figure(data):
    """Two native time grids. Lower panels enlarge the same cells as above."""
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D

    # Share labels so both paths stay legible in one ACL column.
    span, height = 1562, 1315
    fig = plt.figure(figsize=(COLUMN_MM/25.4, COLUMN_MM/25.4 * height/span))
    unit = fig.get_figwidth()*72/span
    serif = "STIXGeneral"

    def axes(x, y, w, h):
        return fig.add_axes([x/span, 1-(y+h)/height, w/span, h/height])

    def text(x, y, value, size, **kwargs):
        fig.text(x/span, 1-y/height, value, fontsize=unit*size, ha="center",
                 va="center", **kwargs)

    def stroke(xy, color):
        x, y = np.array(xy).T
        fig.add_artist(Line2D(x/span, 1-y/height, color=color, lw=unit*15,
                              solid_capstyle="butt", solid_joinstyle="miter",
                              transform=fig.transFigure))

    text(773, 811, "Reference-to-target Boundary Details", 53, family=serif, color="#ee0000")
    for model, title, x in [("aligndit", "AlignDiT", 162), ("ours", "JointDub (Ours)", 834)]:
        cut = int(data[model + "_reference_chars"])
        p, hz = (int(data[model+"_"+key]) for key in ("prefix", "hz"))
        col, share = data[model+"_path"], data[model+"_share"]
        n = data[model+"_weights"].shape[-1] - 2
        assert col.shape == share.shape and np.all((share > 0) & (share <= 1))
        pixels = np.zeros((n, len(col)))
        pixels[col, np.arange(len(col))] = share
        text(x+275, 43, title, 55, color="black")
        for detail, (y, h) in enumerate([(86, 570), (849, 400)]):
            ax = axes(x, y, 550, h)
            if detail:
                radius, half_tokens = hz // 2, 7
                assert radius <= p <= len(col)-radius and half_tokens <= cut <= n-half_tokens
                patch = pixels[cut-half_tokens:cut+half_tokens, p-radius:p+radius]
                ax.set_xticks([])
                ax.set_yticks([])
                xx, yy = radius-.5, half_tokens-.5
            else:
                patch = pixels
                ax.set_xticks(np.arange(0, len(col), 200 if hz == 100 else 40))
                ax.set_yticks(np.arange(0, n, 30 if n > 100 else 20))
                xx, yy = p-.5, cut-.5
            im = ax.imshow(patch, aspect="auto", origin="lower", interpolation="nearest",
                           cmap="viridis", vmin=0, vmax=1)
            for draw, pos in [(ax.axvline, xx), (ax.axhline, yy)]:
                draw(pos, color="white", lw=3.1*unit, ls=(0, (3.3, 2.1)))
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("black")
                spine.set_linewidth(2.6*unit)
            ax.tick_params(color="black", labelcolor="black", length=8*unit, width=2.5*unit,
                           pad=7*unit, labelsize=40*unit)
            for tick in ax.get_xticklabels()+ax.get_yticklabels():
                tick.set_family(serif)
            ax.set_xlabel("Hidden Frame Index", fontsize=46*unit, family=serif,
                          color="black", labelpad=(15 if detail else 5)*unit)
            if model == "aligndit":
                text(42, y+h/2, "Text Token Index", 46, color="black", family=serif, rotation=90)
        # Test the two frames directly adjacent to the transition.
        ok = col[p-1] < cut <= col[p]
        center = (x+263, 1037)
        fig.add_artist(Circle(np.array([center[0], height-center[1]]) * unit/72,
                              94*unit/72, transform=fig.dpi_scale_trans, facecolor="none",
                              edgecolor="white", lw=10*unit))
        if ok:
            stroke([(x+344,1139), (x+373,1168), (x+431,1110)], "#52d600")
        else:
            stroke([(x+357,1117), (x+424,1184)], "#ff0000")
            stroke([(x+424,1117), (x+357,1184)], "#ff0000")
    cb = fig.colorbar(im, cax=axes(1412, 86, 32, 1163), ticks=np.linspace(0,1,6),
                      format="%.1f")
    cb.ax.tick_params(labelsize=40*unit, colors="black", width=2.5*unit,
                      length=9*unit, pad=8*unit)
    cb.outline.set_visible(True)
    cb.outline.set_edgecolor("black")
    cb.outline.set_linewidth(2.6*unit)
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
    with np.load(args.source / "paths.npz") as data:
        fig = path_figure(data)
    args.out.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.out / "Attention.pdf", dpi=600, metadata={"CreationDate": None})
    fig.savefig(args.out / "Attention.svg", dpi=600, metadata={"Date": None})
    fig.savefig(args.out / "Attention.png", dpi=1200)
    plt.close(fig)
    fig = additional_examples(args.source, stats, PowerNorm(.5, vmin=0, vmax=55))
    fig.savefig(args.out / "Attention-Examples.pdf", dpi=600, metadata={"CreationDate": None})
    fig.savefig(args.out / "Attention-Examples.svg", dpi=600, metadata={"Date": None})
    fig.savefig(args.out / "Attention-Examples.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
