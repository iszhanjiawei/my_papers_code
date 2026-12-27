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
    """Show one paired input at native resolution and a common time scale."""
    import matplotlib.patheffects as effects
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    for key in ("index", "id", "ref_id", "reference_chars"):
        assert data["aligndit_" + key] == data["ours_" + key]
    cmap = LinearSegmentedColormap.from_list("boundary", [
        "#101b37", "#1d4572", "#118487", "#50c5a4", "#efe672", "#fff9bf",
    ], N=256)
    orange, rust = "#ff9358", "#a5401e"
    width, height = COLUMN_MM * 72 / 25.4, 197
    fig = plt.figure(figsize=(width / 72, height / 72))

    def axes(x, y, w, h):
        return fig.add_axes([x / width, 1 - (y+h) / height, w / width, h / height])

    def text(x, y, value, size=6, bold=False, **kwargs):
        fig.text(x / width, 1-y / height, value, fontsize=size, ha="center",
                 va="center", weight="bold" if bold else "normal", **kwargs)

    def heatmap(ax, cells, bounds):
        im = ax.imshow(cells, extent=bounds, origin="lower", aspect="auto",
                       interpolation="nearest", cmap=cmap, vmin=0, vmax=1)
        for draw in (ax.axvline, ax.axhline):
            draw(0, lw=.52, ls=(0, (3.1, 2.25)), color="white", alpha=.96)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        return im

    # Place panels in points from the top left of one ACL column.
    w, top, full_h, zoom, zoom_h = 92, 12, 89, 130, 43
    ms, tokens = 200, 6
    cut = int(data["ours_reference_chars"])
    chars = data["ours_weights"].shape[-1] - 2
    ref_h = full_h * cut / chars
    text(4.5, top+full_h/2, "Text tokens", 6.4, True, rotation=90)
    text(13.8, top+(full_h-ref_h)/2, "Target", 5.35, rotation=90)
    text(13.8, top+full_h-ref_h/2, "Reference", 5.35, rotation=90)
    for label, frac in (("Tgt.", .25), ("Ref.", .75)):
        text(10, zoom + frac * zoom_h, label, 5.9)

    panels = [("aligndit", "(a)  AlignDiT", 20), ("ours", "(b)  JointDub (Ours)", 123)]
    for model, title, x in panels:
        p, hz = (int(data[model+"_"+key]) for key in ("prefix", "hz"))
        path, share = data[model+"_path"], data[model+"_share"]
        assert chars == data[model+"_weights"].shape[-1] - 2
        assert path.shape == share.shape and np.all((share > 0) & (share <= 1))
        assert np.all((0 <= path) & (path < chars))
        cells = np.zeros((chars, len(path)))
        cells[path, np.arange(len(path))] = share
        text(x+w/2, 5.5, title, 7.5, True)
        ax = axes(x, top, w, full_h)
        frame_ms = 1000 / hz
        extent = (-p*frame_ms, (len(path)-p)*frame_ms, -cut, chars-cut)
        im = heatmap(ax, cells, extent)
        ax.add_patch(Rectangle((-ms, -tokens), 2*ms, 2*tokens, zorder=3,
                               edgecolor=orange, facecolor="none", linewidth=.8))
        zero = x + w*p/len(path)
        text((zero+x)/2, 109.3, "Reference\nframes", 5.95, linespacing=1.05)
        text(zero, top+full_h-4.4, "0", 5.9, color="white",
             bbox=dict(facecolor=cmap(0), edgecolor="none", pad=.1))
        text((zero+x+w)/2, 109.3, "Target\nframes", 5.95, linespacing=1.05)
        text(x+w/2, 123.2, "Boundary detail", 6.6, True, color=rust)

        # A slice, not a new alignment. Keep the same bins and color scale.
        radius = int(ms / frame_ms)
        assert radius*frame_ms == ms and radius <= p <= len(path)-radius
        local = path[p-radius:p+radius]-cut
        assert np.all((-tokens <= local) & (local < tokens))
        patch = cells[cut-tokens:cut+tokens, p-radius:p+radius]
        ax = axes(x, zoom, w, zoom_h)
        heatmap(ax, patch, (-ms, ms, -tokens, tokens))
        ax.set_xticks([-ms, 0, ms], [f"−{ms}", "0", f"+{ms}"])
        ax.tick_params(axis="x", labelsize=5.6, colors=INK, length=0, pad=1.9)
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
        # The path is monotonic in this window. Point to the reference
        # character during the overrun or to the crossing itself.
        assert np.all(np.diff(local) >= 0)
        delay = (np.flatnonzero(local >= 0)[0] - radius)*frame_ms
        assert delay >= 0
        note = f"{delay:g} ms late" if delay else "At onset"
        annotation = ax.annotate(
            note, xy=(delay/2, -.5 if delay else 0), xytext=(-105, 3.4),
            ha="center", va="center", fontsize=6.3, weight="bold", color="white",
            arrowprops=dict(arrowstyle="->", color="white", lw=.7,
                            shrinkA=1.5, shrinkB=1, mutation_scale=6),
        )
        annotation.arrow_patch.set_path_effects([
            effects.withStroke(linewidth=1.3, foreground=cmap(0)), effects.Normal()])

    text(117.5, 185, "Time from target onset (ms)", 6.1)
    text(55, 193.3, "Fraction of steps", 5.9)
    fig.colorbar(im, cax=axes(100, 191, 80, 4), orientation="horizontal",
                 ticks=[]).outline.set_visible(False)
    text(94.5, 193.2, "0", 5.8)
    text(185.5, 193.2, "1", 5.8)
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
    fig.savefig(args.out / "Attention.pdf", dpi=1200, metadata={"CreationDate": None})
    fig.savefig(args.out / "Attention.svg", dpi=1200, metadata={"Date": None})
    fig.savefig(args.out / "Attention.png", dpi=1200)
    plt.close(fig)
    fig = additional_examples(args.source, stats, PowerNorm(.5, vmin=0, vmax=55))
    fig.savefig(args.out / "Attention-Examples.pdf", dpi=600, metadata={"CreationDate": None})
    fig.savefig(args.out / "Attention-Examples.svg", dpi=600, metadata={"Date": None})
    fig.savefig(args.out / "Attention-Examples.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
