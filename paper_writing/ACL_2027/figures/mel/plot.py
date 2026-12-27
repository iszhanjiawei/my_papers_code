"""Draw the one-column CelebV-Dub comparison and optional full test set atlas."""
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
    "font.size": 6.3, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "JointDub-mel",
    "text.color": "#172236", "figure.facecolor": "white",
})
WIDTH_MM = 77
WIDTH = WIDTH_MM / 25.4 * 72   # One ACL column in PDF points
PINK = "#ff6594"
WHITE = "#ffffff"
MUTED = "#465668"
THRESHOLD = -30
DETAIL = (150, 210, 30)   # Time bins [150, 210), lowest 30 Mel bands
INDEX = 203
STEM = "Mel-Spectrogram"


def intervals(energy):
    low = np.r_[False, energy <= THRESHOLD, False]
    return np.flatnonzero(low[1:] != low[:-1]).reshape(-1, 2)


def internal_pauses(energy):
    return [(int(l), int(r)) for l, r in intervals(energy)
            if 0 < l and r < len(energy) and r-l >= 25]


def extract(source, manifest, records, out):
    import cv2
    inputs = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert [r["id"] for r in inputs] == [r["id"] for r in records]
    with np.load(source / "maps.npz") as maps:
        eligible = []
        for i, row in enumerate(records):
            gt = maps[f"energy_{i:03}"][0]
            if len(internal_pauses(gt)) >= 2:
                eligible.append((len(gt), i))
        print("Clips with at least two internal low-energy intervals", len(eligible))
        assert min(eligible)[1] == INDEX
        spec = maps[f"mel_{INDEX:03}"]
        energy = maps[f"energy_{INDEX:03}"]
    item = inputs[INDEX]
    cap = cv2.VideoCapture(item["video"])
    assert cap.get(cv2.CAP_PROP_FPS) == item["fps"] == 25
    # Sample the middle of each fifth of the common time span.
    indices = np.floor((np.arange(5)+0.5) / 5 * spec.shape[-1] / 100 * item["fps"]).astype(int)
    images = []
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        assert ok and cap.get(cv2.CAP_PROP_POS_FRAMES) == index+1
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (300, round(300*h/w)), interpolation=cv2.INTER_AREA)
        images.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    cap.release()
    np.savez_compressed(out / "example.npz", mel=spec, energy=energy, images=images,
                        frames=indices, key=item["id"])


def diagnostics(spec, energy, names, out):
    windows = internal_pauses(energy[0])
    assert windows == [(71, 97), (246, 281)]
    a, b, k = DETAIL
    with (out / "regions.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["system", "start_s", "end_s", "bands_1based", "mae_db",
                         "low_frames", "longest_overlapping_run_start_s", "run_end_s"])
        for name, x, y in zip(names, spec, energy):
            for l, r in windows:
                mae = np.abs(x[:, l:r]-spec[0, :, l:r]).mean(dtype=np.float64)
                runs = [(min(r, end)-max(l, start), start, end) for start, end in intervals(y)
                        if start < r and end > l]
                span = [f"{v/100:.2f}" for v in max(runs)[1:]] if runs else ["", ""]
                writer.writerow([name, l/100, r/100, "1-80", f"{mae:.5f}",
                                 (y[l:r] <= THRESHOLD).sum(), *span])
            detail = np.abs(x[:k, a:b]-spec[0, :k, a:b]).mean(dtype=np.float64)
            writer.writerow([name, a/100, b/100, f"1-{k}", f"{detail:.5f}", "", "", ""])
    return windows


def draw(spec, energy, names, *, images=None, windows=(), heading=""):
    paper = images is not None
    t = spec.shape[-1] / 100
    assert spec.shape == (7, 80, energy.shape[-1])
    # Coordinates below are in PDF points with the origin at bottom left.
    width, left, height, gap = (WIDTH, 61, 38, 2.5) if paper else (468, 96, 70, 4)
    size = mpl.rcParams["font.size"] if paper else 10
    right = width - (1 if paper else 14)
    w = right - left
    bottom = 33 if paper else 53
    top = bottom + 7*height + 6*gap
    frame_w = (w-4)/5
    head_h = frame_w*images.shape[1]/images.shape[2] if paper else 42
    h = top + head_h + (5 if paper else 13)
    fig = plt.figure(figsize=(width/72, h/72))

    def label(x, y, value, weight="normal", color="#172236", scale=1, align="right"):
        fig.text(x/width, y/h, value, ha=align, va="center", color=color,
                 fontsize=size*scale, fontweight=weight)

    def panel(x, y, dx, dy):
        ax = fig.add_axes((x/width, y/h, dx/width, dy/h))
        ax.set_axis_off()
        return ax

    def box(x, y, dx, dy, color, lw, pattern):
        rect = Rectangle((x/width, y/h), dx/width, dy/h, transform=fig.transFigure,
                         fill=False, edgecolor=color, linewidth=lw,
                         linestyle=(0, pattern), joinstyle="miter", zorder=10)
        rect.set_path_effects([effects.Stroke(linewidth=lw+0.55, foreground="#1a132f",
                                              alpha=0.7), effects.Normal()])
        fig.add_artist(rect)

    anchor = left - (3.5 if paper else 6)
    if paper:
        label(anchor, top+4+head_h/2, "Video", "bold")
        for j, frame in enumerate(images):
            ax = panel(left+j*(frame_w+1), top+4, frame_w, head_h)
            ax.imshow(frame, aspect="auto", interpolation="none")
    else:
        label(12, top+36, heading, "bold", scale=1.16, align="left")
        label(right, top+36, f"{t:.2f} s", color=MUTED)
        label(12, top+16, "Log-Mel MAE (dB) and energy correlation (r) with GT over the entire clip",
              color=MUTED, scale=0.95, align="left")
    for j, (x, name) in enumerate(zip(spec, names)):
        y = top-height-j*(height+gap)
        ax = panel(left, y, w, height)
        ax.imshow(x, origin="lower", aspect="auto", interpolation="none",
                  cmap="viridis", vmin=-80, vmax=0)
        bold = "bold" if j in (0, 6) else "normal"
        label(anchor, y+height/2+(0.7*size if j else 0),
              name + (" (ours)" if j == 6 else ""), bold)
        if j:
            mae = np.abs(x-spec[0]).mean(dtype=np.float64)
            label(anchor, y+height/2-0.7*size, f"{mae:.2f} dB", color=MUTED, scale=0.96)
        if paper:
            a, b, k = DETAIL
            box(left+a*w/spec.shape[-1], y, (b-a)*w/spec.shape[-1],
                k*height/80, WHITE, 0.8, (2.6, 1.8))
        elif j:
            corr = np.corrcoef(energy[0], energy[j])[0, 1]
            label(anchor, y+height/2-2*size, f"r = {corr:.3f}", color=MUTED, scale=0.95)
    for l, r in windows:
        box(left+w*l/spec.shape[-1], bottom-0.6, w*(r-l)/spec.shape[-1],
            top-bottom+1.2, PINK, 1.15, (3.2, 1.6))
    tick_y = bottom - size*1.15
    label(anchor-2, tick_y, "Time (s)", color=MUTED)
    step = next(v for v in [0.1, 0.2, 0.5, 1, 2, 2.5, 5] if t/v < 8)
    for tick in np.arange(0, t+1e-6, step):
        x = left+w*tick/t
        label(x, tick_y, f"{tick:g}", color=MUTED, align="center")
        fig.add_artist(mpl.lines.Line2D([x/width]*2, [(bottom-2)/h, bottom/h],
                       color=MUTED, linewidth=0.5, transform=fig.transFigure))
    bar_y = size*1.85
    bar_h = size*0.75
    label(anchor, bar_y+bar_h/2, "Power (dB)", color=MUTED)
    panel(left, bar_y, w, bar_h).imshow(np.linspace(-80, 0, 256)[None, :],
            cmap="viridis", vmin=-80, vmax=0, aspect="auto", interpolation="none")
    for value in range(-80, 1, 20):
        label(left+w*(value+80)/80, size*0.75, str(value).replace("-", "−"),
              color=MUTED, align="right" if value == 0 else "center")
    return fig


def atlas(source, out, records, names):
    with np.load(source / "maps.npz") as maps, PdfPages(out / "CelebV-Dub-Mel-atlas.pdf",
            metadata={"Title": "CelebV-Dub | GT and six dubbing systems", "CreationDate": None}) as pdf:
        for i, row in enumerate(records):
            assert i == int(row["index"])
            spec = maps[f"mel_{i:03}"]
            assert spec.shape[-1]*160 == int(row["common_samples"])
            fig = draw(spec, maps[f"energy_{i:03}"], names,
                       heading=f"CelebV-Dub   /   {i:03}     {row['id']}")
            pdf.savefig(fig)
            plt.close(fig)
            if (i+1) % 25 == 0 or i == len(records)-1:
                print("Atlas pages written", i+1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, help="Extract the example from maps and video")
    parser.add_argument("--atlas", action="store_true", help="Also render every clip from maps.npz")
    args = parser.parse_args()
    source, out = args.source, args.out
    out.mkdir(parents=True, exist_ok=True)
    names = json.loads((source / "summary.json").read_text())["order"]
    with (source / "clips.csv").open() as f:
        records = list(csv.DictReader(f))
    if args.manifest:
        extract(source, args.manifest, records, out)
    with np.load((out if args.manifest else source) / "example.npz") as data:
        assert str(data["key"]) == records[INDEX]["id"]
        spec, energy = data["mel"], data["energy"]
        windows = diagnostics(spec, energy, names, out)
        fig = draw(spec, energy, names, images=data["images"], windows=windows)
        fig.savefig(out / (STEM+".pdf"), metadata={"CreationDate": None}, dpi=600)
        fig.savefig(out / (STEM+".svg"), metadata={"Date": None}, dpi=600)
        fig.savefig(out / (STEM+".png"), dpi=600)
        plt.close(fig)
    if args.atlas:
        atlas(source, out, records, names)


if __name__ == "__main__":
    main()
