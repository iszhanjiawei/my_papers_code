"""Render the four CrossDub-Bench excerpts in ACL Figure 4 from full-clip ASR."""
import argparse
import csv
import json
from pathlib import Path
import re

import jiwer
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.optimize import isotonic_regression

from align_crossdub import MANIFEST, RUNS

# One-based Setting 2 manifest index, YouTube source, start, end, highlighted
# regions. All bounds are 10 ms bins on the original clock, right end excluded.
EXAMPLES = (
    (674, "FriwRsAz4DA", 0, 250, [(16, 64)]),
    (652, "94F82TEaBGQ", 242, 437, [(316, 358)]),
    (65, "A7IvS5stFFI", 301, 452, [(320, 356), (371, 396)]),
    (894, "4UE4e6b2qtA", 352, 572, [(407, 501)]),
)
# Reference word intervals (zero-based, end exclusive). Match the same
# phrase across systems, including any internal substitutions or deletions.
PHRASES = {674: (0, 5), 652: (8, 14), 65: (10, 15), 894: (8, 12)}
STEM = "Mel-Spectrogram"
WIDTH_MM = 160
WIDTH = WIDTH_MM / 25.4 * 72
LEFT, RIGHT, GUTTER = 17.5, 1, 5.5
COL = (WIDTH - LEFT - RIGHT - 3 * GUTTER) / 4
HEADER, ROW, SPEC = 14, 35.5, 23.5
HEIGHT = HEADER + len(RUNS) * ROW - 1
DARK, RED = "#101820", "#c41520"
BOXES = ("#ff3148", "#ffda32")
mpl.rcParams.update({
    "font.family": "STIXGeneral", "font.size": 7, "text.color": DARK,
    "figure.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "JointDub-CrossDub",
    "image.composite_image": False, "text.usetex": False,
})


def words_with_edits(track, gt, span):
    """Compare complete hypotheses before windowing to avoid edge artifacts."""
    truth, hypo = track["truth"], track["hypothesis"]
    assert truth == gt["truth"] == gt["hypothesis"]
    words = track["words"]
    assert [re.sub("[^a-z0-9]", "", w.lower()) for w, _, _ in words] == hypo.split()
    aligned = jiwer.process_words(truth, hypo).alignments[0]
    for part in aligned:
        left, right = part.hyp_start_idx, part.hyp_end_idx
        if part.type == "delete":
            # A dash is an edit marker between two words, never an ASR timestamp.
            before = words[left-1][2] if left else 0
            after = words[left][1] if left < len(words) else track["samples"]/16000
            for i in range(part.ref_start_idx, part.ref_end_idx):
                if not span[0] <= i < span[1]:
                    continue
                yield "–", (before+after)*50, part.type
        else:
            assert part.type != "insert"  # No insertions in these four examples.
            for offset, (word, start, end) in enumerate(words[left:right]):
                if not span[0] <= part.ref_start_idx + offset < span[1]:
                    continue
                word = word.strip(".,!?").replace("'", "’")
                # Ignore sentence breaks inside these punctuation-free excerpts.
                # Preserve the capitalization of acronyms and mixed-case names.
                i = left + offset
                if i and words[i-1][0].endswith((".", "!", "?")) and word.istitle():
                    word = word.lower()
                yield word, (start+end)*50, part.type


def centers(midpoints, widths, gap=1.75):
    """Minimize squared displacement under nonoverlap and column bounds."""
    widths = np.asarray(widths)
    anchors = np.cumsum(widths + gap) - gap - widths/2
    spare = COL - anchors[-1] - widths[-1]/2 - 0.8
    if spare < 0:
        raise ValueError(f"Labels exceed panel by {-spare:.1f} pt")
    offsets = isotonic_regression(np.asarray(midpoints) - anchors).x
    return anchors + np.clip(offsets, 0.4, 0.4 + spare)


def text(fig, x, y, label, **kwargs):
    return fig.text(x/WIDTH, y/HEIGHT, label, va="center", **kwargs)


def plot(data, maps, out):
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72), dpi=600)
    renderer = fig.canvas.get_renderer()
    audit = []
    previous_label_bottom = HEIGHT
    for col, (number, _, start, stop, highlights) in enumerate(EXAMPLES):
        x = LEFT + col * (COL + GUTTER)
        scale = COL / (stop - start)
        text(fig, x + COL/2 - 3, HEIGHT - 5.65, f"Sample {col+1}", ha="right",
             fontsize=8.25, weight="bold")
        text(fig, x + COL/2 + 1.3, HEIGHT - 5.9, f"{start/100:.2f}–{stop/100:.2f} s",
             fontsize=6.05, family="sans-serif", ha="left", color="#435363")
        tracks = data["clips"][str(number)]["tracks"]
        for row, name in enumerate(RUNS):
            y = HEIGHT - HEADER - row*ROW - SPEC
            if col == 0:
                # Wrap only the display label. Keep the run and audit keys intact.
                label = "Speaker2\nDubber" if name == "Speaker2Dubber" else name
                tag = text(fig, LEFT/2, y + SPEC/2, label, fontsize=6.4,
                           weight="bold", ha="center", multialignment="center",
                           rotation=90, linespacing=1.32)
                bounds = tag.get_window_extent(renderer).extents * 72 / fig.dpi
                x0, y0, x1, y1 = bounds
                assert 0 < x0 < x1 < LEFT-1 and 0 < y0 < y1 < previous_label_bottom-2
                previous_label_bottom = y0
            ax = fig.add_axes([x/WIDTH, y/HEIGHT, COL/WIDTH, SPEC/HEIGHT])
            ax.set_axis_off()
            ax.imshow(maps[f"{number}_{name}"], origin="lower", cmap="viridis",
                      vmin=-65, vmax=0, aspect="auto", interpolation="none")
            for color, (a, b) in zip(BOXES, highlights):
                assert start <= a < b <= stop
                box = Rectangle(((a-start)/(stop-start), 0), (b-a)/(stop-start), 1,
                                transform=ax.transAxes, clip_on=False, fill=False,
                                edgecolor=color, linewidth=1.05, linestyle=(0, (2, 1.25)))
                ax.add_patch(box)
            shown = list(words_with_edits(tracks[name], tracks["GT"], PHRASES[number]))
            assert shown and all(start <= t < stop for _, t, _ in shown)
            labels = [text(fig, 0, y-5.45, w, fontsize=6.4, ha="center",
                           color=DARK if op == "equal" else RED,
                           weight="normal" if op == "equal" else "bold")
                      for w, t, op in shown]
            widths = [label.get_window_extent(renderer).width*72/fig.dpi for label in labels]
            targets = [(t-start)*scale for w, t, op in shown]
            print(number, name, " ".join(w for w, _, _ in shown))
            for label, target, center, (w, t, op) in zip(
                    labels, targets, centers(targets, widths), shown):
                label.set_x((x+center)/WIDTH)
                audit.append((col+1, number, name, w, op, round(t/100, 3),
                              round((center-target)/scale/100, 3)))
    with (out/"labels.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["column", "index", "row", "word", "edit", "midpoint_s", "label_offset_s"])
        writer.writerows(audit)
    fig.savefig(out/f"{STEM}.pdf", dpi=600)
    fig.savefig(out/f"{STEM}.svg", dpi=600)
    fig.savefig(out/f"{STEM}.png", dpi=600)
    plt.close(fig)


def extract(data):
    from evaluate import HOP, features, load_wave
    audio = {}
    for number, _, start, stop, _ in EXAMPLES:
        clip = data["clips"][str(number)]
        for name in RUNS:
            tr = clip["tracks"][name]
            samples = load_wave(Path(tr["path"]), tr["sha256"], tr["samples"])
            # Drop only the incomplete terminal bin before computing the
            # full-utterance dB reference. Keep the time origin unchanged.
            mel, _ = features(samples[:len(samples)//HOP*HOP])
            assert 0 <= start < stop <= mel.shape[1]
            audio[f"{number}_{name}"] = mel[:, start:stop]
    return audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alignment", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--maps", type=Path, help="Redraw from a saved set of mel arrays")
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    data = json.loads(args.alignment.read_text())
    assert data["manifest_sha256"] == MANIFEST
    data["clips"] = {str(k): data["clips"][str(k)] for k, *_ in EXAMPLES}
    maps = dict(np.load(args.maps, allow_pickle=False)) if args.maps else extract(data)
    for k, source, start, stop, _ in EXAMPLES:
        assert data["clips"][str(k)]["id"].split("/")[1] == source
        for name in RUNS:
            arr = maps[f"{k}_{name}"]
            assert arr.shape == (80, stop-start) and np.isfinite(arr).all()
            data["clips"][str(k)]["tracks"][name].pop("path", None)
    (out/"alignment.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    np.savez_compressed(out/"maps.npz", **maps)
    plot(data, maps, out)


if __name__ == "__main__":
    main()
