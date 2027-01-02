"""Select a fixed head per model and recover the modal character at each frame."""
import argparse
import csv
from pathlib import Path

import numpy as np

MODELS = ("aligndit", "ours")


def scores(weights):
    """One score per block and head, without consulting either boundary."""
    blocks, heads, frames, chars = weights.shape
    w = weights.reshape(blocks * heads, frames, chars)
    peak = w.argmax(-1)
    t = np.arange(frames) - (frames - 1) / 2
    corr = (peak @ t) / np.maximum(peak.std(-1) * frames * t.std(), 1e-8)
    keys = peak + chars * np.arange(blocks * heads)[:, None]
    counts = np.bincount(keys.ravel(), minlength=blocks*heads*chars).reshape(-1, chars)
    coverage = (counts > 0).mean(-1)
    strength = w.max(-1).mean(-1)
    return (np.maximum(corr, 0)**2 * coverage * strength).reshape(blocks, heads)


def select(raw, dest):
    with (dest / "head_scores.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "block", "head", "mean_score"])
        for model in MODELS:
            values = []
            for i in range(213):
                with np.load(raw / model / f"{i:03}.npz") as z:
                    assert str(z["replay"]) == str(z["original"])
                    values.append(scores(z["heads"].astype(np.float32)))
            mean = np.mean(values, axis=0)
            best = mean.argmax()
            # The same head must win after leaving out any of the 213 clips.
            loo = np.sum(values, axis=0) - np.stack(values)
            assert np.all(loo.reshape(len(values), -1).argmax(1) == best)
            for b, h in np.ndindex(mean.shape):
                writer.writerow([model, b + 1, h + 1, mean[b, h]])
            print(model, "block", best // 12 + 1, "head", best % 12 + 1, "score", mean.max())


def modal_path(weights, cut=None):
    # The two joiners are outside both transcripts. Do not constrain token
    # order or force a switch between transcripts at the frame boundary.
    # CrossDub keeps the two actual separator tokens. A supplied cut reproduces
    # the earlier CelebV-Dub readout that excluded them before taking peaks.
    w = weights if cut is None else np.delete(weights, [cut, cut+1], axis=2)
    steps, frames, chars = w.shape
    assert steps == 32 and np.isfinite(w).all() and w.min() >= 0
    top = w.argmax(axis=-1)
    counts = np.zeros((frames, chars), dtype=np.int32)
    np.add.at(counts, (np.arange(frames)[None, :], top), 1)
    assert np.all(counts.sum(1) == steps)
    winner = counts.argmax(1)
    share = counts.max(1) / steps
    return top, winner, share


def crossing(path, prefix, cut):
    return path[prefix-1] < cut <= path[prefix]


def export(raw, traces, dest, indices):
    with (dest / "head_scores.csv").open() as f:
        records = list(csv.DictReader(f))
    arrays = {}
    with (dest / "clips.csv").open() as f:
        clips = list(csv.DictReader(f))
    assert len(clips) == 213
    rows = [dict(index=k) for k in range(len(clips))]
    all_top = {}
    for model, index in zip(MODELS, indices):
        best = max((r for r in records if r["model"] == model), key=lambda r: float(r["mean_score"]))
        b, h = int(best["block"]), int(best["head"])
        folder = traces / model / f"block{b}-head{h}"
        for k, row in enumerate(rows):
            with np.load(folder / f"{k:03}.npz") as z:
                assert str(z["replay"]) == str(z["original"]) and not float(z["max_diff"])
                assert str(z["id"]) == clips[k]["id"] and str(z["ref_id"]) == clips[k]["ref_id"]
                assert np.array_equal(z["trace"], [b, h])
                p, cut = int(z["prefix"]), int(z["ref_chars"])
                assert p == int(clips[k][model + "_reference_frames"])
                assert cut == int(clips[k][model + "_reference_chars"])
                top, path, share = modal_path(z["weights"], cut)
                all_top[f"{model}_{k:03}"] = top.astype(np.int16)
                for where, position in [("before", p-1), ("after", p)]:
                    row[f"{model}_{where}"] = path[position]
                    row[f"{model}_{where}_share"] = share[position]
                row[model + "_crosses_at_boundary"] = int(crossing(path, p, cut))
        name = f"{index:03}.npz"
        trace = folder / name
        with np.load(trace) as z, np.load(raw / model / name) as original:
            assert str(z["original"]) == str(z["replay"]) == str(original["original"])
            assert np.array_equal(z["trace"], [b, h])
            for key in ("id", "ref_id"):
                assert str(original[key]) == str(z[key]) == clips[index][key]
                arrays[model + "_" + key] = str(z[key])
            p, hz, cut = [int(z[k]) for k in ("prefix", "hz", "ref_chars")]
            assert hz == int(clips[index][model + "_hz"])
            w = z["weights"]
            assert w.shape == (32, p + int(z["target"]), cut + 2 + int(z["target_chars"]))
            np.testing.assert_allclose(w.mean(0), original["heads"][b-1, h-1], atol=1e-6, rtol=6e-4)
            top, path, share = modal_path(w, cut)
            for key, value in dict(index=index, block=b, head=h, prefix=p, hz=hz,
                                   reference_chars=cut, weights=w, top=top, path=path, share=share).items():
                arrays[model + "_" + key] = value
            print(model, "last reference, first target", path[p-1:p+1], "text cut", cut)
    with (dest / "boundary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(dest / "top_tokens.npz", **all_top)
    np.savez_compressed(dest / "paths.npz", **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--traces", type=Path, help="Use existing scores and export a pair of 32-step traces")
    parser.add_argument("--indices", type=int, nargs=2, metavar=("ALIGNDIT", "JOINTDUB"),
                        help="Zero-based manifest indices for the two columns")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    if args.traces is None:
        select(args.raw, args.dest)
    else:
        if args.indices is None or not all(0 <= i < 213 for i in args.indices):
            parser.error("--traces requires two --indices from 0 to 212")
        export(args.raw, args.traces, args.dest, args.indices)


if __name__ == "__main__":
    main()
