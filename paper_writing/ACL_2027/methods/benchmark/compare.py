"""Compute visual diversity and pair statistics from the frozen evaluation sets."""

import argparse
import csv
import json
from pathlib import Path
import string
import numpy as np

from manifests import DATA, OUT, load_rows, sha

SEED, MATCHED, DRAWS = 42, 200, 100
WEIGHTS = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def entropy_rank(matrix):
    eigen = np.linalg.eigvalsh(matrix)
    assert eigen.min() >= -1e-10 and abs(eigen.sum() - 1) < 1e-9
    pos = eigen[eigen > 0]
    return float(np.exp(-pos @ np.log(pos)))


def visual_scores(path, name, pairs):
    with np.load(path, allow_pickle=False) as source:
        assert str(source["manifest_sha256"]) == DATA[name][2]
        assert str(source["weights_sha256"]) == WEIGHTS
        assert list(source["ids"]) == [r["id"] for r in pairs]
        assert np.allclose(source["fractions"], [0.1, 0.3, 0.5, 0.7, 0.9])
        indices = [
            [round((r["num_frames"] - 1) * f) for f in (0.1, 0.3, 0.5, 0.7, 0.9)] for r in pairs
        ]
        assert np.array_equal(source["frame_indices"], indices)
        feats = source["features"]
        assert feats.shape == (len(pairs), 5, 384) and np.isfinite(feats).all()
    z = feats.mean(axis=1, dtype=np.float64)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    n = len(z)
    gram = z @ z.T
    assert np.allclose(np.diag(gram), 1)
    full = entropy_rank(gram / n)
    # Non-zero eigenvalues must agree for the two matrix representations.
    assert abs(full - entropy_rank(z.T @ z / n)) < 1e-7
    rng = np.random.default_rng(SEED)
    subsamples = []
    for i in range(DRAWS if n > MATCHED else 1):
        indices = rng.choice(n, MATCHED, replace=False) if n > MATCHED else np.arange(n)
        value = entropy_rank(gram[np.ix_(indices, indices)] / MATCHED)
        subsamples.append(
            dict(
                dataset=name,
                draw=i + 1,
                vendi=value,
                rows_1_based=" ".join(map(str, indices + 1)),
            )
        )
    return full, subsamples


def describe(name, pairs):
    records = []
    for i, r in enumerate(pairs, 1):
        t, rlen = r["target_samples_16khz"], r["reference_samples_16khz"]
        # Use the same punctuation-stripped word counts as the paper's WER evaluation.
        words = len(
            r["target_text"].translate(str.maketrans("", "", string.punctuation)).split()
        )
        records.append(
            dict(
                dataset=name,
                row=i,
                target_id=r["id"],
                reference_id=r["reference_id"],
                words=words,
                target_s=t / 16000,
                ref_s=rlen / 16000,
                ref_pct=100 * rlen / (t + rlen),
                joint=int(80000 <= t <= 144000 and rlen <= 32000),
            )
        )
    t = np.array([r["target_s"] for r in records])
    ref = np.array([r["ref_s"] for r in records])
    words = sum(r["words"] for r in records)
    assert words == {"CelebV-Dub": 2378, "VoxDub-EN-80h": 3886, "CrossDub-Bench": 18200}[name]
    stats = dict(
        dataset=name,
        clips=len(t),
        videos=len({r["target_id"].split("/")[1] for r in records}),
        words=words,
        mean_words=words / len(t),
        hours=float(t.sum() / 3600),
        target_s=float(t.mean()),
        min_target_s=float(t.min()),
        max_target_s=float(t.max()),
        ref_s=float(ref.mean()),
        min_ref_s=float(ref.min()),
        max_ref_s=float(ref.max()),
        ref_pct=float((100 * ref / (t + ref)).mean()),
        target_lt5=int((t < 5).sum()),
        target_5to9=int(((t >= 5) & (t <= 9)).sum()),
        target_gt10_pct=float(100 * (t > 10).mean()),
        ref_le2=int((ref <= 2).sum()),
        ref_le25pct=int((3 * ref <= t + 1e-10).sum()),
        joint=sum(r["joint"] for r in records),
    )
    if name == "CrossDub-Bench":
        ref_words = [
            len(
                r["reference_text"].translate(str.maketrans("", "", string.punctuation)).split()
            )
            for r in pairs
        ]
        assert (min(ref_words), max(ref_words)) == (3, 7)
        assert stats["ref_le25pct"] == stats["videos"] == 1000
    return records, stats


def latex(summary):
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Coverage} & \multicolumn{2}{c}{Target} & \multicolumn{2}{c}{Reference} & \multicolumn{2}{c}{Full-image Vendi Score} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
        r"Test set & Clips & Videos & Words & Time (s) & Time (s) & Share (\%) & All clips & 200 clips \\",
        r"\midrule",
    ]
    for r in summary:
        values = [r["dataset"], f"{r['clips']:,}", f"{r['videos']:,}"]
        values.extend(
            f"{r[k]:.2f}"
            for k in ("mean_words", "target_s", "ref_s", "ref_pct", "vendi_all", "vendi_200")
        )
        lines.append(" & ".join(values) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular*}", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--duration-only", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    points, summaries, draws = [], [], []
    metadata = dict(seed=SEED, draws=DRAWS, subset=MATCHED, weights=WEIGHTS, sets={})
    for name in DATA:
        pairs = load_rows(name)
        records, row = describe(name, pairs)
        points.extend(records)
        if not args.duration_only:
            path = args.out / "features" / f"{name}.npz"
            full, subsamples = visual_scores(path, name, pairs)
            values = [d["vendi"] for d in subsamples]
            row.update(
                vendi_all=full,
                vendi_200=float(np.mean(values)),
                vendi_200_sd=float(np.std(values)),
                vendi_200_min=min(values),
                vendi_200_max=max(values),
            )
            draws.extend(subsamples)
            metadata["sets"][name] = dict(
                manifest_sha256=DATA[name][2], feature_sha256=sha(path), draws=len(values)
            )
        summaries.append(row)
        print(name, row, flush=True)
    assert len(points) == 1413 and [r["joint"] for r in summaries] == [0, 0, 1000]
    assert round(summaries[1]["ref_s"] - summaries[2]["ref_s"], 2) == 0.56
    assert summaries[0]["ref_le2"] == 164
    save_csv(args.out / "durations.csv", points)
    if not args.duration_only:
        save_csv(args.out / "scores.csv", summaries)
        save_csv(args.out / "subsets.csv", draws)
        (args.out / "checks.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (args.out / "benchmark_comparison.tex").write_text(latex(summaries))


if __name__ == "__main__":
    main()
