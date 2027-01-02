"""Audit paired attention paths at the end of the reference transcript."""
import argparse
import csv
from pathlib import Path

import numpy as np

from paths import modal_path


def trace(folder, model, index):
    base = folder / model / f"{index:04}"
    with np.load(base.with_suffix(".npz")) as file:
        data = dict(file)
    weights = np.load(base.with_suffix(".npy"), mmap_mode="r")
    assert weights.shape == (32, len(data["path"]), len(str(data["ref"])) + 2 + len(str(data["target"])))
    # Recount from the unmodified native probability matrices. The old readout
    # excluded the two separators, which can carry most of the local attention.
    top, path, share = modal_path(weights)
    if "native" in data:
        for k, values in (("top", top), ("path", path), ("share", share)):
            assert np.array_equal(values, data[k])
    data.update(top=top.astype(np.int16), path=path, share=share, weights=weights)
    return data


def describe(z):
    p, hz, c = (int(z[k]) for k in ("prefix", "hz", "cut"))
    r = hz // 5
    whole = z["path"] - c
    local = whole[p-r:p+r]
    jumps = np.diff(local)
    changes = np.flatnonzero(local >= 0)
    delta = int((changes[0]-r)*1000/hz) if changes.size and local[0] < 0 else None
    return dict(
        switch_ms=delta, monotone=int(np.all(jumps >= 0)),
        skips=int(np.sum(np.maximum(jumps-1, 0))),
        min_token=int(local.min()), max_token=int(local.max()),
        left=int(local[r-1]), right=int(local[r]),
        min_vote=float(z["share"][p-r:p+r].min()),
        avg_vote=float(z["share"][p-r:p+r].mean()),
        full_vote=float(z["share"].mean()),
        pcm_changes=int(z["pcm_changes"]), exact=int(z["original"] == z["replay"]),
    )


def clean(info):
    return (info["monotone"] and info["skips"] == 0 and
            -6 <= info["min_token"] < 0 <= info["max_token"] < 6)


def matches(baseline, ours):
    return int(clean(ours) and clean(baseline) and ours["switch_ms"] == 0
               and baseline["switch_ms"] < 0 and ours["exact"] and baseline["exact"])


def compare(folder, number):
    a, j = [trace(folder, model, number) for model in ("align", "joint")]
    for key in ("id", "index", "reference_id", "cut", "ref", "target"):
        assert a[key] == j[key]
    assert int(a["index"]) == number
    row = {"index": number, "id": str(a["id"]), "reference_id": str(a["reference_id"])}
    baseline, ours = describe(a), describe(j)
    row.update({"align_"+k: v for k, v in baseline.items()})
    row.update({"joint_"+k: v for k, v in ours.items()})
    row["match"] = matches(baseline, ours)
    # Report sensitivity to excluding the two joiners as in the original figure.
    legacy = []
    for z in (a, j):
        p, n = int(z["prefix"]), int(z["hz"])//5
        _, path, share = modal_path(z["weights"][:, p-n:p+n], int(z["cut"]))
        legacy.append(describe(dict(z, prefix=n, path=path, share=share)))
    row["match_excluding_spaces"] = matches(*legacy)
    return row


def export(folder, number, out):
    arrays = {}
    for key, model in (("aligndit", "align"), ("ours", "joint")):
        base = folder / model
        z = trace(folder, model, number)
        with np.load(base / "calibration.npz") as cal:
            assert number not in cal["indices"] and z["original"] == z["replay"]
            means = cal["scores"].mean(axis=0)
            assert np.unravel_index(means.argmax(), means.shape) == (z["block"]-1, z["head"]-1)
            for k in z:
                arrays[key+"_"+{"cut": "reference_chars", "reference_id": "ref_id"}.get(k, k)] = z[k]
            arrays[key+"_native"] = True
            p, n = int(z["prefix"]), int(z["hz"])//5
            print(key, z["id"], z["reference_id"], "block/head", z["block"], z["head"])
            print(str(z["ref"]), "|", str(z["target"]))
            print(z["path"][p-n:p+n]-z["cut"], z["share"][p-n:p+n]*32)
    np.savez_compressed(out / "paths.npz", **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--select", type=int)
    args = parser.parse_args()
    out = args.folder / "source"
    out.mkdir(exist_ok=True)
    files = sorted((args.folder / "align").glob("[0-9][0-9][0-9][0-9].npz"))
    rows = [compare(args.folder, int(f.stem)) for f in files if (args.folder/"joint"/f.name).exists()]
    if not rows:
        raise ValueError("Need replays from both models")
    with (out / "screen.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Paired replays:", len(rows), "identical WAVs:", sum(r["align_exact"]*r["joint_exact"] for r in rows))
    print("Matched after excluding separators:", sum(r["match_excluding_spaces"] for r in rows))
    print("Native matches (index, offset in ms, minimum votes per side):")
    for row in rows:
        if row["match"]:
            print(row["index"], row["align_switch_ms"], row["align_min_vote"]*32, row["joint_min_vote"]*32)
    if args.select is not None:
        assert any(r["index"] == args.select and r["match"] for r in rows)
        export(args.folder, args.select, out)


if __name__ == "__main__":
    main()
