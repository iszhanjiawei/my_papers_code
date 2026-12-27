"""Paired cross-boundary attention on all 213 CelebV-Dub clips."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODELS = ("aligndit", "ours")
WINDOWS = (100, 200)
DIRECTIONS = ("ref_to_target", "target_to_ref")


def conditional(scores, cut):
    # Frame x [reference, separator, target] -> [reference, target].
    keep = np.concatenate((scores[..., :cut], scores[..., cut+2:]), axis=-1)
    mass = keep.sum(-1, keepdims=True, dtype=np.float64)
    assert (mass > 0).all() and np.isfinite(keep).all() and (keep >= 0).all()
    return keep / mass, mass[..., 0]


def crossing(attn, p, r, width):
    assert min(p, attn.shape[-2] - p) >= width
    left = attn[..., p-width:p, r:].sum(-1).mean(-1)
    right = attn[..., p:p+width, :r].sum(-1).mean(-1)
    return np.stack((left, right), axis=-1)


def inspect_clip(z, base, result, row):
    p, t, r, s, hz = [int(z[k]) for k in ("prefix", "target", "ref_chars", "target_chars", "hz")]
    assert str(z["replay"]) == str(z["original"]) and float(z["max_diff"]) == 0
    assert (hz, int(z["update"])) == ((100, 100000) if base else (40, 150000))
    assert p >= hz // 5 and t >= hz // 5
    assert str(z["id"]) == row["id"] and str(z["ref_id"]) == row["reference_id"]
    assert len(row["reference_text"]) == r and len(row["target_text"]) == s
    if base:
        assert p == 4 * len(np.load(row["reference_video_feature"], mmap_mode="r"))
        assert t == 4 * row["num_frames"]
    else:
        assert p == (row["reference_samples_16khz"] + 399) // 400
        assert t == (row["target_samples_16khz"] + 399) // 400
    pool = z["pooled"]
    assert pool.shape == (p+t, r+s+2)
    # Cross-check the aggregation order using an independently accumulated step array.
    steps = z["by_step"].astype(np.float64)
    assert steps.shape == (32, p+t, 2)
    parts = np.stack((pool[:, :r].sum(-1), pool[:, -s:].sum(-1)), axis=-1)
    np.testing.assert_allclose(steps.mean(0), parts, rtol=2e-5, atol=2e-7)
    attn, mass = conditional(pool, r)
    result.update(hz=hz, reference_frames=p, target_frames=t, reference_chars=r, target_chars=s,
                  wav_match=int(str(z["original"]) == str(z["replay"])), rmse=float(z["rmse"]),
                  text_mass=mass.mean(), separator_mass=pool[:, r:r+2].sum(1).mean())
    for ms in WINDOWS:
        k = ms * hz // 1000
        for key, value in zip(DIRECTIONS, crossing(attn, p, r, k)):
            result[f"{key}_{ms}"] = value
    k = hz // 5
    text = row["reference_text"] + row["target_text"]
    spaces = np.array([c.isspace() for c in text])
    # Separate the contributions to the observed share *before* re-normalizing.
    for key, value in zip(DIRECTIONS, crossing(attn * spaces, p, r, k)):
        result[key + "_spaces"] = value
    for key, value in zip(DIRECTIONS, crossing(attn * ~spaces, p, r, k)):
        result[key + "_other"] = value
        np.testing.assert_allclose(value + result[key + "_spaces"], result[key + "_200"])
    # Locate each non-space character's peak along time in the original map.
    # This is distinct from a frame's peak along the character axis in the zoom.
    assert not np.any(attn[:p, ~spaces].max(0) == attn[p:, ~spaces].max(0))
    before = attn.argmax(0) < p
    ref_peaks, target_peaks = before[:r][~spaces[:r]], before[r:][~spaces[r:]]
    result.update(target_peak_in_ref=target_peaks.mean(), ref_peak_in_target=(~ref_peaks).mean(),
                  first_target_in_ref=int(target_peaks[0]), last_ref_in_target=int(not ref_peaks[-1]))
    letters = attn[:, ~spaces]
    letters /= letters.sum(1, keepdims=True)
    for key, value in zip(DIRECTIONS, crossing(letters, p, (~spaces[:r]).sum(), k)):
        result[key + "_nonspace"] = value
    result["internal_space_mass"] = attn[:, spaces].sum(1).mean()
    result.update(text_mass_before=mass[p-k:p].mean(), text_mass_after=mass[p:p+k].mean())
    for where, part in [("first", steps[:16]), ("last", steps[16:])]:
        weights = part.mean(0)
        weights /= weights.sum(-1, keepdims=True)
        for key, value in zip(DIRECTIONS, crossing(weights, p, 1, k)):
            result[f"{key}_{where}"] = value
    # The additional AlignDiT blocks are stored at half precision to save space.
    # Compare the same readout in the first 12 blocks before using all 18.
    if base:
        layers = z["heads"]
        assert layers.shape == (18, 12, p+t, r+s+2)
        win = layers[:, :, p-k:p+k].astype(np.float32)
        np.testing.assert_allclose(win[:12].mean((0, 1)), pool[p-k:p+k], rtol=.0006, atol=2e-7)
        full, _ = conditional(win.mean((0, 1)), r)
        for key, value in zip(DIRECTIONS, crossing(full, k, r, k)):
            result[f"{key}_18"] = value
    # Mean attention share for each common 50-ms bin, ordered by query time.
    return attn[p-k:p+k, :r].sum(1).reshape(8, -1).mean(1)


def estimate(x, groups):
    # Descriptive clip-weighted means. Paired cluster bootstrap, grouped by target video.
    _, inv = np.unique(groups, return_inverse=True)
    assert len(np.unique(inv)) == 33
    rng = np.random.default_rng(20261227)
    idx = rng.integers(0, 33, size=(10000, 33))
    count = np.bincount(inv)
    total = np.bincount(inv, weights=x[:, 1] - x[:, 0])
    boot = total[idx].sum(1) / count[idx].sum(1)
    return dict(means=x.mean(0).tolist(), joint_lower=int((x[:, 1] < x[:, 0]).sum()),
                difference=float((x[:, 1]-x[:, 0]).mean()), interval=np.quantile(boot, [.025, .975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    inputs = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    assert len(inputs) == 213
    args.out.mkdir(exist_ok=True, parents=True)
    rows, bins, ids = [], [], set()
    for index in range(213):
        record = dict(index=index)
        traces = []
        for method in MODELS:
            with np.load(args.raw / method / f"{index:03}.npz", allow_pickle=False) as z:
                curr = {}
                traces.append(inspect_clip(z, method == "aligndit", curr, inputs[index]))
                for key in ("id", "ref_id"):
                    assert record.setdefault(key, str(z[key])) == str(z[key])
                record.update({method + "_" + k: v for k, v in curr.items()})
        assert record["id"] not in ids
        ids.add(record["id"])
        for part in ("reference", "target"):
            assert record[f"aligndit_{part}_chars"] == record[f"ours_{part}_chars"]
        rows.append(record)
        bins.append(traces)

    def pairs(key):
        return np.array([[r[f"{m}_{key}"] for m in MODELS] for r in rows])

    def write(name, data):
        with (args.out / name).open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)

    write("clips.csv", rows)
    summary = {"n": len(rows), "models": MODELS, "identical_wav": pairs("wav_match").sum(0).tolist()}
    videos = [r["id"].split("/")[1] for r in rows]
    for key in DIRECTIONS:
        for suffix in ("100", "200", "first", "last", "18", "spaces", "other", "nonspace"):
            x = pairs(key + "_" + ("200" if suffix == "18" else suffix))
            if suffix == "18":
                x[:, 0] = [r[f"aligndit_{key}_18"] for r in rows]
            summary[key + "_" + suffix] = estimate(x, videos)
    for key in ("target_peak_in_ref", "ref_peak_in_target", "first_target_in_ref", "last_ref_in_target"):
        summary[key] = estimate(pairs(key), videos)
    for key in ("text_mass", "separator_mass", "text_mass_before", "text_mass_after", "internal_space_mass"):
        summary[key] = pairs(key).mean(0).tolist()
    # Keep the illustrated transcript boundary fixed across reruns.
    example = 82
    reference, target = (inputs[example][key] for key in ("reference_text", "target_text"))
    assert reference.endswith("have") and target.startswith("mark ")
    summary.update(example=example, example_id=rows[example]["id"])
    early = pairs("first_target_in_ref").astype(bool)
    summary["first_target_pairs"] = {
        "neither": int((~early).all(1).sum()),
        "aligndit_only": int((early[:, 0] & ~early[:, 1]).sum()),
        "jointdub_only": int((~early[:, 0] & early[:, 1]).sum()),
        "both": int(early.all(1).sum()),
    }

    def export_maps(index, name):
        maps = dict(reference_chars=rows[index]["ours_reference_chars"], index=index)
        text = inputs[index]["reference_text"] + inputs[index]["target_text"]
        maps["spaces"] = np.array([char.isspace() for char in text])
        for method in MODELS:
            with np.load(args.raw / method / f"{index:03}.npz") as z:
                maps[method], _ = conditional(z["pooled"], int(z["ref_chars"]))
                maps[method + "_prefix"] = z["prefix"]
                maps[method + "_hz"] = z["hz"]
        if index == example:
            r = maps["reference_chars"]
            maps["boundary_text"] = text[r-4:r+4]
            summary["letter_peaks_ms"] = {}
            for method in MODELS:
                # Search the entire utterance for each of the four target letters.
                peak = maps[method][:, r:r+4].argmax(0)
                offset = peak + .5 - int(maps[method + "_prefix"])
                times = offset * 1000 / int(maps[method + "_hz"])
                summary["letter_peaks_ms"][method] = times.tolist()
        np.savez(args.out / name, **maps)

    export_maps(example, "example.npz")
    shares = pairs("target_to_ref_200")
    gaps = shares[:, 1] - shares[:, 0]
    summary["percentiles"] = []
    order = gaps.argsort()
    for percentile in (10, 50, 90):
        index = int(order[round((len(rows)-1)*percentile/100)])
        summary["percentiles"].append(dict(percentile=percentile, index=index,
                                           shares=shares[index].tolist(), gap=gaps[index]))
        export_maps(index, f"p{percentile}.npz")

    # Exploratory stratification. Single-word and multi-word references also
    # differ in duration, so this does not isolate a causal effect of spaces.
    multi = np.array([len(row["reference_text"].split()) > 1 for row in inputs])
    duration = np.array([row["reference_samples_16khz"]/16000 for row in inputs])
    for name, keep in [("one_word", ~multi), ("multiple_words", multi)]:
        summary[name] = dict(n=int(keep.sum()), joint_lower=int((gaps[keep] < 0).sum()),
                             means=shares[keep].mean(0).tolist(),
                             median_seconds=float(np.median(duration[keep])))
    np.save(args.out / "reference_share.npy", np.array(bins))
    text = json.dumps(summary, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
