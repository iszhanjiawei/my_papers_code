"""Measure time-aligned log-mel differences on the VoxDub-EN-80h evaluation WAVs."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from librosa.filters import mel
from scipy.fft import rfft
from scipy.signal.windows import hann

MODELS = ("hpmdubbing", "styledubber", "speaker2dubber", "produbber", "aligndit", "ours")
RUNS = ("hpmdubbing_100k", "styledubber_voxdub_50k", "speaker2dubber_100k",
        "produbber_100k", "baseline_100k", "mmdit_rl_cross_speaker_short_151k")
NAMES = ("GT", "HPMDubbing", "StyleDubber", "Speaker2Dubber", "ProDubber", "AlignDiT", "JointDub")
SR, FFT, HOP, BANDS = 16000, 640, 160, 80
FLOOR = -80
WINDOW = hann(FFT, sym=False)
FILTERS = mel(sr=SR, n_fft=FFT, n_mels=BANDS, fmin=0, fmax=SR/2,
              htk=False, norm="slaney", dtype=np.float64)


def read_json(path):
    return json.loads(path.read_text())


def load_wave(path, digest, length):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest, path
    with sf.SoundFile(io.BytesIO(raw)) as f:
        assert (f.samplerate, f.channels, len(f), f.subtype) == (SR, 1, length, "PCM_16"), path
        wave = f.read(dtype="float64")
    assert np.isfinite(wave).all() and np.any(wave), path
    return wave


def relative_db(power):
    return 10 * np.log10(np.maximum(power / power.max(), 10**(FLOOR/10)))


def features(wave):
    # Reflect at both ends. Centers are 5, 15, ... ms, one per complete 10 ms bin.
    assert len(wave) % HOP == 0 and len(wave) >= FFT
    padded = np.pad(wave, (FFT-HOP)//2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT)[::HOP]
    power = np.abs(rfft(frames * WINDOW, axis=1))**2
    bands = FILTERS @ power.T
    assert bands.shape == (BANDS, len(wave)//HOP) and bands.max() > 0
    return relative_db(bands), relative_db(bands.sum(axis=0))


def evaluate(run, manifest, out):
    out.mkdir(exist_ok=True, parents=True)
    evaluation = manifest.with_name("evaluation.jsonl")
    targets = [json.loads(line) for line in evaluation.read_text().splitlines()]
    inputs = [json.loads(line) for line in manifest.read_text().splitlines()]
    ids = [row["id"] for row in targets]
    assert len(targets) == len(inputs) == len(set(ids)) == 200
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    evaluation_digest = hashlib.sha256(evaluation.read_bytes()).hexdigest()
    assert len({r[k].split("/")[1] for r in targets for k in ("id", "reference_id")}) == 400
    assert all(2*SR <= r["reference_samples_16khz"] <= 3*SR for r in inputs)
    receipts = {}
    for model, dirname in zip(MODELS, RUNS):
        d = run / dirname / "setting2"
        cfg = read_json(d / "run_config.json")
        # AlignDiT recorded the evaluation manifest. Its inputs match inference.jsonl.
        assert cfg["manifest_sha256"] == (evaluation_digest if model == "aligndit" else digest)
        hashes = read_json(d / "generated_wav_sha256.json")
        assert set(hashes) == set(ids)
        details = {}
        if model not in ("aligndit", "ours"):
            records = read_json(d / "inference_summary.json")["outputs"]
            assert [r["id"] for r in records] == ids
            assert all(r["wav_sha256"] == hashes[r["id"]] for r in records)
            details = {r["id"]: r for r in records}
        receipts[model] = (d, hashes, details)

    rows = []
    arrays = {}
    for i, (src, row) in enumerate(zip(inputs, targets)):
        key = row["id"]
        assert all(src[k] == row[k] for k in src) and row["fps"] == 25
        count = row["target_samples_16khz"]
        gt = load_wave(Path(row["target_audio"]), row["target_audio_sha256"], count)
        waves = [gt]
        meta = dict(index=i, id=key, reference_id=row["reference_id"], gt_samples=count,
                    gt_sha256=row["target_audio_sha256"])
        end = count
        for model in MODELS:
            d, hashes, details = receipts[model]
            n = count if model == "ours" else row["num_frames"] * (SR//25)
            sha = hashes[key]
            wav = load_wave(d/(key+".wav"), sha, n)
            pad = 0
            if details:
                r = details[key]
                assert (r["reference_id"], r["samples"]) == (row["reference_id"], n)
                pad = max(0, r["tail_adjustment_samples"])
            assert not pad or not np.any(wav[-pad:]), (key, model, pad)
            end = min(end, n-pad)
            waves.append(wav)
            meta.update({model+"_samples": n, model+"_padding": pad, model+"_sha256": sha})
        end -= end % HOP
        meta["common_samples"] = end
        assert 0 <= count-end < .07*SR
        spec, energy = map(np.stack, zip(*(features(x[:end]) for x in waves)))
        assert np.isfinite(spec).all() and np.isfinite(energy).all()
        assert np.all(energy.std(axis=1) > 0)
        errors = np.abs(spec[1:] - spec[0]).mean(axis=(1, 2))
        correlations = np.corrcoef(energy)[0, 1:]
        for j, model in enumerate(MODELS):
            meta[model+"_mae_db"] = float(errors[j])
            meta[model+"_energy_r"] = float(correlations[j])
        arrays[f"mel_{i:03}"] = spec.astype(np.float32)
        arrays[f"energy_{i:03}"] = energy.astype(np.float32)
        rows.append(meta)
        if (i+1) % 50 == 0:
            print("Verified and measured", i+1, "pairs")

    with (out / "clips.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(dataset="VoxDub-EN-80h", runs=RUNS, manifest_sha256=digest,
                   evaluation_sha256=evaluation_digest, clips=len(rows), order=NAMES,
                   sr=SR, win_fft=FFT, hop=HOP, mel_bands=BANDS, floor_db=FLOOR)
    for suffix, sign in [("mae_db", 1), ("energy_r", -1)]:
        values = np.array([[r[m+"_"+suffix] for m in MODELS] for r in rows])
        assert np.isfinite(values).all()
        best = np.min(values*sign, axis=1, keepdims=True)
        summary[suffix] = dict(mean=values.mean(0).tolist(), median=np.median(values, 0).tolist(),
                               best_count=(values*sign == best).sum(0).tolist())
    text = json.dumps(summary, indent=2, allow_nan=False)
    print(text)
    (out / "summary.json").write_text(text+"\n")
    np.savez(out / "maps.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("manifest", type=Path, help="Setting 2 inference.jsonl beside evaluation.jsonl")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evaluate(args.run, args.manifest, args.out)
