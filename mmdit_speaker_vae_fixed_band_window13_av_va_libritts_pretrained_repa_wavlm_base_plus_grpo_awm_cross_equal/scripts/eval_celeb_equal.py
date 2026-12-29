"""Score the same dev-selected EMA on all 213 original CelebV-Dub v4 cross-speaker pairs.

The frozen native baseline and GT features are read-only. Inference runs in a
separate process because the native and CrossDub evaluators both import common.
"""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve()
PROJECT = SCRIPT.parents[1]
WORKSPACE = PROJECT.parents[1]
DATASET = Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/datasets/CelebV-Dub/test_sets/v4")
MANIFEST = DATASET / "setting2/inference.jsonl"
EVALUATION = DATASET / "setting2/evaluation.jsonl"
ARCHIVE = WORKSPACE / "celebvdub_eval/results_v4/run_20261224_200336"
BASE = ARCHIVE / "ours/setting2"
RUN = PROJECT / "runs/grpo_awm/celebvdub_150k_cross_equal"
OUTPUT = RUN / "celebvdub_v4/selected/setting2"
METRICS = ("sim", "wer", "emosim", "avsync")
# This benchmark originally used voxdub_eval/metrics.py without the WER v2 options.
EVALUATOR = WORKSPACE / "voxdub_eval"
WER = dict(asr="faster-whisper-large-v3", language="en", beam_size=5,
           protocol="original_corpus_wer", reference_words=2378)
CHECKSUM = "cf516054fa2616caa3286b41b456c41374673c2ce153e14aab8551235af9abd9"
NAME = "CelebV-Dub v4"


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata():
    return dict(paper_benchmark_sha256=None, reference_list_sha256=sha(DATASET / "references.lst"),
                evaluator_sha256=sha(EVALUATOR / "metrics.py"), wer=WER, benchmark=NAME)


def inputs(*, inference_only=False, full=False):
    receipts = DATASET / "checksums.jsonl"
    if sha(receipts) != CHECKSUM:
        raise ValueError("Unexpected CelebV-Dub v4 release")
    hashes = {r["path"]: r["sha256"] for r in map(json.loads, receipts.read_bytes().splitlines())}

    def verify(path):
        if sha(path) != hashes[Path(path).relative_to(DATASET).as_posix()]:
            raise ValueError(f"Changed benchmark file {path}")

    verify(MANIFEST)
    prompts = list(map(json.loads, MANIFEST.read_bytes().splitlines()))
    for key, filename in (("id", "targets.lst"), ("reference_id", "references.lst")):
        verify(DATASET / filename)
        ids = (DATASET / filename).read_text().splitlines()
        if len(set(ids)) != 213 or len(ids) != 213 or ids != [r[key] for r in prompts]:
            raise ValueError(f"Invalid native evaluation order in {filename}")
    for p in prompts:
        if (p["id"].split("/")[1] == p["reference_id"].split("/")[1] or p["fps"] != 25
                or {"target_audio", "target_latent", "target_speaker_embedding", "target_mel"} & p.keys()):
            raise ValueError(f"Invalid cross-speaker prompt {p['id']}")
    if inference_only:
        return prompts
    verify(EVALUATION)
    rows = list(map(json.loads, EVALUATION.read_bytes().splitlines()))
    if any(any(r[k] != v for k, v in p.items()) for p, r in zip(prompts, rows, strict=True)):
        raise ValueError("Evaluation pairs differ from inference pairs")
    gt = load(ARCHIVE / "gt_av.complete.json")
    if gt["manifest_sha256"] != sha(EVALUATION) or gt["count"] != len(rows):
        raise ValueError("Stale native GT AV-HuBERT features")

    def verify_row(row):
        for key in ("target_audio", "reference_audio", "mouth_video", "reference_latent",
                    "video_40hz", "reference_speaker_embedding"):
            verify(row[key])
        for name, width, samples in (("video_40hz", 1024, row["target_samples_16khz"]),
                                     ("reference_latent", 64, row["reference_samples_16khz"])):
            data = np.load(row[name], allow_pickle=False)
            if data.shape != ((samples + 399) // 400, width) or not np.isfinite(data).all():
                raise ValueError(row["id"])

    if full:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(verify_row, rows))
    return rows


def verify_wavs(dest, rows, *, features=False, publish=False):
    from common import check_wave, save_json

    files = {p.relative_to(dest).with_suffix("").as_posix() for p in dest.glob("test/*/*.wav")}
    if files != {r["id"] for r in rows}:
        raise ValueError(f"Missing or extra generated WAVs in {dest}")

    def verify(row):
        key = row["id"]
        path = dest / (key + ".wav")
        check_wave(path, row["target_samples_16khz"])
        if features:
            for root in (dest / "avhubert_feat", ARCHIVE / "gt_av"):
                a = np.load(root / (key + ".npy"), allow_pickle=False)
                if a.shape != (row["num_frames"], 1024) or not np.isfinite(a).all():
                    raise ValueError(f"Invalid AV-HuBERT feature {root}/{key}")
        return key, sha(path)

    with ThreadPoolExecutor(8) as pool:
        hashes = dict(pool.map(verify, rows))
    receipt = dest / "generated_wav_sha256.json"
    if publish and dest == OUTPUT and not receipt.exists() and not list(dest.glob("_*_results.jsonl")):
        save_json(receipt, hashes)
    if load(receipt) != hashes:
        raise ValueError(f"Generated WAVs changed since inference in {dest}")


def scores(dest, rows):
    from metrics import check_results

    verify_wavs(dest, rows, features=True)
    result = {}
    for metric in METRICS:
        path = dest / f"_{metric}_results.jsonl"
        per_item = [json.loads(s) for s in path.read_text().splitlines() if s.startswith("{")]
        summary = check_results(metric, per_item, [r["id"] for r in rows])
        if load(dest / f"_{metric}_summary.json") != dict(samples=len(rows), **summary):
            raise ValueError(f"Metric summary does not reproduce for {path}")
        if metric == "wer" and (summary["reference_words"] != WER["reference_words"] or any(
            "wer_version" in x or x["raw_truth"] != r["target_text"] for x, r in zip(per_item, rows, strict=True)
        )):
            raise ValueError("Unexpected WER labels, protocol or denominator")
        result[metric] = summary
    return result


def baseline(rows):
    from aligndit.rl.awm_model import CHECKPOINT_SHA256
    from common import SAMPLE_KWARGS

    cfg = load(BASE / "run_config.json")
    if (cfg["checkpoint_sha256"] != CHECKPOINT_SHA256 or cfg["update"] != 150000
            or cfg["config_sha256"] != sha(PROJECT / "src/aligndit/config/finetune_celebvdub_repa.yaml")
            or cfg["sampler"] != dict(SAMPLE_KWARGS, method="euler", truth_duration=True, use_ema=True)
            or cfg["manifest_sha256"] != sha(MANIFEST)
            or cfg["references_sha256"] != sha(DATASET / "references.lst")):
        raise ValueError("CelebV-Dub 150k baseline or prompt configuration changed")
    return cfg, scores(BASE, rows)


def report(rows, cfg, prior):
    from common import save_json
    from select_cross_equal import select

    selection = load(RUN / "dev_selection.json")
    if selection != select(RUN):
        raise ValueError("Selection does not reproduce on validation")
    current = load(OUTPUT / "run_config.json")
    choice = selection["candidate"]
    for key in ("sampler", "normalization_sha256", "config_sha256", "decoder", "target_duration",
                "training_contract_sha256", "vocab_sha256", "manifest_sha256"):
        if current[key] != cfg[key]:
            raise ValueError(f"Changed native run configuration: {key}")
    if (any(current[k] != v for k, v in metadata().items()) or current["update"] != choice["update"]
            or current["checkpoint"] != choice["checkpoint"]
            or current["checkpoint_sha256"] != sha(choice["checkpoint"])
            or current["dev_selection"]["sha256"] != sha(RUN / "dev_selection.json")):
        raise ValueError("Checkpoint or selection mismatch")
    new = scores(OUTPUT, rows)
    improved = {m: (new[m]["value"] - prior[m]["value"]) * (-1 if m == "wer" else 1) > 0 for m in METRICS}
    result = dict(benchmark=NAME, setting=2, pairs=len(rows), wer=WER, baseline=prior, selected=new,
                  selection=current["dev_selection"], improved=improved, update=current["update"],
                  checkpoint_sha256=current["checkpoint_sha256"], baseline_path=str(BASE), selected_path=str(OUTPUT))
    save_json(RUN / "celebvdub_v4_results.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "all", "report", "infer", *METRICS))
    phase = parser.parse_args().phase
    if phase == "infer":
        import torch
        from eval_cross_equal import infer

        torch.set_num_threads(1)
        infer("selected", MANIFEST, inputs(inference_only=True), dest=OUTPUT, extra=metadata())
        return

    sys.path.insert(0, str(EVALUATOR))
    import metrics
    from common import save_json

    if phase in METRICS:
        import torch

        torch.set_num_threads(1)
        rows = inputs()
        verify_wavs(OUTPUT, rows)
        metrics.OUTPUT = ARCHIVE  # Read the same GT cache as the native 150k run.
        summary = metrics.run_metric(phase, OUTPUT, rows, asr=None)
        save_json(OUTPUT / f"_{phase}_summary.json", dict(samples=len(rows), **summary))
        return
    rows = inputs(full=True)
    cfg, prior = baseline(rows)
    print(f"Verified {len(rows)} native v4 pairs, CelebV-Dub 150k baseline", prior, flush=True)
    if phase == "preflight":
        return
    with (RUN / ".celebvdub_eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if phase == "all":
            for stage in ("infer", *METRICS):
                print(f"CelebV-Dub v4 {stage}", flush=True)
                subprocess.run([sys.executable, "-Bu", str(SCRIPT), stage], cwd=PROJECT, check=True)
                if stage == "infer":
                    verify_wavs(OUTPUT, rows, publish=True)
        report(rows, cfg, prior)


if __name__ == "__main__":
    main()
