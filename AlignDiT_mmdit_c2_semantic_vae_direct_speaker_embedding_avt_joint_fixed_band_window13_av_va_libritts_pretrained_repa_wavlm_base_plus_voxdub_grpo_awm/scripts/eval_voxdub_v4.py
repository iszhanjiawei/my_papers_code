"""Evaluate the final VoxDub AWM checkpoints on the published v4 Setting 2 split."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parents[1] / "voxdub_eval"))

from common import (
    BENCHMARK,
    DATA,
    DATASET,
    OUTPUT,
    SAMPLE_KWARGS,
    TEST,
    WORKSPACE,
    atomic_text,
    check_wave,
    get_rows,
    record_config,
    save_json,
    save_wave,
    sha,
)
from metrics import check_results, run_metric


SETTING = "setting2"
UPDATE = 151000
METRICS = ("sim", "wer", "emosim", "avsync")
ARMS = ("cross_speaker_short",)


def arm_directory(arm):
    return OUTPUT / f"mmdit_rl_{arm}_151k" / SETTING


def arm_checkpoint(arm):
    return PROJECT / "runs/grpo_awm" / f"voxdub_150k_{arm}" / "checkpoints" / f"model_{UPDATE}.pt"


def infer(arm):
    from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import (
        build_model,
        load_composed_config,
        load_normalization,
    )
    from aligndit.script.eval.infer_setting2_dubbing import geometry, model_text
    from aligndit.script.eval.semantic_vae_decoder import load_semantic_vae_decoder

    manifest, rows = get_rows(SETTING)
    directory = arm_directory(arm)
    checkpoint = arm_checkpoint(arm)
    config_path = PROJECT / "src/aligndit/config/finetune_voxdub_repa.yaml"
    config = load_composed_config(config_path)
    normalization = Path(config.datasets.normalization_path)
    if sha(normalization) != config.datasets.expected_normalization_sha256:
        raise ValueError("Training normalization differs")
    if sha(config.datasets.vocab_path) != config.datasets.expected_vocab_sha256:
        raise ValueError("Training vocabulary differs")
    mean, std, _ = load_normalization(normalization)
    spec = json.loads((DATA / "CelebVDub_svae1000k_sample_seed666_fp32/state/latents/spec.json").read_text())
    vox_spec = json.loads((DATASET / "features/aligndit_v1/state/latents/spec.json").read_text())
    if any(spec["checkpoint"][k] != vox_spec["checkpoint"][k] for k in ("ema_step", "ema_sha256")):
        raise ValueError("VoxDub and decoder EMA differ")

    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("high")
    model = build_model(config_path, checkpoint, UPDATE, device)
    decoder, codec = load_semantic_vae_decoder(
        repo=WORKSPACE / "papers_codes/Semantic-VAE",
        checkpoint_root=WORKSPACE / "Semantic-VAE/semantic_vae_1000k",
        cache_spec=spec,
        device=device,
    )
    record_config(
        directory,
        {
            "arm": arm,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha(checkpoint),
            "update": UPDATE,
            "manifest": str(manifest),
            "manifest_sha256": sha(manifest),
            "config": str(config_path),
            "normalization_sha256": sha(normalization),
            "decoder": codec,
            "target_duration": "aligned VoxDub 40 Hz cache, cropped to manifest audio sample count",
        },
    )
    print(f"Loaded {arm} {UPDATE} EMA for {len(rows)} clips", flush=True)
    mean_t = torch.from_numpy(mean).to(device)
    std_t = torch.from_numpy(std).to(device)
    with torch.inference_mode():
        for row in tqdm(rows, desc=f"{arm} {SETTING}", mininterval=10):
            path = directory / (row["id"] + ".wav")
            samples = row["target_samples_16khz"]
            if path.is_file():
                check_wave(path, samples)
                continue
            latent = np.load(row["reference_latent"], allow_pickle=False)
            speaker = np.load(row["reference_speaker_embedding"], allow_pickle=False)
            video = np.load(row["video_40hz"], allow_pickle=False)
            if len(video) != (samples + 399) // 400:
                raise ValueError(f"Target duration mismatch {row['id']}")
            text = model_text(row["reference_text"], row["target_text"])
            cond, full_video, prompt, target, total = geometry(latent, video, text, mean, std)
            generated, _ = model.sample(
                cond=torch.from_numpy(cond)[None].to(device),
                text=[text],
                duration=torch.tensor([total], device=device),
                video=torch.from_numpy(full_video)[None].to(device),
                lens=torch.tensor([prompt], device=device),
                speaker_embedding=torch.from_numpy(speaker)[None].to(device),
                **SAMPLE_KWARGS,
            )
            if generated.shape != (1, total, 64) or not torch.isfinite(generated).all():
                raise ValueError(f"Invalid sampled latent {row['id']}")
            raw = generated[:, prompt : prompt + target].float() * std_t + mean_t
            waveform = decoder(raw.transpose(1, 2)).squeeze(0).float().cpu()
            save_wave(path, waveform[:, :samples], samples)


def check_outputs(directory, rows):
    observed = {p.relative_to(directory).with_suffix("").as_posix() for p in directory.glob("test/*/*.wav")}
    if observed != {row["id"] for row in rows}:
        raise ValueError(f"Incomplete or unexpected WAVs in {directory}")
    for row in rows:
        check_wave(directory / (row["id"] + ".wav"), row["target_samples_16khz"])


def evaluate(arm, metric):
    _, rows = get_rows(SETTING, evaluation=True)
    directory = arm_directory(arm)
    check_outputs(directory, rows)
    scores = run_metric(metric, directory, rows)
    save_json(directory / f"_{metric}_summary.json", dict(samples=len(rows), **scores))


def audit(directory, rows):
    check_outputs(directory, rows)
    ids = [row["id"] for row in rows]
    bins = {
        f"[{lo},{lo + 1}" + ("]" if lo == 8 else ")"): [
            i for i, row in enumerate(rows) if min(8, row["target_samples_16khz"] // 16000) == lo
        ]
        for lo in range(5, 9)
    }
    overall = {}
    duration = {group: {"samples": len(indices)} for group, indices in bins.items()}
    for metric in METRICS:
        path = directory / f"_{metric}_results.jsonl"
        per_item = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
        scores = check_results(metric, per_item, ids)
        saved = json.loads((directory / f"_{metric}_summary.json").read_text())
        if saved["samples"] != len(rows) or any(not np.isclose(saved[k], v) for k, v in scores.items()):
            raise ValueError(f"Inconsistent metric reduction for {path}")
        overall[metric] = scores
        for group, indices in bins.items():
            duration[group][metric] = check_results(
                metric,
                [per_item[i] for i in indices],
                [ids[i] for i in indices],
            )
    return overall, duration


def table_values(scores):
    return " | ".join(f"{scores[metric]['value'] * (100 if metric == 'wer' else 1):.5f}" for metric in METRICS)


def summarize():
    from aligndit.rl.awm_model import CHECKPOINT_SHA256, source_checkpoint

    manifest, prompts = get_rows(SETTING)
    evaluation, rows = get_rows(SETTING, evaluation=True)
    if any(any(row[key] != value for key, value in prompt.items()) for row, prompt in zip(rows, prompts, strict=True)):
        raise ValueError("Inference and evaluation manifests describe different pairs")
    baseline = OUTPUT / "mmdit_150k" / SETTING
    results = []
    paths = [("VoxDub 150k EMA", baseline, source_checkpoint(), 150000)]
    paths.extend(
        (f"{arm.replace('_', ' ').title()} 151k EMA", arm_directory(arm), arm_checkpoint(arm), UPDATE) for arm in ARMS
    )
    reference = json.loads((baseline / "run_config.json").read_text())
    if reference["checkpoint_sha256"] != CHECKPOINT_SHA256:
        raise ValueError("VoxDub baseline must be the RL initialization checkpoint")
    manifest_digest = sha(manifest)
    for name, directory, checkpoint, update in paths:
        config = json.loads((directory / "run_config.json").read_text())
        if (
            config["manifest_sha256"] != manifest_digest
            or Path(config["checkpoint"]) != checkpoint
            or config["update"] != update
            or config["checkpoint_sha256"] != sha(checkpoint)
        ):
            raise ValueError(f"Unexpected checkpoint or manifest for {name}")
        for key in ("sampler", "decoder", "normalization_sha256", "target_duration"):
            if config[key] != reference[key]:
                raise ValueError(f"Inconsistent evaluation protocol {key} for {name}")
        metrics, duration = audit(directory, rows)
        for row in rows:
            path = directory / "avhubert_feat" / (row["id"] + ".npy")
            feature = np.load(path, allow_pickle=False)
            if feature.shape != (row["num_frames"], 1024) or not np.isfinite(feature).all():
                raise ValueError(f"Invalid generated AV-HuBERT features {path}")
        wav_sha256 = {row["id"]: sha(directory / (row["id"] + ".wav")) for row in rows}
        wav_receipt = directory / "generated_wav_sha256.json"
        if directory == baseline:
            if json.loads(wav_receipt.read_text()) != wav_sha256:
                raise ValueError("Baseline WAVs differ from the published run")
        else:
            save_json(wav_receipt, wav_sha256)
        results.append(
            {
                "model": name,
                "samples": len(rows),
                "metrics": metrics,
                "by_target_seconds": duration,
                "configuration": config,
            }
        )

    save_json(
        OUTPUT / "cross_speaker_short_summary.json",
        {
            "test_set": str(TEST),
            "setting": SETTING,
            "evaluation_manifest_sha256": sha(evaluation),
            "inference_manifest_sha256": manifest_digest,
            "results": results,
        },
    )
    columns = "SPKSIM ↑ | WER (%) ↓ | EMOSIM ↑ | AVSync ↑ |"
    lines = [
        "# VoxDub v4 Setting 2 强化学习后训练评测",
        "",
        "| 权重 | 样本 | " + columns,
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        lines.append(f"| {row['model']} | {row['samples']} | {table_values(row['metrics'])} |")
    print("\n".join(lines))
    lines.extend(
        [
            "",
            "## 按目标时长分组",
            "",
            "| 权重 | 目标时长（秒） | 样本 | " + columns,
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in results:
        for label, metrics in row["by_target_seconds"].items():
            lines.append(f"| {row['model']} | {label} | {metrics['samples']} | {table_values(metrics)} |")
    lines.extend(
        [
            "",
            "两组使用同一份跨说话人短参考清单，共 200 条。150k 基线沿用已有 v4 评测，已核对配对、权重和生成音频校验值。",
            "推理使用 EMA、seed 0、Euler 32 NFE、EPSS、sway −1、文本 CFG 5 和视频 CFG 2。",
            "SPKSIM 对照指定参考录音。EMOSIM 和 AVSync 对照目标音频。WER 按目标转写的语料总编辑数与词数计算。",
        ]
    )
    atomic_text(OUTPUT / "cross_speaker_short_report.md", "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("summary")
    commands.add_parser("infer").add_argument("arm", choices=ARMS)
    metric = commands.add_parser("metric")
    metric.add_argument("arm", choices=ARMS)
    metric.add_argument("metric", choices=METRICS)
    args = parser.parse_args()
    if BENCHMARK != "v4":
        parser.error("Set VOXDUB_BENCHMARK=v4")
    torch.set_num_threads(1)
    if args.command == "summary":
        summarize()
    elif args.command == "infer":
        infer(args.arm)
    else:
        evaluate(args.arm, args.metric)


if __name__ == "__main__":
    main()
