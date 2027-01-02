"""VoxDub v4 Setting 2. Set VOXDUB_AB_BEST=1 to compare the two validation-selected EMA snapshots."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


PROJECT = Path(__file__).resolve().parents[1]
# The separate dual-run driver reuses this sampler and chooses the matching metric module.
# The historical standalone A/B command always stays on VoxDub.
CROSSDUB = __name__ != "__main__" and os.environ.get("DUAL_V4_EVAL") == "crossdub"
workspace_root = next(p.parent for p in PROJECT.parents if p.name == "my_papers_code")
sys.path.insert(0, str(workspace_root / ("crossdub_eval" if CROSSDUB else "voxdub_eval")))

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
AB_ARMS = ("cross_speaker_short", "cross_speaker_short_hard")
AB_BEST = os.environ.get("VOXDUB_AB_BEST", "0") == "1"
ARMS = AB_ARMS if AB_BEST else AB_ARMS[:1]
RUNS = PROJECT / "runs/grpo_awm"
DEV_STEPS = (250, 500, 750, 1000)
DEV_PAIRS_SHA256 = "cff637a73eb656a3c67e8282988d30926d7c728af8b54b0e900ed412de0ea5cc"


def frozen_dev():
    """Read validation IDs and word counts only. Selection has no dependency on v4 outputs."""
    from aligndit.rl.cross_speaker import CACHE_NAME
    from aligndit.rl.experiment_data import VAL_SHA256
    from aligndit.rl.reward_worker import normalized_word_count

    manifest = DATASET / "features/aligndit_v1/manifests/val.jsonl"
    pairs = RUNS / "cache" / CACHE_NAME / "val.jsonl"
    if sha(pairs) != DEV_PAIRS_SHA256 or sha(manifest) != VAL_SHA256:
        raise ValueError("Frozen validation pairs or label manifest changed")
    texts = {r["utterance_key"]: r["text"] for r in map(json.loads, manifest.read_bytes().splitlines())}
    expected = {}
    for row in map(json.loads, pairs.read_bytes().splitlines()):
        target, reference = row["target_key"], row["reference_key"]
        if not target.startswith("val/") or not reference.startswith("val/") or target in expected:
            raise ValueError(f"Invalid or repeated validation pair {row}")
        expected[target] = (reference, normalized_word_count(texts[target]))
    if len(expected) != 104:
        raise ValueError("Expected 104 fixed validation pairs")
    return expected


def dev_score(path, step, expected, seed):
    from aligndit.rl.experiment_data import seed_for

    data = json.loads(path.read_bytes())
    if data["rl_step"] != step or data["sampling_seed"] != seed or data["policy"] != "ema":
        raise ValueError(f"Wrong EMA step or seed in {path}")
    remaining = dict(expected)
    edits = words = 0
    for row in data["records"]:
        target = row["target_key"]
        if row["protocol"] != "s2" or target not in remaining or len(row["candidates"]) != 1:
            raise ValueError(f"Unexpected validation record {target} in {path}")
        reference, count = remaining.pop(target)
        candidate = row["candidates"][0]
        wer = candidate["wer"]
        if (
            row["reference_key"] != reference
            or candidate["candidate"] != 0
            or candidate["seed"] != seed_for(seed, "dev", target, 0)
            or wer["words"] != count
            or type(wer["edits"]) is not int
            or wer["edits"] < 0
        ):
            raise ValueError(f"Incorrect partner, noise seed or WER counts for {target} in {path}")
        edits += wer["edits"]
        words += count
    if remaining:
        raise ValueError(f"Missing {len(remaining)} validation pairs in {path}")
    pct = 100 * edits / words
    metrics = data["protocol_metrics"]
    if set(metrics) != {"s2"} or not math.isclose(metrics["s2"]["corpus_wer_pct"], pct, abs_tol=1e-10):
        raise ValueError(f"Validation corpus WER mismatch in {path}")
    return {"update": 150000 + step, "word_errors": edits, "reference_words": words, "corpus_wer_pct": pct}


def select_ema():
    """Rank only the four RL snapshots, with earlier updates winning exact ties."""
    from aligndit.rl.experiment_data import SEED

    expected = frozen_dev()
    choices = {}
    for arm in AB_ARMS:
        run = RUNS / f"voxdub_150k_{arm}"
        targets = json.loads((run / "dev_targets.json").read_bytes())
        pairs = {(p["target_key"], p["reference_key"], p["protocol"]) for p in targets}
        if len(targets) != len(expected) or pairs != {(t, r, "s2") for t, (r, _) in expected.items()}:
            raise ValueError(f"Training run {arm} did not use the frozen validation pairs")
        scores = []
        for step in DEV_STEPS:
            checkpoint = arm_checkpoint(arm, 150000 + step)
            if not checkpoint.is_file() or not checkpoint.stat().st_size:
                raise FileNotFoundError(f"Missing retained EMA checkpoint {checkpoint}")
            scores.append(dev_score(run / "dev" / f"step_{step:06d}.json", step, expected, SEED))
        best = min(scores, key=lambda s: (s["corpus_wer_pct"], s["update"]))
        choices[arm] = {
            "method": "minimum validation corpus WER only, earliest update on tie",
            "pairs_sha256": DEV_PAIRS_SHA256,
            "samples": len(expected),
            "seed": SEED,
            "scores": scores,
            "update": best["update"],
        }
    return choices


def arm_directory(arm):
    from aligndit.rl.reward_ablation import ARM

    if arm == ARM:
        return OUTPUT / f"mmdit_rl_{arm}_speakervid_dev_selected" / SETTING
    suffix = "dev_best" if AB_BEST else "151k"
    return OUTPUT / f"mmdit_rl_{arm}_{suffix}" / SETTING


def arm_checkpoint(arm, update=UPDATE):
    return RUNS / f"voxdub_150k_{arm}" / "checkpoints" / f"model_{update}.pt"


def infer(arm, selection, *, directory=None):
    from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import (
        build_model,
        load_composed_config,
        load_normalization,
    )
    from aligndit.script.eval.infer_setting2_dubbing import geometry, model_text
    from aligndit.script.eval.semantic_vae_decoder import load_semantic_vae_decoder

    manifest, rows = get_rows(SETTING)
    directory = arm_directory(arm) if directory is None else directory
    update = selection["update"] if selection else UPDATE
    checkpoint = arm_checkpoint(arm, update)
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
    model = build_model(config_path, checkpoint, update, device)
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
            "update": update,
            **({"dev_selection": selection} if selection else {}),
            "manifest": str(manifest),
            "manifest_sha256": sha(manifest),
            "config": str(config_path),
            "normalization_sha256": sha(normalization),
            "decoder": codec,
            "target_duration": (
                "40 Hz target video aligned to the manifest, cropped to target_samples_16khz" if CROSSDUB
                else "aligned VoxDub 40 Hz cache, cropped to manifest audio sample count"
            ),
        },
    )
    print(f"Loaded {arm} {update} EMA for {len(rows)} clips", flush=True)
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


def evaluate(arm, metric, *, directory=None):
    _, rows = get_rows(SETTING, evaluation=True)
    directory = arm_directory(arm) if directory is None else directory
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


def summarize(choices):
    from aligndit.rl.awm_model import CHECKPOINT_SHA256, source_checkpoint

    manifest, prompts = get_rows(SETTING)
    evaluation, rows = get_rows(SETTING, evaluation=True)
    if any(any(row[key] != value for key, value in prompt.items()) for row, prompt in zip(rows, prompts, strict=True)):
        raise ValueError("Inference and evaluation manifests describe different pairs")
    baseline = OUTPUT / "mmdit_150k" / SETTING
    results = []
    paths = [("VoxDub 150k EMA", baseline, source_checkpoint(), 150000, None)]
    for arm in ARMS:
        selection = choices.get(arm)
        update = selection["update"] if selection else UPDATE
        label = str(update) if selection else "151k"
        name = f"{arm.replace('_', ' ').title()} {label} EMA"
        paths.append((name, arm_directory(arm), arm_checkpoint(arm, update), update, selection))
    reference = json.loads((baseline / "run_config.json").read_text())
    if reference["checkpoint_sha256"] != CHECKPOINT_SHA256:
        raise ValueError("VoxDub baseline must be the RL initialization checkpoint")
    manifest_digest = sha(manifest)
    for name, directory, checkpoint, update, selection in paths:
        config = json.loads((directory / "run_config.json").read_text())
        if (
            config["manifest_sha256"] != manifest_digest
            or Path(config["checkpoint"]) != checkpoint
            or config["update"] != update
            or config["checkpoint_sha256"] != sha(checkpoint)
            or config.get("dev_selection") != selection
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

    report_name = "cross_speaker_short_ab_dev_best" if choices else "cross_speaker_short"
    save_json(
        OUTPUT / f"{report_name}_summary.json",
        {
            "test_set": str(TEST),
            "setting": SETTING,
            "evaluation_manifest_sha256": sha(evaluation),
            "inference_manifest_sha256": manifest_digest,
            **({"dev_selection": choices} if choices else {}),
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
    if choices:
        lines.extend(
            [
                "",
                "## 验证集选取 EMA 权重",
                "",
                (
                    "A 为原始短参考训练，B 为困难样本增强训练。两组分别只按相同 104 对验证样本的语料 WER 选取最低值，"
                    "并列时取较早的训练步。v4 测试集不参与选取。"
                ),
                "",
                "| 训练组 | EMA 更新步 | 编辑数 | 目标词数 | 验证 WER (%) ↓ | 入选 |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for letter, arm in zip("AB", AB_ARMS, strict=True):
            for score in choices[arm]["scores"]:
                selected = "是" if score["update"] == choices[arm]["update"] else ""
                lines.append(
                    f"| {letter} {arm} | {score['update']} | {score['word_errors']} | "
                    f"{score['reference_words']} | {score['corpus_wer_pct']:.5f} | {selected} |"
                )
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
            "所有模型使用同一份跨说话人短参考清单，共 200 条。150k 基线沿用已有 v4 评测，已核对配对、权重和生成音频校验值。",
            "推理使用 EMA、seed 0、Euler 32 NFE、EPSS、sway −1、文本 CFG 5 和视频 CFG 2。",
            "SPKSIM 对照指定参考录音。EMOSIM 和 AVSync 对照目标音频。WER 按目标转写的语料总编辑数与词数计算。",
        ]
    )
    atomic_text(OUTPUT / f"{report_name}_report.md", "\n".join(lines) + "\n")
    print(f"Report: {OUTPUT / report_name}_report.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("summary")
    commands.add_parser("select", help="Audit both validation runs and print EMA choices without opening the test set")
    commands.add_parser("infer").add_argument("arm", choices=ARMS)
    metric = commands.add_parser("metric")
    metric.add_argument("arm", choices=ARMS)
    metric.add_argument("metric", choices=METRICS)
    args = parser.parse_args()
    if BENCHMARK != "v4":
        parser.error("Set VOXDUB_BENCHMARK=v4")
    if os.environ.get("VOXDUB_AB_BEST", "0") not in ("0", "1") or (args.command == "select" and not AB_BEST):
        parser.error("Use VOXDUB_AB_BEST=1 for validation selection or 0 for the final control")
    torch.set_num_threads(1)
    choices = select_ema() if AB_BEST else {}
    if args.command == "select":
        print(json.dumps(choices, indent=2, allow_nan=False))
    elif args.command == "summary":
        summarize(choices)
    elif args.command == "infer":
        if choices:
            print(f"{args.arm} validation selection: {choices[args.arm]}", flush=True)
        infer(args.arm, choices.get(args.arm))
    else:
        if choices:
            config = json.loads((arm_directory(args.arm) / "run_config.json").read_bytes())
            if config.get("dev_selection") != choices[args.arm]:
                raise ValueError("Inference output and current validation selection differ")
        evaluate(args.arm, args.metric)


if __name__ == "__main__":
    main()
