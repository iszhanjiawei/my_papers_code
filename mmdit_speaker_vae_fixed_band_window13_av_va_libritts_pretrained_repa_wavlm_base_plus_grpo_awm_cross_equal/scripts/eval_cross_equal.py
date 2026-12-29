"""Evaluate CelebV-Dub EMA before/after GRPO on the fixed CrossDub paper release.

Source scripts/cross_equal_env.sh, set CUDA_VISIBLE_DEVICES to one physical
GPU, and run this script with 'all'. The CPU-only 'preflight' needs no RL run.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from tqdm import tqdm

SCRIPT = Path(__file__).resolve()
PROJECT = SCRIPT.parents[1]
BENCH = PROJECT.parents[1] / "crossdub_eval"
RUN = PROJECT / "runs/grpo_awm/celebvdub_150k_cross_equal"
CONFIG = PROJECT / "src/aligndit/config/finetune_celebvdub_repa.yaml"
RELEASE = "v4_margin100_listening1000"
PAPER_SHA = "64dd42b2494ace5898d577ac68fbb1b481d688439e02a45f66cfb39c0d115095"
PAPER = json.loads((BENCH / "paper_benchmark.json").read_bytes())
os.environ.setdefault("CROSSDUB_RELEASE", PAPER["release"])
# Use the benchmark's original Whisper beam-5 English decoder, independent of ASR v2.
os.environ["CROSSDUB_ASR_WORKERS"] = "4"
sys.path[:0] = [str(PROJECT / "src"), str(BENCH)]
import common as cb
from metrics import check_results, run_metric
from readiness import bind

ARMS = ("baseline", "selected")
METRICS = ("sim", "wer", "emosim", "avsync")
SAMPLER = dict(steps=32, cfg_strength=5.0, cfg_strength_v=2.0, sway_sampling_coef=-1.0, seed=0, use_epss=True)


def load(path):
    return json.loads(path.read_bytes())


def release(full=False):
    if (cb.TEST != cb.ROOT / RELEASE or cb.TEST != Path(PAPER["release"])
            or cb.sha(BENCH / "paper_benchmark.json") != PAPER_SHA or cb.SAMPLE_KWARGS != SAMPLER):
        raise ValueError("Expected the pinned CrossDub v4 paper release and original sampler")
    command = [sys.executable, "-B", str(BENCH / "paper_benchmark.py")]
    verified = subprocess.check_output(command + (["--full"] if full else []), text=True).strip()
    if verified != str(cb.TEST):
        raise ValueError("Unexpected paper benchmark path")
    inference, prompts = cb.get_rows("setting2")
    evaluation, rows = cb.get_rows("setting2", evaluation=True)
    receipt = load(cb.OUTPUT / "gt_av.complete.json")
    if receipt["count"] != 1000 or receipt["evaluation_sha256"] != cb.sha(evaluation):
        raise ValueError("Stale CrossDub GT AV-HuBERT cache")
    for row in prompts:
        if row["fps"] != 25 or {"target_audio", "target_latent", "target_speaker_embedding", "target_mel"} & row.keys():
            raise ValueError(row["id"])
    return inference, prompts, evaluation, rows


def decision(run):
    from select_cross_equal import select

    path = run / "dev_selection.json"
    data = load(path)
    if data != select(run):
        raise ValueError("Selection does not reproduce from the fixed validation reports")
    candidate = data["candidate"]
    update = candidate["update"]
    checkpoint = run / "checkpoints" / f"model_{update}.pt"
    if update not in (150250, 150500, 150750, 151000) or str(checkpoint) != candidate["checkpoint"]:
        raise ValueError("Unexpected validation-selected weight")
    return checkpoint, update, dict(sha256=cb.sha(path), exploratory=data["best"] is None)


def identity(arm, manifest):
    from aligndit.rl.awm_model import CHECKPOINT_SHA256, source_checkpoint
    from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import load_composed_config, validate_fixed_band_contract

    parent = source_checkpoint(cb.DATA)
    if arm == "baseline":
        checkpoint, update, selection = parent, 150000, None
    else:
        training = load(RUN / "run_config.json")
        if training["base_sha256"] != CHECKPOINT_SHA256 or training["base_update"] != 150000:
            raise ValueError("Wrong initial model for RL")
        checkpoint, update, selection = decision(RUN)
    digest = cb.sha(checkpoint)
    if arm == "baseline" and digest != CHECKPOINT_SHA256:
        raise ValueError("Wrong CelebV-Dub parent checkpoint")
    cfg = load_composed_config(CONFIG)
    contract = "speaker_training_contract.json"
    validate_fixed_band_contract(cfg, checkpoint)
    if checkpoint.with_name(contract).read_bytes() != parent.with_name(contract).read_bytes():
        raise ValueError("Training geometry changed")
    ckpt = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if ckpt["update"] != update or not bool(ckpt["ema_model_state_dict"]["initted"]):
        raise ValueError("Unexpected EMA checkpoint")
    del ckpt
    ds = cfg.datasets
    if (ds.name != "CelebVDub" or (cfg.model.arch.n_mm_layers, cfg.model.arch.depth) != (12, 18)
            or cb.sha(ds.normalization_path) != ds.expected_normalization_sha256
            or cb.sha(ds.vocab_path) != ds.expected_vocab_sha256):
        raise ValueError("Unexpected architecture, training data, normalization or vocabulary")
    spec = load(Path(ds.cache_root) / "state/latents/spec.json")
    if spec["checkpoint"]["ema_sha256"] != "7c455aa8ab3f7d576b4834f8342558894aafaa61a371b84a9bfa4d10a100e516":
        raise ValueError("Expected the CrossDub reference codec's Semantic-VAE 1000k EMA")
    info = dict(
        checkpoint=str(checkpoint), checkpoint_sha256=digest, update=update, dev_selection=selection,
        training_dataset=ds.name, project=str(PROJECT), training_contract_sha256=cb.sha(checkpoint.with_name(contract)),
        config=str(CONFIG), config_sha256=cb.sha(CONFIG), normalization_sha256=ds.expected_normalization_sha256,
        vocab_sha256=ds.expected_vocab_sha256, manifest=str(manifest), manifest_sha256=cb.sha(manifest),
        paper_benchmark_sha256=PAPER_SHA, evaluator_sha256=cb.sha(BENCH / "metrics.py"),
        reference_list_sha256=cb.sha(cb.TEST / "references.lst"), wer=PAPER["wer"],
        target_duration="40 Hz target video aligned to the manifest, cropped to target_samples_16khz",
    )
    return info, spec, Path(ds.normalization_path)


def directory(arm):
    return RUN / "crossdub_v4" / arm / "setting2"


def infer(arm, manifest, prompts, *, dest=None, extra=None):
    from aligndit.model.speaker_embedding import validate_speaker_embedding_array
    from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import build_model, load_normalization
    from aligndit.script.eval.infer_setting2_dubbing import geometry, model_text
    from aligndit.script.eval.semantic_vae_decoder import load_semantic_vae_decoder

    info, spec, normalization = identity(arm, manifest)
    if extra is not None:
        allowed = {"paper_benchmark_sha256", "reference_list_sha256", "evaluator_sha256", "wer", "benchmark"}
        if dest is None or set(extra) != allowed:
            raise ValueError("A separate benchmark requires its own destination and complete metadata")
        info.update(extra)
    dest = directory(arm) if dest is None else Path(dest)
    if not (dest / "run_config.json").exists() and (dest / "test").exists():
        raise ValueError(f"WAV files without provenance in {dest}")
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mean, std, _ = load_normalization(normalization)
    mean_t, std_t = [torch.from_numpy(a).to(device) for a in (mean, std)]
    model = build_model(CONFIG, Path(info["checkpoint"]), info["update"], device)
    decoder, codec = load_semantic_vae_decoder(
        repo=cb.WORKSPACE / "papers_codes/Semantic-VAE",
        checkpoint_root=cb.WORKSPACE / "Semantic-VAE/semantic_vae_1000k", cache_spec=spec, device=device,
    )
    cb.record_config(dest, dict(info, decoder=codec))
    with torch.inference_mode():
        for row in tqdm(prompts, desc=arm, mininterval=10):
            count = row["target_samples_16khz"]
            wav = dest / (row["id"] + ".wav")
            if wav.exists():
                cb.check_wave(wav, count)
                continue
            latent = np.load(row["reference_latent"], allow_pickle=False)
            video = np.load(row["video_40hz"], allow_pickle=False)
            voice = np.load(row["reference_speaker_embedding"], allow_pickle=False)
            validate_speaker_embedding_array(voice, source=row["reference_speaker_embedding"])
            if (latent.shape != ((row["reference_samples_16khz"] + 399) // 400, 64)
                    or video.shape != ((count + 399) // 400, 1024)
                    or not np.isfinite(latent).all() or not np.isfinite(video).all()):
                raise ValueError(f"Bad input geometry for {row['id']}")
            text = model_text(row["reference_text"], row["target_text"])
            cond, features, prompt, target, total = geometry(latent, video, text, mean, std)
            sampled, _ = model.sample(
                cond=torch.from_numpy(cond)[None].to(device), text=[text],
                duration=torch.tensor([total], device=device), video=torch.from_numpy(features)[None].to(device),
                lens=torch.tensor([prompt], device=device), speaker_embedding=torch.from_numpy(voice)[None].to(device),
                **cb.SAMPLE_KWARGS,
            )
            if sampled.shape != (1, total, 64) or not torch.isfinite(sampled).all():
                raise ValueError(row["id"])
            raw = sampled[:, prompt:prompt + target].float() * std_t + mean_t
            wave = decoder(raw.transpose(1, 2)).squeeze(0).float().cpu()[:, :count]
            cb.save_wave(wav, wave, count)


def validate_outputs(dest, rows, evaluation, *, features=False):
    expected = {row["id"] for row in rows}
    actual = {p.relative_to(dest).with_suffix("").as_posix() for p in dest.glob("test/*/*.wav")}
    if len(expected) != len(rows) or expected != actual:
        raise ValueError(f"Missing, extra or duplicate synthesis IDs in {dest}")

    def check(row):
        key = row["id"]
        cb.check_wave(dest / (key + ".wav"), row["target_samples_16khz"])
        if features:
            for root in (dest / "avhubert_feat", cb.OUTPUT / "gt_av"):
                array = np.load(root / (key + ".npy"), allow_pickle=False)
                if array.shape != (row["num_frames"], 1024) or not np.isfinite(array).all():
                    raise ValueError(f"Invalid AV-HuBERT array for {key}")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(check, rows))
    bind(dest, rows, evaluation)


def summary(dest, rows):
    scores = {}
    for name in METRICS:
        path = dest / f"_{name}_results.jsonl"
        values = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
        scores[name] = check_results(name, values, [r["id"] for r in rows])
        saved = load(dest / f"_{name}_summary.json")
        if any(saved[k] != v for k, v in dict(samples=len(rows), **scores[name]).items()):
            raise ValueError(f"Recomputed {name} scores differ from the stored summary")
        if name == "wer" and (
            scores[name]["reference_words"] != PAPER["wer"]["reference_words"]
            or any(v["raw_truth"] != r["target_text"] for v, r in zip(values, rows, strict=True))
        ):
            raise ValueError("Incorrect WER reference text or word count")
    return scores


def report(manifest, evaluation, rows):
    result = dict(setting=2, pairs=len(rows), benchmark=PAPER["name"], wer=PAPER["wer"])
    contracts = []
    for arm in ARMS:
        dest = directory(arm)
        info, spec, _ = identity(arm, manifest)
        cfg = load(dest / "run_config.json")
        if (any(cfg[k] != v for k, v in info.items())
                or cfg["sampler"] != dict(SAMPLER, method="euler", truth_duration=True, use_ema=True)
                or cfg["decoder"]["checkpoint_sha256"] != spec["checkpoint"]["ema_sha256"]):
            raise ValueError(f"Changed evaluation contract for {arm}")
        contracts.append(cfg["decoder"])
        validate_outputs(dest, rows, evaluation, features=True)
        result[arm] = summary(dest, rows)
        result[arm + "_provenance"] = dict(update=info["update"], checkpoint_sha256=info["checkpoint_sha256"],
                                           inputs_sha256=cb.sha(dest / "metric_inputs.json"), path=str(dest))
    if contracts[0] != contracts[1]:
        raise ValueError("Decoder changed between models")
    result["selection"] = info["dev_selection"]
    result["improved"] = {
        m: (result["selected"][m]["value"] - result["baseline"][m]["value"]) * (-1 if m == "wer" else 1) > 0
        for m in METRICS
    }
    cb.save_json(RUN / "crossdub_v4_results.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["preflight", *ARMS, "all", "report", "infer", *METRICS])
    parser.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    phase = args.phase
    if phase == "preflight":
        manifest, prompts, _, _ = release()
        info, _, _ = identity("baseline", manifest)
        print(f"CrossDub v4 verified, {len(prompts)} pairs, CelebV-Dub 150k EMA {info['checkpoint_sha256']}")
        return
    if phase in ("infer", *METRICS):
        if args.arm is None:
            parser.error("Missing --arm")
        manifest, prompts, evaluation, rows = release()
        dest = directory(args.arm)
        if phase == "infer":
            infer(args.arm, manifest, prompts)
        else:
            validate_outputs(dest, rows, evaluation)
            scores = run_metric(phase, dest, rows)
            cb.save_json(dest / f"_{phase}_summary.json", dict(samples=len(rows), **scores))
        return

    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / ".crossdub_eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, _, evaluation, rows = release(full=phase != "report")
        if phase in ("all", "selected"):
            decision(RUN)
        if phase != "report":
            for arm in (ARMS if phase == "all" else [phase]):
                for stage in ("infer", *METRICS):
                    print(f"CrossDub v4 {arm} {stage}", flush=True)
                    subprocess.run([sys.executable, "-Bu", str(SCRIPT), stage, "--arm", arm], cwd=PROJECT, check=True)
        if phase in ("all", "report"):
            report(manifest, evaluation, rows)


if __name__ == "__main__":
    main()
