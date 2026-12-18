"""Paired 150k EMA pilot on train only. Run generate, score and gt, then summarize."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean

import torch
import torchaudio
from probe_ctc_ties import score_probe

from aligndit.rl.awm_model import CHECKPOINT_SHA256, CONFIG_PATH, build_source, load_composed_config
from aligndit.rl.cross_speaker import _within, adjacent_repeat, read_cross_splits
from aligndit.rl.experiment_data import seed_for
from aligndit.rl.train_awm import atomic_json


def match(pairs, records):
    def geometry(p):
        t, r = p["seconds"], p["reference_seconds"]
        return t, r / (t + r)

    def key(p):
        return seed_for(666, "hard-pilot", p["target_key"])

    result = []
    used = set()
    for low in range(5, 9):
        group = sorted((p for p in pairs if min(8, int(p["seconds"])) == low), key=key)
        hard = [p for p in group if adjacent_repeat(records[p["target_key"]])]
        normal = [p for p in group if not adjacent_repeat(records[p["target_key"]])]
        count = 0
        for h in hard:
            vid = h["target_key"].split("/")[1]
            if vid in used:
                continue
            t, frac = geometry(h)

            def cost(p, t=t, frac=frac):
                a, b = geometry(p)
                return abs(t - a) / 0.1 + abs(frac - b) / 0.005

            taken = used | {vid}
            choices = [p for p in normal if p["target_key"].split("/")[1] not in taken]
            n = min(choices, key=cost)
            if abs(geometry(n)[0] - t) > 0.15 or abs(geometry(n)[1] - frac) > 0.01:
                continue
            used.update((vid, n["target_key"].split("/")[1]))
            result.extend([dict(p, arm=arm, block=len(result) // 2) for arm, p in (("ordinary", n), ("repeat", h))])
            count += 1
            if count == 16:
                break
        if count != 16:
            raise ValueError(f"Could not match 16 targets at {low}s")
    if len(used) != 128 or any(not p[k].startswith("train/") for p in result for k in ("target_key", "reference_key")):
        raise ValueError("Non-unique sources or unapproved split")
    return result


def summarize(out, selected):
    gt = json.loads((out / "gt.json").read_bytes())
    groups = json.loads((out / "reward_probe.json").read_bytes())["groups"]
    if set(gt) != {p["target_key"] for p in selected} or len(groups) != 128:
        raise ValueError("Pilot GT or generated coverage")
    rows = []
    for g, p in zip(groups, selected, strict=True):
        if any(p[k] != g[k] for k in ("target_key", "reference_key")) or len(g["candidates"]) != 4:
            raise ValueError("Unexpected candidate group")
        truth = gt[g["target_key"]]
        candidates = g["candidates"]
        if any(c["silent"] or c["wer"]["words"] != truth["words"] for c in candidates):
            raise ValueError(f"Silent or mismatched candidate at {g['target_key']}")
        errors = [c["wer"]["edits"] for c in candidates]
        scores = [c["ctc_logp_per_char"] for c in candidates if "ctc_logp_per_char" in c]
        rows.append(
            dict(
                arm=p["arm"],
                block=p["block"],
                target=g["target_key"],
                t=p["seconds"],
                ratio=p["reference_seconds"] / (p["seconds"] + p["reference_seconds"]),
                words=truth["words"],
                gt=truth["edits"],
                errors=errors,
                untied=min(errors) < max(errors),
                mixed=min(errors) == 0 < max(errors),
                perfect=max(errors) == 0,
                active=g["ctc_status"] == "active",
                spread=max(scores) - min(scores) if scores else None,
                **{k: mean(c["reward"][k] for c in candidates) for k in ("spk", "emo", "sync")},
            )
        )

    def stats(rr):
        if not rr:
            return {"n": 0}
        n = sum(r["words"] for r in rr)
        spreads = [r["spread"] for r in rr if r["spread"] is not None]
        return dict(
            n=len(rr),
            words=n,
            gt_zero=sum(r["gt"] == 0 for r in rr),
            gt_wer_pct=100 * sum(r["gt"] for r in rr) / n,
            generated_wer_pct=100 * sum(sum(r["errors"]) for r in rr) / (4 * n),
            ctc_scored=len(spreads),
            mean_ctc_range=mean(spreads) if spreads else None,
            **{k: sum(r[k] for r in rr) for k in ("untied", "mixed", "perfect", "active")},
            **{k: mean(r[k] for r in rr) for k in ("spk", "emo", "sync", "t", "ratio")},
        )

    summary = {}
    for arm in ("ordinary", "repeat"):
        sub = [r for r in rows if r["arm"] == arm]
        summary[arm] = stats(sub)
        summary[arm]["gt_clean"] = stats([r for r in sub if r["gt"] == 0])
    blocks = list(zip(rows[0::2], rows[1::2], strict=True))
    summary["paired"] = {
        key + "_repeat_only": sum(n[key] != h[key] and h[key] for n, h in blocks) for key in ("untied", "mixed")
    }
    summary["paired"].update(
        {key + "_ordinary_only": sum(n[key] != h[key] and n[key] for n, h in blocks) for key in ("untied", "mixed")}
    )
    atomic_json(out / "observations.json", rows)
    atomic_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["generate", "score", "gt", "gt-repeat", "summarize"])
    p.add_argument("--output", type=Path, default=Path("runs/grpo_awm/pilot_hard_train_v1"))
    p.add_argument("--cache-root", type=Path, default=Path("runs/grpo_awm/cache"))
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/projects/data"))
    p.add_argument("--wait", type=int, default=1800)
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(666)
    config = load_composed_config(CONFIG_PATH)
    pairs, _, records, digest = read_cross_splits(config, args.cache_root)
    selected = match(pairs, records)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    path = out / "conditions.json"
    cfg = {
        "pairs": selected,
        "parent": digest,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "nfe": 32,
        "seed": 666,
        "group": 4,
    }
    if args.stage != "gt-repeat" and path.exists() and json.loads(path.read_bytes()) != cfg:
        raise ValueError("Different pilot exists")
    if not path.exists() and args.stage != "gt-repeat":
        from aligndit.rl.cross_speaker import _atomic

        _atomic(path, json.dumps(cfg, ensure_ascii=False, indent=2).encode())
    if args.stage == "generate":
        source = build_source(args.data_root, torch.device("cuda:0"), records)
        for i, pair in enumerate(selected):
            cond = source.condition(pair)
            for j in range(cfg["group"]):
                dest = out / f"{i:03}_{j}.wav"
                if dest.exists():
                    inf = torchaudio.info(str(dest))
                    if inf.num_frames != cond.target_samples or inf.sample_rate != 16000:
                        raise ValueError(dest)
                    continue
                _, wav = source.rollout(cond, seed_for(666, "probe", cond.target_key, j), cfg["nfe"])
                if not torch.isfinite(wav).all():
                    raise ValueError(dest)
                tmp = dest.with_suffix(".tmp.wav")
                torchaudio.save(str(tmp), wav[None], 16000, encoding="PCM_S", bits_per_sample=16)
                tmp.replace(dest)
            print(f"generated {i + 1}/128", pair["arm"], cond.target_key, flush=True)
    elif args.stage == "score":
        score_probe(args, selected, records, cfg)
    elif args.stage in ("gt", "gt-repeat"):
        from types import SimpleNamespace

        from faster_whisper import WhisperModel

        from aligndit.rl.reward_worker import CorpusEvaluators

        worker = SimpleNamespace(
            asr=WhisperModel(
                str(args.data_root / "faster-whisper-large-v3"),
                device="cuda",
                device_index=0,
                compute_type="float16",
                local_files_only=True,
            )
        )
        gt_path = out / "gt.json"
        keys = [pair["target_key"] for pair in selected]
        if args.stage == "gt-repeat":
            gt_path = out / "repeat_gt.json"
            keys = sorted(
                k for k, r in records.items() if r["split"] == "train" and _within(r, 5, 9) and adjacent_repeat(r)
            )
        progress = gt_path.with_suffix(".partial.json")
        gt = json.loads(progress.read_bytes()) if progress.is_file() else {}
        if not set(gt) <= set(keys):
            raise ValueError("Inconsistent GT resume state")
        for i, key in enumerate(keys):
            if key in gt:
                continue
            t = records[key]
            wav = Path(config.datasets.cache_root).parents[1] / t["media_audio"]
            gt[key] = CorpusEvaluators.transcribe(worker, wav, t["text"])[1]
            if (i + 1) % 8 == 0:
                atomic_json(progress, gt)
                print(f"GT {i + 1}/{len(keys)}", flush=True)
        atomic_json(gt_path, gt)
        progress.unlink(missing_ok=True)
        print("GT done", len(gt), "clean", sum(v["edits"] == 0 for v in gt.values()))
    else:
        summarize(out, selected)


if __name__ == "__main__":
    main()
