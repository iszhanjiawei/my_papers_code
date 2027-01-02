"""Fixed SpeakerVid experiment schedule. Preserve the native batch and seed stream."""
import hashlib
import itertools
import json
import os
from pathlib import Path

from . import reward_ablation
from .speakervid_condition import validate

ROOT = Path(os.environ.get("ROOT_PREFIX", "") + "/zjw524/datasets/speakervid_grpo_v1/manifests")
ORDER = ["short", "short", "standard", "standard"]
# Exact byte prefixes of the frozen G16 control schedule, eight rows per step.
SCHEDULE_HASHES = {
    500: "52108f21e70bd7a3dbdb4dfeb546ae42c0143e2e3c11000a2029b90dae9bc523",
    1000: "4a2400daa73425eb6e71ba9b0856bb51d18dc02c1fe3680ef4d362dd8efbd7c4",
}


def mixed_batches(native_stream, extra):
    """Replace slots 3,4,7,8. Repeated targets must get a new cross-video prompt."""
    seen = set()
    originals = set()
    if len(extra) % 4:
        raise ValueError("Incomplete SpeakerVid batch")
    for i, native in enumerate(itertools.islice(native_stream, len(extra) // 4)):
        original = native[:2] + native[4:6]
        new = extra[4 * i:4 * i + 4]
        if len(native) != 8 or any([p["ref_regime"] for p in rows] != ORDER for rows in (original, new)):
            raise ValueError("Unbalanced reference lengths")
        for p in new:
            validate(p)
            edge = (p["target_key"], p["reference_key"])
            if edge in seen:
                raise ValueError(f"Repeated SpeakerVid pair: {edge}")
            seen.add(edge)
        for p in original:
            if p["protocol"] != "s2" or p["target_key"] in originals or p["target_key"].startswith("speakervid/"):
                raise ValueError("Expected distinct native cross-speaker pairs")
            originals.add(p["target_key"])
        batch = original[:2] + new[:2] + original[2:] + new[2:]
        if len({p["target_key"] for p in batch}) != 8 or len({p["reference_key"] for p in new}) != 4:
            raise ValueError("Duplicated target or SpeakerVid prompt in a batch")
        yield batch
    if len(seen) != len(extra):
        raise ValueError("Native schedule ended early")


def prepare_mixed(args, native_stream, config):
    if (
        args.steps not in SCHEDULE_HASHES
        or (args.seed, args.batch_conditions, args.group, args.nfe) != (666, 8, 16, 32)
        or (args.steps == 500 and (args.eval_every or args.keep_eval_weights))
        or args.same_conditions
        or args.ctc_weight
        or tuple(args.weights) != reward_ablation.WEIGHTS
        or args.normalization != reward_ablation.NORMALIZATION
    ):
        raise ValueError(f"Unexpected G16 training protocol for {reward_ablation.NAME}")
    config["reward_ablation"] = reward_ablation.NAME
    payload = (ROOT / "pairs.jsonl").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    summary = json.loads((ROOT / "pairs.verified.json").read_bytes())
    extra = list(map(json.loads, payload.splitlines()))
    if len(extra) != 4000 or digest != summary["pairs_sha256"]:
        raise ValueError("SpeakerVid schedule missing, incomplete or changed")
    extra = extra[:args.steps * 4]
    flat = [p for batch in mixed_batches(native_stream, extra) for p in batch]
    schedule = b"".join((json.dumps(p, sort_keys=True) + "\n").encode() for p in flat)
    expected = SCHEDULE_HASHES[args.steps]
    if hashlib.sha256(schedule).hexdigest() != expected:
        raise ValueError("The schedule must match the G16 control prefix")
    dest = args.output / "mixed_train.jsonl"
    if dest.exists():
        if dest.read_bytes() != schedule:
            raise ValueError("Training schedule changed on resume")
    else:
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(schedule)
        tmp.replace(dest)
    config.update(protocol=config["protocol"] + "_speakervid", rl_train=len(flat),
                  native_manifest_sha256=config["pair_manifest_sha256"],
                  pair_manifest_sha256=hashlib.sha256(schedule).hexdigest(),
                  mix=dict(native=len(flat) - len(extra), speakervid=len(extra),
                           speakervid_targets=len({p["target_key"] for p in extra}),
                           speakervid_sha256=digest, per_regime_per_source=2, recovery_every=25))
    return flat
