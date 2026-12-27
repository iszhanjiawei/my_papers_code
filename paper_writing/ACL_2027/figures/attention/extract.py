"""Replay one shard of the recorded CelebV-Dub test set without changing model code."""
import argparse
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import torch


class Collect:
    """Average native text weights over steps, preserving heads and layers for audits."""

    def __init__(self, row, depth, trace=None):
        self.trace = trace
        self.depth = depth
        self.ref = len(row["reference_text"])
        self.target = len(row["target_text"])
        assert row["reference_text"][-1].isascii()  # Two separator spaces in this release.
        self.count = 0

    def __call__(self, step, layer, weights, prefix, target):
        assert (step, layer) == divmod(self.count, self.depth)
        assert weights.shape == (12, prefix + target, self.ref + 2 + self.target)
        if not self.count:
            self.prefix, self.n = prefix, target
            self.total = weights.new_zeros((self.depth, *weights.shape), dtype=torch.float32)
            self.by_step = weights.new_zeros((32, prefix + target, 2), dtype=torch.float32)
        assert (prefix, target) == (self.prefix, self.n)
        if self.trace is not None and layer == self.trace[0] - 1:
            if step == 0:
                self.trace_weights = weights.new_empty((32, *weights.shape[1:]), dtype=torch.float32)
            self.trace_weights[step].copy_(weights[self.trace[1] - 1])
        self.total[layer].add_(weights)
        if layer < 12:
            frame = weights.sum(dim=0)
            self.by_step[step, :, 0].add_(frame[:, :self.ref].sum(-1))
            self.by_step[step, :, 1].add_(frame[:, -self.target:].sum(-1))
        self.count += 1

    @torch.inference_mode()
    def export(self):
        assert self.count == 32 * self.depth
        self.total.div_(32)
        assert self.total.amin() >= 0 and self.total.sum(-1).amax() <= 1.0001
        if self.trace is not None:
            block, head = self.trace
            torch.testing.assert_close(self.trace_weights.mean(0), self.total[block-1, head-1])
            return dict(prefix=self.prefix, target=self.n, ref_chars=self.ref, target_chars=self.target,
                        trace=np.asarray(self.trace), weights=self.trace_weights.cpu().numpy())
        return dict(prefix=self.prefix, target=self.n, ref_chars=self.ref, target_chars=self.target,
                    pooled=self.total[:12].mean((0, 1)).cpu().numpy(),
                    by_step=self.by_step.div_(144).cpu().numpy(),
                    heads=self.total.half().cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Audited v4 directory with scripts/, aligndit/ and ours/")
    parser.add_argument("out", type=Path)
    parser.add_argument("method", choices=["aligndit", "ours"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--stop", type=int, default=213, help="Exclusive manifest index for a diagnostic replay")
    parser.add_argument("--trace-head", type=int, nargs=2, metavar=("BLOCK", "HEAD"),
                        help="Save all 32 attention matrices of this one-based head in a separate directory")
    parser.add_argument("--indices", type=int, nargs="+", help="Replay only these zero-based manifest rows")
    args = parser.parse_args()
    assert 0 <= args.shard < args.shards and 0 < args.stop <= 213
    base = args.method == "aligndit"
    run = args.run.resolve()
    original = run / args.method / "setting2"
    out = args.out.resolve() / args.method
    if args.trace_head:
        block, head = args.trace_head
        assert 1 <= block <= (18 if base else 12) and 1 <= head <= 12
        out = out / f"block{block}-head{head}"
    out.mkdir(exist_ok=True, parents=True)
    receipt = json.loads((original / "run_config.json").read_text())
    project, checkpoint = map(Path, (receipt["project"], receipt["checkpoint"]))
    workspace = run.parents[2]
    sys.path[:0] = [str(p) for p in [project / "src", workspace / "celebvdub_prep",
                                     workspace / "voxdub_eval", run / "scripts"]]
    os.chdir(project)
    from common import sha, save_wave
    from check_inputs import read_rows, ROOT
    module = importlib.import_module("infer_aligndit_initial" if base else "infer_aligndit")
    observe = importlib.import_module("align_probe" if base else "joint_probe").observe
    loader = module.baseline if base else module.mmdit
    for key, path in [("manifest", ROOT / "setting2/inference.jsonl"),
                      ("config", receipt["config"]), ("adapter", module.__file__),
                      ("checkpoint", checkpoint)]:
        assert sha(path) == receipt[key + "_sha256"], (key, path)
    assert all(receipt["sampler"][k] == v for k, v in module.SAMPLER.items())
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    rows = read_rows(ROOT)
    saved = json.loads((original / "inference_summary.json").read_text())["outputs"]
    assert len(saved) == len(rows) == 213
    print(args.method, "loading", receipt["update"], torch.cuda.get_device_name(0))
    generate, config = loader(project, checkpoint, torch.device("cuda:0"))
    for key in ("vocab_sha256", "config_sha256", "normalization_sha256", "decoder"):
        assert config.get(key) == receipt.get(key), key
    model = inspect.getclosurevars(inspect.unwrap(generate)).nonlocals["model"]
    start = time.monotonic()
    indices = range(args.shard, args.stop, args.shards)
    if args.indices:
        assert args.shards == 1 and all(i in indices for i in args.indices)
        indices = sorted(set(args.indices))
    cold = True
    for n, idx in enumerate(indices):
        item, ref = rows[idx], saved[idx]
        assert (item["id"], item["reference_id"]) == (ref["id"], ref["reference_id"])
        fn = out / f"{idx:03}.npz"
        if fn.exists():
            with np.load(fn) as f:
                assert str(f["id"]) == item["id"] and str(f["original"]) == ref["sha256"]
                if str(f["replay"]) == ref["sha256"]:
                    continue
        # Some CUDA kernels differ slightly on the first item. On a resumed
        # run or a later shard, initialize them with the original first clip.
        if cold and idx:
            with torch.inference_mode():
                generate(rows[0])
        cold = False
        collector = Collect(item, 18 if base else 12, args.trace_head)
        with torch.inference_mode(), observe(model, item, range(32), collector):
            wave = generate(item)
        assert wave.shape == (1, ref["samples"])
        tmp = out / f"{idx:03}.wav"
        save_wave(tmp, wave, ref["samples"])
        raw = original / (item["id"] + ".wav")
        assert sha(raw) == ref["sha256"]
        digest = sha(tmp)
        delta = sf.read(tmp)[0] - sf.read(raw)[0]
        tmp.unlink()
        diff = np.max(np.abs(delta))
        rmse = np.sqrt(np.mean(delta ** 2))
        arrays = collector.export()
        with fn.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, **arrays, id=item["id"], ref_id=item["reference_id"],
                     replay=digest, original=ref["sha256"], max_diff=diff, rmse=rmse,
                     hz=100 if base else 40, update=receipt["update"])
        fn.with_suffix(".tmp").replace(fn)
        print(f"{args.method} {n+1}/{len(indices)} idx={idx} frames={collector.prefix}+{collector.n} "
              f"wav_match={digest==ref['sha256']} max={diff:.3g} rmse={rmse:.3g} "
              f"elapsed={time.monotonic()-start:.1f}s")
        del collector, arrays
    print("DONE", args.method, args.shard, len(indices))


if __name__ == "__main__":
    main()
