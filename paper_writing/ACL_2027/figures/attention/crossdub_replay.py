"""Replay the frozen CrossDub runs with passive attention probes. See CROSSDUB.md."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from paths import modal_path, scores

RUN_NAMES = {"align": "baseline_100k", "joint": "mmdit_rl_cross_dual_v4_equal_speakervid_g16_150500"}
CALIBRATION = range(985, 1001)  # Manifest indices in this file are one-based.


class Readout:
    """Calibrate without boundary labels, then freeze a single head for all examples."""
    def __init__(self, name, out):
        self.out = out
        self.depth, self.hz = (18, 100) if name == "align" else (12, 40)
        self.fixed = None
        self.calibration = out / "calibration.npz"
        self.ratings = []
        if self.calibration.exists():
            with np.load(self.calibration) as data:
                assert np.array_equal(data["indices"], list(CALIBRATION))
                self.ratings = list(data["scores"])
            self.freeze()

    def freeze(self):
        avg = np.mean(self.ratings, axis=0)
        self.fixed = tuple(map(int, np.unravel_index(avg.argmax(), avg.shape)))
        print("Fixed block/head (one-based):", self.fixed[0]+1, self.fixed[1]+1, avg.max())

    def begin(self, number, row):
        self.number, self.row = number, row
        self.count = 0
        self.cut = len(row["reference_text"])
        assert row["reference_text"].isascii() and row["target_text"].isascii()
        assert (number in CALIBRATION) == (self.fixed is None)

    def emit(self, step, block, weights, prefix, target):
        assert weights.shape == (12, prefix+target, self.cut+2+len(self.row["target_text"]))
        if not self.count:
            self.prefix = prefix
            shape = (self.depth, *weights.shape) if self.fixed is None else (32, *weights.shape[1:])
            self.data = weights.new_zeros(shape, dtype=torch.float32)
        assert self.prefix == prefix
        if self.fixed is None:
            assert (step, block) == divmod(self.count, self.depth)
            self.data[block].add_(weights)
        else:
            assert (step, block) == (self.count, self.fixed[0])
            self.data[step].copy_(weights[self.fixed[1]])
        self.count += 1

    def finish(self, original, replay, sha):
        x, sr = sf.read(original, dtype="int16")
        y, sr2 = sf.read(replay, dtype="int16")
        assert x.shape == y.shape and sr == sr2 == 16000
        delta = np.abs(x.astype(np.int32)-y)
        print(f"#{self.number:04} {self.row['id']} changed PCM samples {np.count_nonzero(delta)}, max {delta.max()}")
        if self.fixed is None:
            assert self.count == self.depth * 32
            self.ratings.append(scores(self.data.div_(32).cpu().numpy()))
            if len(self.ratings) == len(CALIBRATION):
                np.savez(self.calibration, indices=list(CALIBRATION), scores=self.ratings)
                self.freeze()
        else:
            assert self.count == 32
            weights = self.data.cpu().numpy()
            top, path, share = modal_path(weights)
            p, n = self.prefix, self.hz//5
            local = path[p-n:p+n] - self.cut
            print("  path", local.tolist())
            # Keep the unaggregated probabilities separately from the small voting record.
            np.save(self.out / f"{self.number:04}.npy", weights, allow_pickle=False)
            np.savez(self.out / f"{self.number:04}.npz", native=True, top=top.astype(np.int16), path=path,
                     share=share, prefix=p, hz=self.hz, cut=self.cut, block=self.fixed[0]+1,
                     head=self.fixed[1]+1, index=self.number, id=self.row["id"],
                     reference_id=self.row["reference_id"], ref=self.row["reference_text"],
                     target=self.row["target_text"], original=sha(original), replay=sha(replay),
                     max_pcm_diff=delta.max(), pcm_changes=np.count_nonzero(delta))
        del self.data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=RUN_NAMES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=96)
    parser.add_argument("--indices", type=Path, help="Optional file of one-based row indices")
    args = parser.parse_args()
    assert 1 <= args.start <= args.end < min(CALIBRATION)
    out = args.output.resolve() / args.model
    from common import OUTPUT, get_rows, sha
    from aligndit.model.cfm_vt import CFM_VT

    run = OUTPUT / RUN_NAMES[args.model] / "setting2"
    config = json.loads((run / "run_config.json").read_text())
    manifest, rows = get_rows("setting2")
    assert len(rows) == 1000 and sha(manifest) == config["manifest_sha256"]
    assert all("target_audio" not in r for r in rows)
    assert config["sampler"]["use_ema"] and config["sampler"]["steps"] == 32
    assert config["update"] == (100000 if args.model == "align" else 150500)
    assert not out.is_relative_to(OUTPUT.resolve())
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(0.25, device=0)
    reader = Readout(args.model, out)
    ids = [] if reader.fixed else list(CALIBRATION)
    requested = (list(map(int, args.indices.read_text().split())) if args.indices
                 else list(range(args.start, args.end+1)))
    assert len(set(requested)) == len(requested) and all(1 <= i < min(CALIBRATION) for i in requested)
    ids += [i for i in requested if not (out / f"{i:04}.npz").exists()]
    if not ids:
        return
    replay = out / f"replay-{os.getpid()}"
    assert not replay.exists()
    sys.path.insert(0, str(OUTPUT / "scripts"))
    if args.model == "align":
        import baseline as ev
        from baseline_frontend_batch2 import attach, FEATURES
        from align_probe import observe
        assert config["frontend_receipt_sha256"] == sha(FEATURES / "receipt.json")
        ev.OUTPUT = replay
        sys.argv = [sys.argv[0], "setting2"]
        infer = ev.main
    else:
        import eval_voxdub_v4 as ev
        from joint_probe import observe
        ev.UPDATE = 150500
        assert ev.CROSSDUB
        def attach(row):
            return row

        def infer():
            ev.infer(config["arm"], None, directory=replay)
    ev.get_rows = lambda setting: (manifest, [attach(rows[i-1]) for i in ids])
    sample, save_wave, record = CFM_VT.sample, ev.save_wave, ev.record_config
    queue = iter(ids)

    def capture(model, *a, **kw):
        i = next(queue)
        row = rows[i-1]
        reader.begin(i, row)
        assert kw["text"] == [row["reference_text"] + "  " + row["target_text"]]
        block = None if reader.fixed is None else reader.fixed[0]
        with observe(model, row, range(32), reader.emit, block=block):
            return sample(model, *a, **kw)

    def check_config(directory, fields):
        assert directory.resolve().is_relative_to(replay)
        record(directory, fields)
        actual = json.loads((directory / "run_config.json").read_text())
        assert all(config[k] == value for k, value in actual.items())

    def compare(path, wave, samples):
        relative = reader.row["id"] + ".wav"
        assert path.is_relative_to(replay) and str(path).endswith("/" + relative)
        save_wave(path, wave, samples)
        reader.finish(run / relative, path, sha)

    with patch.object(CFM_VT, "sample", capture), patch.object(ev, "save_wave", compare), \
            patch.object(ev, "record_config", check_config):
        infer()
    assert next(queue, None) is None
    print("Complete; peak MiB", torch.cuda.max_memory_reserved()/2**20)


if __name__ == "__main__":
    main()
