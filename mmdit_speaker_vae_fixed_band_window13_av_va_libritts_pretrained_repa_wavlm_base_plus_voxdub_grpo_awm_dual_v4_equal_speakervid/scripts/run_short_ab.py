"""Launch the paired short-reference runs after pilot review, then evaluate the dev-selected EMAs.

Run via setsid with the project's interpreter. The mining process may already be running.
Use --attach-a [PID] to keep a running A trainer. B requires 1,600 model-unstable and 800 natural repeat cases.
"""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/grpo_awm"
LOG = ROOT / "logs"
MINED = RUNS / "mine_unstable"
HARD = RUNS / "cache_hard"
A = "cross_speaker_short"
B = A + "_hard"
QUOTA = 1600
CACHE_NAME = "voxdub_cross_speaker_short_v1"
PY = [sys.executable, "-u", "-B"]
EVAL = ["bash", "scripts/run_eval_voxdub_v4.sh"]


def read(path):
    return json.loads(path.read_bytes())


def launch(name, command, **env):
    with (LOG / f"{name}.log").open("ab") as handle:
        proc = subprocess.Popen(
            ["setsid", *command],
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env={**os.environ, **env},
            cwd=ROOT,
        )
    (LOG / f"{name}.pid").write_text(f"{proc.pid}\n")
    print(time.strftime("%F %T"), name, "PID", proc.pid, flush=True)
    return proc


def finish(proc):
    result = proc.wait()
    if result:
        raise RuntimeError(f"{proc.args} exited with code {result}")


def alive(name, arg):
    try:
        pid = int((LOG / f"{name}.pid").read_text())
        return arg.encode() in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (OSError, ValueError):
        return False


class AttachedA:
    """An existing trainer is not our child. Check its identity and require positive proof of completion."""

    def __init__(self, pid):
        self.run = RUNS / f"voxdub_150k_{A}"
        name = f"grpo_awm_voxdub_150k_{A}"
        self.log = LOG / f"{name}.log"
        self.pid = int((LOG / f"{name}.pid").read_text())
        if self.pid <= 0 or pid not in (0, self.pid):
            raise ValueError(f"Expected control trainer PID {self.pid}, received {pid}")
        self.args = f"A trainer PID {self.pid}"
        self.returncode = None
        if self.poll():
            raise RuntimeError(f"Could not attach to {self.args}")
        print("Using existing", self.args, flush=True)

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        try:
            argv = Path(f"/proc/{self.pid}/cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError):
            argv = []
        if argv and argv[0]:
            if b"aligndit.rl.train_awm" not in argv or os.fsencode(self.run) not in argv:
                raise RuntimeError(f"Wrong process at {self.args}")
            return None
        # Only the original parent can reap the trainer. A checkpoint alone predates the final dev pass.
        final = self.run / "dev/step_001000.json"
        ckpts = [self.run / f"checkpoints/model_{step}.pt" for step in (150250, 150500, 150750, 151000)]
        completed = (
            self.log.is_file()
            and "Completed VoxDub AWM at update 151000" in self.log.read_text().splitlines()
            and all(path.is_file() and path.stat().st_size for path in ckpts)
            and final.is_file()
            and read(final).get("rl_step") == 1000
        )
        self.returncode = 0 if completed else 1
        return self.returncode

    def wait(self):
        while self.poll() is None:
            time.sleep(10)
        return self.returncode


def start_arm(arm):
    which = "voxdub_150k_" + arm
    opts = ["--output", str(RUNS / which), "--keep-eval-weights", "--weights", "2", "1", "1", "1"]
    if arm == B:
        opts += ["--cache-root", str(HARD)]
    return launch(
        "grpo_awm_" + which,
        ["bash", "scripts/run_grpo_awm.sh", *opts],
        CUDA_VISIBLE_DEVICES="0,1" if arm == A else "1,0",
    )


def verify_loss(arm, proc):
    name = f"voxdub_150k_{arm}/events"
    for _ in range(240):
        if proc.poll() is not None and proc.returncode:
            raise RuntimeError(f"Check {name} training log, exit {proc.returncode}")
        try:
            service = read(LOG / "tensorboard_voxdub_awm.json")
            with urllib.request.urlopen(service["local_url"] + "data/plugin/scalars/tags", timeout=5) as resp:
                tags = json.load(resp).get(name, {})
            if all("loss/" + k in tags for k in ("total", "policy", "fm", "reference_velocity")):
                print("TensorBoard verified", name, service, flush=True)
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(5)
    raise RuntimeError("No complete TensorBoard losses for " + name)


def mining_ready():
    path = MINED / "summary.json"
    if not path.exists():
        return False
    status = read(path)
    return (
        status.get("finished") is True
        and status.get("quota") == status.get("selected") == QUOTA
        and status.get("shortfall", 0) == 0
    )


def ensure_repeat_gt():
    if not (HARD / "repeat_gt.json").exists():
        while alive("repeat_gt", "scripts/probe_hard_pairs.py"):
            time.sleep(10)
        if not (HARD / "repeat_gt.json").exists():
            finish(
                launch(
                    "repeat_gt",
                    [*PY, "scripts/probe_hard_pairs.py", "gt-repeat", "--output", str(HARD)],
                    CUDA_VISIBLE_DEVICES="0",
                )
            )
    if len(read(HARD / "repeat_gt.json")) != 1359:
        raise ValueError("Incomplete GT check")


def miner_oom(log, start):
    if not log.is_file():
        return False
    with log.open("rb") as handle:
        handle.seek(max(start, log.stat().st_size - 65536))
        tail = handle.read().lower()
    return any(msg in tail for msg in (b"out of memory", b"cuda_error_out_of_memory", b"cublas_status_alloc_failed"))


def run_miner(workers):
    command = [*PY, "scripts/mine_unstable.py", "--quota", str(QUOTA), "--workers", str(workers), "--verify-batch"]
    log = LOG / "mine_unstable.log"
    start = log.stat().st_size if log.is_file() else 0
    print(f"Starting {workers} mining worker(s), target {QUOTA} unstable pairs", flush=True)
    miner = launch("mine_unstable", command, CUDA_VISIBLE_DEVICES="0,1" if workers == 2 else "1")
    if not miner.wait():
        return True
    if not miner_oom(log, start):
        raise RuntimeError("Mining failed, see logs/mine_unstable.log")
    return False


def ensure_mining(first):
    log = LOG / "mine_unstable.log"
    start = log.stat().st_size if log.is_file() else 0
    waited = False
    while alive("mine_unstable", "scripts/mine_unstable.py"):
        waited = True
        time.sleep(20)
    if mining_ready():
        return
    if (waited and miner_oom(log, start)) or not run_miner(2):
        print("Mining ran out of memory. Resuming on GPU 1 alongside A.", flush=True)
        if not run_miner(1):
            print("Waiting for A to release GPU memory before one final mining retry.", flush=True)
            finish(first)
            if not run_miner(1):
                raise RuntimeError("Mining ran out of memory on GPU 1 after A completed")
    if not mining_ready():
        raise RuntimeError(f"Need exactly {QUOTA} verified unstable pairs before building B")


def ensure_monitor():
    if not alive("short_ab_memory", "scripts/monitor_grpo_awm.py"):
        launch("short_ab_memory", [*PY, "scripts/monitor_grpo_awm.py"])


def main(attach_a=None):
    pilot = read(RUNS / "pilot_hard_train_v1/summary.json")
    if any(pilot[k]["n"] != 64 for k in ("ordinary", "repeat")):
        raise ValueError("Expected a completed 64+64 pilot")
    first = start_arm(A) if attach_a is None else AttachedA(attach_a)
    verify_loss(A, first)
    ensure_monitor()
    ensure_repeat_gt()
    ensure_mining(first)
    finish(launch("short_ab_build", [*PY, "scripts/build_hard_pairs.py", "--selected", str(MINED / "selected.jsonl")]))
    hard = read(HARD / CACHE_NAME / "summary.json")["hard_mining"]
    counts = hard["counts"]
    if (
        set(counts) - {"ordinary", "repeat", "repeat_bigram", "unstable"}
        or any(type(v) is not int or v < 0 for v in counts.values())
        or counts.get("ordinary") != 5600
        or counts.get("unstable") != QUOTA
        or counts.get("repeat", 0) + counts.get("repeat_bigram", 0) != 800
        or hard.get("shortfall", 0) != 0
    ):
        raise RuntimeError("Refusing to start B without 5,600 ordinary, 800 natural repeat and 1,600 unstable pairs")
    second = start_arm(B)
    verify_loss(B, second)
    ensure_monitor()
    finish(first)
    finish(second)
    finish(launch("short_ab_select", [*EVAL, "select"], VOXDUB_AB_BEST="1"))
    jobs = [
        launch("short_ab_eval_" + arm, [*EVAL, arm, str(gpu)], VOXDUB_AB_BEST="1") for gpu, arm in enumerate((A, B))
    ]
    for job in jobs:
        finish(job)
    finish(launch("short_ab_results", [*EVAL, "summary"], VOXDUB_AB_BEST="1"))
    print("VoxDub v4 Setting 2 comparison completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--attach-a",
        nargs="?",
        const=0,
        type=int,
        metavar="PID",
        help="Reuse the original run A from its PID file, optionally checking the exact PID",
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    LOG.mkdir(exist_ok=True)
    prefix = Path(sys.executable).parent
    libs = prefix.parent / "lib/python3.10/site-packages/nvidia"
    os.environ.update(
        PYTHONPATH=str(ROOT / "src"),
        PATH=f"{prefix}:" + os.environ["PATH"],
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        LD_LIBRARY_PATH=f"{libs}/cublas/lib:{libs}/cudnn/lib:" + os.environ.get("LD_LIBRARY_PATH", ""),
    )
    with (LOG / "short_ab.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.attach_a)
