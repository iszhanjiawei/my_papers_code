"""Launch the paired short-reference runs after pilot review, then evaluate the dev-selected EMAs.

Run via setsid with the project's interpreter. The mining process may already be running.
A uses the original 8k pairs, B is launched only once train-only mining and GT screening finish.
"""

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


def start_arm(arm):
    which = "voxdub_150k_" + arm
    opts = ["--output", str(RUNS / which), "--keep-eval-weights"]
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


def main():
    pilot = read(RUNS / "pilot_hard_train_v1/summary.json")
    if any(pilot[k]["n"] != 64 for k in ("ordinary", "repeat")):
        raise ValueError("Expected a completed 64+64 pilot")
    first = start_arm(A)
    verify_loss(A, first)
    monitor = launch("short_ab_memory", [*PY, "scripts/monitor_grpo_awm.py"])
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
    while alive("mine_unstable", "scripts/mine_unstable.py"):
        time.sleep(20)
    if not read(MINED / "summary.json")["finished"]:
        # Resume a preempted search. If a GPU is short on memory, retry alone after the control run.
        miner = launch("mine_unstable", [*PY, "scripts/mine_unstable.py", "--verify-batch"], CUDA_VISIBLE_DEVICES="1")
        if miner.wait():
            if "out of memory" not in (LOG / "mine_unstable.log").read_text()[-4000:].lower():
                raise RuntimeError("Mining failed, see logs/mine_unstable.log")
            finish(first)
            finish(
                launch("mine_unstable", [*PY, "scripts/mine_unstable.py", "--verify-batch"], CUDA_VISIBLE_DEVICES="1")
            )
    finish(launch("short_ab_build", [*PY, "scripts/build_hard_pairs.py", "--selected", str(MINED / "selected.jsonl")]))
    second = start_arm(B)
    verify_loss(B, second)
    if monitor.poll() is not None:
        launch("short_ab_memory", [*PY, "scripts/monitor_grpo_awm.py"])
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
        main()
