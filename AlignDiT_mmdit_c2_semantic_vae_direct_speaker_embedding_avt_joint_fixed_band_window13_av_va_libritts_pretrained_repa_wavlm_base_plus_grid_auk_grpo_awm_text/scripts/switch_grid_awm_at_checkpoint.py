"""Switch an active GRID AWM run to two rollout workers at a published recovery step."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import time
import zipfile


PROJECT = Path(__file__).resolve().parents[1]
MODULE = "aligndit.rl.train_awm"


def read_json(path):
    return json.loads(path.read_text())


def atomic_text(path, text):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(text)
    os.replace(temp, path)


def identity(pid, run):
    proc = Path(f"/proc/{pid}")
    # The comm field is in parentheses and can contain whitespace.
    fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    if int(fields[2]) != pid or int(fields[3]) != pid or pid == os.getpgrp():
        raise RuntimeError("Expected a dedicated trainer session and process group")
    if (proc / "cwd").resolve(strict=True) != PROJECT:
        raise RuntimeError("Trainer belongs to another project")
    cmd = os.fsdecode((proc / "cmdline").read_bytes()).strip("\0").split("\0")
    if "-m" not in cmd or cmd[cmd.index("-m") + 1:][:1] != [MODULE]:
        raise RuntimeError("PID is not the online AWM trainer")
    args = cmd[cmd.index("-m") + 2:]
    # An explicit output after the launcher's default takes precedence in argparse.
    outputs = []
    for i, arg in enumerate(args):
        if arg == "--output" and i + 1 < len(args):
            outputs.append(args[i + 1])
        elif arg.startswith("--output="):
            outputs.append(arg.split("=", 1)[1])
    if not outputs or (PROJECT / outputs[-1]).resolve(strict=True) != run:
        raise RuntimeError("Trainer is writing another run")
    return fields[19], args  # kernel start ticks and the original training arguments


def check_boundary(run, step, config):
    marker = run / "latest.json"
    latest = read_json(marker)
    if latest["rl_step"] != step:
        raise RuntimeError(f"Requested checkpoint {step} is no longer current")
    # A short window excludes an optimizer update whose step JSON is still being written.
    if time.time() - marker.stat().st_mtime > 5:
        raise RuntimeError("Checkpoint was published earlier; select the next checkpoint")
    train = run / "train"
    if not (train / f"step_{step:06d}.json").is_file() or any(train.glob(f"step_{step+1:06d}.json*")):
        raise RuntimeError("Training already advanced or the completed step is missing")
    ckpts = (run / "checkpoints").resolve(strict=True)
    target = (run / latest["checkpoint"]).resolve(strict=True)
    names = {f"model_{config['base_update']+step}.pt",
             f"recovery_{(step // config['recovery_every']) % 2}.pt"}
    if target.name not in names or target.parent != ckpts or not zipfile.is_zipfile(target):
        raise RuntimeError("Expected the completed atomic torch checkpoint for this step")
    return target


def wait_for_release(lock):
    deadline = time.monotonic() + 60
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise RuntimeError("Previous trainer did not release its run lock")
            time.sleep(0.1)
        else:
            fcntl.flock(lock, fcntl.LOCK_UN)
            return


def switch(run, pid, step):
    config = read_json(run / "run_config.json")
    if (Path(config["output"]).resolve() != run or step <= 0 or step >= config["steps"]
            or step % 25 or step % config["recovery_every"]):
        raise ValueError("Choose an intermediate recovery step that is a multiple of 25")
    previous = identity(pid, run)
    launcher = PROJECT / "scripts/run_grid_auk_text_awm.sh"
    if not launcher.is_file() or not os.access(launcher, os.X_OK):
        raise RuntimeError("New launcher is missing or is not executable")
    logs = PROJECT / "logs"
    pidfile = logs / f"{run.name}.pid"
    logfile = (Path(f"/proc/{pid}/fd/1")).resolve(strict=True)
    if logfile.parent != logs or not stat.S_ISREG(logfile.stat().st_mode):
        raise RuntimeError("Cannot identify the original training log")
    if int(pidfile.read_text().strip()) != pid:
        raise RuntimeError("Recorded training PID differs")
    command = [str(launcher), *previous[1], "--rollout-policy-device", "cuda:2",
               "--rollout-reward-device", "cuda:3"]
    lock_path = run / ".run.lock"
    marker = run / "latest.json"
    with lock_path.open("r+b") as lock, logfile.open("ab", buffering=0) as log:
        print(f"Waiting for trainer {pid} to publish RL step {step}", flush=True)
        while True:
            if identity(pid, run) != previous:
                raise RuntimeError("Trainer identity changed while waiting")
            current = read_json(marker)["rl_step"] if marker.exists() else 0
            if current >= step:
                break
            time.sleep(0.25)
        ckpt = check_boundary(run, step, config)
        stopped = False
        try:
            if identity(pid, run) != previous:
                raise RuntimeError("Original trainer changed before handoff")
            stopped = True
            os.killpg(pid, signal.SIGSTOP)
            # The leader may be in a syscall briefly when the stop is requested.
            deadline = time.monotonic() + 3
            while True:
                states = [p.read_text().rsplit(")", 1)[1].split()[0]
                          for p in Path(f"/proc/{pid}/task").glob("*/stat")]
                if states and all(state in ("T", "t") for state in states):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("Could not confirm that all trainer threads are paused")
                time.sleep(0.02)
            if identity(pid, run) != previous or check_boundary(run, step, config) != ckpt:
                raise RuntimeError("Handoff checkpoint changed")
            os.killpg(pid, signal.SIGTERM)
        finally:
            if stopped:
                # SIGCONT also delivers the pending SIGTERM after successful validation.
                try:
                    os.killpg(pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass
        wait_for_release(lock)
        log.write(f"\nSwitching from PID {pid} at saved RL step {step} to two rollout workers.\n".encode())
        new = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        atomic_text(pidfile, f"{new.pid}\n")
        record = {"step": step, "old_pid": pid, "new_pid": new.pid, "checkpoint": str(ckpt),
                  "log": str(logfile), "command": command, "started_unix": time.time()}
        atomic_text(run / f"parallel_handoff_{step:06d}.json", json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--pid", required=True, type=int)
    p.add_argument("--step", required=True, type=int)
    args = p.parse_args()
    if args.pid <= 1:
        p.error("Expected an existing trainer PID")
    run = args.run.resolve(strict=True)
    def cancel(signum, frame):
        raise KeyboardInterrupt(f"Handoff cancelled by signal {signum}")
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGHUP, cancel)
    with (run / ".parallel_handoff.lock").open("a") as control:
        fcntl.flock(control, fcntl.LOCK_EX | fcntl.LOCK_NB)
        switch(run, args.pid, args.step)


if __name__ == "__main__":
    main()
