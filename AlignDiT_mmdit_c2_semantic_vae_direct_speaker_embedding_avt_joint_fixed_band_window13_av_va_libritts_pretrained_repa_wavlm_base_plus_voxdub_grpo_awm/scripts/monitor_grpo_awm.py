"""Record per-GPU memory while either short-prompt AWM policy is running."""

import csv
import fcntl
import time
from pathlib import Path

import pynvml as nv
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


PROJECT = Path(__file__).resolve().parents[1]
LOGS = PROJECT / "logs"
MIB = 1024**2
INTERVAL = 2


def active(arm):
    try:
        pid = int((LOGS / f"grpo_awm_voxdub_150k_{arm}.pid").read_text())
        return b"aligndit.rl.train_awm" in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (OSError, ValueError):
        return False


def monitor(log, writer):
    rows = csv.writer(log)
    if log.tell() == 0:
        rows.writerow(["unix_seconds", "gpu", "used_mib", "free_mib", "util_pct", "cross_short_alive", "hard_alive"])
    devices = [nv.nvmlDeviceGetHandleByIndex(index) for index in (0, 1)]
    previous = None
    low_memory = set()
    peaks = [0.0, 0.0]
    minimum = [float("inf"), float("inf")]
    while True:
        baseline, hard = active("cross_speaker_short"), active("cross_speaker_short_hard")
        running = baseline or hard
        now = int(time.time())
        if (baseline, hard) != previous:
            print(f"{now} Cross Speaker Short A={baseline} B={hard}", flush=True)
            previous = (baseline, hard)
        if not running:
            return
        values = []
        for index, device in enumerate(devices):
            mem = nv.nvmlDeviceGetMemoryInfo(device, version=nv.nvmlMemory_v2)
            used, free = round(mem.used / MIB, 1), round(mem.free / MIB, 1)
            util = nv.nvmlDeviceGetUtilizationRates(device).gpu
            peaks[index] = max(peaks[index], used)
            minimum[index] = min(minimum[index], free)
            rows.writerow([now, index, used, free, util, int(baseline), int(hard)])
            metrics = {
                "used_mib": used,
                "free_mib": free,
                "peak_mib": peaks[index],
                "min_free_mib": minimum[index],
                "util_pct": util,
            }
            for name, value in metrics.items():
                values.append(Summary.Value(tag=f"gpu_{index}/{name}", simple_value=value))
            if free < 2048 and index not in low_memory:
                low_memory.add(index)
                print(f"{now} GPU {index} low memory, {free} MiB free", flush=True)
            elif free >= 2048 and index in low_memory:
                low_memory.remove(index)
                print(f"{now} GPU {index} recovered, {free} MiB free", flush=True)
        log.flush()
        writer.add_event(Event(wall_time=time.time(), step=now, summary=Summary(value=values)))
        time.sleep(INTERVAL)


def main():
    LOGS.mkdir(exist_ok=True)
    with (LOGS / "grpo_awm_cross_short_ab_gpu_memory.csv").open("a", newline="") as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        nv.nvmlInit()
        try:
            writer = EventFileWriter(str(PROJECT / "runs/grpo_awm/cross_short_gpu_memory"), flush_secs=5)
            try:
                monitor(log, writer)
            finally:
                writer.close()
        finally:
            nv.nvmlShutdown()


if __name__ == "__main__":
    main()
