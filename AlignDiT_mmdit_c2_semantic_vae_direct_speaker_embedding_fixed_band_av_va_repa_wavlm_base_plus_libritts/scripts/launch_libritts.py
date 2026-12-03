"""Keep a shared run directory locked for this Accelerate launcher's lifetime."""

import errno
import fcntl
from pathlib import Path
import subprocess
import sys


def main():
    output = Path(sys.argv.pop(1)).resolve()
    # POSIX record locks belong to the process and are never inherited by the
    # detached TensorBoard server or DDP workers. Both snapshots lock this inode.
    with (output / ".libritts-writer.posix-lock").open("a+b") as writer_lock:
        try:
            fcntl.lockf(writer_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise SystemExit(f"Another LibriTTS trainer already owns {output}") from exc
            raise
        try:
            subprocess.run(
                ["bash", Path(__file__).with_name("start_libritts_text_audio_tensorboard.sh"), output],
                check=True,
            )
            from accelerate.commands.launch import main as launch

            launch()
        finally:
            fcntl.lockf(writer_lock, fcntl.LOCK_UN)


if __name__ == "__main__":
    main()
