#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/env.sh"
cd "$project_root"
python_bin="${PYTHON_BIN:-${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python}"
if [[ $# != 1 ]]; then
    echo "Usage: $0 <LibriTTS checkpoint/run directory>" >&2
    exit 2
fi
run_dir="$(realpath -m "$1")"
event_dir="$run_dir/tensorboard"
logdir="$(realpath -m "${TENSORBOARD_LOGDIR:-$event_dir}")"
if [[ "$event_dir/" != "$logdir/"* && "$logdir" != / ]]; then
    echo "TENSORBOARD_LOGDIR must include the event directory $event_dir" >&2
    exit 2
fi
logs="$run_dir/logs"
mkdir -p "$event_dir" "$logs"
report="$logs/tensorboard_$(hostname).json"
# Reuse only the exact live service previously started for this snapshot.
# This lets preparation expose the port before training creates event files.
existing_service="$("$python_bin" - "$report" "$logdir" <<'PY'
import json, os, sys, urllib.request
from pathlib import Path
try:
    state = json.loads(Path(sys.argv[1]).read_text())
    pid, port = int(state['pid']), int(state['port'])
    if pid <= 0 or Path(state['logdir']).resolve() != Path(sys.argv[2]).resolve():
        raise ValueError('different service')
    if os.environ.get('TENSORBOARD_PORT') and int(os.environ['TENSORBOARD_PORT']) != port:
        raise ValueError('different requested port')
    argv = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
    if 'tensorboard.main' not in argv or argv[argv.index('--logdir') + 1] != sys.argv[2]:
        raise ValueError('PID no longer belongs to this TensorBoard')
    if int(argv[argv.index('--port') + 1]) != port:
        raise ValueError('different listener')
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=2) as response:
        if response.status != 200:
            raise ValueError('unhealthy listener')
    print(json.dumps(state, ensure_ascii=False))
except (OSError, ValueError, KeyError, IndexError):
    pass
PY
)"
if [[ -n "$existing_service" ]]; then
    printf 'Reusing LibriTTS TensorBoard: %s\n' "$existing_service"
    exit 0
fi
# A requested port must be free; otherwise select the first free port >=6040.
port="$("$python_bin" - <<'PY'
import os, socket
requested = os.environ.get('TENSORBOARD_PORT')
ports = [int(requested)] if requested else range(6040, 6140)
for port in ports:
    with socket.socket() as sock:
        try:
            sock.bind(('0.0.0.0', port))
        except OSError:
            continue
        print(port)
        break
else:
    raise SystemExit('No free TensorBoard port; set TENSORBOARD_PORT to a free port')
PY
)"
setsid "$python_bin" -u -m tensorboard.main \
    --logdir "$logdir" --host 0.0.0.0 --port "$port" \
    > "$logs/tensorboard_${port}.log" 2>&1 < /dev/null &
tb_pid=$!
"$python_bin" - "$tb_pid" "$port" "$logdir" "$report" <<'PY'
import json, os, sys, time, urllib.request
from pathlib import Path
pid, port, logdir, report = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
url = f'http://127.0.0.1:{port}/'
for _ in range(60):
    os.kill(pid, 0)
    try:
        with urllib.request.urlopen(url, timeout=1) as response:
            if response.status == 200:
                break
    except OSError:
        time.sleep(0.5)
else:
    raise SystemExit(f'TensorBoard HTTP startup failed; inspect the TensorBoard log for port {port}')
state = {'pid': pid, 'port': port, 'logdir': logdir, 'local_url': url}
report.write_text(json.dumps(state, indent=2) + '\n')
print(json.dumps(state, ensure_ascii=False))
print(f'打开底部“端口”页签，找到 {port}，点击该行的“转发地址”链接。')
PY
