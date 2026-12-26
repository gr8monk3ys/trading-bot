set -euo pipefail
cd "$(dirname "$0")"; git fetch -q origin main; git worktree add -q /tmp/before origin/main
python3 -m venv /tmp/v; /tmp/v/bin/pip install -q fastapi uvicorn jinja2 python-dotenv
here=$PWD; for s in 8001:/tmp/before 8002:"$PWD/.." 8003:"$PWD/.."; do (nohup /tmp/v/bin/python "$here/sample.py" "$(realpath "${s#*:}")" "${s%%:*}" >/tmp/${s%%:*}.log 2>&1 &); done
sleep 6; cat /tmp/800*.log
export TOKEN=sample WAIT=2500
MODES=dark node shoot.mjs http://localhost:8001 out before=/
AXE=1 node shoot.mjs http://localhost:8002 out after=/
node shoot.mjs http://localhost:8003 out empty=/
