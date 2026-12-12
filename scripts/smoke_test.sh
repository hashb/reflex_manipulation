#!/usr/bin/env bash
# End-to-end check on a new machine (GPU box, Mac, CPU): data -> train -> streaming eval -> async runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/smoke}
python -m pytest -q tests
python scripts/collect_sim.py --out "$OUT/data" --episodes 24 --workers 2
python -m reflex.train --data "$OUT/data" --out "$OUT/model" --steps 60 --batch 4 --log-every 20 --save-every 60
python scripts/eval_sim.py --ckpt "$OUT/model/last.pt" --episodes 2 --delay 3
python scripts/run_ur5e.py --ckpt "$OUT/model/last.pt" --backend sim --duration 3
echo "smoke test OK (an untrained model is expected to fail the task; this only checks the plumbing)"
