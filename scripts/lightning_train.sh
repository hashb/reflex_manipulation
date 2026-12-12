#!/usr/bin/env bash
# Train Reflex on a Lightning AI GPU job, from a CUDA PyTorch image.
#
# From your machine (after `lightning login`):
#   tar -cf sim_pick.tar -C data sim_pick
#   lightning cp sim_pick.tar lit:///uploads/reflex/sim_pick.tar
#   lightning job run reflex-train-1 \
#     "python -c \"import urllib.request as u;print(u.urlopen('https://raw.githubusercontent.com/hashb/reflex_manipulation/main/scripts/lightning_train.sh').read().decode())\" | bash" \
#     --image pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime --machine L4 --max-run-attempts 1 \
#     -e STEPS=15000 -e BATCH=32
#
# Outputs (checkpoint, log.jsonl, train.log) land in $OUT_DIR on the teamspace drive;
# fetch them with `lightning cp -r lit:///<path> runs/`.
set -euo pipefail

REPO=${REPO:-https://github.com/hashb/reflex_manipulation}
REF=${REF:-main}
DATA_TAR=${DATA_TAR:-/teamspace/uploads/reflex/sim_pick.tar}
RUN=${RUN:-sim_tiny_gpu}
OUT_DIR=${OUT_DIR:-/teamspace/jobs/${LIGHTNING_JOB_NAME:-$RUN}/artifacts}
PRESET=${PRESET:-tiny}
STEPS=${STEPS:-15000}
BATCH=${BATCH:-32}
EXTRA=${EXTRA:-}

nvidia-smi -L || true
WORK=$(mktemp -d)
cd "$WORK"
if command -v git >/dev/null; then
  git clone --depth 1 --branch "$REF" "$REPO" repo
else
  mkdir repo && python -c "import sys,urllib.request;sys.stdout.buffer.write(urllib.request.urlopen(sys.argv[1]).read())" \
    "$REPO/archive/$REF.tar.gz" | tar -xz --strip-components=1 -C repo
fi
cd repo
# torch is already in the image; training needs only numpy on top (no MuJoCo).
pip install -q --no-deps -e . && pip install -q "numpy>=1.24"

mkdir -p data "$OUT_DIR"
tar -xf "$DATA_TAR" -C data
DATA=${DATA:-data/$(basename "$DATA_TAR" .tar)}   # the tar holds one top-level folder named like the tar

python -m reflex.train --data "$DATA" --out "$OUT_DIR" --preset "$PRESET" --steps "$STEPS" --batch "$BATCH" \
  --device cuda --log-every 250 --save-every 2500 $EXTRA 2>&1 | tee "$OUT_DIR/train.log"
echo "checkpoint: $OUT_DIR/last.pt"
