#!/usr/bin/env bash
# Train Reflex on a Lightning AI Studio GPU. Run it inside the Studio (over `lightning studio ssh`
# or plain ssh), from any folder: it clones the repo, unpacks the data and trains. Outputs land in
# the Studio's persistent home folder. (Files a `lightning job run --image ...` job writes are not
# kept after it ends, so use a Studio.)
#
#   # on your machine: upload the episodes once
#   tar -cf sim_pick.tar -C data sim_pick
#   lightning cp sim_pick.tar lit:///uploads/reflex/sim_pick.tar
#   # GCP is about half the price of AWS for an L4 on Lightning
#   lightning studio create --name reflex-train --cloud gcp-lightning-public-prod
#   lightning studio start reflex-train && lightning studio switch-machine reflex-train L4
#   # in the Studio
#   STEPS=8000 BATCH=32 bash lightning_train.sh   # non-interactive ssh: put the Studio's conda python on PATH first
#   # afterwards: lightning studio stop reflex-train
#
set -euo pipefail

REPO=${REPO:-https://github.com/hashb/reflex_manipulation}
REF=${REF:-main}
DATA_TAR=${DATA_TAR:-/teamspace/uploads/reflex/sim_pick.tar}
RUN=${RUN:-sim_tiny_gpu}
OUT_DIR=${OUT_DIR:-$HOME/reflex_runs/$RUN}
PRESET=${PRESET:-tiny}
STEPS=${STEPS:-15000}
BATCH=${BATCH:-32}
EXTRA=${EXTRA:-}

nvidia-smi -L || true
WORK=${WORK:-$HOME/reflex_work}
mkdir -p "$WORK" && cd "$WORK"
if [ -d repo/.git ]; then
  git -C repo fetch -q origin "$REF" && git -C repo checkout -q FETCH_HEAD
elif command -v git >/dev/null; then
  git clone --depth 1 --branch "$REF" "$REPO" repo
else
  mkdir repo && python -c "import sys,urllib.request;sys.stdout.buffer.write(urllib.request.urlopen(sys.argv[1]).read())" \
    "$REPO/archive/$REF.tar.gz" | tar -xz --strip-components=1 -C repo
fi
cd repo
# torch with CUDA comes with the Studio; training needs only numpy on top (no MuJoCo).
pip install -q --no-deps -e . && pip install -q "numpy>=1.24"

mkdir -p data "$OUT_DIR"
tar -xf "$DATA_TAR" -C data 2>/dev/null
find data -name '._*' -delete   # macOS tar adds AppleDouble files
DATA=${DATA:-data/$(basename "$DATA_TAR" .tar)}   # the tar holds one top-level folder named like the tar

python -m reflex.train --data "$DATA" --out "$OUT_DIR" --preset "$PRESET" --steps "$STEPS" --batch "$BATCH" \
  --device cuda --compile --log-every 250 --save-every 2500 $EXTRA 2>&1 | tee "$OUT_DIR/train.log"
echo "checkpoints: $OUT_DIR/best.pt (lowest held-out loss), $OUT_DIR/last.pt"
