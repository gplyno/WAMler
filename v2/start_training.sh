#!/usr/bin/env bash
# Relaunch WAMler v2 training for the full run.
#
# Run this on the HOST terminal (outside the OpenCode/Flatpak sandbox):
#   ./v2/start_training.sh
#
# The script kills any previous train.py, resumes from the newest checkpoint
# and appends to logs/train.log. Safe to re-run at any time.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-/home/gplyno/Documents/WAMler/.venv_permanent/bin/python}"
mkdir -p logs checkpoints

pkill -f "[t]rain.py --steps" 2>/dev/null || true
sleep 1

setsid env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY" -u train.py \
  --steps "${STEPS:-60000}" \
  --batch-size "${BATCH:-24}" \
  --grad-accum 1 \
  --seq-len 1024 \
  --grad-checkpoint \
  --lr 4e-4 --min-lr 4e-5 --warmup 500 \
  --log-every 10 --val-every 500 \
  --save-every 300 --full-save-every 3000 \
  --stop-after-minutes "${MINUTES:-0}" \
  --resume "${RESUME:-auto}" \
  --out-dir checkpoints --data-dir data --tokenizer tokenizer/tokenizer.json \
  >> logs/train.log 2>&1 < /dev/null &

echo "training started (pid $!), log: $(pwd)/logs/train.log"
sleep 5
tail -n 8 logs/train.log
