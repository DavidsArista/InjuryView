#!/usr/bin/env bash
# Live second-look test on the front/back clips, with the same settings as runs/front-back-live.
# Usage: ./run_second_look_test.sh [number_of_runs]   (default 1; each run makes about 6 model calls)
set -euo pipefail
cd "$(dirname "$0")"
RUNS="${1:-1}"
PY=".venv/bin/python"
[ -x "$PY" ] || { echo "ERROR: $PY not found. Create the venv first (see README)."; exit 1; }
STAMP="$(date +%Y%m%d-%H%M)"
for i in $(seq 1 "$RUNS"); do
  OUT="runs/second-look-$STAMP-$i"
  echo "=== run $i of $RUNS -> $OUT ==="
  PYTHONPATH=src "$PY" -m injury_analysis analyze \
    --video data/raw/backview.mov --label back --clip-window 0-11.45 \
    --video data/raw/fornt.mov --label front --clip-window 0-2.92 \
    --broad-fps 4 --focused-fps 8 --max-frames 125 --stage-images all \
    --subject "Quarterback wearing number 8, white jersey and purple pants" \
    --second-look --output "$OUT"
done
echo "DONE: runs/second-look-$STAMP-*"
