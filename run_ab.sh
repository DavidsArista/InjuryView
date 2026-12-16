#!/usr/bin/env bash
# A/B: baseline-v0 vs perf-retries-concurrency-judge-diff on the wide sideline clip.
# Usage: ./run_ab.sh [path/to/clip.mov]
set -euo pipefail
cd ~/InjuryView
set -a; source .env; set +a

CLIP="${1:-$(ls ~/Desktop/caleb_injury/*2.59.58*.mov 2>/dev/null | head -1 || true)}"
if [ -z "$CLIP" ] || [ ! -f "$CLIP" ]; then
  echo "ERROR: clip not found. Restore 'Screen Recording 2026-09-23 at 2.59.58 PM.mov'"
  echo "       to ~/Desktop/caleb_injury/ or pass its path: ./run_ab.sh /path/to/clip.mov"
  exit 1
fi
echo "Using clip: $CLIP"

git fetch -q origin
[ -d ../iv-baseline ] || git worktree add -f ../iv-baseline origin/baseline-v0
[ -d ../iv-pr ]       || git worktree add -f ../iv-pr perf-retries-concurrency-judge-diff

for v in baseline pr; do
  echo "=== $v ==="
  (cd ../iv-$v && PYTHONPATH=src "$HOME/InjuryView/.venv/bin/python" -m injury_analysis analyze \
     --video "$CLIP" --output ~/InjuryView/runs/ab-$v \
     --focus-start 5.2 --focus-end 8.8 --max-frames 90 \
     --subject "QB, 18, Brown Jersey with White pants")
done
echo "DONE"
