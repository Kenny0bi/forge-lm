#!/bin/sh
# The scaling study: five model sizes, two fixed wall-clock compute budgets.
# Runs sequentially; each run logs JSONL to checkpoints/ and saves a sample.
cd "$(dirname "$0")/.."
PY=./.venv/bin/python

for size in xs s m l xl; do
  echo "=== budget20 $size ==="
  $PY forge/train.py --size $size --minutes 20 --tag budget20
done

for size in xs s m l xl; do
  echo "=== budget60 $size ==="
  $PY forge/train.py --size $size --minutes 60 --tag budget60
done

echo "ladder complete"
