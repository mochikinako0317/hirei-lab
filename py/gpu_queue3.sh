#!/bin/bash
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
until grep -q "queue2 done" ../results/gpu_queue.log; do sleep 60; done
./guard.sh ../results/ensemble_grid_h.out $PY ensemble.py grid_h.txt --regen 0.5
./guard.sh ../results/eval_H.log ./eval_list.sh 'H_*'
echo "queue3 done" >> ../results/gpu_queue.log
