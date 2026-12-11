#!/bin/bash
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
until grep -q "queue3 done" ../results/gpu_queue.log; do sleep 60; done
./guard.sh ../results/ensemble_grid_e4.out $PY ensemble.py grid_e4.txt --nmin 24 --nmax 96 --iters 4000 --lr 1e-3
./guard.sh ../results/eval_E4.log ./eval_list.sh 'E4_*'
echo "queue4 done" >> ../results/gpu_queue.log
