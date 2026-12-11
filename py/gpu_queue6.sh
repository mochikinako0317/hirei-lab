#!/bin/bash
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
until grep -q "queue5 done" ../results/gpu_queue.log; do sleep 60; done
./guard.sh ../results/ensemble_grid_l.out $PY ensemble.py grid_l.txt --regen 0.5 --nmin 24 --nmax 96 --iters 4000 --lr 1e-3
./guard.sh ../results/eval_L.log ./eval_list.sh 'L_*'
echo "queue6 done" >> ../results/gpu_queue.log
