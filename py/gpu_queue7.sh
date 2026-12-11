#!/bin/bash
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
./guard.sh ../results/ensemble_grid_n.out $PY ensemble.py grid_n.txt --regen 0.5 --nmin 12 --nmax 128 --logsize --ramp 0.5 --iters 3000 --lr 1e-3 --snap 250
./guard.sh ../results/eval_N.log ./eval_list.sh 'N_*'
echo "queue7 done" >> ../results/gpu_queue.log
