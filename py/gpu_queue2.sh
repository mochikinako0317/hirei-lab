#!/bin/bash
# waits for gpu_queue.sh, then fine-tunes scale-free rules with cut-and-repair training
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
until grep -q "queue done" ../results/gpu_queue.log; do sleep 60; done
./guard.sh ../results/ensemble_grid_g.out $PY ensemble.py grid_g.txt --regen 0.5 --iters 1500 --lr 5e-4 --snap 100
./guard.sh ../results/eval_G.log ./eval_list.sh 'G_*'
echo "queue2 done" >> ../results/gpu_queue.log
