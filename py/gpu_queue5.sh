#!/bin/bash
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
until grep -q "queue4 done" ../results/gpu_queue.log; do sleep 60; done
./guard.sh ../results/ensemble_grid_g2.out $PY ensemble.py grid_g2.txt --regen 0.5 --iters 1500 --lr 5e-4 --snap 100 --mix 96:192:0.25
./guard.sh ../results/eval_G2.log ./eval_list.sh 'G2_*' &
./guard.sh ../results/ensemble_grid_k.out $PY ensemble.py grid_k.txt --regen 0.5 --mix 96:192:0.25
wait
./guard.sh ../results/eval_K.log ./eval_list.sh 'K_*'
echo "queue5 done" >> ../results/gpu_queue.log
