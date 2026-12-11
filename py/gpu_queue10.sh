#!/bin/bash
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
./guard.sh ../results/ensemble_grid_r2.out $PY ensemble.py grid_r2.txt --channels 8 --quant 3 --qramp 0.6 --regen 0.5 --nmin 12 --nmax 128 --logsize --ramp 0.5 --iters 3000 --lr 1e-3 --snap 250
./guard.sh ../results/eval_R2.log ./eval_list.sh 'R2_*'
echo "queue10 done" >> ../results/gpu_queue.log
