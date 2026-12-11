#!/bin/bash
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
for c in 6 8; do
  ./guard.sh ../results/ensemble_grid_r$c.out $PY ensemble.py grid_r$c.txt --channels $c --quant 3 --regen 0.5 --nmin 12 --nmax 128 --logsize --ramp 0.5 --iters 3000 --lr 1e-3
done
./guard.sh ../results/eval_R.log ./eval_list.sh 'R_*'
echo "queue9 done" >> ../results/gpu_queue.log
