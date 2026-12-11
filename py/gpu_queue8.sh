#!/bin/bash
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
for c in 6 8; do
  ./guard.sh ../results/ensemble_grid_p$c.out $PY ensemble.py grid_p$c.txt --channels $c --regen 0.5 --nmin 12 --nmax 128 --logsize --ramp 0.5 --iters 3000 --lr 1e-3
done
./guard.sh ../results/eval_P.log ./eval_list.sh 'P_*'
echo "queue8 done" >> ../results/gpu_queue.log
