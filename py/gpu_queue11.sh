#!/bin/bash
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
until grep -q "queue10 done" ../results/gpu_queue.log; do sleep 60; done
for q in 3 5; do
  ./guard.sh ../results/ensemble_grid_s$q.out $PY ensemble.py grid_s$q.txt --channels 8 --quant $q --qramp 0.8 --regen 0.5 --nmin 12 --nmax 128 --logsize --iters 2000 --lr 5e-4 --snap 250
done
./guard.sh ../results/eval_S.log ./eval_list.sh 'S_*'
echo "queue11 done" >> ../results/gpu_queue.log
