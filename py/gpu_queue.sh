#!/bin/bash
# Runs GPU ensembles one after another (never two at once), each under the memory guard,
# then evaluates their runs on CPU one at a time.
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
while pgrep -f "ensemble.py grid_q" > /dev/null; do sleep 60; done
./guard.sh ../results/ensemble_grid_f.out $PY ensemble.py grid_f.txt
./guard.sh ../results/eval_F.log ./eval_list.sh 'F_*' &
./guard.sh ../results/ensemble_grid_e2.out $PY ensemble.py grid_e2.txt --nmin 24 --nmax 96
wait
./guard.sh ../results/eval_E2.log ./eval_list.sh 'E2_*' &
./guard.sh ../results/ensemble_grid_e3.out $PY ensemble.py grid_e3.txt --nmin 48 --nmax 192
wait
./guard.sh ../results/eval_E3.log ./eval_list.sh 'E3_*'
./guard.sh ../results/eval_Q.log ./eval_list.sh 'Q_*'
echo "queue done" >> ../results/gpu_queue.log
