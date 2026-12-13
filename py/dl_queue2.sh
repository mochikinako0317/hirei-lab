#!/bin/bash
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
./guard.sh ../results/dl_anneal.out $PY train_dlca.py sync_k8_anneal --init sync_k8 --tau0 1 --tau1 0.03 --k 8 --widths 64,64,32 --seeds 0,1,2,3,4,5,6,7 --iters 2000 --lr 0.02
echo "dl_queue2 done" >> ../results/gpu_queue.log
