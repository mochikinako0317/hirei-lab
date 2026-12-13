#!/bin/bash
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
./guard.sh ../results/dl_bin.out $PY train_dlca.py sync_k8_bin --init sync_k8_anneal --tau0 0.03 --tau1 0.03 --bin 1.0 --k 8 --widths 64,64,32 --seeds 0,1,2,3,4,5,6,7 --iters 1000 --lr 0.02
echo "dl_queue3 done" >> ../results/gpu_queue.log
