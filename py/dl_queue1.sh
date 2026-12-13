#!/bin/bash
cd "$(dirname "$0")"
PY=~/.local/opt/torchgpu/bin/python
./guard.sh ../results/dl_sync_k8.out $PY train_dlca.py sync_k8 --k 8 --widths 64,64,32 --seeds 0,1,2,3,4,5,6,7 --iters 3000
echo "dl_queue1 done" >> ../results/gpu_queue.log
