#!/bin/bash
cd "$(dirname "$0")"
while pgrep -x python3 -a | grep -q "evo.py E_k[68]_cut_s[123]"; do sleep 60; done
xargs -P 6 -L 1 nice python3 evo.py < evo_jobs2.txt
echo "evo grid2 done" >> ../results/gpu_queue.log
