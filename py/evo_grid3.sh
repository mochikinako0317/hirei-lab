#!/bin/bash
cd "$(dirname "$0")"
xargs -P 6 -L 1 nice python3 evo.py < evo_jobs3.txt
echo "evo grid3 done" >> ../results/gpu_queue.log
