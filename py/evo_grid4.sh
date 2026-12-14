#!/bin/bash
cd "$(dirname "$0")"
xargs -P 6 -L 1 nice python3 evo.py < evo_jobs4.txt
echo "evo grid4 done" >> ../results/gpu_queue.log
