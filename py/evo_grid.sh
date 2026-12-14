#!/bin/bash
cd "$(dirname "$0")"
xargs -P 6 -L 1 nice python3 evo.py < evo_jobs.txt
echo "evo grid done" >> ../results/gpu_queue.log
