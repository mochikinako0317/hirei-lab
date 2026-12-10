#!/bin/bash
# usage: run_grid.sh GRIDFILE PARALLEL  — trains every line (name + args), then evaluates it
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
grep -v '^$' "$1" | xargs -P "$2" -I{} bash -c 'set -- {}; name=$1; [ -e ../results/runs/$name/eval.json ] && exit 0; python3 train.py {} >/dev/null 2>&1 && python3 evaluate.py $name --threads 2 > ../results/runs/$name/eval.txt 2>&1; echo "done $name"'
