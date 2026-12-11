#!/bin/bash
# usage: eval_list.sh PATTERN — evaluates every run dir matching PATTERN that has no eval.json, one at a time
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
for d in ../results/runs/$1; do
  name=$(basename $d)
  [ -e $d/eval.json ] && continue
  python3 evaluate.py $name --threads 3 > $d/eval.txt 2>&1 && echo "evaluated $name"
done
echo "eval_list done"
