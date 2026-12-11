"""Boundary spread vs tissue size with many replicates.
Usage: python precision.py NAME [reps] -> results/runs/NAME/precision.json"""
import sys, json
import numpy as np
import torch
from evaluate import load, grow, fractions
from train import budget

torch.set_num_threads(3)
name = sys.argv[1]
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 32
model, cfg, d = load(name)
out = []
for n in (48, 96, 192, 384, 768):
    tmax = int(max(4 * budget(n, cfg["budget"], cfg["a"]), 8 * n))
    torch.manual_seed(100 + n)
    s, accs, _ = grow(model, cfg, n, reps, tmax, cfg["sigma"], cfg["p"])
    f1, f2 = fractions(s, n)
    out.append({"n": n, "b1_sd": float(f1.std()), "b2_sd": float(f2.std()),
                "b1_mean": float(f1.mean()), "b2_mean": float(f2.mean()), "acc": float(accs[-1].mean())})
    print(out[-1], flush=True)
ns = np.array([r["n"] for r in out]); sd = np.array([(r["b1_sd"] + r["b2_sd"]) / 2 for r in out])
k = float(np.polyfit(np.log(ns), np.log(sd), 1)[0])
print("slope", round(k, 3))
(d / "precision.json").write_text(json.dumps({"rows": out, "slope": k}))
