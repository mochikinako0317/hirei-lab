"""Space-time diagrams of evolved rules: n = 48 and 192, tail cut (keep 2/3) half-way.
python plot_evo.py RUN [RUN ...] -> results/evo_<RUN>.png"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from evo import Genome, table_from_genome
from verify_dlca import Sim

ROOT = Path(__file__).resolve().parent.parent
COL = {1: (0.13, 0.28, 0.62), 2: (0.95, 0.95, 0.95), 4: (0.80, 0.16, 0.18)}


def movie(tab, k, n):
    W = n + 2
    al = np.zeros((1, W), bool); al[0, 1:n + 1] = True
    s = np.where(al, 0, 1).astype(np.uint16)
    frames = []
    rec = lambda t, s: frames.append(s[0, 1:n + 1].copy())
    s = Sim(tab, k).run(s, al, 4 * n, rec)
    m = int(round(2 * n / 3))
    al2 = np.zeros((1, W), bool); al2[0, 1:m + 1] = True
    s = np.where(al2, s, 1).astype(np.uint16)
    Sim(tab, k).run(s, al2, 4 * n, lambda t, s: frames.append(np.where(np.arange(n) < m, s[0, 1:n + 1], 999)))
    img = np.zeros((len(frames), n, 3))
    for t, f in enumerate(frames):
        band = (f >> 1) & 7
        for v, c in COL.items():
            img[t][band == v] = c
        img[t][(band != 1) & (band != 2) & (band != 4)] = (0.85, 0.75, 0.2)   # not one-hot: yellow
        img[t][f == 999] = (0.55, 0.55, 0.55)
    return img


for run in sys.argv[1:]:
    b = json.loads((ROOT / "results" / "evo_runs" / run / "best.json").read_text())
    g = Genome.from_json(b); tab = table_from_genome(g)
    fig, ax = plt.subplots(1, 2, figsize=(8, 5))
    for a, n in zip(ax, (48, 192)):
        a.imshow(movie(tab, g.k, n), aspect="auto", interpolation="nearest")
        a.axhline(4 * n, color="k", lw=0.8, ls="--"); a.set_title(f"n = {n}"); a.set_xlabel("cell")
    ax[0].set_ylabel("step (dashed: cut, keep 2/3)")
    fig.suptitle(f"{run}  fitness {b['fitness']:.3f}  (yellow = not one-hot)", fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "results" / f"evo_{run}.png", dpi=80)
