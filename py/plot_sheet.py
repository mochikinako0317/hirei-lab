"""Contact sheet: band kymograph (n=192) of every run matching a glob.
Usage: python plot_sheet.py 'A_*' OUT.png [n]"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FLAG = np.array([[0.13, 0.28, 0.62], [0.95, 0.95, 0.95], [0.80, 0.16, 0.18]])
pat, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 192
runs = sorted(d for d in (ROOT / "results" / "runs").glob(pat) if (d / f"kymo_{n}.npz").exists())
cols = 6
rows = (len(runs) + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.6 * rows))
for ax in np.ravel(axes):
    ax.axis("off")
for ax, d in zip(np.ravel(axes), runs):
    z = np.load(d / f"kymo_{n}.npz")
    S = z["states"].astype(np.float32)[:, 1:4, 1:n + 1]
    T = S.shape[0] * int(z["every"])
    ax.imshow(FLAG[S.argmax(1)], aspect="auto", extent=[0, n, T, 0], interpolation="nearest")
    ax.set_title(d.name.replace("A_", "").replace("C_regen_", ""), fontsize=8)
    ax.axis("on"); ax.set_xticks([]); ax.tick_params(labelsize=6)
fig.tight_layout()
fig.savefig(ROOT / "results" / out, dpi=80)
