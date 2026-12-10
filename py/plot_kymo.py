"""Space-time pictures of a trained rule: band readout plus the hidden channels.

Usage: python plot_kymo.py NAME [n]
Writes results/runs/NAME/kymo_<n>.png (time runs downward).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FLAG = np.array([[0.13, 0.28, 0.62], [0.95, 0.95, 0.95], [0.80, 0.16, 0.18]])


def main():
    name = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 48
    d = ROOT / "results" / "runs" / name
    z = np.load(d / f"kymo_{n}.npz")
    S = z["states"].astype(np.float32)[:, :, 1:n + 1]  # (T, C, n)
    every = int(z["every"])
    T, C, _ = S.shape
    band = S[:, 1:4].argmax(1)
    hidden = list(range(4, C))
    var = S[:, hidden].std(axis=(0, 2))
    order = [hidden[i] for i in np.argsort(-var)[:8]]
    fig, axes = plt.subplots(1, 1 + len(order), figsize=(2.0 * (1 + len(order)), 5), sharey=True)
    ext = [0.5, n + 0.5, T * every, 0]
    axes[0].imshow(FLAG[band], aspect="auto", extent=ext, interpolation="nearest")
    axes[0].set_title("band")
    axes[0].set_ylabel("step")
    for ax, c in zip(axes[1:], order):
        ax.imshow(S[:, c], aspect="auto", extent=ext, cmap="RdBu_r", vmin=-1, vmax=1,
                  interpolation="nearest")
        ax.set_title(f"ch {c}")
    for ax in axes:
        ax.set_xlabel("cell")
    fig.suptitle(f"{name}  n={n}")
    fig.tight_layout()
    fig.savefig(d / f"kymo_{n}.png", dpi=90)


if __name__ == "__main__":
    main()
