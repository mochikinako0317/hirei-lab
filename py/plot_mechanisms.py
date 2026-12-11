"""Figure: four rules, n = 192, tail cut (keep 2/3) half-way. Time runs downward.
Writes results/mechanisms.png."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate import load
from nca import make_masks, init_state, step, logits
from restart_ca import RestartCA

ROOT = Path(__file__).resolve().parent.parent
FLAG = np.array([[0.13, 0.28, 0.62], [0.95, 0.95, 0.95], [0.80, 0.16, 0.18]])
GREY = np.array([0.55, 0.55, 0.55])
N, KEEP = 192, 128
T1, T2 = 4 * N, 4 * N


def nca_movie(name):
    model, cfg, _ = load(name)
    torch.manual_seed(3)
    alive = make_masks([N], N + 2)
    s = init_state(alive, cfg["channels"])
    frames = []
    with torch.no_grad():
        for t in range(T1 + T2):
            if t == T1:
                s = s.clone()
                s[:, :, KEEP + 1:] = 0
                s[:, 0, KEEP + 1:] = 1
                alive = make_masks([KEEP], N + 2)
            s = step(model, s, alive, cfg["sigma"], cfg["p"])
            b = logits(s).argmax(1)[0, 1:N + 1].numpy()
            img = FLAG[b].copy()
            if t >= T1:
                img[KEEP:] = GREY
            frames.append(img)
    return np.stack(frames)


def ca_movie():
    ca = RestartCA(N, 1.0, np.random.default_rng(0))
    frames = []
    for t in range(T1 + T2):
        if t == T1:
            ca.cut(KEEP / N, "tail")
        ca.step()
        img = FLAG[ca.band[1:N + 1]].copy()
        if t >= T1:
            img[KEEP:] = GREY
        frames.append(img)
    return np.stack(frames)


def main():
    panels = [
        ("A_s0.01_p1_r1", "learned: signals\n(synchronous)"),
        ("A_s0.02_p0.5_r2", "learned: fixed length\n(asynchronous)"),
        ("C_regen_s0.02_p1_r0", "learned with cuts\n(synchronous)"),
        (None, "hand-made restart rule"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(11, 5.4), sharey=True)
    for ax, (name, title) in zip(axes, panels):
        mov = ca_movie() if name is None else nca_movie(name)
        ax.imshow(mov, aspect="auto", interpolation="nearest", extent=[0.5, N + 0.5, T1 + T2, 0])
        ax.axhline(T1, color="#222", lw=0.8, ls="--")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("cell")
    axes[0].set_ylabel("step  (dashed: right third cut off)")
    fig.suptitle("n = 192 (4× the largest training tissue); bands should sit at 1/3 and 2/3", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "mechanisms.png", dpi=100)


if __name__ == "__main__":
    main()
