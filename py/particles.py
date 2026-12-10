"""Find the moving signals ("particles") in a trained rule.

1. Simulate one tissue of size n, recording every step.
2. Cluster cell states (k-means, k symbols) so the run becomes a symbol field.
3. Every position where the symbol changes between neighbours is an edge.
   Link edges between consecutive steps (nearest, at most 1 cell apart) into
   trajectories; fit a straight line to each trajectory that lives >= Lmin steps.
4. Report the speed spectrum (cells per step; + = rightward) weighted by length.

Usage: python particles.py NAME [--n 192] [--k 8] [--steps 0]
"""
import argparse
import json

import numpy as np
import torch

from evaluate import load
from nca import make_masks, init_state, step
from train import budget


def kmeans(X, k, iters=50, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        d = ((X[:, None] - C[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            if (lab == j).any():
                C[j] = X[lab == j].mean(0)
    return C, lab


def trajectories(L, lmin):
    """L: (T, n) symbol field. returns list of (t0, positions) for edges."""
    T, n = L.shape
    active = []  # each: [t0, [x...]]
    done = []
    for t in range(T):
        xs = list(np.where(L[t, 1:] != L[t, :-1])[0] + 0.5)
        used = set()
        nxt = []
        for tr in active:
            last = tr[1][-1]
            best = None
            for i, x in enumerate(xs):
                if i in used:
                    continue
                if abs(x - last) <= 1.0 and (best is None or abs(x - last) < abs(xs[best] - last)):
                    best = i
            if best is None:
                done.append(tr)
            else:
                used.add(best)
                tr[1].append(xs[best])
                nxt.append(tr)
        for i, x in enumerate(xs):
            if i not in used:
                nxt.append([t, [x]])
        active = nxt
    done += active
    return [tr for tr in done if len(tr[1]) >= lmin]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--n", type=int, default=192)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--lmin", type=int, default=20)
    args = ap.parse_args()
    torch.set_num_threads(2)
    model, cfg, d = load(args.name)
    n = args.n
    T = args.steps or int(3 * budget(n, cfg["budget"], cfg["a"]))
    alive = make_masks([n], n + 2)
    s = init_state(alive, cfg["channels"])
    torch.manual_seed(0)
    rec = []
    with torch.no_grad():
        for _ in range(T):
            s = step(model, s, alive, cfg["sigma"], cfg["p"])
            rec.append(s[0, 1:, 1:n + 1].T.numpy().copy())
    S = np.stack(rec)  # (T, n, C-1)
    X = S.reshape(-1, S.shape[-1])
    sub = X[np.random.default_rng(0).choice(len(X), min(20000, len(X)), replace=False)]
    C, _ = kmeans(sub.copy(), args.k)
    L = ((S[..., None, :] - C[None, None]) ** 2).sum(-1).argmin(-1)  # (T, n)
    trs = trajectories(L, args.lmin)
    speeds = []
    for t0, xs in trs:
        tt = np.arange(t0, t0 + len(xs))
        v = np.polyfit(tt, xs, 1)[0]
        speeds.append((float(v), len(xs), t0, float(xs[0]), float(xs[-1])))
    speeds.sort(key=lambda r: -r[1])
    hist = {}
    win = args.lmin
    for t0, xs in trs:
        xs = np.asarray(xs)
        for i in range(0, len(xs) - win + 1, win // 2):
            v = np.polyfit(np.arange(win), xs[i:i + win], 1)[0]
            b = round(v * 40) / 40
            hist[b] = hist.get(b, 0) + 1
    print("moving-window speed spectrum (cells/step; windows of lmin steps; |v|>0.02):")
    for b in sorted(hist):
        if hist[b] >= 3 and abs(b) > 0.02:
            print(f"  {b:+.3f}  {hist[b]}")
    print("longest trajectories (v, life, t0, x0, x1):")
    for r in speeds[:15]:
        print("  %+.3f %5d %5d %6.1f %6.1f" % r)
    (d / f"particles_{n}.json").write_text(json.dumps({"n": n, "k": args.k, "T": T, "traj": speeds[:400]}))
    np.save(d / f"symbols_{n}.npy", L.astype(np.int8))


if __name__ == "__main__":
    main()
