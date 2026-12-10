"""Twin experiment: how does news of the far wall travel through the tissue?

Two tissues of sizes n and n+dn start from the same state and share every random
draw (same update masks and same noise, both drawn on the wider row). They differ
only in where the right wall sits. For each cell x of the smaller tissue, record
the first step at which its state differs between the twins by more than eps.
That is the arrival time of "size information" at distance d = n + 1 - x from
the right wall. Ballistic signals give t ∝ d; diffusion gives t ∝ d².

Usage: python probe.py NAME [--n 128] [--dn 6]
"""
import argparse
import json

import numpy as np
import torch

from nca import make_masks, init_state
from evaluate import load

EPS = (1e-3, 1e-2, 1e-1)


@torch.no_grad()
def twin(model, cfg, n, dn, tmax, seed=0):
    W = n + dn + 2
    alive = make_masks([n, n + dn], W)
    s = init_state(alive, cfg["channels"])
    g = torch.Generator().manual_seed(seed)
    first = {e: np.full(n, -1) for e in EPS}
    sigma, p = cfg["sigma"], cfg["p"]
    for t in range(1, tmax + 1):
        ds = model.delta(s)
        ds[:, 0] = 0
        if p < 1:
            m = (torch.rand((1, 1, W), generator=g) < p).float()
            ds = ds * m
        s_new = s + ds
        if sigma > 0:
            nz = sigma * torch.randn((1, s.shape[1], W), generator=g)
            nz[:, 0] = 0
            s_new = s_new + nz
        s_new = s_new.clamp(-1, 1)
        s = s_new * alive + s * (1 - alive)
        diff = (s[0, 1:, 1:n + 1] - s[1, 1:, 1:n + 1]).abs().max(0).values.numpy()
        for e in EPS:
            new = (first[e] < 0) & (diff > e)
            first[e][new] = t
    return first


def fit_exponent(first, n):
    """slope of log t vs log d over cells that received the news, d >= 4."""
    d = n + 1 - np.arange(1, n + 1)
    ok = (first > 0) & (d >= 4)
    if ok.sum() < 5:
        return None, int(ok.sum())
    k, _ = np.polyfit(np.log(d[ok]), np.log(first[ok]), 1)
    return float(k), int(ok.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--dn", type=int, default=6)
    ap.add_argument("--tmax", type=int, default=0)
    args = ap.parse_args()
    model, cfg, d = load(args.name)
    from train import budget
    tmax = args.tmax or int(min(20000, 4 * budget(args.n, cfg["budget"], cfg["a"])))
    first = twin(model, cfg, args.n, args.dn, tmax)
    out = {}
    for e in EPS:
        k, m = fit_exponent(first[e], args.n)
        out[str(e)] = {"exponent": k, "cells_reached": m,
                       "arrival": first[e].tolist()}
        print(f"eps={e}: exponent {k} over {m} cells; arrival at x=1: {first[e][0]}  x=n/3: {first[e][args.n // 3]}")
    (d / f"probe_{args.n}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
