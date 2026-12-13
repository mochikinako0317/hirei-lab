"""Exact evaluation of hard DiffLogic CA rules (k <= 8 bits: full lookup table).

python verify_dlca.py RUN [--nmax 1000] [--big] [--p 1.0]
For every model in results/dl_runs/RUN: build the 2^(3k) lookup table, simulate
every n in 12..nmax (and a log-spaced sample up to 10,000 with --big), check
exact / +-1-cell correctness at 4n and 8n steps, and repair after cuts.
Writes results/dl_runs/RUN/verify.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dlca import Circuit

ROOT = Path(__file__).resolve().parent.parent
GATE_NP = [
    lambda a, b: np.zeros_like(a), lambda a, b: a & b, lambda a, b: a & ~b, lambda a, b: a,
    lambda a, b: ~a & b, lambda a, b: b, lambda a, b: a ^ b, lambda a, b: a | b,
    lambda a, b: ~(a | b), lambda a, b: ~(a ^ b), lambda a, b: ~b, lambda a, b: a | ~b,
    lambda a, b: ~a, lambda a, b: ~a | b, lambda a, b: ~(a & b), lambda a, b: np.ones_like(a),
]


def load(run):
    d = ROOT / "results" / "dl_runs" / run
    cfg = json.loads((d / "config.json").read_text())
    c = Circuit(len(cfg["seeds"]), cfg["k"], cfg["widths"], cfg["seeds"])
    c.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    return c, cfg, d


def table(circ_layers, k):
    """lookup table: index (left << 2k) | (self << k) | right -> new state (bit 0 cleared)"""
    N = 1 << (3 * k)
    out = np.zeros(N, dtype=np.uint16)
    chunk = 1 << 20
    for s0 in range(0, N, chunk):
        idx = np.arange(s0, min(N, s0 + chunk), dtype=np.uint32)
        # input bit order matches dlca.ca_step: [left bits 0..k-1, self bits, right bits]
        x = []
        for part, shift in ((0, 2 * k), (1, k), (2, 0)):
            v = (idx >> shift) & ((1 << k) - 1)
            x += [((v >> j) & 1).astype(bool) for j in range(k)]
        for a, b, g in circ_layers:
            x = [GATE_NP[gi](x[ai], x[bi]) for ai, bi, gi in zip(a, b, g)]
        val = np.zeros(len(idx), dtype=np.uint16)
        for j in range(1, k):
            val |= (x[j].astype(np.uint16) << j)
        out[s0:s0 + len(idx)] = val
    return out


def correct(band, n):
    """band: (n,) values of bits 1-3 as int (1 blue, 2 white, 4 red). -> (exact, within1)"""
    tgt = np.array([1, 2, 4])[np.minimum(((np.arange(n) + 0.5) / n * 3).astype(int), 2)]
    exact = bool((band == tgt).all())
    code = np.full(n, -1)
    code[band == 1], code[band == 2], code[band == 4] = 0, 1, 2
    if (code < 0).any() or (np.diff(code) < 0).any():
        return exact, False
    b1, b2 = int((code == 0).sum()), int((code <= 1).sum())
    return exact, abs(b1 - n / 3) <= 1 and abs(b2 - 2 * n / 3) <= 1


class Sim:
    def __init__(self, tab, k, p=1.0, rng=None):
        self.tab, self.k, self.p = tab, k, p
        self.rng = rng or np.random.default_rng(0)

    def run(self, s, alive, steps, record=None):
        """s: (R, W) int states; alive: (R, W) bool. Walls hold state 1."""
        k = self.k
        for t in range(1, steps + 1):
            left = np.concatenate([np.ones((s.shape[0], 1), s.dtype), s[:, :-1]], 1)
            right = np.concatenate([s[:, 1:], np.ones((s.shape[0], 1), s.dtype)], 1)
            new = self.tab[(left.astype(np.int64) << 2 * k) | (s.astype(np.int64) << k) | right]
            if self.p < 1:
                m = self.rng.random(s.shape) < self.p
                new = np.where(m, new, s)
            s = np.where(alive, new, 1).astype(s.dtype)
            if record is not None:
                record(t, s)
        return s


def all_sizes(sim, ns, mult=(4, 8)):
    ns = list(ns)
    W = max(ns) + 2
    R = len(ns)
    alive = np.zeros((R, W), bool)
    for r, n in enumerate(ns):
        alive[r, 1:n + 1] = True
    s = np.where(alive, 0, 1).astype(np.uint16)
    res = {n: {} for n in ns}
    when = {}
    for r, n in enumerate(ns):
        for m in mult:
            when.setdefault(m * n, []).append((r, n, m))

    def rec(t, s):
        for r, n, m in when.get(t, []):
            band = (s[r, 1:n + 1] >> 1) & 7
            res[n][m] = correct(band, n)
    sim.run(s, alive, max(mult) * max(ns), rec)
    return res


def repair(sim, n0, keep_frac, side):
    W = n0 + 2
    alive = np.zeros((1, W), bool)
    alive[0, 1:n0 + 1] = True
    s = np.where(alive, 0, 1).astype(np.uint16)
    s = sim.run(s, alive, 4 * n0)
    m = int(round(n0 * keep_frac))
    alive2 = np.zeros((1, W), bool)
    if side == "tail":
        lo, hi = 1, m
    else:
        lo, hi = n0 - m + 1, n0
    alive2[0, lo:hi + 1] = True
    s = np.where(alive2, s, 1).astype(np.uint16)
    s = sim.run(s, alive2, 4 * m)
    return correct((s[0, lo:hi + 1] >> 1) & 7, m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--nmax", type=int, default=1000)
    ap.add_argument("--big", action="store_true")
    ap.add_argument("--p", type=float, default=1.0)
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()
    circ, cfg, d = load(args.run)
    k = cfg["k"]
    assert k <= 8, "lookup table only for k <= 8"
    out = {}
    for mi, seed in enumerate(cfg["seeds"]):
        tab = table(circ.export(mi), k)
        r = {"seed": seed}
        reps = args.reps if args.p < 1 else 1
        tr = [all_sizes(Sim(tab, k, args.p, np.random.default_rng(i)), range(12, 49)) for i in range(reps)]
        r["train_within1"] = float(np.mean([v[4][1] for t in tr for v in t.values()]))
        r["train_exact"] = float(np.mean([v[4][0] for t in tr for v in t.values()]))
        ok = [all_sizes(Sim(tab, k, args.p, np.random.default_rng(100 + i)), range(12, args.nmax + 1)) for i in range(reps)]
        w1 = {n: np.mean([o[n][4][1] and o[n][8][1] for o in ok]) for n in ok[0]}
        r["frac_sizes_within1"] = float(np.mean(list(w1.values())))
        r["all_sizes_within1"] = bool(all(v == 1 for v in w1.values()))
        r["first_fail"] = next((n for n, v in sorted(w1.items()) if v < 1), None)
        r["frac_sizes_exact"] = float(np.mean([o[n][4][0] and o[n][8][0] for o in ok for n in o]))
        if args.big:
            big = sorted(set(np.geomspace(1000, 10000, 30).astype(int)))
            bb = all_sizes(Sim(tab, k, args.p, np.random.default_rng(7)), big, mult=(4,))
            r["big_within1"] = float(np.mean([bb[n][4][1] for n in big]))
        rep = {}
        for n0 in (48, 96, 192):
            for kf in (0.5, 2 / 3):
                for side in ("tail", "head"):
                    vals = [repair(Sim(tab, k, args.p, np.random.default_rng(200 + i)), n0, kf, side)[1] for i in range(reps)]
                    rep[f"{n0}_{kf:.2f}_{side}"] = float(np.mean(vals))
        r["repair"] = rep
        r["repair_all"] = bool(all(v == 1 for v in rep.values()))
        out[str(seed)] = r
        print(seed, json.dumps({kk: v for kk, v in r.items() if kk != "repair"}), "repair_all", r["repair_all"], flush=True)
    (d / "verify.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
