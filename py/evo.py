"""Evolve finite-state proportion rules as Boolean circuits (Cartesian GP, (1 + lambda) ES).

python evo.py NAME --k 6 --nodes 80 --seed 0 [--cuts] [--gens 20000]
Writes results/evo_runs/NAME/{best.json, log.txt}.

State per cell: k bits; bit 0 = wall flag (1 in walls, 0 in living cells); bits 1-3
are blue / white / red and a cell is correct only if they equal the one-hot target.
Circuit inputs: left bits 0..k-1, self bits k..2k-1, right bits 2k..3k-1 (same order
as dlca.py / verify_dlca.py). Synchronous updates.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FUNCS = [
    lambda a, b: np.zeros_like(a), lambda a, b: a & b, lambda a, b: a & ~b, lambda a, b: a,
    lambda a, b: ~a & b, lambda a, b: b, lambda a, b: a ^ b, lambda a, b: a | b,
    lambda a, b: ~(a | b), lambda a, b: ~(a ^ b), lambda a, b: ~b, lambda a, b: a | ~b,
    lambda a, b: ~a, lambda a, b: ~a | b, lambda a, b: ~(a & b), lambda a, b: np.ones_like(a),
]


class Genome:
    def __init__(self, k, nodes, rng):
        self.k, self.N = k, nodes
        self.ni = 3 * k
        self.f = [rng.randrange(16) for _ in range(nodes)]
        self.a = [rng.randrange(self.ni + i) for i in range(nodes)]
        self.b = [rng.randrange(self.ni + i) for i in range(nodes)]
        self.out = [rng.randrange(self.ni + nodes) for _ in range(k - 1)]   # bits 1..k-1

    def copy(self):
        g = Genome.__new__(Genome)
        g.k, g.N, g.ni = self.k, self.N, self.ni
        g.f, g.a, g.b, g.out = self.f[:], self.a[:], self.b[:], self.out[:]
        return g

    def active(self):
        act = set()
        stack = [o for o in self.out if o >= self.ni]
        while stack:
            v = stack.pop()
            if v in act:
                continue
            act.add(v)
            i = v - self.ni
            for u in (self.a[i], self.b[i]):
                if u >= self.ni:
                    stack.append(u)
        return sorted(act)

    def mutate(self, rng):
        g = self.copy()
        act = set(self.active())
        while True:
            n_genes = 3 * g.N + len(g.out)
            j = rng.randrange(n_genes)
            if j >= 3 * g.N:
                o = j - 3 * g.N
                g.out[o] = rng.randrange(g.ni + g.N)
                return g
            i, which = divmod(j, 3)
            if which == 0:
                g.f[i] = rng.randrange(16)
            elif which == 1:
                g.a[i] = rng.randrange(g.ni + i)
            else:
                g.b[i] = rng.randrange(g.ni + i)
            if g.ni + i in act:
                return g

    def to_json(self):
        return {"k": self.k, "N": self.N, "f": self.f, "a": self.a, "b": self.b, "out": self.out}

    @staticmethod
    def from_json(d):
        g = Genome.__new__(Genome)
        g.k, g.N, g.ni = d["k"], d["N"], 3 * d["k"]
        g.f, g.a, g.b, g.out = d["f"], d["a"], d["b"], d["out"]
        return g

    def run_circuit(self, inputs, act=None):
        """inputs: list of 3k bool arrays -> list of k-1 output arrays (bits 1..k-1)"""
        val = {}
        act = self.active() if act is None else act
        for v in act:
            i = v - self.ni
            x = inputs[self.a[i]] if self.a[i] < self.ni else val[self.a[i]]
            y = inputs[self.b[i]] if self.b[i] < self.ni else val[self.b[i]]
            val[v] = FUNCS[self.f[i]](x, y)
        return [inputs[o] if o < self.ni else val[o] for o in self.out]


def make_tasks(cuts, nmin=12, nmax=48, a=2):
    """rows of the batch; each row: phases [(t_start, lo, hi)] and checks [(t, phase)]"""
    rows = []
    for n in range(nmin, nmax + 1):
        T = a * n
        rows.append(([(0, 1, n)], [(T, 0), (int(1.5 * T), 0), (2 * T, 0)]))
    if cuts:
        for n in range(nmin, nmax + 1, 3):
            T = a * n
            keep = max(6, int(round(0.6 * n)))
            Tm = a * keep
            tc = 2 * T
            for lo, hi in ((1, keep), (n - keep + 1, n)):
                rows.append(([(0, 1, n), (tc, lo, hi)],
                             [(T, 0), (tc + Tm, 1), (tc + int(1.5 * Tm), 1), (tc + 2 * Tm, 1)]))
    return rows


class Evaluator:
    def __init__(self, rows, k):
        self.k = k
        self.rows = rows
        R = len(rows)
        W = max(ph[0][2] for ph, _ in rows) + 2
        self.R, self.W = R, W
        self.T = max(t for _, ck in rows for t, _ in ck)
        self.alive0 = np.zeros((R, W), bool)
        self.changes = {}       # t -> list of (row, alive mask)
        self.checks = {}        # t -> list of (row, lo, hi, target (m,3) bool)
        for r, (ph, ck) in enumerate(rows):
            self.alive0[r, ph[0][1]:ph[0][2] + 1] = True
            for t0, lo, hi in ph[1:]:
                m = np.zeros(W, bool)
                m[lo:hi + 1] = True
                self.changes.setdefault(t0, []).append((r, m))
            for t, phi in ck:
                _, lo, hi = ph[phi]
                mm = hi - lo + 1
                band = np.minimum(((np.arange(mm) + 0.5) / mm * 3).astype(int), 2)
                tgt = np.eye(3, dtype=bool)[band]
                self.checks.setdefault(t, []).append((r, lo, hi, tgt))
        self.n_checks = sum(len(v) for v in self.checks.values())

    def fitness(self, g):
        k, R, W = self.k, self.R, self.W
        act = g.active()
        alive = self.alive0.copy()
        bits = [~alive] + [np.zeros((R, W), bool) for _ in range(k - 1)]   # bit 0 = wall
        wall_col = [np.ones((R, 1), bool)] + [np.zeros((R, 1), bool)] * (k - 1)
        score = 0.0
        for t in range(1, self.T + 1):
            if t - 1 in self.changes:
                for r, m in self.changes[t - 1]:
                    alive[r] = m
            left = [np.concatenate([wall_col[j], bits[j][:, :-1]], 1) for j in range(k)]
            right = [np.concatenate([bits[j][:, 1:], wall_col[j]], 1) for j in range(k)]
            outs = g.run_circuit(left + bits + right, act)
            dead = ~alive
            bits = [dead] + [o & alive for o in outs]
            if t in self.checks:
                for r, lo, hi, tgt in self.checks[t]:
                    y = np.stack([bits[1][r, lo:hi + 1], bits[2][r, lo:hi + 1], bits[3][r, lo:hi + 1]], 1)
                    score += (y == tgt).all(1).mean()
        return score / self.n_checks


def table_from_genome(g):
    """2^(3k) lookup table (index (left << 2k) | (self << k) | right) for verify_dlca"""
    k = g.k
    N = 1 << (3 * k)
    out = np.zeros(N, dtype=np.uint16)
    act = g.active()
    chunk = 1 << 20
    for s0 in range(0, N, chunk):
        idx = np.arange(s0, min(N, s0 + chunk), dtype=np.uint32)
        x = []
        for shift in (2 * k, k, 0):
            v = (idx >> shift) & ((1 << k) - 1)
            x += [((v >> j) & 1).astype(bool) for j in range(k)]
        outs = g.run_circuit(x, act)
        val = np.zeros(len(idx), dtype=np.uint16)
        for j, o in enumerate(outs, start=1):
            val |= (o.astype(np.uint16) << j)
        out[s0:s0 + len(idx)] = val
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--nodes", type=int, default=80)
    ap.add_argument("--lam", type=int, default=4)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cuts", action="store_true")
    ap.add_argument("--hours", type=float, default=6.0, help="wall-clock cap")
    ap.add_argument("--snap", type=int, default=0, help="save the parent every SNAP generations")
    ap.add_argument("--init", default="", help="start from results/evo_runs/INIT/best.json")
    ap.add_argument("--slow", action="store_true", help="numpy evaluator instead of numba")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = ROOT / "results" / "evo_runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    if args.slow:
        ev = Evaluator(make_tasks(args.cuts), args.k)
    else:
        from evo_fast import FastEvaluator
        ev = FastEvaluator(make_tasks(args.cuts), args.k)
    if args.init:
        parent = Genome.from_json(json.loads((ROOT / "results" / "evo_runs" / args.init / "best.json").read_text()))
        assert parent.k == args.k
    else:
        parent = Genome(args.k, args.nodes, rng)
    pf = ev.fitness(parent)
    log = open(out / "log.txt", "a")
    t0 = time.time()
    for gen in range(1, args.gens + 1):
        best_c, best_f = None, -1
        for _ in range(args.lam):
            c = parent.mutate(rng)
            f = ev.fitness(c)
            if f > best_f:
                best_c, best_f = c, f
        if best_f >= pf:
            parent, pf = best_c, best_f
        if args.snap and (gen % args.snap == 0 or gen == 1):
            (out / "snaps").mkdir(exist_ok=True)
            (out / "snaps" / f"g{gen:08d}.json").write_text(json.dumps(dict(parent.to_json(), fitness=pf, gen=gen)))
        if gen % 5000 == 0 or gen == 1:
            line = f"{gen} {time.time() - t0:.0f}s fit {pf:.4f} active {len(parent.active())}"
            log.write(line + "\n")
            log.flush()
            (out / "best.json").write_text(json.dumps(dict(parent.to_json(), fitness=pf, gen=gen, args=vars(args))))
        if time.time() - t0 > args.hours * 3600:
            break
    (out / "best.json").write_text(json.dumps(dict(parent.to_json(), fitness=pf, gen=gen, args=vars(args))))
    log.write("finished\n")
    log.close()


if __name__ == "__main__":
    main()
