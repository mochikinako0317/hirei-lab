"""Exact all-size and repair test of evolved rules (k <= 8).

python verify_evo.py RUN [RUN ...] [--nmax 1000] [--big]
Writes results/evo_runs/RUN/verify.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from evo import Genome, table_from_genome
from verify_dlca import Sim, all_sizes, repair

ROOT = Path(__file__).resolve().parent.parent


def evaluate(tab, k, nmax=1000, big=False):
    r = {}
    tr = all_sizes(Sim(tab, k), range(12, 49))
    r["train_within1"] = float(np.mean([v[4][1] for v in tr.values()]))
    r["train_exact"] = float(np.mean([v[4][0] for v in tr.values()]))
    ok = all_sizes(Sim(tab, k), range(12, nmax + 1))
    w1 = {n: ok[n][4][1] and ok[n][8][1] for n in ok}
    r["frac_sizes_within1"] = float(np.mean(list(w1.values())))
    r["all_sizes_within1"] = bool(all(w1.values()))
    r["first_fail"] = next((n for n, v in sorted(w1.items()) if not v), None)
    r["frac_sizes_exact"] = float(np.mean([ok[n][4][0] and ok[n][8][0] for n in ok]))
    if big:
        sizes = sorted(set(np.geomspace(1000, 10000, 30).astype(int)))
        bb = all_sizes(Sim(tab, k), sizes, mult=(4,))
        r["big_within1"] = float(np.mean([bb[n][4][1] for n in sizes]))
    rep = {}
    for n0 in (48, 96, 192):
        for kf in (0.5, 2 / 3):
            for side in ("tail", "head"):
                rep[f"{n0}_{kf:.2f}_{side}"] = bool(repair(Sim(tab, k), n0, kf, side)[1])
    r["repair"] = rep
    r["repair_frac"] = float(np.mean(list(rep.values())))
    r["repair_all"] = bool(all(rep.values()))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--nmax", type=int, default=1000)
    ap.add_argument("--big", action="store_true")
    args = ap.parse_args()
    for run in args.runs:
        d = ROOT / "results" / "evo_runs" / run
        b = json.loads((d / "best.json").read_text())
        g = Genome.from_json(b)
        tab = table_from_genome(g)
        r = evaluate(tab, g.k, args.nmax, args.big)
        r.update(fitness=b["fitness"], gen=b["gen"], active=len(g.active()))
        (d / "verify.json").write_text(json.dumps(r, indent=1))
        print(run, json.dumps({kk: v for kk, v in r.items() if kk != "repair"}), flush=True)


if __name__ == "__main__":
    main()
