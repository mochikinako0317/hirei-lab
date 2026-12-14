"""Scaling and repair along an evolution run (snapshots).

python snaptrack_evo.py RUN [--every 4] -> results/evo_runs/RUN/snaptrack.json
For each kept snapshot: fitness, fraction of sizes 12-300 within +-1 cell (at 4n and 8n),
and fraction of the 12 cut tests repaired.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from evo import Genome, table_from_genome
from verify_dlca import Sim, all_sizes, repair

ROOT = Path(__file__).resolve().parent.parent


def score(g):
    tab = table_from_genome(g)
    ok = all_sizes(Sim(tab, g.k), range(12, 301))
    scal = float(np.mean([ok[n][4][1] and ok[n][8][1] for n in ok]))
    rep = [repair(Sim(tab, g.k), n0, kf, side)[1]
           for n0 in (48, 96, 192) for kf in (0.5, 2 / 3) for side in ("tail", "head")]
    return scal, float(np.mean(rep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--every", type=int, default=4)
    args = ap.parse_args()
    d = ROOT / "results" / "evo_runs" / args.run
    snaps = sorted((d / "snaps").glob("g*.json"))
    keep = snaps[::args.every]
    if snaps[-1] not in keep:
        keep.append(snaps[-1])
    best = d / "best.json"
    rows = []
    for f in keep + [best]:
        b = json.loads(f.read_text())
        s, r = score(Genome.from_json(b))
        rows.append({"gen": b["gen"], "fitness": b["fitness"], "scaling": s, "repair": r})
        print(args.run, rows[-1], flush=True)
    (d / "snaptrack.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
