"""Collect eval.json of every run into results/summary.csv (one row per run)."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TRAIN_MAX = 48


def row(d):
    e = json.loads((d / "eval.json").read_text())
    c = e["cfg"]
    S = {r["n"]: r for r in e["sizes"]}
    inside = [S[n]["acc_final"] for n in S if 12 <= n <= TRAIN_MAX]
    out2 = [S[n]["acc_final"] for n in S if 2 * TRAIN_MAX <= n <= 256]
    out8 = [S[n]["acc_final"] for n in S if n >= 384]
    ts = [(n, S[n]["t_star_median"]) for n in S if S[n]["t_star_median"] and S[n]["formed"] >= 0.5]
    slope = None
    if len(ts) >= 4:
        x = np.log([a for a, _ in ts]); y = np.log([b for _, b in ts])
        slope = float(np.polyfit(x, y, 1)[0])
    big = [n for n in (192, 384, 768, 1024) if n in S]
    expo = {}
    for band in ("blue", "white", "red"):
        xs, ys = [], []
        for n in big:
            f1, f2 = S[n]["f1_mean"], S[n]["f2_mean"]
            w = {"blue": f1, "white": f2 - f1, "red": 1 - f2}[band] * n
            if w >= 1:
                xs.append(np.log(n)); ys.append(np.log(w))
        expo[band] = round(float(np.polyfit(xs, ys, 1)[0]), 3) if len(xs) >= 3 else None
    cuts = e.get("cuts", [])
    regen = [k["acc_end"] for k in cuts if k["n0"] == 48]
    regen_big = [k["acc_end"] for k in cuts if k["n0"] == 192]
    return {
        "name": d.name, "grid": c.get("grid", ""), "budget": c["budget"], "a": c["a"],
        "sigma": c["sigma"], "p": c["p"], "seed": c["seed"], "regen_train": c.get("regen", 0),
        "acc_in": round(float(np.mean(inside)), 4),
        "acc_2to5x": round(float(np.mean(out2)), 4),
        "acc_8to21x": round(float(np.mean(out8)), 4),
        "tstar_exponent": None if slope is None else round(slope, 3),
        "tstar_over_n_48": None if not S.get(48, {}).get("t_star_median") else round(S[48]["t_star_median"] / 48, 2),
        "scal_blue": expo["blue"], "scal_white": expo["white"], "scal_red": expo["red"],
        "regen_48": round(float(np.mean(regen)), 4) if regen else None,
        "regen_192": round(float(np.mean(regen_big)), 4) if regen_big else None,
    }


def main():
    rows = [row(d) for d in sorted((ROOT / "results" / "runs").iterdir()) if (d / "eval.json").exists()]
    with open(ROOT / "results" / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
