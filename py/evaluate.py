"""Evaluate a trained rule far outside its training sizes.

For each size n (replicates in one batch):
  acc(t) every step, final band fractions, time to pattern T* (the step after
  which accuracy stays >= 0.95 until the end).
Cut test: grow at size n, then keep only the left m cells and continue.
Kymographs of the hidden channels are saved as npz for plotting.

Usage: python evaluate.py NAME [--sizes ...] [--reps 8] [--cap 20000]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from nca import NCA, make_masks, init_state, step, logits, targets
from train import budget

ROOT = Path(__file__).resolve().parent.parent
THR = 0.95


def load(name):
    d = ROOT / "results" / "runs" / name
    cfg = json.loads((d / "config.json").read_text())
    m = NCA(cfg["channels"], cfg["hidden"])
    m.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    m.quant = cfg.get("quant", 0)
    m.eval()
    return m, cfg, d


def accuracy(s, tgt):
    m = tgt >= 0
    hit = (logits(s).argmax(1) == tgt) & m
    return (hit.sum(1).float() / m.sum(1).float())  # per tissue


@torch.no_grad()
def grow(model, cfg, n, reps, tmax, sigma, p, record=None, s0=None):
    W = n + 2
    alive = make_masks([n] * reps, W)
    tgt = targets([n] * reps, W)
    s = init_state(alive, cfg["channels"]) if s0 is None else s0
    accs = np.zeros((tmax, reps), np.float32)
    rec = []
    for t in range(tmax):
        s = step(model, s, alive, sigma, p)
        accs[t] = accuracy(s, tgt).numpy()
        if record and t % record == 0:
            rec.append(s[0].numpy().copy())
    return s, accs, (np.stack(rec) if rec else None)


def time_to_pattern(accs):
    """per replicate: first t after which acc >= THR until the end (or None)."""
    out = []
    for r in range(accs.shape[1]):
        a = accs[:, r]
        if a[-1] < THR:
            out.append(None)
            continue
        bad = np.where(a < THR)[0]
        out.append(int(bad[-1] + 2) if len(bad) else 1)
    return out


def fractions(s, n):
    pred = logits(s).argmax(1)[:, 1:n + 1]
    f1 = (pred == 0).float().mean(1).numpy()
    f2 = (pred <= 1).float().mean(1).numpy()
    return f1, f2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--sizes", default="8,12,16,24,32,48,64,96,128,192,256,384,512,768,1024")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--cap", type=int, default=20000)
    ap.add_argument("--mult", type=float, default=4.0, help="run to mult * training budget")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model, cfg, d = load(args.name)
    sigma, p = cfg["sigma"], cfg["p"]
    sizes = [int(x) for x in args.sizes.split(",")]
    res = {"name": args.name, "cfg": cfg, "sizes": []}
    for n in sizes:
        T = budget(n, cfg["budget"], cfg["a"])
        tmax = int(min(args.cap, max(args.mult * T, 8 * n)))
        torch.manual_seed(n)
        s, accs, _ = grow(model, cfg, n, args.reps, tmax, sigma, p)
        f1, f2 = fractions(s, n)
        tt = time_to_pattern(accs)
        ok = [x for x in tt if x is not None]
        row = {
            "n": n, "tmax": tmax, "budget": T,
            "acc_final": float(accs[-1].mean()),
            "acc_min_last_quarter": float(accs[int(0.75 * tmax):].min()),
            "f1_mean": float(f1.mean()), "f1_sd": float(f1.std()),
            "f2_mean": float(f2.mean()), "f2_sd": float(f2.std()),
            "t_star": tt, "formed": len(ok) / len(tt),
            "t_star_median": float(np.median(ok)) if ok else None,
            "acc_curve": accs.mean(1)[np.unique(np.geomspace(1, tmax, 60).astype(int)) - 1].round(4).tolist(),
        }
        res["sizes"].append(row)
        print(f"n={n:5d} tmax={tmax:6d} acc={row['acc_final']:.3f} formed={row['formed']:.2f} "
              f"T*={row['t_star_median']} f1={row['f1_mean']:.3f}±{row['f1_sd']:.3f} "
              f"f2={row['f2_mean']:.3f}±{row['f2_sd']:.3f}", flush=True)

    # cut test: grow at n0, keep left 2/3 (and left 1/2), continue
    cuts = []
    for n0 in (48, 192):
        T = budget(n0, cfg["budget"], cfg["a"])
        tgrow = int(min(args.cap, max(args.mult * T, 8 * n0)))
        torch.manual_seed(1)
        s, accs, _ = grow(model, cfg, n0, args.reps, tgrow, sigma, p)
        for keep, side in ((2 / 3, "tail"), (1 / 2, "tail"), (2 / 3, "head"), (1 / 2, "head")):
            m = int(round(n0 * keep))
            if side == "tail":
                s2 = s[:, :, :m + 2].clone()
                s2[:, :, m + 1] = 0
                s2[:, 0, m + 1] = 1  # new wall
            else:
                s2 = s[:, :, n0 - m:n0 + 2].clone()
                s2[:, :, 0] = 0
                s2[:, 0, 0] = 1
            tm = int(min(args.cap, max(args.mult * budget(m, cfg["budget"], cfg["a"]), 8 * m)))
            s3, accs2, _ = grow(model, cfg, m, args.reps, tm, sigma, p, s0=s2)
            f1, f2 = fractions(s3, m)
            cuts.append({"n0": n0, "m": m, "side": side, "acc_before": float(accs[-1].mean()),
                         "acc_right_after_cut": float(accs2[0].mean()),
                         "acc_end": float(accs2[-1].mean()),
                         "f1": float(f1.mean()), "f2": float(f2.mean())})
            print("cut", cuts[-1], flush=True)
    res["cuts"] = cuts

    # kymographs for plotting
    for n in (48, 192):
        T = budget(n, cfg["budget"], cfg["a"])
        tmax = int(min(args.cap, max(args.mult * T, 8 * n)))
        rec_every = max(1, tmax // 400)
        torch.manual_seed(7)
        _, _, rec = grow(model, cfg, n, 1, tmax, sigma, p, record=rec_every)
        np.savez_compressed(d / f"kymo_{n}.npz", states=rec.astype(np.float16), every=rec_every)
    (d / "eval.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
