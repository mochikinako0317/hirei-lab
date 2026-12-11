"""Can the NCA architecture represent a rule that both scales and repairs?

Teacher: the hand-made RestartCA (synchronous). For random tissues (12–48 cells),
half of them cut after the first pattern, record the teacher's band at every step.
Student: the usual NCA, trained with cross-entropy against the teacher's band at
every step (dense supervision), same walls/cut representation as ensemble.py.
If the student then scales and repairs, the architecture can represent such a
rule and the usual training simply does not find it.

Usage: python imitate.py NAME [--iters 3000] [--device cpu|cuda]
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nca import NCA, LOGIT_SCALE, masks_range, init_state, step
from restart_ca import RestartCA

ROOT = Path(__file__).resolve().parent.parent


def teacher_episode(n, cut, rng):
    """returns list of (lo, hi, band array over 1..n) per step, and cut step."""
    ca = RestartCA(n, 1.0, rng)
    T0 = 3 * n
    out = []
    for _ in range(T0):
        ca.step()
        out.append((ca.lo, ca.hi, ca.band[1:n + 1].copy()))
    tcut = None
    if cut:
        keep = random.uniform(0.4, 0.8)
        side = random.choice(["tail", "head"])
        ca.cut(keep, side)
        tcut = T0
        m = ca.hi - ca.lo + 1
        for _ in range(3 * m):
            ca.step()
            out.append((ca.lo, ca.hi, ca.band[1:n + 1].copy()))
    return out, tcut


def batch(ns, regen, rng, dev):
    eps = [teacher_episode(n, random.random() < regen, rng) for n in ns]
    T = max(len(e) for e, _ in eps)
    W = max(ns) + 2
    B = len(ns)
    lo = np.zeros((T, B), int)
    hi = np.zeros((T, B), int)
    tgt = -np.ones((T, B, W), int)
    for b, (e, _) in enumerate(eps):
        for t in range(T):
            l, h, band = e[min(t, len(e) - 1)]
            lo[t, b], hi[t, b] = l, h
            tgt[t, b, l:h + 1] = band[l - 1:h]
    return lo, hi, torch.tensor(tgt, device=dev), W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--channels", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--regen", type=float, default=0.5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    random.seed(0)
    rng = np.random.default_rng(0)
    dev = torch.device(args.device)
    model = NCA(args.channels, args.hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(args.iters * .6), int(args.iters * .85)], .3)
    out = ROOT / "results" / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"name": args.name, "budget": "lin", "a": 3.0, "sigma": 0.0, "p": 1.0, "seed": 0,
           "channels": args.channels, "hidden": args.hidden, "trainer": "imitate",
           "regen": args.regen, "iters": args.iters, "nmin": 12, "nmax": 48}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    log = open(out / "train.log", "w")
    t0 = time.time()
    for it in range(1, args.iters + 1):
        ns = [random.randint(12, 48) for _ in range(args.batch)]
        lo, hi, tgt, W = batch(ns, args.regen, rng, dev)
        T = tgt.shape[0]
        alive = masks_range(lo[0], hi[0], W, dev)
        s = init_state(alive, args.channels)
        loss, cnt, hit = 0.0, 0, 0.0
        for t in range(T):
            if t > 0 and (lo[t] != lo[t - 1]).any() or t > 0 and (hi[t] != hi[t - 1]).any():
                alive = masks_range(lo[t], hi[t], W, dev)
                s = s * alive + init_state(alive, args.channels) * (1 - alive)
            s = step(model, s, alive)
            if t % 2 == 0:
                lg = LOGIT_SCALE * s[:, 1:4]
                tg = tgt[t]
                m = (tg >= 0).float()
                ce = F.cross_entropy(lg, tg.clamp(min=0), reduction="none")
                loss = loss + (ce * m).sum() / m.sum()
                cnt += 1
                with torch.no_grad():
                    hit += (((lg.argmax(1) == tg).float() * m).sum() / m.sum()).item()
        loss = loss / cnt
        opt.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.grad /= p.grad.norm() + 1e-8
        opt.step()
        sched.step()
        if it % 25 == 0 or it <= 2:
            print(f"{it} loss {loss.item():.4f} acc {hit / cnt:.4f} {time.time() - t0:.0f}s", file=log, flush=True)
        if it % 250 == 0 or it == args.iters:
            torch.save(model.state_dict(), out / "model.pt")
    print("finished", file=log, flush=True)


if __name__ == "__main__":
    main()
