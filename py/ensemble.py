"""Train many independent NCAs at once on the GPU (grouped 1x1 convolutions).

Each model k has its own weights, its own noise level sigma_k, update probability
p_k and time budget (kind_k, a_k). All models see the same tissue sizes in a batch
but their own noise. After training each model is written as an ordinary run
directory (config.json + model.pt) so evaluate.py / probe.py work unchanged.

Usage: python ensemble.py GRIDFILE [--iters 3000] [--device cuda]
GRIDFILE lines: NAME sigma p kind a seed   (kind = lin | quad)
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import random

from nca import quantize, N_BANDS, LOGIT_SCALE, targets, make_masks, masks_range, targets_range

ROOT = Path(__file__).resolve().parent.parent


class Ensemble(nn.Module):
    def __init__(self, K, C, H, seeds):
        super().__init__()
        self.K, self.C, self.H = K, C, H
        w1 = torch.empty(K, H, 3 * C)
        b1 = torch.empty(K, H)
        for k, sd in enumerate(seeds):
            g = torch.Generator().manual_seed(int(sd))
            bound = 1 / (3 * C) ** 0.5
            w1[k] = (torch.rand(H, 3 * C, generator=g) * 2 - 1) * bound
            b1[k] = (torch.rand(H, generator=g) * 2 - 1) * bound
        self.w1 = nn.Parameter(w1)
        self.b1 = nn.Parameter(b1)
        self.w2 = nn.Parameter(torch.zeros(K, C, H))
        self.b2 = nn.Parameter(torch.zeros(K, C))

    def delta(self, s):
        # s: (B, K, C, W)
        p = F.pad(s, (1, 1))
        x = torch.cat([p[..., :-2], s, p[..., 2:]], 2)  # (B,K,3C,W)
        h = torch.relu(torch.einsum("khc,bkcw->bkhw", self.w1, x) + self.b1[None, :, :, None])
        return torch.einsum("kch,bkhw->bkcw", self.w2, h) + self.b2[None, :, :, None]

    def export(self, k):
        return {"l1.weight": self.w1[k].detach().cpu()[:, :, None].clone(),
                "l1.bias": self.b1[k].detach().cpu().clone(),
                "l2.weight": self.w2[k].detach().cpu()[:, :, None].clone(),
                "l2.bias": self.b2[k].detach().cpu().clone()}


def budget_t(n, kind, a):
    return max(4, int(round(a * n))) if kind == "lin" else max(4, int(round(a * n * n)))


def plan_batch(ns, cfgs, regen):
    """per sample: list of phases (t_start, lo, hi) and check times per model.
    With probability regen a sample is cut after its first pattern: keep a random
    40-80 % from the left or from the right."""
    plans = []
    for n in ns:
        ph = [(0, 1, n)]
        if random.random() < regen:
            keep = max(6, int(round(n * random.uniform(0.4, 0.8))))
            if random.random() < 0.5:
                ph.append((None, 1, keep))          # tail removed
            else:
                ph.append((None, n - keep + 1, n))  # head removed
        plans.append(ph)
    checks = {}
    tcut = {}
    for k, c in enumerate(cfgs):
        for b, ph in enumerate(plans):
            T0 = budget_t(ph[0][2], c["kind"], c["a"])
            for t in (T0, int(1.5 * T0), 2 * T0):
                checks.setdefault(t, []).append((b, k, 0))
            if len(ph) > 1:
                m = ph[1][2] - ph[1][1] + 1
                Tm = budget_t(m, c["kind"], c["a"])
                tc = 2 * T0
                tcut[(b, k)] = tc
                for t in (tc + Tm, tc + int(1.5 * Tm), tc + 2 * Tm):
                    checks.setdefault(t, []).append((b, k, 1))
    return plans, checks, tcut


def run_batch(model, ns, cfgs, dev, sig, pu, regen=0.0):
    K, C = model.K, model.C
    B = len(ns)
    W = max(ns) + 2
    plans, checks, tcut = plan_batch(ns, cfgs, regen)
    lo0 = [ph[0][1] for ph in plans]
    hi0 = [ph[0][2] for ph in plans]
    alive = masks_range(lo0, hi0, W, dev)[:, None].expand(B, K, 1, W).contiguous()
    tg0 = targets_range(lo0, hi0, W, dev)
    cut = [b for b, ph in enumerate(plans) if len(ph) > 1]
    if cut:
        lo1 = [plans[b][1][1] for b in cut]
        hi1 = [plans[b][1][2] for b in cut]
        alive1 = masks_range(lo1, hi1, W, dev)  # (len(cut),1,W)
        tg1 = targets_range(lo1, hi1, W, dev)
        row1 = {b: i for i, b in enumerate(cut)}
    cut_at = {}
    for (b, k), tc in tcut.items():
        cut_at.setdefault(tc, []).append((b, k))
    s = torch.zeros(B, K, C, W, device=dev)
    s[:, :, 0] = 1 - alive[:, :, 0]
    tmax = max(checks)
    loss = torch.zeros(K, device=dev)
    cnt = torch.zeros(K, device=dev)
    acc = torch.zeros(K, device=dev)
    chan = (torch.arange(C, device=dev) > 0).float()[None, None, :, None]
    for t in range(1, tmax + 1):
        if t - 1 in cut_at:
            alive = alive.clone()
            s = s.clone()
            for b, k in cut_at[t - 1]:
                a1 = alive1[row1[b]]
                alive[b, k] = a1
                dead = (1 - a1)
                s[b, k] = s[b, k] * a1
                s[b, k, 0] = dead[0]
        ds = model.delta(s)
        ds = torch.cat([torch.zeros_like(ds[:, :, :1]), ds[:, :, 1:]], 2)
        upd = (torch.rand(B, K, 1, W, device=dev) < pu[None, :, None, None]).float()
        s_new = s + ds * upd + sig[None, :, None, None] * torch.randn_like(s) * chan
        s_new = quantize(s_new.clamp(-1, 1), getattr(model, "quant", 0), getattr(model, "qlam", 1.0))
        s = s_new * alive + s * (1 - alive)
        if t in checks:
            bkp = checks[t]
            b_idx = torch.tensor([x[0] for x in bkp], device=dev)
            k_idx = torch.tensor([x[1] for x in bkp], device=dev)
            lg = LOGIT_SCALE * s[b_idx, k_idx, 1:1 + N_BANDS]
            tg = torch.stack([tg0[b] if ph == 0 else tg1[row1[b]] for b, _, ph in bkp])
            ce = F.cross_entropy(lg, tg.clamp(min=0), reduction="none")
            m = (tg >= 0).float()
            per = (ce * m).sum(1) / m.sum(1)
            loss = loss.index_add(0, k_idx, per)
            cnt = cnt.index_add(0, k_idx, torch.ones_like(per))
            with torch.no_grad():
                a_ = ((lg.argmax(1) == tg).float() * m).sum(1) / m.sum(1)
                acc = acc.index_add(0, k_idx, a_)
    return loss / cnt, (acc / cnt).detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--nmin", type=int, default=12)
    ap.add_argument("--nmax", type=int, default=48)
    ap.add_argument("--channels", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--regen", type=float, default=0.0)
    ap.add_argument("--quant", type=int, default=0, help="round states to this many levels (straight-through)")
    ap.add_argument("--qramp", type=float, default=0.0, help="ramp rounding strength 0 -> 1 over this fraction of iterations")
    ap.add_argument("--logsize", action="store_true", help="sample tissue sizes log-uniformly in nmin..nmax")
    ap.add_argument("--ramp", type=float, default=0.0, help="grow nmax from 2*nmin to nmax over this fraction of iterations")
    ap.add_argument("--mix", default="", help="LO:HI:FRAC — that fraction of iterations uses tissues LO..HI")
    ap.add_argument("--snap", type=int, default=0, help="also save a copy every SNAP iterations")
    args = ap.parse_args()
    cfgs = []
    for line in Path(args.grid).read_text().split("\n"):
        if line.strip() and not line.startswith("#"):
            parts = line.split()
            name, sg, p, kind, a, seed = parts[:6]
            cfgs.append({"name": name, "sigma": float(sg), "p": float(p), "kind": kind,
                         "a": float(a), "seed": int(seed),
                         "init": parts[6] if len(parts) > 6 else None})
    K = len(cfgs)
    dev = torch.device(args.device)
    torch.manual_seed(sum(c["seed"] for c in cfgs) + K)
    random.seed(K)
    model = Ensemble(K, args.channels, args.hidden, [c["seed"] * 1000 + k for k, c in enumerate(cfgs)]).to(dev)
    model.quant = args.quant
    with torch.no_grad():
        for k, c in enumerate(cfgs):
            if c["init"]:
                sd = torch.load(ROOT / "results" / "runs" / c["init"] / "model.pt", map_location="cpu")
                model.w1[k] = sd["l1.weight"][:, :, 0].to(dev)
                model.b1[k] = sd["l1.bias"].to(dev)
                model.w2[k] = sd["l2.weight"][:, :, 0].to(dev)
                model.b2[k] = sd["l2.bias"].to(dev)
    sig = torch.tensor([c["sigma"] for c in cfgs], device=dev)
    pu = torch.tensor([c["p"] for c in cfgs], device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, [int(args.iters * 0.6), int(args.iters * 0.85)], 0.3)
    tag = Path(args.grid).stem
    logf = open(ROOT / "results" / f"ensemble_{tag}.log", "w")
    t0 = time.time()

    def save():
        for k, c in enumerate(cfgs):
            d = ROOT / "results" / "runs" / c["name"]
            d.mkdir(parents=True, exist_ok=True)
            cfg = {"name": c["name"], "budget": c["kind"], "a": c["a"], "sigma": c["sigma"],
                   "p": c["p"], "seed": c["seed"], "nmin": args.nmin, "nmax": args.nmax,
                   "channels": args.channels, "hidden": args.hidden, "batch": args.batch,
                   "iters": args.iters, "lr": args.lr, "trainer": "ensemble", "grid": tag,
                   "regen": args.regen, "init": c["init"], "mix": args.mix, "logsize": args.logsize, "quant": args.quant, "qramp": args.qramp, "ramp": args.ramp}
            (d / "config.json").write_text(json.dumps(cfg, indent=1))
            torch.save(model.export(k), d / "model.pt")

    for it in range(1, args.iters + 1):
        model.qlam = min(1.0, it / (args.qramp * args.iters)) if args.qramp > 0 else 1.0
        if args.mix and random.random() < float(args.mix.split(":")[2]):
            lo_, hi_ = (int(x) for x in args.mix.split(":")[:2])
            ns = torch.randint(lo_, hi_ + 1, (max(4, args.batch // 2),)).tolist()
        else:
            hi = args.nmax
            if args.ramp > 0:
                f = min(1.0, it / (args.ramp * args.iters))
                hi = int(round(2 * args.nmin * (args.nmax / (2 * args.nmin)) ** f))
            if args.logsize:
                lo_l, hi_l = math.log(args.nmin), math.log(hi + 1)
                ns = [int(math.exp(lo_l + (hi_l - lo_l) * random.random())) for _ in range(args.batch)]
            else:
                ns = torch.randint(args.nmin, hi + 1, (args.batch,)).tolist()
        loss, acc = run_batch(model, ns, cfgs, dev, sig, pu, args.regen)
        opt.zero_grad()
        loss.sum().backward()
        with torch.no_grad():
            for p in model.parameters():
                g = p.grad
                norm = g.reshape(K, -1).norm(dim=1).reshape(-1, *([1] * (g.dim() - 1)))
                p.grad = g / (norm + 1e-8)
        opt.step()
        sched.step()
        if it % 50 == 0 or it <= 2:
            a = acc.cpu().numpy()
            print(f"{it} {time.time()-t0:.0f}s acc " + " ".join(f"{x:.3f}" for x in a), file=logf, flush=True)
        if it % 500 == 0 or it == args.iters:
            save()
        if args.snap and it % args.snap == 0:
            for k, c in enumerate(cfgs):
                d = ROOT / "results" / "runs" / c["name"] / "snaps"
                d.mkdir(parents=True, exist_ok=True)
                torch.save(model.export(k), d / f"it{it:05d}.pt")
    print("finished", file=logf, flush=True)


if __name__ == "__main__":
    main()
