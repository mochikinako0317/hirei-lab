"""Train K 1D DiffLogic CA models at once on the proportion task.

python train_dlca.py NAME --k 8 --widths 64,64,32 --seeds 0,1,2,3 [--p 0.5] [--regen 0.5]
Saves results/dl_runs/NAME/{config.json, model.pt}; log results/dl_runs/NAME/train.log
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from dlca import Circuit, ca_step, wall_state

ROOT = Path(__file__).resolve().parent.parent


def plan(ns, regen, a):
    """per sample: phases [(t_start, lo, hi)], check times [(t, phase)]"""
    out = []
    for n in ns:
        T0 = a * n
        ph = [(0, 1, n)]
        ck = [(T0, 0), (int(1.5 * T0), 0), (2 * T0, 0)]
        if random.random() < regen:
            keep = max(6, int(round(n * random.uniform(0.4, 0.8))))
            tc = 2 * T0
            if random.random() < 0.5:
                ph.append((tc, 1, keep))
            else:
                ph.append((tc, n - keep + 1, n))
            Tm = a * keep
            ck = ck[:2] + [(tc + Tm, 1), (tc + int(1.5 * Tm), 1), (tc + 2 * Tm, 1)]
        out.append((ph, ck))
    return out


def masks(ph, W, dev):
    """alive (W,) and one-hot target (W,3) of a phase"""
    _, lo, hi = ph
    alive = torch.zeros(W, device=dev)
    alive[lo:hi + 1] = 1
    m = hi - lo + 1
    i = torch.arange(W, device=dev).float() - lo
    band = ((i + 0.5) / m * 3).floor().clamp(0, 2).long()
    tgt = torch.nn.functional.one_hot(band, 3).float()
    return alive, tgt


def rollout(circ, ns, plans, k, dev, p_update, train=True, bin_w=0.0):
    K = circ.K
    B, W = len(ns), max(ns) + 2
    wall = wall_state(k, dev)
    ph_masks = [[masks(ph, W, dev) for ph in pl[0]] for pl in plans]
    cur = [0] * B
    alive = torch.stack([pm[0][0] for pm in ph_masks])[None, :, :, None]
    s = (1 - alive) * wall
    s = s.expand(K, B, W, k).contiguous()
    T = max(t for _, ck in plans for t, _ in ck)
    checks = {}
    for b, (_, ck) in enumerate(plans):
        for t, phi in ck:
            checks.setdefault(t, []).append((b, phi))
    cut_at = {}
    for b, (ph, _) in enumerate(plans):
        if len(ph) > 1:
            cut_at.setdefault(ph[1][0], []).append(b)
    loss = torch.zeros(K, device=dev)
    hit = torch.zeros(K, device=dev)
    n_ck = 0
    for t in range(1, T + 1):
        if t - 1 in cut_at:
            al = alive[0, :, :, 0].clone()
            for b in cut_at[t - 1]:
                cur[b] = 1
                al[b] = ph_masks[b][1][0]
            alive = al[None, :, :, None]
        if train:
            s = checkpoint(ca_step, circ, s, alive, wall, p_update, use_reentrant=False)
        else:
            s = ca_step(circ, s, alive, wall, p_update)
        if bin_w > 0:
            loss = loss + bin_w * (s * (1 - s))[..., 1:].mean((1, 2, 3)) * 4 * len(checks) / T
        if t in checks:
            for b, phi in checks[t]:
                a_m, tgt = ph_masks[b][phi]
                cells = a_m.bool()
                y = s[:, b, cells, 1:4]                           # (K, m, 3)
                loss = loss + ((y - tgt[cells]) ** 2).sum((1, 2)) / cells.sum()
                ok = ((y > 0.5).float() == tgt[cells]).all(-1).float().mean(-1)
                hit = hit + ok
                n_ck += 1
    return loss / n_ck, hit / n_ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--widths", default="64,64,32")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--p", type=float, default=1.0)
    ap.add_argument("--regen", type=float, default=0.0)
    ap.add_argument("--a", type=int, default=2)
    ap.add_argument("--nmin", type=int, default=12)
    ap.add_argument("--nmax", type=int, default=48)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--bin", type=float, default=0.0, help="weight of the penalty on non-binary states")
    ap.add_argument("--tau0", type=float, default=1.0)
    ap.add_argument("--tau1", type=float, default=1.0, help="temperature at the end (geometric schedule)")
    ap.add_argument("--init", default="", help="start from results/dl_runs/INIT/model.pt (same k, widths, seeds)")
    ap.add_argument("--gnorm", action="store_true", help="normalise each model's gradient to unit norm (drop non-finite)")
    ap.add_argument("--gumbel", action="store_true", help="Gumbel noise on gate logits, fixed per rollout (use with --st)")
    ap.add_argument("--pass_value", type=float, default=10.0)
    ap.add_argument("--init_std", type=float, default=0.0)
    ap.add_argument("--st", action="store_true", help="straight-through training (forward runs the hard rule)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = torch.device(args.device)
    seeds = [int(x) for x in args.seeds.split(",")]
    widths = [int(x) for x in args.widths.split(",")] if args.widths else []
    torch.manual_seed(seeds[0])
    random.seed(seeds[0])
    circ = Circuit(len(seeds), args.k, widths, seeds, args.pass_value, args.init_std).to(dev)
    circ.st = args.st
    if args.init:
        circ.load_state_dict(torch.load(ROOT / "results" / "dl_runs" / args.init / "model.pt", map_location=dev))
    opt = torch.optim.AdamW(circ.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-2)
    out = ROOT / "results" / "dl_runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(args), seeds=seeds, widths=widths, dims=circ.dims)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    log = open(out / "train.log", "a")
    t0 = time.time()
    for it in range(1, args.iters + 1):
        circ.tau = args.tau0 * (args.tau1 / args.tau0) ** ((it - 1) / max(1, args.iters - 1))
        ns = [random.randint(args.nmin, args.nmax) for _ in range(args.batch)]
        plans = plan(ns, args.regen, args.a)
        circ.hard = False
        if args.gumbel:
            circ.sample_noise()
        loss, soft_acc = rollout(circ, ns, plans, args.k, dev, args.p, train=True, bin_w=args.bin)
        opt.zero_grad()
        loss.sum().backward()
        if args.gnorm:
            gs = [p.grad.nan_to_num(0.0, 0.0, 0.0) for p in circ.parameters()]
            nrm = torch.sqrt(sum((g ** 2).sum((1, 2)) for g in gs)) + 1e-8      # per model
            for p, g in zip(circ.parameters(), gs):
                p.grad = g / nrm[:, None, None]
        else:
            for p in circ.parameters():
                p.grad.clamp_(-100, 100)
        opt.step()
        if it % 50 == 0 or it <= 2:
            circ.hard = True
            with torch.no_grad():
                _, hard_acc = rollout(circ, ns, plans, args.k, dev, args.p, train=False)
            circ.hard = False
            line = (f"{it} {time.time() - t0:.0f}s loss " + " ".join(f"{x:.3f}" for x in loss.tolist())
                    + " | hard " + " ".join(f"{x:.3f}" for x in hard_acc.tolist()) + f" | tau {circ.tau:.3f}")
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
        if it % 250 == 0 or it == args.iters:
            torch.save(circ.state_dict(), out / "model.pt")
    log.write("finished\n")
    log.close()


if __name__ == "__main__":
    main()
