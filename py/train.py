"""Train a 1D NCA to make a French flag on tissues of random size.

Usage: python train.py NAME --budget lin|quad [--a 2] [--sigma 0.02] [--p 1.0] ...
The rule is scored at times T(n), 1.5 T(n), 2 T(n) starting from the uniform
initial state, so it must finish by T(n) and then hold the pattern.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nca import NCA, make_masks, init_state, step, logits, targets

ROOT = Path(__file__).resolve().parent.parent


def budget(n, kind, a):
    if kind == "lin":
        return max(4, int(round(a * n)))
    return max(4, int(round(a * n * n)))


def run_batch(model, ns, args, device):
    W = max(ns) + 2
    alive = make_masks(ns, W, device)
    tgt = targets(ns, W, device)
    s = init_state(alive, args.channels)
    Ts = [budget(n, args.budget, args.a) for n in ns]
    checks = {}
    for b, T in enumerate(Ts):
        for t in (T, int(1.5 * T), 2 * T):
            checks.setdefault(t, []).append(b)
    tmax = max(checks)
    loss, count, accs = 0.0, 0, []
    for t in range(1, tmax + 1):
        s = step(model, s, alive, args.sigma, args.p)
        if t in checks:
            bs = checks[t]
            lg = logits(s[bs])
            tg = tgt[bs]
            ce = F.cross_entropy(lg, tg.clamp(min=0), reduction="none")
            m = (tg >= 0).float()
            loss = loss + (ce * m).sum() / m.sum() * len(bs)
            count += len(bs)
            with torch.no_grad():
                acc = ((lg.argmax(1) == tg).float() * m).sum() / m.sum()
                accs.append(acc.item())
    return loss / count, sum(accs) / len(accs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--budget", default="lin", choices=["lin", "quad"])
    ap.add_argument("--a", type=float, default=2.0)
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--p", type=float, default=1.0)
    ap.add_argument("--nmin", type=int, default=12)
    ap.add_argument("--nmax", type=int, default=48)
    ap.add_argument("--channels", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    model = NCA(args.channels, args.hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, [int(args.iters * 0.6), int(args.iters * 0.85)], 0.3)
    out = ROOT / "results" / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    log = open(out / "train.log", "w")
    t0 = time.time()
    ema = None
    for it in range(1, args.iters + 1):
        ns = torch.randint(args.nmin, args.nmax + 1, (args.batch,)).tolist()
        loss, acc = run_batch(model, ns, args, dev)
        opt.zero_grad()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                p.grad /= p.grad.norm() + 1e-8
        opt.step()
        sched.step()
        ema = acc if ema is None else 0.95 * ema + 0.05 * acc
        if it % 50 == 0 or it <= 3 or it == 10:
            msg = f"{it} loss {loss.item():.4f} acc {acc:.4f} ema {ema:.4f} {time.time()-t0:.0f}s"
            print(msg, file=log, flush=True)
        if it % 500 == 0 or it == args.iters:
            torch.save(model.state_dict(), out / "model.pt")
    print("finished", file=log, flush=True)


if __name__ == "__main__":
    main()
