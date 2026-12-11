"""Follow a fine-tuning run snapshot by snapshot: does it lose scaling as it learns repair?

For each snapshot (and the starting model): accuracy at n = 384 (8× training size)
and accuracy after a tail cut and a head cut at n = 48 (keep 2/3).
Usage: python snaptrack.py NAME -> results/runs/NAME/snaptrack.json"""
import json
import sys
from pathlib import Path

import torch

from evaluate import load, grow
from nca import NCA

torch.set_num_threads(3)
ROOT = Path(__file__).resolve().parent.parent


def metrics(model, cfg):
    reps, sg, p = 4, cfg["sigma"], cfg["p"]
    torch.manual_seed(0)
    _, accs, _ = grow(model, cfg, 384, reps, 8 * 384, sg, p)
    big = float(accs[-1].mean())
    n0, out = 48, []
    s, _, _ = grow(model, cfg, n0, reps, 8 * n0, sg, p)
    for side in ("tail", "head"):
        m = 32
        if side == "tail":
            s2 = s[:, :, :m + 2].clone(); s2[:, :, m + 1] = 0; s2[:, 0, m + 1] = 1
        else:
            s2 = s[:, :, n0 - m:n0 + 2].clone(); s2[:, :, 0] = 0; s2[:, 0, 0] = 1
        _, a2, _ = grow(model, cfg, m, reps, 8 * m, sg, p, s0=s2)
        out.append(float(a2[-1].mean()))
    return big, sum(out) / 2


def main():
    name = sys.argv[1]
    model, cfg, d = load(name)
    init = NCA(cfg["channels"], cfg["hidden"])
    init.load_state_dict(torch.load(ROOT / "results" / "runs" / cfg["init"] / "model.pt"))
    rows = [{"it": 0, **dict(zip(("acc384", "repair48"), metrics(init.eval(), cfg)))}]
    for f in sorted((d / "snaps").glob("it*.pt")):
        m = NCA(cfg["channels"], cfg["hidden"])
        m.load_state_dict(torch.load(f))
        rows.append({"it": int(f.stem[2:]), **dict(zip(("acc384", "repair48"), metrics(m.eval(), cfg)))})
        print(name, rows[-1], flush=True)
    (d / "snaptrack.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
