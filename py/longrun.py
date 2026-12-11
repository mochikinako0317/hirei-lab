"""Give a rule much more time than it was trained with and watch the boundaries.
Usage: python longrun.py NAME [sizes] [cap]  -> prints b1/n, b2/n at log-spaced times."""
import sys
import numpy as np
import torch
from evaluate import load, grow, fractions

torch.set_num_threads(3)
name = sys.argv[1]
sizes = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "48,96,192,384").split(",")]
cap = int(sys.argv[3]) if len(sys.argv) > 3 else 40000
model, cfg, d = load(name)
for n in sizes:
    torch.manual_seed(0)
    from nca import make_masks, init_state, step
    alive = make_masks([n] * 4, n + 2)
    s = init_state(alive, cfg["channels"])
    marks = set(np.unique(np.geomspace(n, cap, 10).astype(int)).tolist())
    out = []
    with torch.no_grad():
        for t in range(1, cap + 1):
            s = step(model, s, alive, cfg["sigma"], cfg["p"])
            if t in marks:
                f1, f2 = fractions(s, n)
                out.append(f"t={t}:{f1.mean():.3f}/{f2.mean():.3f}")
    print(name, "n=", n, " ".join(out), flush=True)
