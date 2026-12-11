"""Measure band-front speeds of a rule on one large tissue (deterministic part).
Blue grows from the left wall, red from the right; each stops when the boundary
is set. Reports speeds and stop times, and the implied speed of the unseen
signal that stopped each front (distance to the far wall / stop time).
Usage: python fronts.py NAME [n]"""
import sys
import json
import numpy as np
import torch
from evaluate import load
from nca import make_masks, init_state, step, logits

torch.set_num_threads(2)
name = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 384
model, cfg, d = load(name)
alive = make_masks([n], n + 2)
s = init_state(alive, cfg["channels"])
torch.manual_seed(0)
T = 6 * n
B, R = [], []
with torch.no_grad():
    for t in range(T):
        s = step(model, s, alive, cfg["sigma"], cfg["p"])
        p = logits(s).argmax(1)[0, 1:n + 1].numpy()
        B.append((p == 0).sum()); R.append((p == 2).sum())
B, R = np.array(B), np.array(R)


def front(x):
    final = x[-1]
    stop = int(np.argmax(x >= final - 1)) + 1  # first time within 1 cell of final
    i0 = int(np.argmax(x >= 0.1 * final))
    i1 = int(np.argmax(x >= 0.8 * final))
    v = (x[i1] - x[i0]) / max(1, i1 - i0)
    return float(final), stop, float(v)


fb, tb, vb = front(B)
fr, tr, vr = front(R)
res = {"name": name, "n": n, "blue": fb / n, "red": fr / n, "t_blue_stop": tb, "t_red_stop": tr,
       "v_blue": vb, "v_red": vr,
       "implied_from_right_at_blue": (n - fb) / tb, "implied_from_left_at_red": (n - fr) / tr}
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}))
