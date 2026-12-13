"""Hard torch rollout and numpy lookup-table simulation must agree exactly."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "py"))
import numpy as np
import torch
from dlca import Circuit, ca_step, wall_state
from verify_dlca import table, Sim

k = 6
torch.manual_seed(0)
c = Circuit(2, k, [24, 16], [3, 4])
for lg in c.logits:
    lg.data = torch.randn_like(lg) * 3
c.hard = True
n, W, steps = 20, 22, 30
alive = torch.zeros(1, 1, W, 1); alive[0, 0, 1:n + 1] = 1
wall = wall_state(k, "cpu")
s = (1 - alive) * wall
s = s.expand(2, 1, W, k).contiguous()
with torch.no_grad():
    for _ in range(steps):
        s = ca_step(c, s, alive, wall)
ints = (s.round().long() * (1 << torch.arange(k))).sum(-1)[:, 0].numpy()
for mi in range(2):
    tab = table(c.export(mi), k)
    al = np.zeros((1, W), bool); al[0, 1:n + 1] = True
    s0 = np.where(al, 0, 1).astype(np.uint16)
    out = Sim(tab, k).run(s0, al, steps)[0]
    print("model", mi, "agree:", bool((out == ints[mi]).all()))
