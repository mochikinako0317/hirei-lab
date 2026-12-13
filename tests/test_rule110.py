"""Stage-1 check: the gate circuit learns elementary CA rules exactly (hard = soft)."""
import sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "py"))
import torch
from dlca import Circuit


def learn(rule, seeds=(0, 1, 2, 3), iters=600):
    X = torch.tensor(list(itertools.product([0, 1], repeat=3)), dtype=torch.float32)  # (8, 3) l,c,r
    idx = (X[:, 0] * 4 + X[:, 1] * 2 + X[:, 2]).long()
    Y = ((rule >> idx) & 1).float()[:, None]
    c = Circuit(len(seeds), 1, [8, 4], list(seeds))
    opt = torch.optim.AdamW(c.parameters(), lr=0.05, betas=(0.9, 0.99), weight_decay=1e-2)
    x = X[None].expand(len(seeds), 8, 3)
    for _ in range(iters):
        loss = ((c(x) - Y) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    c.hard = True
    with torch.no_grad():
        ok = (c(x).round() == Y).all(1).all(1)
    return ok.tolist()


if __name__ == "__main__":
    for rule in (30, 90, 110, 184):
        print(rule, learn(rule))
