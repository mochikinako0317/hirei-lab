"""A hand-designed local rule that both scales and repairs (existence proof).

Finite-state cells, nearest-neighbour interactions only. Written as moving
"particles" inside cells, which is the same thing as a cellular automaton whose
cell state lists the particles it holds.

Round started by an initiator cell c with direction d (away from its wall):
  F   speed 1 in direction d; clears every cell it enters (starts a new round there).
  S2  speed 1/2 in direction d; marks cells "S2 passed".
  S5  speed 1/5 in direction d; marks cells "S5 passed".
  F reflects at the far wall into R (speed 1, direction −d).
  When R reaches a cell, the cell fixes its band: S5 already passed → first third
  (counted from the initiator), else S2 passed → middle, else last third.
  R passes x at ≈ 2n − x; S2 at 2x; S5 at 5x, so the thirds fall at n/3 and 2n/3
  for any n.
Initiators: the left edge cell at t = 0, and any edge cell whose neighbour has just
become a wall (a cut). A new F overtakes and deletes particles of the old round.

Asynchrony: each cell updates with probability p per step; a particle moves only
when its cell updates.
"""
import numpy as np


class RestartCA:
    def __init__(self, n, p=1.0, rng=None):
        self.n = n
        self.p = p
        self.rng = rng or np.random.default_rng(0)
        self.lo, self.hi = 1, n            # living cells lo..hi
        self.seen2 = np.zeros(n + 2, bool)
        self.seen5 = np.zeros(n + 2, bool)
        self.orient = np.ones(n + 2, int)
        self.band = np.ones(n + 2, int)    # white until fixed
        self.parts = []                    # dicts: kind, x, d, c
        self.t = 0
        self.initiate(self.lo, +1)

    def initiate(self, c, d):
        # delete everything of older rounds in the initiator cell
        self.parts = [q for q in self.parts if q["x"] != c]
        self.seen2[c] = self.seen5[c] = True
        self.orient[c] = d
        for kind in ("F", "S2", "S5"):
            self.parts.append({"kind": kind, "x": c, "d": d, "c": 0})

    def wall(self, x):
        return x < self.lo or x > self.hi

    def cut(self, keep, side):
        m = int(round((self.hi - self.lo + 1) * keep))
        if side == "tail":
            self.hi = self.lo + m - 1
            self.parts = [q for q in self.parts if not self.wall(q["x"])]
            self.initiate(self.hi, -1)
        else:
            self.lo = self.hi - m + 1
            self.parts = [q for q in self.parts if not self.wall(q["x"])]
            self.initiate(self.lo, +1)

    def step(self):
        self.t += 1
        upd = self.rng.random(self.n + 2) < self.p
        new = []
        self.entered = set()
        fronts = [(q["x"], q["d"]) for q in self.parts if q["kind"] == "F"]
        for q in self.parts:
            x = q["x"]
            if not upd[x]:
                new.append(q)
                continue
            k = q["kind"]
            if k == "F":
                nx = x + q["d"]
                if self.wall(nx):
                    new.append({"kind": "R", "x": x, "d": -q["d"], "c": 0})
                    self.fix(x)
                else:
                    self.enter_F(nx, q["d"])
                    new.append({**q, "x": nx})
            elif k in ("S2", "S5"):
                need = 2 if k == "S2" else 5
                c = q["c"] + 1
                if c < need:
                    new.append({**q, "c": c})
                    continue
                nx = x + q["d"]
                if self.wall(nx):
                    continue
                if k == "S2":
                    self.seen2[nx] = True
                else:
                    self.seen5[nx] = True
                new.append({**q, "x": nx, "c": 0})
            else:  # R
                nx = x + q["d"]
                if self.wall(nx):
                    continue
                # an R meeting a newer F head-on is from an old round: drop it
                if any(fx in (x, nx) and fd == -q["d"] for fx, fd in fronts):
                    continue
                self.fix(nx)
                new.append({**q, "x": nx})
        # F clears the cell it entered: drop older-round particles there
        self.parts = [q for q in new if q["kind"] == "F" or q["x"] not in self.entered]

    def enter_F(self, x, d):
        self.seen2[x] = self.seen5[x] = False
        self.orient[x] = d
        self.entered.add(x)

    def fix(self, x):
        q3 = 0 if self.seen5[x] else (1 if self.seen2[x] else 2)
        self.band[x] = q3 if self.orient[x] == 1 else 2 - q3

    def accuracy(self):
        n = self.hi - self.lo + 1
        xs = (np.arange(n) + 0.5) / n
        tgt = np.digitize(xs, [1 / 3, 2 / 3])
        return float((self.band[self.lo:self.hi + 1] == tgt).mean())


def grow(n, p, steps, rng):
    ca = RestartCA(n, p, rng)
    for _ in range(steps):
        ca.step()
    return ca


def main():
    rng = np.random.default_rng(0)
    for p in (1.0, 0.5):
        print(f"--- p = {p}")
        for n in (12, 24, 48, 96, 192, 384, 768):
            accs = [grow(n, p, int(4 * n / p), rng).accuracy() for _ in range(5 if p < 1 else 1)]
            print(f"  n={n:4d} accuracy {np.mean(accs):.3f}")
        for n0 in (48, 192):
            for keep, side in ((2 / 3, "tail"), (1 / 2, "tail"), (2 / 3, "head"), (1 / 2, "head")):
                accs = []
                for _ in range(5 if p < 1 else 1):
                    ca = grow(n0, p, int(4 * n0 / p), rng)
                    ca.cut(keep, side)
                    for _ in range(int(4 * n0 / p)):
                        ca.step()
                    accs.append(ca.accuracy())
                print(f"  cut n0={n0} keep={keep:.2f} {side}: accuracy {np.mean(accs):.3f}")


if __name__ == "__main__":
    main()
