"""Two hand-made reference mechanisms, run under the same kinds of noise.

signals:  from each wall a fast (speed 1) and a slow (speed 1/2) signal start at t=0.
          left-slow meets right-fast at n/3 at time 2n/3 (the light-cone limit);
          left-fast meets right-slow at 2n/3. A cell's band is fixed by which
          signal reached it first. Asynchrony: each cell updates with prob p per
          step, so a signal advances only when the cell holding it updates.
average:  u_0 = 0, u_{n+1} = 1, every cell moves toward the mean of its
          neighbours (rate D) plus Gaussian noise sigma; band = thresholds 1/3, 2/3.

Prints time to pattern and the spread of the boundary positions versus n.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)


def signals(n, p, reps):
    """returns boundary positions (b1, b2) in units of n, and finishing time."""
    out = []
    for _ in range(reps):
        # positions of the four fronts; slow signals need two updates per move
        xl_fast, xl_slow, xr_fast, xr_slow = 0.0, 0.0, n + 1.0, n + 1.0
        cl, cr = 0, 0
        b1 = b2 = None
        t = 0
        while b1 is None or b2 is None:
            t += 1
            u = rng.random(4) < p
            if b2 is None:
                xl_fast += u[0]
            if b1 is None:
                cl += u[1]
                if cl == 2:
                    xl_slow += 1
                    cl = 0
                xr_fast -= u[2]
            if b2 is None:
                cr += u[3]
                if cr == 2:
                    xr_slow -= 1
                    cr = 0
            if b1 is None and xr_fast <= xl_slow:
                b1, t1 = (xl_slow + xr_fast) / 2, t
            if b2 is None and xl_fast >= xr_slow:
                b2, t2 = (xl_fast + xr_slow) / 2, t
        out.append((b1 / n, b2 / n, max(t1, t2)))
    return np.array(out)


def average(n, sigma, reps, D=0.45, tmax=None, read_every=1):
    """noisy relaxation; returns boundary positions at the end and the time
    the mean profile first gets within 1/(6n)·n of linear (pattern time)."""
    tmax = tmax or int(3 * n * n)
    u = np.zeros((reps, n + 2))
    u[:, -1] = 1
    target = np.arange(n + 2) / (n + 1)
    tdone = None
    for t in range(1, tmax + 1):
        lap = u[:, :-2] - 2 * u[:, 1:-1] + u[:, 2:]
        u[:, 1:-1] += D * lap + sigma * rng.standard_normal((reps, n))
        np.clip(u[:, 1:-1], 0, 1, out=u[:, 1:-1])
        if tdone is None and t % 10 == 0:
            band = np.digitize(u[:, 1:-1], [1 / 3, 2 / 3])
            tb = np.digitize(target[1:-1], [1 / 3, 2 / 3])
            if (band == tb).mean() >= 0.95:
                tdone = t
    band = np.digitize(u[:, 1:-1], [1 / 3, 2 / 3])
    b1 = (band == 0).mean(1)
    b2 = (band <= 1).mean(1)
    return np.c_[b1, b2], tdone


def main():
    res = {"signals": [], "average": []}
    for n in (16, 32, 64, 128, 256, 512, 1024):
        r = signals(n, 0.5, 200)
        res["signals"].append({"n": n, "b1_sd": float(r[:, 0].std()), "b2_sd": float(r[:, 1].std()),
                               "b1": float(r[:, 0].mean()), "t_mean": float(r[:, 2].mean())})
        print("signals", res["signals"][-1], flush=True)
    for n in (16, 32, 64, 128, 256):
        r, td = average(n, 0.02, 64)
        res["average"].append({"n": n, "b1_sd": float(r[:, 0].std()), "b2_sd": float(r[:, 1].std()),
                               "b1": float(r[:, 0].mean()), "t_done": td})
        print("average", res["average"][-1], flush=True)
    (ROOT / "results" / "baselines.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
