"""Does the hand-made restart rule satisfy the *training* objective?
Checks accuracy at T, 1.5T, 2T after a blank start (T = 2n) and at the same
multiples of T(m) after a cut, as in ensemble.py, for n = 12..48 (sync)."""
import numpy as np
from restart_ca import RestartCA

A = 2


def run(n, cut=None):
    ca = RestartCA(n, 1.0, np.random.default_rng(0))
    T = A * n
    acc = {}
    if cut is None:
        for t in range(1, 2 * T + 1):
            ca.step()
            if t in (T, int(1.5 * T), 2 * T):
                acc[t / T] = ca.accuracy()
        return acc
    keep, side = cut
    for _ in range(2 * T):
        ca.step()
    ca.cut(keep, side)
    m = ca.hi - ca.lo + 1
    Tm = A * m
    for t in range(1, 2 * Tm + 1):
        ca.step()
        if t in (Tm, int(1.5 * Tm), 2 * Tm):
            acc[t / Tm] = ca.accuracy()
    return acc


def first_correct(n, cut=None, a_max=6):
    """smallest a (step multiple of size) at which the pattern is exact."""
    ca = RestartCA(n, 1.0, np.random.default_rng(0))
    if cut:
        for _ in range(4 * n):
            ca.step()
        ca.cut(*cut)
    m = ca.hi - ca.lo + 1
    for t in range(1, a_max * m + 1):
        ca.step()
        if ca.accuracy() == 1.0:
            return t / m
    return None


if __name__ == "__main__":
    for label, cut in [("blank", None), ("tail 0.6", (0.6, "tail")), ("head 0.6", (0.6, "head")),
                       ("tail 0.4", (0.4, "tail")), ("head 0.4", (0.4, "head"))]:
        rows = [run(n, cut) for n in range(12, 49)]
        mean = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
        fc = [first_correct(n, cut) for n in (12, 24, 48)]
        print(f"{label:9s}", " ".join(f"{k:.1f}T:{v:.3f}" for k, v in mean.items()),
              " first exact (steps/size) at n=12,24,48:", fc)
