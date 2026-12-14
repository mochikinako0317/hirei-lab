"""numba fitness for evo.py: each tissue row is a set of k uint64 bit-planes (cell i = bit i).
Same dynamics and scoring as evo.Evaluator (checked in tests/test_evo_consistency.py)."""
import numpy as np
from numba import njit

FULL = np.uint64(0xFFFFFFFFFFFFFFFF)


@njit(cache=True)
def popcount(x):
    c = 0
    while x:
        x &= x - np.uint64(1)
        c += 1
    return c


@njit(cache=True)
def gate(f, a, b):
    if f == 0:
        return np.uint64(0)
    if f == 1:
        return a & b
    if f == 2:
        return a & ~b
    if f == 3:
        return a
    if f == 4:
        return ~a & b
    if f == 5:
        return b
    if f == 6:
        return a ^ b
    if f == 7:
        return a | b
    if f == 8:
        return ~(a | b)
    if f == 9:
        return ~(a ^ b)
    if f == 10:
        return ~b
    if f == 11:
        return a | ~b
    if f == 12:
        return ~a
    if f == 13:
        return ~a | b
    if f == 14:
        return ~(a & b)
    return FULL


@njit(cache=True)
def fitness_core(act_v, act_f, act_a, act_b, outs, k, nval, alive0, T,
                 ch_t, ch_r, ch_m, ck_t, ck_r, ck_mask, ck_tb, ck_tw, ck_tr, ck_m):
    R = alive0.shape[0]
    alive = alive0.copy()
    planes = np.zeros((R, k), dtype=np.uint64)
    for r in range(R):
        planes[r, 0] = ~alive[r]
    val = np.zeros(nval, dtype=np.uint64)
    ci = 0
    ki = 0
    score = 0.0
    for t in range(1, T + 1):
        while ci < ch_t.shape[0] and ch_t[ci] == t - 1:
            alive[ch_r[ci]] = ch_m[ci]
            ci += 1
        for r in range(R):
            for j in range(k):
                p = planes[r, j]
                left = p << np.uint64(1)
                right = p >> np.uint64(1)
                if j == 0:
                    left |= np.uint64(1)
                    right |= np.uint64(1) << np.uint64(63)
                val[j] = left
                val[k + j] = p
                val[2 * k + j] = right
            for i in range(act_v.shape[0]):
                val[act_v[i]] = gate(act_f[i], val[act_a[i]], val[act_b[i]])
            al = alive[r]
            planes[r, 0] = ~al
            for j in range(1, k):
                planes[r, j] = val[outs[j - 1]] & al
        while ki < ck_t.shape[0] and ck_t[ki] == t:
            r = ck_r[ki]
            m = ck_mask[ki]
            ok = ~(planes[r, 1] ^ ck_tb[ki]) & ~(planes[r, 2] ^ ck_tw[ki]) & ~(planes[r, 3] ^ ck_tr[ki]) & m
            score += popcount(ok) / ck_m[ki]
            ki += 1
    return score / ck_t.shape[0]


class FastEvaluator:
    def __init__(self, rows, k):
        self.k = k
        W = max(ph[0][2] for ph, _ in rows) + 2
        assert W <= 64
        R = len(rows)
        self.alive0 = np.zeros(R, dtype=np.uint64)
        ch, ck = [], []
        bit = lambda lo, hi: sum(1 << i for i in range(lo, hi + 1))
        for r, (ph, cks) in enumerate(rows):
            self.alive0[r] = np.uint64(bit(ph[0][1], ph[0][2]))
            for t0, lo, hi in ph[1:]:
                ch.append((t0, r, bit(lo, hi)))
            for t, phi in cks:
                _, lo, hi = ph[phi]
                m = hi - lo + 1
                band = np.minimum(((np.arange(m) + 0.5) / m * 3).astype(int), 2)
                tb = sum(1 << (lo + i) for i in range(m) if band[i] == 0)
                tw = sum(1 << (lo + i) for i in range(m) if band[i] == 1)
                tr = sum(1 << (lo + i) for i in range(m) if band[i] == 2)
                ck.append((t, r, bit(lo, hi), tb, tw, tr, m))
        ch.sort()
        ck.sort()
        u = lambda xs: np.array(xs, dtype=np.uint64)
        self.ch_t = np.array([c[0] for c in ch], dtype=np.int64)
        self.ch_r = np.array([c[1] for c in ch], dtype=np.int64)
        self.ch_m = u([c[2] for c in ch])
        self.ck_t = np.array([c[0] for c in ck], dtype=np.int64)
        self.ck_r = np.array([c[1] for c in ck], dtype=np.int64)
        self.ck_mask, self.ck_tb, self.ck_tw, self.ck_tr = (u([c[i] for c in ck]) for i in (2, 3, 4, 5))
        self.ck_m = np.array([c[6] for c in ck], dtype=np.float64)
        self.T = int(self.ck_t.max())

    def fitness(self, g):
        act = g.active()
        act_v = np.array(act, dtype=np.int64)
        act_f = np.array([g.f[v - g.ni] for v in act], dtype=np.int64)
        act_a = np.array([g.a[v - g.ni] for v in act], dtype=np.int64)
        act_b = np.array([g.b[v - g.ni] for v in act], dtype=np.int64)
        outs = np.array(g.out, dtype=np.int64)
        return fitness_core(act_v, act_f, act_a, act_b, outs, g.k, g.ni + g.N, self.alive0, self.T,
                            self.ch_t, self.ch_r, self.ch_m, self.ck_t, self.ck_r, self.ck_mask,
                            self.ck_tb, self.ck_tw, self.ck_tr, self.ck_m)
