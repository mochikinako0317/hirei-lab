"""1D differentiable logic cellular automaton (after Miotti et al. 2025, arXiv 2506.04912).

Each cell holds k bits. A fixed-wiring circuit of two-input gates maps the bits of
(left, self, right) to the k new bits; the new state replaces the old one (no
residual). In training every gate is a softmax mixture of the 16 two-input Boolean
functions on relaxed bits in [0, 1]; at inference each gate takes its argmax and
the rule is an exact finite-state CA with 2^k states.

Bit 0 marks walls (1 in walls, forced to 0 in living cells). Bits 1-3 are read as
blue / white / red; a cell is correct only if those three bits equal the one-hot
target exactly.

K independent models (different seeds, different wirings) are trained at once.
"""
import torch
import torch.nn as nn

# every two-input gate is c0 + c1*a + c2*b + c3*a*b
GATES = torch.tensor([
    [0, 0, 0, 0],    # 0  FALSE
    [0, 0, 0, 1],    # 1  a AND b
    [0, 1, 0, -1],   # 2  a AND NOT b
    [0, 1, 0, 0],    # 3  a
    [0, 0, 1, -1],   # 4  NOT a AND b
    [0, 0, 1, 0],    # 5  b
    [0, 1, 1, -2],   # 6  XOR
    [0, 1, 1, -1],   # 7  OR
    [1, -1, -1, 1],  # 8  NOR
    [1, -1, -1, 2],  # 9  XNOR
    [1, 0, -1, 0],   # 10 NOT b
    [1, 0, -1, 1],   # 11 a OR NOT b
    [1, -1, 0, 0],   # 12 NOT a
    [1, -1, 0, 1],   # 13 NOT a OR b
    [1, 0, 0, -1],   # 14 NAND
    [1, 0, 0, 0],    # 15 TRUE
], dtype=torch.float32)
PASS_A = 3


def wiring(m, o, gen):
    """indices (a, b) for o gates reading from m inputs; every input is used if 2o >= m."""
    reps = (2 * o + m - 1) // m
    pool = torch.cat([torch.randperm(m, generator=gen) for _ in range(reps)])[: 2 * o]
    pool = pool[torch.randperm(2 * o, generator=gen)]
    a, b = pool[:o].clone(), pool[o:].clone()
    same = a == b
    b[same] = (b[same] + 1) % m
    return a, b


class Circuit(nn.Module):
    def __init__(self, K, k, widths, seeds, pass_value=10.0, init_std=0.0):
        super().__init__()
        self.K, self.k = K, k
        dims = [3 * k] + list(widths) + [k]
        self.dims = dims
        self.logits = nn.ParameterList()
        for li in range(len(dims) - 1):
            m, o = dims[li], dims[li + 1]
            ai, bi = [], []
            for s in seeds:
                g = torch.Generator().manual_seed(int(s) * 7919 + li)
                a, b = wiring(m, o, g)
                ai.append(a)
                bi.append(b)
            self.register_buffer(f"a{li}", torch.stack(ai))   # (K, o)
            self.register_buffer(f"b{li}", torch.stack(bi))
            g = torch.Generator().manual_seed(int(seeds[0]) * 31 + li)
            lg = torch.randn(K, o, 16, generator=g) * init_std
            lg[:, :, PASS_A] += pass_value
            self.logits.append(nn.Parameter(lg))
        self.register_buffer("G", GATES.clone())
        self.hard = False
        self.st = False   # straight-through: forward = hard gates, gradient = softmax
        self.tau = 1.0    # softmax temperature for soft training
        self.noise = None # per-layer Gumbel noise, fixed for one rollout (Gumbel straight-through)

    def coeffs(self, li):
        lg = self.logits[li]
        if self.hard:
            p = torch.nn.functional.one_hot(lg.argmax(-1), 16).float()
        elif self.st:
            z = lg if self.noise is None else lg + self.noise[li]
            soft = torch.softmax(z / self.tau, -1)
            p = torch.nn.functional.one_hot(z.argmax(-1), 16).float() + soft - soft.detach()
        else:
            p = torch.softmax(lg / self.tau, -1)
        return p @ self.G                                    # (K, o, 4)

    def sample_noise(self):
        self.noise = [-torch.log(-torch.log(torch.rand_like(lg).clamp(1e-9, 1 - 1e-9))) for lg in self.logits]

    def forward(self, x):
        """x: (K, N, m) in [0, 1] -> (K, N, k)"""
        for li in range(len(self.dims) - 1):
            a_idx, b_idx = getattr(self, f"a{li}"), getattr(self, f"b{li}")
            o = a_idx.shape[1]
            a = x.gather(2, a_idx[:, None, :].expand(-1, x.shape[1], o))
            b = x.gather(2, b_idx[:, None, :].expand(-1, x.shape[1], o))
            c = self.coeffs(li)[:, None]                     # (K, 1, o, 4)
            x = c[..., 0] + c[..., 1] * a + c[..., 2] * b + c[..., 3] * a * b
        return x

    def export(self, k_idx):
        """hard circuit of model k: list of (a, b, gate) per layer"""
        out = []
        for li in range(len(self.dims) - 1):
            out.append((getattr(self, f"a{li}")[k_idx].cpu().numpy(),
                        getattr(self, f"b{li}")[k_idx].cpu().numpy(),
                        self.logits[li][k_idx].argmax(-1).cpu().numpy()))
        return out


def wall_state(k, device):
    w = torch.zeros(k, device=device)
    w[0] = 1.0
    return w


def ca_step(circ, s, alive, wall, p_update=1.0):
    """s: (K, B, W, k); alive: (K, B, W, 1) or (1, B, W, 1)"""
    K, B, W, k = s.shape
    left = torch.cat([wall.expand(K, B, 1, k), s[:, :, :-1]], 2)
    right = torch.cat([s[:, :, 1:], wall.expand(K, B, 1, k)], 2)
    x = torch.cat([left, s, right], 3).reshape(K, B * W, 3 * k)
    new = circ(x).reshape(K, B, W, k)
    new = torch.cat([torch.zeros_like(new[..., :1]), new[..., 1:]], 3)
    if p_update < 1.0:
        m = (torch.rand(K, B, W, 1, device=s.device) < p_update).float()
        new = m * new + (1 - m) * s
    return alive * new + (1 - alive) * wall
