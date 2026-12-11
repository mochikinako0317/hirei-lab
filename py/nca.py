"""1D neural cellular automaton for the French flag problem.

Layout of one tissue in a row of width W:
  index 0            left wall
  1 .. n             living cells
  n+1 .. W-1         wall / outside
Walls hold a fixed state (channel 0 = 1, everything else 0). Living cells keep
channel 0 at 0 and can change every other channel. Channels 1..3 are read out as
blue / white / red. Cells see only themselves and their two neighbours, and they
are polar (the rule treats the left and right neighbour differently).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_BANDS = 3
LOGIT_SCALE = 6.0


class NCA(nn.Module):
    def __init__(self, channels=16, hidden=64):
        super().__init__()
        self.C = channels
        self.l1 = nn.Conv1d(3 * channels, hidden, 1)
        self.l2 = nn.Conv1d(hidden, channels, 1)
        nn.init.zeros_(self.l2.weight)
        nn.init.zeros_(self.l2.bias)

    def delta(self, s):
        p = F.pad(s, (1, 1))
        x = torch.cat([p[:, :, :-2], s, p[:, :, 2:]], 1)
        return self.l2(torch.relu(self.l1(x)))


def make_masks(ns, width, device="cpu"):
    """alive (B,1,W) float mask for each tissue size in ns."""
    idx = torch.arange(width, device=device)[None, :]
    n = torch.as_tensor(ns, device=device)[:, None]
    alive = ((idx >= 1) & (idx <= n)).float()
    return alive[:, None, :]


def wall_state(B, C, W, device="cpu"):
    w = torch.zeros(B, C, W, device=device)
    w[:, 0] = 1.0
    return w


def init_state(alive, C):
    B, _, W = alive.shape
    return wall_state(B, C, W, alive.device) * (1 - alive)


def quantize(x, levels, lam=1.0):
    """round to `levels` evenly spaced values in [-1, 1]; straight-through gradient.
    lam < 1 moves only part of the way to the grid (used to anneal in training)."""
    if not levels or lam <= 0:
        return x
    q = torch.round((x + 1) * (levels - 1) / 2) * 2 / (levels - 1) - 1
    return x + lam * (q - x).detach()


def step(model, s, alive, sigma=0.0, p_update=1.0):
    ds = model.delta(s)
    ds[:, 0] = 0
    if p_update < 1.0:
        m = (torch.rand_like(alive) < p_update).float()
        ds = ds * m
    s_new = s + ds
    if sigma > 0:
        noise = sigma * torch.randn_like(s)
        noise[:, 0] = 0
        s_new = s_new + noise
    s_new = quantize(s_new.clamp(-1.0, 1.0), getattr(model, "quant", 0))
    return s_new * alive + s * (1 - alive)


def logits(s):
    return LOGIT_SCALE * s[:, 1:1 + N_BANDS]


def targets(ns, width, device="cpu"):
    """band index for every position (−1 outside the tissue)."""
    idx = torch.arange(width, device=device)[None, :].float()
    n = torch.as_tensor(ns, device=device)[:, None].float()
    x = (idx - 0.5) / n  # cell i occupies ((i-1)/n, i/n); centre (i-0.5)/n
    band = torch.clamp((x * N_BANDS).floor().long(), 0, N_BANDS - 1)
    alive = (idx >= 1) & (idx <= n)
    return torch.where(alive, band, torch.full_like(band, -1))


def band_fractions(s, ns):
    """fraction of cells predicted in band 0 and in bands 0..1, per tissue."""
    pred = logits(s).argmax(1)  # (B,W)
    out = []
    for b, n in enumerate(ns):
        p = pred[b, 1:n + 1]
        out.append(((p == 0).float().mean().item(),
                    (p <= 1).float().mean().item()))
    return out


def masks_range(lo, hi, width, device="cpu"):
    """alive (B,1,W) for living cells lo..hi (inclusive) in each row."""
    idx = torch.arange(width, device=device)[None, :]
    lo = torch.as_tensor(lo, device=device)[:, None]
    hi = torch.as_tensor(hi, device=device)[:, None]
    return ((idx >= lo) & (idx <= hi)).float()[:, None, :]


def targets_range(lo, hi, width, device="cpu"):
    idx = torch.arange(width, device=device)[None, :].float()
    lo_ = torch.as_tensor(lo, device=device)[:, None].float()
    hi_ = torch.as_tensor(hi, device=device)[:, None].float()
    n = hi_ - lo_ + 1
    x = (idx - lo_ + 0.5) / n
    band = torch.clamp((x * N_BANDS).floor().long(), 0, N_BANDS - 1)
    alive = (idx >= lo_) & (idx <= hi_)
    return torch.where(alive, band, torch.full_like(band, -1))
