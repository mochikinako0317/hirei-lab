# Simple theory for local proportion regulation

Setting: a line of n cells, each talking only to its two neighbours once per step.
Both ends are marked by walls; cells know left from right, but not n.
Goal: k bands of equal width (k = 3 here).

## 1. Light-cone bound

After t steps a cell's state depends only on cells within distance t. Cell x
cannot know whether it lies left or right of a boundary at fn until it has
information from both walls, i.e. t ≥ max(x, n − x). The hardest cells are those
next to the boundary nearest a wall. For k = 3 the cell next to n/3 needs the
right wall, 2n/3 away:

  **T_min(k=3) = 2n/3, and in general T_min = (1 − 1/k) n.**

## 2. Signals reach the bound

Send from the left wall a signal of speed 1 and one of speed 1/2; from the right
wall the mirror image. Left speed-1/2 meets right speed-1 where x/(1/2) = (n−x)/1,
i.e. x = n/3, at t = 2n/3. Mirrored, left speed-1 meets right speed-1/2 at 2n/3.
Bands follow from which signal arrived first. Done at 2n/3, the bound.

More generally, two signals of speeds u (from left) and w (from right) meet at
x = n·u/(u + w). Any ratio u : w = f : (1 − f) puts a boundary at fn, so a
boundary position is set by a *ratio of speeds*, which is size-free.

### The learned rule (lin_clean)

The trained rule uses three signals with speeds v, v/2, v/4 with v ≈ 0.73:
- left v meets right v/2 at x = n·v/(v + v/2) = 2n/3, at t = (2n/3)/v ≈ 0.91n;
- left v/4 meets right v/2 at x = n·(v/4)/(3v/4) = n/3, at t = (n/3)/(v/4) = 4n/(3v) ≈ 1.83n.

So it is correct by the same size-free geometry, but 2.7× slower than the bound,
because the slowest signal carries the last boundary.

## 3. Precision under asynchronous updates

If each cell updates with probability p per step, a signal that needs one update
per cell travels distance d in a time that is a sum of d geometric variables:
mean d/p, variance d(1 − p)/p². Two such signals meeting after travelling ~n
cells give a meeting point whose standard deviation grows like √n:

  **absolute error ∝ √n, relative error ∝ 1/√n.**

So larger tissues are relatively *more* precise. Checked in `py/baselines.py`:
sd(b1/n) = 0.074, 0.049, 0.034, 0.024, 0.017, 0.012, 0.0089 for
n = 16 … 1024 (each doubling divides by ≈ √2).

## 4. Precision of a noisy averaged gradient

With fixed values 0 and 1 at the walls and each cell relaxing toward its
neighbours' mean with additive noise σ per step, the steady state is the line
x/n plus a discrete Gaussian free field. Its variance at an interior point is
~ σ² x(n − x)/(D n), so the fluctuation of u near x = n/3 grows like σ√n, while
the slope is 1/n. A threshold crossing at u = 1/3 therefore wanders by
δx ≈ δu · n:

  **relative error δx/n ≈ δu ∝ σ√n — it gets worse as the tissue grows.**

Settling takes ~n²/D steps. Checked in `py/baselines.py`: sd(b1/n) = 0.051,
0.057, 0.069, 0.104, 0.111 for n = 16 … 256 (σ = 0.02).

## 5. Consequences to test

| | signals | averaging |
|---|---|---|
| time | ∝ n, ≥ 2n/3 | ∝ n² |
| relative error with noise | ∝ n^(−1/2) | ∝ n^(+1/2) |
| after a cut | frozen unless signals keep coming | repairs by itself |

A rule that both *extrapolates* and *repairs* must either keep re-sending
signals (a clock and travelling waves) or average (slow, imprecise for large n).
