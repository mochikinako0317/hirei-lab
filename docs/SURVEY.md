# Survey and research questions

Written before any code, 2026-12-10.

## The problem

Wolpert's French flag problem asks how a line of identical cells can split into
three bands (blue, white, red) whose widths are a fixed *fraction* of the tissue,
whatever its size. Real embryos do this. Frog and fly embryos of different sizes
place their boundaries at the same relative position (scaling, or proportion
regulation), and planarian fragments re-proportion after being cut.

The hard part is that no cell knows how big the tissue is. Some signal has to
carry information about the far ends to every cell.

## Prior work, grouped by approach

| Work | How cells talk | External gradient? | How the rule is found | What it finds |
|---|---|---|---|---|
| Wolpert 1969; morphogen gradient models | diffusion | yes, one source | by hand | single gradients do not scale |
| Houchmandzadeh 2005, McHale 2006 | diffusion | two opposing sources | by hand | opposing gradients scale |
| Ben-Zvi & Barkai 2010 | diffusion + feedback | source | by hand | expansion–repression scales |
| Rohlf & Bornholdt 2009 (arXiv 0908.3600) | neighbours only, 3-state CA | no; local direction cue | genetic algorithm | travelling "quasi-particles"; noise *helps* reach a fixed ratio; tested 15–150 cells, fails below ~25 |
| Ancona, Bajwa, Lynch, Mallmann-Trenn 2019 (arXiv 1905.00342) | message passing to neighbours | no (message model) | by hand, with proofs | counting algorithms, time linear in n, memory down to log log n bits; 2D with corner gradients cannot reach ε < 1/6 |
| Kremser, Vercelli, Gerland 2024 (eLife RP 94699) | neighbours only, discrete CA | no | evolutionary search + rule alignment | "sorting" and "bulldozer" modules; works with noise and growth; reviewers: link to biology weak, information moves as a discontinuity set by the boundaries |
| Pio-Lopez, Bischof, LaPalme, Levin 2023 (Interface Focus) | neural CA | no | evolution | French flag at a fixed size; homeostatic "stress" sharing |
| Friedman, Tkačik, Gregor, François 2026 (arXiv 2611.20172) | reaction–diffusion gene network | yes, two opposing exponentials | gradient descent through a stochastic simulator | scaling networks with ~4 bits of positional information; only ±5 % length variation |
| Mordvintsev et al. 2020 and later NCA work | neural CA | no | gradient descent | growth and regeneration of fixed-size images; size generalisation studied for mazes and arithmetic, not for proportion |

I could read only the abstract and reviews of Kremser et al. (the full text was blocked).

## What is solved and what is open

- Solved: hand-designed and evolved *discrete* rules can make a 1D flag without an
  external gradient. Opposing gradients make a flag when sources sit at both ends.
- Not studied, as far as I found:
  1. Gradient-trained continuous local rules (neural CA) for proportion
     regulation without any external gradient, tested far outside the training sizes.
  2. What decides *which* mechanism a learned or evolved system ends up with. The
     papers above each report one family of mechanisms; none varies the
     conditions to see the mechanism switch.
  3. How the precision of the boundaries changes with tissue size for each
     mechanism, and how long patterning takes compared with the physical limit.
  4. Whether asking for regeneration (re-proportioning after a cut) changes the
     mechanism.

## A simple theory to test against

With nearest-neighbour communication, information moves at most one cell per step.
A cell near the first boundary (x ≈ n/3) cannot know its band until it has heard
from the far end, 2n/3 cells away. So **no local rule can finish before about 2n/3
steps** (light-cone bound). Two signals reach it: a speed-1 signal from the left
end and a speed-1/2 signal from the right end meet exactly at n/3 at time 2n/3, and
mirrored signals meet at 2n/3. So the bound can be reached.

A second, very different solution needs no clever signals at all. If the left end
holds a value 0, the right end holds 1, and every cell averages its neighbours, the
steady state is the straight line x/n. This is scale-invariant for free, but
averaging spreads information slowly: it settles in about n² steps.

That gives two predictions that can be measured in a learned rule:

| | signals (waves) | averaging (harmonic gradient) |
|---|---|---|
| time to pattern | ∝ n, at best 2n/3 | ∝ n² |
| effect of per-step noise on boundary position | front position wanders like a random walk, so absolute error ∝ √n and relative error ∝ 1/√n — larger embryos are *relatively more* precise | each cell's value carries independent noise of fixed size, so relative error stays roughly constant |
| after a cut | the signals have already passed; the pattern stays frozen unless signals keep being sent | the line re-forms by itself |

## Research questions and hypotheses

- **RQ1.** Can a neural CA trained on tissues of 16–64 cells make a correct flag
  on 1,000 cells?
- **RQ2 (main).** Does the time allowed for development decide the mechanism?
  *H2:* if training allows time ∝ n, the rule learns signals; if it allows ∝ n²,
  it learns averaging.
- **RQ3.** Does each learned mechanism follow its predicted laws for time and
  precision?
- **RQ4.** If training also demands regeneration after cuts, does the signal
  mechanism turn into a repeating wave train — a clock — because one-shot signals
  cannot repair?
- **RQ5 (stretch).** What changes in 2D?

## Contribution if it works

A controlled demonstration that the physical time budget selects the patterning
mechanism, with measured scaling laws for speed and precision. Each part on its
own (signals, opposing gradients, light-cone limits) is known. The new part is
showing that a general learner picks between them depending on the conditions,
and checking the predicted laws on what it learned. If the learner finds a third
mechanism, that is the more interesting outcome.

## Honest risks

- Neural CAs are known to be fragile out of distribution; RQ1 may simply fail.
- Continuous states allow "cheating" by storing exact numbers; noise is needed to
  make the setting biologically meaningful, and how much noise is a modelling choice.
- 1D is a strong simplification of real embryos.
