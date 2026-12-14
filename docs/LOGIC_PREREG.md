# Chapter 2 — logic-gate rules (DiffLogic CA): pre-registration

Written 2026-12-13, before any trained logic rule was evaluated. Portfolio theme
T-0008. Code: `py/dlca.py`, `py/train_dlca.py`, `py/verify_dlca.py`.

## Why

Chapter 1 found that gradient-trained continuous NCAs either scale (signals) or
repair (fixed lengths), never both, and traced this to two obstacles: inside a
finite training range the objective cannot tell the general rule from a rule that
fits the widths of the sizes seen, and continuous channels can fit those widths
over a ten-fold range. Rounding the continuous state (grids R, R2, S) collapsed
training, so the finite-state question stayed open.

DiffLogic CA (Miotti et al. 2025) trains circuits of two-input logic gates; at
inference the rule is an exact finite-state CA with 2^k states (k bits per cell).
That allows (i) exact evaluation at every size, and (ii) direct control of the
memory available for fitting widths through k.

## Set-up (fixed before results)

- 1D, neighbours (left, self, right), k bits per cell, bit 0 = wall flag, bits 1–3
  = blue/white/red one-hot. A cell counts as correct only if bits 1–3 equal the
  one-hot target exactly. New state = circuit output (no residual).
- Training sizes 12–48, budget T = 2n, checks at T, 1.5T, 2T (and after a cut as
  in chapter 1). Same scoring as chapter 1, so results are comparable.
- Hard rules are evaluated by exact simulation.

## Outcome measures

- **Correct at size n**: after 4n steps (and still at 8n), every cell correct, or
  the boundaries within ±1 cell of n/3 and 2n/3 (both are reported; the ±1 rule is
  primary because exact thirds are impossible when 3 ∤ n under some roundings).
- **All-size correct**: correct for every n in 12–1,000 (exhaustive), plus every n in
  a log-spaced sample of 30 sizes up to 10,000.
- **Repair**: after a tail or head cut keeping 1/2 or 2/3, correct again within
  4m steps, for n0 = 48, 96, 192.

## Hypotheses

- **H1 (discrete → signals)**: synchronous, no cuts. Among trained rules (hard
  accuracy ≥ 0.95 on 12–48), the fraction that is all-size correct is *higher* than
  the continuous NCA's strict scale-free fraction under the same condition
  (chapter 1, grid A synchronous σ ≤ 0.02: 6 of 8 trained). Because that baseline
  is already high, H1 is supported only if ≥ 90 % of trained rules are all-size
  correct; refuted if < 75 %.
- **H2 (both)**: synchronous with cuts (half the tissues). At least one trained
  rule is all-size correct *and* repairs at all three n0. Refuted if 0 of ≥ 16
  trained rules.
- **H3 (memory controls range-fitting)**: chapter 1's account predicts that rules
  with fewer bits cannot fit widths and must use signals. With cuts, the fraction
  of trained rules that are all-size correct decreases as k grows (k = 5, 6, 8, 12).
  Refuted if it is flat or increasing. If small-k rules do not train, H3 is
  untestable and reported so.
- **H4 (descriptive)**: the mechanism of each all-size-correct rule is identified
  from its space-time diagram and compared with the hand-made restart rule and the
  modules of Kremser et al. 2024 (sorting, bulldozer).

## Risks noted in advance

- Training instability (stated by the DiffLogic CA authors).
- Long soft rollouts (4n–8n steps) may fail as in chapter 1.
- For asynchronous rules exact correctness is random; they are tested over 20
  runs per size and reported as a rate.

## Amendment 1 (2026-12-14, before any evolved rule was evaluated)

Gradient training of the gate circuits failed in six variants (docs/NOTEBOOK.md,
2026-12-13). With the user's agreement the optimiser is replaced by evolution of
the circuits; everything else (state layout, scoring, outcome measures, H1–H4)
stays as above.

- Genome: Cartesian genetic programming (Miller 1999) — a feed-forward list of N
  two-input gates (any of the 16 Boolean functions), each reading the 3k input bits
  or any earlier gate; k − 1 output genes (bit 0 is forced to 0 in living cells).
- Search: (1 + λ) evolution strategy, λ = 4, offspring replace the parent when
  fitness is equal or better (neutral drift), mutation until at least one active
  gene changes. Fitness = the chapter-1 objective, exact and deterministic:
  mean cell accuracy at T, 1.5T, 2T (T = 2n) over every n in 12–48, plus, for the
  cut condition, head and tail cuts keeping 60 % for every third n, checked at
  tc + T(m), 1.5T(m), 2T(m).
- "Trained" = fitness ≥ 0.95. Comparisons and thresholds of H1–H3 apply to the
  trained rules. Only synchronous updates in this amendment.
- Novelty caveat recorded in advance: evolving CA rules for the French flag has
  been done (Rohlf & Bornholdt 2009; Kremser et al. 2024). What remains specific
  here is the exact all-size test, repair, and the bit budget k as the
  manipulated variable.

## Amendment 2 (2026-12-15, before the runs below were evaluated)

Grid results so far: no run with cuts reached fitness 0.95 (best 0.85), so H2 and
H3 cannot be judged among trained rules. Added test **H2b** (analogue of chapter-1
grid G): start evolution with cuts from each of the 4 exactly scaling rules (2 seeds
each, ≤ 2.5 h). Prediction from chapter 1: scaling is lost before repair is gained,
and no rule keeps both. Refuted if any descendant is all-size correct (12–1,000)
and repairs in all 12 cut tests.
