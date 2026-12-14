# Proportion without a ruler — what learned local rules do, and what they cannot find

*2026-12-13. Numbers come from `results/summary.csv` and the run directories;
the day-by-day record is `docs/NOTEBOOK.md`.*

## 1. Question

A line of identical cells must split into three bands at 1/3 and 2/3 of its length
(Wolpert's French flag), whatever the length. Cells talk only to their two
neighbours, have no external gradient, and do not know the size. Two abilities
matter in real embryos:

- **scaling** — the same proportions in a small and a large embryo;
- **repair** — re-proportioning after part of the tissue is cut away.

We train neural cellular automata (NCA: one small neural network shared by all
cells, applied to each cell and its two neighbours) and ask: which mechanism do
they learn, under which conditions, and can a learned rule have both abilities?

## 2. Prior work and what is new

See `docs/SURVEY.md`. Discrete rules for a 1D flag without gradients exist
(Rohlf & Bornholdt 2009, genetic algorithm; Kremser, Vercelli & Gerland 2024,
evolved "sorting"/"bulldozer" modules; Ancona et al. 2019, hand-designed
algorithms with proofs). Gradient-trained gene networks scale when two opposing
external gradients are given (Friedman, Tkačik, Gregor & François 2026). NCAs
make French flags at a fixed size (Pio-Lopez et al. 2023).

Not done before, as far as I found: gradient-trained local rules with **no**
external gradient tested **far** outside the training sizes (up to 21×), a
systematic look at **what decides** the learned mechanism, and the
**scaling-vs-repair** question for learned rules.

## 3. Theory used as a yardstick (`docs/THEORY.md`)

- Light-cone bound: no nearest-neighbour rule finishes before (1 − 1/k)·n steps
  (2n/3 for three bands).
- Two signals of speeds u (from the left) and w (from the right) meet at
  n·u/(u + w): a boundary set by a *ratio of speeds* is size-free.
- With random (asynchronous) updates, signal fronts jitter: boundary error
  ∝ √n, relative error ∝ n^−1/2. A noisy averaged gradient instead gets
  relatively worse with n.
- Both laws were checked on hand-made reference rules (`py/baselines.py`).

## 4. Setup

- 16 state channels per cell; channel 0 marks walls; channels 1–3 are read out
  as blue/white/red. Update: s ← clip(s + MLP(left, self, right) + noise, −1, 1).
- Training: tissues of 12–48 cells, loss at T(n), 1.5T(n), 2T(n) from a blank
  start, T(n) = 2n unless stated. 3,000 Adam steps, normalised gradients.
- Conditions: synchronous or asynchronous (each cell updates with p = 0.5),
  state noise σ ∈ {0 … 0.08}, optional cuts during training (half the tissues
  lose 20–60 % from the head or tail and must redraw within the same budget).
- Many models are trained at once on one GPU with grouped weights
  (`py/ensemble.py`).
- Evaluation (`py/evaluate.py`): n = 8 … 1,024, cut tests at n = 48 and 192.
  Per-band **scaling exponent** = slope of log(band width) vs log n over
  n = 192 … 1,024: 1 means the band scales, 0 means a fixed width.

## 5. Results

### 5.1 Two mechanisms, decided by update order

| training condition | runs | scale-free (all three exponents 0.85–1.15) | accuracy at 8–21× | repair at n = 48 |
|---|---|---|---|---|
| synchronous, σ ≤ 0.02 (grid A) | 9 | 6 | 0.98–0.99 in those 6 | 0.37–0.49 |
| asynchronous, σ ≤ 0.03 (grids A + F) | 25 | 1 | 0.25–0.55 | 0.37–1.00 (median 0.92) |
| trained with cuts (grid C) | 12 | 0 | 0.36–0.46 | 0.98–1.00 |

- Synchronous rules use **signals**: straight fronts with speeds ≈ v, v/2, v/4
  (v ≈ 0.73). The geometry puts boundaries at n/3 and 2n/3 for any n; time to
  pattern ≈ 1.4n (exponent ≈ 1.1), about twice the light-cone bound.
- Asynchronous and cut-trained rules use **fixed lengths**: run for 40,000
  steps, the end bands keep the same width in cells (e.g. blue 17, red 18 at
  n = 96, 192, 384). Inside 12–48 cells the widths stretch with n, then saturate.
  They are not slow averaging.

![four rules](results/mechanisms.png)

### 5.2 No learned rule both scales and repairs

![trade-off](results/tradeoff.png)

Every learned rule is good at one of the two, never both.

### 5.3 Both are possible: a hand-made rule

`py/restart_ca.py`: one initiator sends a fast signal and signals of speed
1/2 and 1/5; the fast one reflects at the far wall; a cell fixes its band when
the reflection passes, according to which slow signals have already passed. A
cut makes the new edge cell start a fresh round. Finite states, nearest
neighbours only.

- synchronous: accuracy 1.000 for n = 12 … 768 and after every head or tail cut;
- asynchronous: 0.92 → 0.986 as n grows (error shrinking like n^−1/2), repair 0.88–0.975.

So the trade-off is not a law of local rules; it is about what training finds.

### 5.4 Why training does not find it — tests so far

| test | result |
|---|---|
| precision: hand-made async signals on n = 12–48 | 0.906, vs 0.95–0.985 for learned fixed-length rules: in the training range signals *lose* |
| precision law in a learned async signal rule | sd(b1/n) slope −0.51 (theory −0.5) |
| longer time budget n²/4 (grid Q, 8 runs) | no averaging appears; signals disappear even under synchrony; training is harder |
| fine-tune scale-free rules with cuts (grid G, 6 runs, snapshots) | scaling is lost within 100–200 iterations, *before* repair improves; 2 runs end as fixed-length repairers, 4 with neither |
| fine-tune with cuts + 25 % large-tissue rehearsal (grid G2, 6 runs) | intermediate compromises appear (best 0.88 / 0.64, 0.61 / 0.88, 0.67 / 0.68) but never both; final rules worse at both |
| cuts + 25 % large tissues from scratch (grid K, 6 runs) | 4 trained: repair 0.99–1.00, accuracy 0.78–0.86 at 2–5× but 0.42–0.72 at 8–21×; best rule scales the end bands, not the middle — best compromise so far, still not both |
| cut training on tissues 24–96 (grid L, 8 runs) | all repair, none scales (end bands fixed in all 8), despite E4 flipping to signals without cuts |
| score the hand-made rule with the training objective (`py/budget_check.py`) | 0.97–0.99 on 12–48 and 0.98–0.99 on 24–96 (±1-cell rounding); learned fixed-length rules score 0.99–1.00 there — the objective does not prefer the rule that does both |
| size curriculum, log-uniform 12–128, with cuts (grid N, 6 runs) | all train: 0.90–1.00 on the whole range and repair 0.83–0.99, matching the hand-made rule's 0.98–0.99 in range; outside it 0.36–0.43 at 1,024 — fixed-length rules fitted to 12–128 |
| fewer state channels, 6 or 8 (grid P, 8 runs) | still fit 12–128 with repair; 0.37–0.67 at 1,024 |
| round states to 3 levels: from scratch (R), ramped (R2), from a working rule with 3 or 5 levels (S) | all 20 runs end at one colour; finite-state rules could not be trained this way (negative result) |
| imitate the hand-made rule step by step (`py/imitate.py`) | without cuts: 0.9995 on training episodes but still size-specific outside them; with cuts: stalls at 0.74, also with twice the capacity |
| looser budget for repair, 4n and 6n (grid H, 9 runs) | still only fixed-length repairers (3 trained well); 6n runs mostly fail to train |
| more noise under asynchrony (grid F) | does not favour signals; σ ≥ 0.05 mostly fails to train |
| larger training tissues 24–96 (grid E2, lr 2e-3) | 5 of 8 fail to train; the 2 that train are both scale-free |
| same, asynchronous, lr 1e-3, 4,000 iterations (grid E4, 8 seeds) | 7 train; 3 fully scale-free, none with both end bands fixed (matched σ = 0.02 on 12–48: 5 of 7 fixed, 0 scale-free; Fisher p = 0.010); repair 0.41–0.61. Confound: more iterations, lower lr |

## 6. Interpretation (current)

1. The learner picks whichever mechanism is most accurate **inside the training
   range under the given time budget**. Grid E4 confirms the key prediction:
   moving the training range from 12–48 to 24–96 cells flips asynchronous rules
   from fixed lengths to signals. A tight budget (∝ n) with synchronous
   updates makes signals the exact solution; random updates make signals noisy
   at small n, and cut training rewards fast local repair — both favour fixed
   lengths.
2. Inside a finite training range the objective **cannot distinguish** a rule
   that scales and repairs from one that fits the widths of the sizes it saw;
   the hand-made rule even scores slightly lower there because of rounding
   (`py/budget_check.py`). With cuts, nothing rewards the general rule.
   When large tissues are mixed in (grid K) the objective does prefer it
   (hand-made 0.99 vs learned 0.71–0.96 on 96–192), yet training stops at a
   compromise. A size curriculum (grid N) removes that gap — but by finding a
   better range-fitting rule, which brings back obstacle (1). The network can
   fit widths over at least a ten-fold size range, so no finite range of
   training sizes forces the general rule with this objective.
3. The scale-free signal solution is a **narrow basin**: any pressure toward
   repair leaves it at once, and nothing in the training range rewards staying.
4. The rule that does both needs coordinated, multi-stage behaviour (a restart
   round) whose benefit appears only at sizes the training never shows.

## 7. Limitations

- 1D only; one architecture (16 channels, 64 hidden units); one readout.
- Long rollouts (> ~400 steps) often fail to train (one-colour solutions), which
  limits the tests with large tissues and long budgets; seeds per condition are small.
- Training sizes up to 48 cells; "scale-free" is judged up to 1,024 cells.
- The hand-made rule is one existence proof, not an optimal design.

## 8. Next

- An objective that looks outside the training range: select or regularise with
  a held-out set of *larger* sizes, the only signal that separates the general
  rule from range-fitted ones.
- Training finite-state rules by other means (discrete search, evolution seeded
  from gradient-trained rules), since straight-through rounding failed (R, R2, S).
- Better optimisation for long rollouts (truncated back-propagation) to repeat
  the larger-tissue comparison with matched iterations and learning rate.
- 2D, and proportion during growth.

## 9. Novelty, honestly

The mechanisms themselves (signals with speed ratios; fixed lengths) are known
from evolved CAs and hand-designed algorithms. What is new here, as far as I
found: gradient-trained rules with no external gradient tested up to 21× the
training size; the dependence of the learned mechanism on update order and on
training size (a 7 vs 7 comparison, p = 0.010, with a confound); and the
separation of why a scale-and-repair rule, which exists, is not learned —
the objective is indifferent inside any range the network can fit, and
optimisation stalls when it is not. Kremser et al. 2024 could only be compared
from its abstract and reviews.

## 10. Chapter 2 — finite-state rules as logic circuits (2026-12-13 to 15)

Pre-registration: `docs/LOGIC_PREREG.md` (hypotheses H1–H4, amendments 1–2).
Portfolio theme T-0008.

**Question.** Chapter 1 left open whether a *finite-state* rule — the class of the
hand-made rule that does both — would be found more easily, because it cannot fit
widths with fine-grained continuous counters. Rules here are circuits of two-input
logic gates over k bits per cell (bit 0 = wall, bits 1–3 = one-hot colour), so every
learned rule is an exact finite-state CA and can be tested exactly at every size.

**Gradient training failed.** A 1D version of DiffLogic CA (Miotti et al. 2025;
`py/dlca.py`) learned in its soft relaxation (soft loss 0.06–0.32) but the hard
rules reached at most 0.40: near-tied gates let the soft model use intermediate
values. Temperature annealing, a penalty on non-binary states, and Gumbel
straight-through (Yousefi et al. 2025) with per-model gradient normalisation all
failed over the 100–200 recurrent steps this task needs (6 variants; NOTEBOOK
2026-12-13). Same wall as the rounding grids R/R2/S of chapter 1.

**Evolution instead** (amendment 1): Cartesian genetic programming, (1 + 4) ES with
neutral drift, the chapter-1 objective computed exactly (numba bit-plane simulator
`py/evo_fast.py`, identical to the reference simulator). 32 runs: k ∈ {4, 5, 6, 8}
× {no cuts, cuts} × 4 seeds, ≤ 2.5 h each (0.4–2.3 M generations).

| result | numbers |
|---|---|
| exact rules (no cuts) | 4 of 16 runs reach fitness 1.000 (k = 5, 6, 8, 8; 19–23 gates). Each is exact at 4n and 8n for **every** n = 12–1,000 and within ±1 cell at 30 sizes up to 10,000 (`py/verify_evo.py`) |
| mechanism (H4) | all four: fronts from both walls whose speed ratio puts the collision at n/3, then a second signal fixes 2n/3; done in ≈ 1.2–1.6n steps |
| H1 (≥ 90 % of trained rules all-size correct) | 4 of 6 trained = 67 % → **refuted** (continuous NCA: 6 of 8). The two near-perfect rules (0.96, 0.98) are range-fitted; every rule perfect on 12–48 was perfect everywhere (4/4, not pre-registered) |
| cuts from scratch (H2, H3) | 0 of 16 runs reach 0.95 (best 0.85) — not testable among trained rules |
| cuts starting from the 4 exact rules (H2b, 8 runs) | fitness 0.80 → 0.88–0.97; **scaling kept in every snapshot** (unlike chapter 1); repair 0 of 12 strict tests — the added response is a fixed-offset correction (cut 192 → 128: blue ≈ 60, white ≈ 7, red ≈ 61 vs 43/42/43) |

**Reading.** Discreteness changes one thing and not another. It makes scaling
*robust*: mutations that add a cut response leave the few gates that set the front
speeds alone, so scaling survives neutral drift, where gradient steps destroyed it.
It does not make the general scale-and-repair rule easier to find: evolution again
settles on a correction tuned to the training sizes, which is what the objective
cannot distinguish from real re-proportioning inside the training range (§6, point 2).

**Limits.** Search budget (≤ 2.5 h per run) and 4 seeds per cell; synchronous only;
the all-size claim is exhaustive to 1,000 and sampled to 10,000, not proved; the
genome encoding (CGP, up to 80 gates) may bias which rules are reachable. Evolving
French-flag CAs is not new (Rohlf & Bornholdt 2009; Kremser et al. 2024); new here
are the exact all-size test, the repair test, and the comparison with gradient
training.
