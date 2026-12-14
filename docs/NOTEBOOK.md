# Lab notebook

## 2026-12-10 night

- Single runs (CPU, 3,000 iterations, tissues 12–48 cells, time budget 2n):
  - `lin_clean` (synchronous, no noise): exact flag up to n = 512 (10.7× the
    largest training tissue); the 2/3 boundary stays right up to n = 1,024. Time
    to pattern ≈ 1.5 n. Space-time picture: three straight fronts with speeds
    ≈ 0.73, 0.37, 0.18 (ratio 4 : 2 : 1). The geometry puts boundaries at n/3
    and 2n/3 for any n (docs/THEORY.md §2). Cut test: no repair.
  - `lin_noisy` (asynchronous p = 0.5, state noise σ = 0.02): fits the training
    range, fails beyond n ≈ 64, but *repairs* after cuts at n = 48.
- Reference mechanisms (`py/baselines.py`): random-update signals give relative
  error ∝ n^−1/2; noisy averaging gives error growing with n. Matches theory.
- The machine was overloaded (my CPU grid + other sessions); moved training to
  a GPU ensemble trainer (`py/ensemble.py`, all models of a grid in one process).

## 2026-12-11

- WSL crashed during the night under my load. New rule: one GPU job at a time,
  ≤ 8 CPU threads, everything under `py/guard.sh` (kills my job if memory runs short).
- Grid A (24 models: σ ∈ {0, .01, .02, .05} × p ∈ {1, .5} × 3 seeds) — checkpoint at
  iteration 2,500 of 3,000 because of the crash.
  - Synchronous: 8 of 9 trainable runs extrapolate (accuracy 0.98–0.99 at 8–21× the
    training size), time exponent ≈ 1.1, no repair (≈ 0.42).
  - Asynchronous, σ ≤ 0.02: 0 of 9 extrapolate (0.39–0.55), but repair at n = 48
    (0.67–0.99).
  - Asynchronous, σ = 0.05: 2 of 3 make straight fronts; one reaches 0.94 at 8–21×.
- `A_s0.02_p0.5_r2` run for 40,000 steps: blue ≈ 17 cells and red ≈ 18 cells at
  n = 96, 192, 384, unchanged over time. So the asynchronous rules use a fixed
  length scale, not slow averaging. Within 12–48 cells this scale stretches with n,
  then saturates.
- Working hypothesis (mechanism selection): the learner picks what is most accurate
  in the training range.
  - Synchronous signals are exact, so they win.
  - Asynchronous signals have error ∝ n^−1/2, large for small tissues, so a tuned
    local length scale wins.
  - Strong state noise spoils analog length scales, so signals win again.
  Predictions: (a) training on larger tissues favours signals; (b) the share of
  signal rules rises with σ under asynchrony. Grids E2/E3 and F test these.
- Grid C (training with cuts, 12 models): every model repairs (0.97–0.999 at n = 48)
  and none extrapolates (0.36–0.40 at 8–21×), even synchronous ones. Long runs show
  fixed band widths (e.g. red ≈ 22, white ≈ 45 cells from the tail).
- Per-band scaling exponent (slope of log width vs log n over n = 192–1,024):
  signal rules ≈ 1.00 for all three bands; fixed-length rules ≈ 0 for the end bands.
  So far no learned rule both scales and repairs.
- Existence proof (`py/restart_ca.py`): a hand-made finite-state local rule (fast
  signal + speed-1/2 and speed-1/5 signals from one initiator, fast signal reflects,
  cells fix their band when the reflection passes; a cut makes the new edge cell
  restart a round). Synchronous: accuracy 1.000 for n = 12–768 and after every
  head/tail cut. Asynchronous p = 0.5: 0.92 → 0.986 as n grows, repair 0.88–0.975.
  **The trade-off is not fundamental; it comes from what the learner finds.**
- Candidate reason: time. This restart rule needs ≈ 2m steps to redraw m cells,
  exactly the training budget; local fixed-length repair is much faster. Grid H
  repeats cut training with budgets 4n and 6n. Grid G fine-tunes scale-free rules
  with cuts, saving snapshots every 100 iterations to watch what is lost first.
- Hand-made asynchronous signals score 0.906 on n = 12–48 versus 0.95–0.985 for the
  learned fixed-length rules, supporting the "most accurate in the training range"
  explanation.
- Imitation (`py/imitate.py`, student NCA copies the hand-made rule's band at every
  step, tissues 12–48):
  - with cuts: stalls at 0.74 agreement; no red band; useless.
  - without cuts: 0.9995 agreement on training episodes, yet it does *not* inherit
    the teacher's mechanism. Sizes between the training ones (16, 32) are slightly
    off, n ≥ 96 fails, and patterns decay after the trained horizon (3n steps).
    Even step-by-step supervision of the outputs leaves room for a size-specific
    solution, and gradient descent finds one. (Contrast: final-state training under
    synchrony found genuinely scale-free signals in 8 of 9 runs.)
  - with cuts, twice the channels (32) and hidden units (128): also stalls at 0.74;
    so model size is not what blocks copying the restart behaviour.
- Precision of learned signal rules (32 replicates, `py/precision.py`):
  - synchronous with state noise (σ = 0.01–0.05): spread of boundaries at n = 1,024 is
    0.03–0.08 % of the length, i.e. under one cell; state noise hardly matters.
  - asynchronous signal rule `A_s0.05_p0.5_r0`: sd(b1/n) = 0.0195, 0.0150, 0.0096,
    0.0059, 0.0048 for n = 48 … 768 → slope −0.51, the predicted n^−1/2 law.
    Its second boundary is biased (0.57 → 0.62, drifting toward 2/3 with n) and
    its spread falls more slowly (slope −0.17); that rule was only 0.86 accurate
    in training.
- Grid Q (time budget n²/4 instead of 2n; 8 models, σ ∈ {0, .02} × p ∈ {1, .5} × 2 seeds):
  H2 ("a loose time budget selects averaging") is **not supported**. No rule scales
  all three bands; none shows the n² timing or the smooth profile of averaging.
  Training is also worse: 4 of 8 reach only 0.44–0.84 inside the training range
  (rollouts up to 1,152 steps; long back-propagation is a likely confound). The
  synchronous runs lose the selection for signals that the 2n budget gave (only
  1 of 4 sync Q runs is even partly scale-free, vs 8 of 9 in grid A). Reading: a
  tight time budget is what *forces* signals; with slack, fixed-length solutions
  are reachable and win.
- Grid G (fine-tune 6 scale-free synchronous rules with cut training, lr 5e-4,
  1,500 iterations, snapshots every 100; `py/snaptrack.py`):
  scaling is lost *first and fast*. Accuracy at n = 384 falls from 0.98–1.00 to
  0.33–0.67 within 100–200 iterations, while repair has not improved yet
  (≈ 0.35–0.52). Repair then climbs in 2 of 6 runs (to 0.92–0.97), and those end
  as fixed-length rules (end-band scaling exponents ≈ 0). The other 4 end with
  neither property. No run passes through a state with both. The signal solution
  sits in a narrow basin that the cut objective leaves at once.
- Noise sweep F (28 more models, async): scale-free rules stay rare at every σ
  (1/7 at σ = 0 and 1/7 at 0.05; 0 elsewhere); from σ = 0.05 most runs do not
  train at all. Prediction (b) is not supported.
- Grid E2 (tissues 24–96): 5 of 8 runs stuck at a one-colour pattern (long rollouts
  are hard to train). The 2 that trained are both scale-free, including the first
  scale-free asynchronous rule (0.95 at n = 192–1,024). Weak support for (a);
  8 more asynchronous seeds queued (E4, 4,000 iterations, lr 1e-3).
- E3 (48–192) stopped at iteration 250: still one-colour, ~5 h for the full run.
- Grid H (cut training with budgets 4n and 6n, 9 runs): no rule both scales and
  repairs. The 3 runs that trained well (budget 4n) are fixed-length repairers
  (repair 0.99–1.00, end-band exponents ≈ 0); 3 are stuck at one colour (all 6n
  synchronous runs fail or half-fail). More time for repair does not open the way
  to restart-like rules; long rollouts again hurt training.
- Grid E4 (asynchronous p = 0.5, σ = 0.02, tissues 24–96, 4,000 iterations, lr 1e-3,
  8 seeds): 7 of 8 trained (in-range accuracy 0.82–0.97). **Mechanism flipped**:
  3 of 7 are fully scale-free (all three exponents 0.93–1.07; accuracy at
  n = 384–1,024 up to 0.956) and the other 4 scale two of three bands; none is a
  fixed-length rule. Repair is poor (0.41–0.61), as for synchronous signal rules.
  Compare tissues 12–48 under the same noise: 1 scale-free rule in 25, most with
  both end bands fixed. Prediction (a) — larger training tissues favour signals
  under asynchrony — is supported. Lower learning rate (1e-3) fixed most
  one-colour failures.
- Grid G2 (as G, but 25 % of iterations use tissues 96–192 as rehearsal; 6 runs,
  snapshots): rehearsal slows the loss of scaling but does not give both. Scaling
  still drops in the first 100 iterations in 4 of 6 runs. Best intermediate
  states sit *off* the axes for the first time — e.g. 0.88 at n = 384 with 0.64
  repair (iteration 200), 0.61 with 0.88 (iteration 1,300), 0.67 with 0.68 — but
  none is good at both, and the final rules are worse than either parent type.
- Grid K (synchronous σ = 0.01, from scratch, cuts on half the tissues, 25 % of
  iterations on tissues 96–192; 6 seeds): 4 trained well. All 4 repair
  (0.99–1.00 at n = 48, 0.83–0.92 at n = 192), and accuracy at 2–5× rises to
  0.78–0.86 (vs ~0.5 for grid C). At 8–21× they still fall to 0.42–0.72.
  Best rule, K_mix_s0.01_p1_r22: both end bands scale (exponents 1.11, 1.09)
  but the middle band does not (0.00); blue fraction drifts 0.27 → 0.40 over
  n = 96–1,024; 0.72 at 8–21× with 0.99 repair — the best compromise so far
  (previous best 0.67 / 0.68 in G2), but still not both.
  Reading: showing large tissues during training moves rules toward scaling up
  to the sizes shown, not beyond.
- Tradeoff figure now includes G2 and K (purple +), legend moved outside.
- Grid L (cut training on tissues 24–96, 4,000 iterations, lr 1e-3; 4 synchronous
  σ = 0.01 + 4 asynchronous σ = 0.02 seeds): all 8 train, all repair (0.79–0.997 at
  n = 48, 0.73–0.96 at n = 192), **none scales**: blue exponent ≈ 0 in all 8, red
  ≈ 0 in 6. Accuracy is 0.96–1.00 up to n = 96 and falls to 0.66–0.79 at n = 192.
  Contrast E4 (same larger range, no cuts: 0 fixed-length). Cut training overrides
  the training-range effect.
- Why (`py/budget_check.py`): under the *exact training objective* the hand-made
  restart rule is not better than what the learner finds. Mean accuracy at the
  loss checkpoints, n = 12–48: blank 0.987, after cuts 0.972–0.974 (it reaches its
  final state before T; the shortfall is ±1-cell rounding of speed-ratio
  boundaries). On 24–96: 0.983–0.994. The learned fixed-length L rules reach
  0.99–1.00 on 24–96 (synchronous). So inside any finite training range a rule that
  fits the widths of those sizes scores as well as or better than the scale-free
  one; the objective cannot tell them apart, and the fitted rule is easier to reach.
  Without cuts (E4) signals are also good in range and are picked at the larger
  range; with cuts the signal rules lose on repair, the restart rule ties at best,
  and fixed lengths win.
- The same check on grid K's wide range: on tissues 96–192 the hand-made rule
  scores 0.998 (blank) / 0.994 (after a cut), while the trained K rules reach only
  0.71–0.96 at n = 96–192. Here the objective *does* prefer the rule that does
  both, and training still does not find it. Two separate obstacles:
  (1) narrow range — the objective is indifferent (L, C);
  (2) wide range — the objective prefers it, optimisation stops at a compromise (K).
- Grid N (curriculum: sizes log-uniform 12–128, upper size ramped 24 → 128 over
  the first half, cuts on half the tissues, 3,000 iterations, lr 1e-3; 3 sync
  σ = 0.01 + 3 async σ = 0.02): **all 6 train**, accuracy 0.90–1.00 over the
  whole range 24–128 and repair 0.96–0.99 at n = 48 and 0.83–0.98 at n = 192.
  This removes K's gap: on the same range the hand-made rule scores 0.977–0.990
  (log-uniform 12–128), so the learned rules now match it inside the range.
  But beyond the range they fall off (0.67–0.84 at 192, 0.36–0.43 at 1,024);
  end-band exponents ≈ 0 in 4 of 6, white ≈ 1.2–1.4. They are fixed-length
  rules that fit 12–128.
  Reading: the curriculum fixed the optimisation obstacle, and that sent the
  learner straight back to obstacle (1): once a range-fitting rule is found, the
  objective has nothing left to prefer. A 16-channel network can fit widths
  across at least a ten-fold size range, so no finite training range of this
  kind forces the general rule.
- Grid P (as N, synchronous σ = 0.01, but only 6 or 8 state channels, i.e. 2 or 4
  hidden channels besides wall + 3 bands; 4 seeds each): all 8 fit 12–128
  (0.91–1.00) and repair (0.97–1.00 at 48, 0.76–0.98 at 192). Less memory does
  **not** force scaling: outside the range 0.37–0.67 at 1,024; one partial
  exception (P_c8_r51: 0.81 at 384, 0.62 at 1,024). Continuous channels can
  count finely, so two hidden channels suffice to fit widths over 12–128.
- Next (grid R): make the state *discrete* — every channel rounded to 3 levels each
  step (straight-through gradient), no noise; 6 and 8 channels. This is a true
  finite-state CA with 3^5 or 3^7 states per cell, the same class as the hand-made rule.
- Grid R (hard 3-level rounding from iteration 1): all 8 runs stayed one colour
  (0.33) for all 3,000 iterations. With zero-initialised updates, every early
  change is smaller than half a level and is rounded away, so the dynamics never
  start (the straight-through gradient does not help when the forward pass is
  frozen). Not a result about finite-state rules, a training failure.
- Grid R2: same, 8 channels, but the rounding strength is ramped 0 → 1 over the
  first 60 % of training (`--qramp 0.6`); evaluation uses full rounding.

## 2026-12-13 — correction while making slides
- The E4 line above overstates. By the 0.85–1.15 rule, E4 has 3 fully scale-free
  rules and 4 "mixed" ones (one end band or the middle out of range), not "4 that
  scale two of three bands". What holds: none of the 7 has both end bands fixed
  (|exponent| < 0.3). Likewise "most" 12–48 async rules having both ends fixed is
  only 9 of 25 over σ ≤ 0.03.
- Matched comparison (asynchronous σ = 0.02 only): 12–48 → 5 of 7 with both end
  bands fixed, 0 fully scale-free, accuracy at 8–21× 0.39–0.47; 24–96 (E4) → 0 of
  7 fixed, 3 fully scale-free, up to 0.96. Fisher exact, one-sided, ends-fixed 5/7
  vs 0/7: p = 0.010. Confound: E4 also used 4,000 iterations and lr 1e-3 (A/F:
  3,000, 2e-3).
- Grid R2 (rounding ramped 0 → 1 over 60 %): 0.72–0.81 at iteration 50 with weak
  rounding, then all 4 collapse to one colour by iteration 1,000 (λ ≈ 0.55); eval
  0.33 everywhere. (Two host-sleep pauses stretched wall time to 33 h; no errors.)
- Grid S (warm start from the 8-channel P rules, rounding to 3 or 5 levels ramped
  over 80 % of 2,000 iterations, lr 5e-4): the start is good (0.69–0.89 at
  iteration 250 for some seeds) but all 8 collapse to one colour as rounding
  strengthens (3 levels by ~1,000, 5 levels by ~1,600). Final eval 0.33–0.36.
  Conclusion: with straight-through rounding, gradient training does not yield
  working finite-state rules here, even from a working continuous rule. The
  discrete-state route is recorded as a negative result; it cannot test whether a
  finite-state bias would favour the general rule.

## 2026-12-13 — chapter 2: logic-gate rules (T-0008, pre-registration docs/LOGIC_PREREG.md)
- `py/dlca.py`: 1D DiffLogic CA (16 relaxed two-input gates as c0 + c1·a + c2·b + c3·ab,
  softmax over gates, fixed random wiring that uses every input, pass-through init 10,
  no residual, per-step gradient checkpointing). `tests/test_rule110.py`: rules 30,
  90, 110, 184 learned exactly by 2–3 of 4 seeds. `tests/test_verify_consistency.py`:
  hard torch rollout and numpy lookup-table simulation agree on random circuits.
- Run sync_k8 (k = 8 bits, widths 64-64-32, 8 seeds, 3,000 iterations, lr 0.05, AdamW,
  clip 100): soft loss falls 0.9 → 0.06–0.32, but the hard (argmax) rules reach only
  0.00–0.40 — the soft model relies on intermediate values. Large soft/hard gap.
- Pure straight-through (forward = hard gates, gradient = softmax) from the
  pass-through init: loss rises 1.0 → 2.0 in 150 iterations. Dropped.
- Now: warm start from sync_k8, temperature annealed 1 → 0.03 over 2,000 iterations
  (lr 0.02), so the soft model is pushed gradually to one-hot gates.
- Temperature anneal 1 → 0.03 (warm start, 2,000 it): soft accuracy at τ = 0.03 is
  0.74–0.93 but hard 0.00–0.35. Cause: near-tied gates (top-2 logit gap < 0.05 for
  3–8 % of first-layer gates, up to 25–38 % of last-layer gates in two models); the
  soft model mixes tied functions into intermediate values.
- Penalty on non-binary states (weight 1, τ = 0.03, 1,000 it): hard ≤ 0.37, and
  NaNs in 4 of 8 models.
- Gumbel straight-through (Yousefi et al. 2025, arXiv 2506.07500; forward = hard rule
  with Gumbel noise fixed per rollout, backward = Gumbel-softmax τ = 1; N(0,1) init
  with pass bias 0 or 3): no learning in 200–300 iterations; NaNs from exploding
  gradients through 100–200 hard steps. Per-model gradient normalisation removes the
  NaNs but not the failure, also with lr 0.1 and tissues 6–24.
- Status: 6 variants, none gives a working hard rule. DiffLogic CA was shown on
  12–50-step, fixed-size 2D tasks; the proportion task needs 100–200 recurrent steps
  of long-range signalling. Bottleneck = training finite-state rules by gradients
  over long horizons, the same wall as grids R/R2/S in chapter 1.

## 2026-12-14 — chapter 2 switches to evolution (user agreed; prereg amendment 1)
- `py/evo.py`: Cartesian GP circuits, (1 + 4) ES with neutral drift, exact fitness
  = chapter-1 objective (12–48, T/1.5T/2T; with cuts: head/tail keep 60 % for every
  third n). 18 ms per evaluation with cuts. `tests/test_evo_consistency.py`: the
  evolution simulator and the lookup-table simulator agree.
- Trial (k = 6, no cuts, 3,000 generations): fitness 0.51–0.61.
- Grid launched: k ∈ {4, 5, 6, 8} × {no cuts, cuts} × 4 seeds, ≤ 2.5 h each, 6 in
  parallel (CPU only, under guard.sh). `py/verify_evo.py` for exact tests.
- First slow runs (k = 6, 8 with cuts, 3 seeds each, ~45,000 generations in 2.5 h):
  fitness 0.59–0.84, none trained. Best (E_k6_cut_s1, 0.84): the blue band is set by
  a front and is exactly n/3 even at n = 192 (scaling part), red is a flickering
  fixed-width strip at the right wall; after a cut red regrows, blue does not move.
  Exact test: within ±1 cell at only 4 of 37 training sizes. (`py/plot_evo.py`.)
- A job-file bug (trailing spaces merged xargs lines) had started only 6 of 32 runs.
- `py/evo_fast.py`: numba bit-plane evaluator (one uint64 per tissue and bit),
  identical fitness to the numpy evaluator on 60 random genomes, 1–2 ms per
  evaluation (10–25× faster). Grid restarted with it (≤ 2.5 h, up to 5 M
  generations per run); slow runs kept in results/evo_runs_slow/.
- **First exact rule.** E_k6_nocut_s1 (k = 6, no cuts, fitness 1.000 at generation
  2.29 M, 22 active gates): exact at 4n and 8n for every n = 12–1,000 and within ±1
  cell at all 30 log-spaced sizes 1,000–10,000. Mechanism (space-time diagram,
  results/evo_E_k6_nocut_s1.png): a front from the left wall at speed ≈ 1/4 and a
  front from the right wall at speed ≈ 1/2 meet at n·(1/4)/(1/4 + 1/2) = n/3; a signal
  from the meeting point then fixes 2n/3. No repair (0 of 12 cut tests).
- E_k6_nocut_s3 (fitness 0.980) is a range-fitted rule even with 6 bits: exact at
  46 % of training sizes, within ±1 at 78 %, and at only 3 % of sizes up to 1,000.
  Discreteness alone does not prevent range fitting.
- Other first-batch runs: k6 nocut s0 0.87, s2 0.93; k6 cut s0 0.68, s1 0.85.

## 2026-12-15 — evolution grid (32 runs, ≤ 2.5 h each, numba)
| k | no cuts: fitness (4 seeds) | exact at all sizes | cuts: fitness (4 seeds) |
|---|---|---|---|
| 4 | 0.78 0.84 0.92 0.92 | 0 | 0.59 0.66 0.81 0.70 |
| 5 | 0.96 0.84 0.75 **1.00** | 1 (s3) | 0.70 0.80 0.79 0.66 |
| 6 | 0.87 **1.00** 0.93 0.98 | 1 (s1) | 0.68 0.85 0.77 0.69 |
| 8 | 0.64 **1.00** **1.00** 0.93 | 2 (s1, s2) | 0.72 0.66 0.67 0.73 |
- All 4 rules with fitness 1.000 are exact at 4n and 8n for every n = 12–1,000 and
  within ±1 at 30 sizes up to 10,000 (19–23 active gates). The 2 other "trained"
  rules (k5 s0 0.962, k6 s3 0.980) are range-fitted: k5 s0 is within ±1 at no size,
  k6 s3 at 3 % of sizes up to 1,000.
- **H1** (pre-registered threshold: ≥ 90 % of trained rules all-size correct
  supports, < 75 % refutes): 4 of 6 = 67 % → **refuted**. Comparable to the
  continuous NCA (6 of 8 = 75 %). Observation not pre-registered: every rule that
  was *perfect* on 12–48 was perfect everywhere (4/4); the near-perfect ones were
  range-fitted.
- **H2/H3**: no cut-trained run reached 0.95 (best 0.85; 0/16), so they cannot be
  judged among trained rules. The best cut runs are within ±1 at ≤ 11 % of training
  sizes and repair in 0 of 12 tests.
- **H4** (space-time diagrams, results/evo_E_k*_nocut_s*.png): all four exact rules
  use colliding fronts from both walls whose speed ratio puts the meeting point at
  n/3, then a second signal fixes 2n/3; patterns finish at ≈ 1.2–1.6n steps. Same
  family as the continuous signal rules and as Rohlf & Bornholdt's quasi-particles.
  None repairs.
- Amendment 2: H2b — evolve with cuts starting from each exact rule (8 runs,
  snapshots every 50,000 generations), running.
- **H2b** (evolve with cuts from each exact rule, 8 runs, ≤ 2.5 h, snapshots every
  50,000 generations; `py/snaptrack_evo.py`): cut fitness rises from 0.80 to
  0.88–0.97 (3 runs ≥ 0.95). **Scaling is kept in every snapshot of every run**
  (within ±1 at all n = 12–300) — the opposite of chapter 1, where gradient
  fine-tuning destroyed scaling within 100–200 iterations. But repair stays 0 of 12
  strict tests in every snapshot. Space-time diagrams (results/evo_W_*.png): after a
  tail cut a red front runs in from the new wall and the blue band shrinks a little;
  final bands after cutting n = 48 to 32: blue 12, white 6, red 14 (target 11/11/10);
  after cutting 192 to 128: blue ≈ 60, white ≈ 7, red ≈ 61 (target 43/42/43). The
  added repair is a fixed-offset correction tuned to the training sizes, not a
  re-proportioning. Prediction "no rule keeps both" holds; "scaling lost first" is
  refuted for discrete rules.
- Reading: in the discrete rules the scaling machinery (front speeds set by a few
  gates) is not touched by mutations that add the cut response, so neutral drift
  keeps it; in the continuous NCA every gradient step moves all of it.
