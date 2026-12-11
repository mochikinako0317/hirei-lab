# hirei-lab — proportion without a ruler

Can a line of cells that only talk to their neighbours draw a French flag whose
bands keep the same *proportions* at any tissue size, and which mechanism does a
learned local rule (a neural cellular automaton) end up using?

Work in progress (started 2026-12-10). Read in this order:

- `docs/SURVEY.md` — prior work, what is open, research questions
- `docs/THEORY.md` — light-cone bound (2n/3 steps), precision laws for signals and averaging
- `docs/NOTEBOOK.md` — dated results

Code (`py/`): `nca.py` model, `train.py` single run (CPU), `ensemble.py` many
models at once on a GPU, `evaluate.py` sizes up to 1,024 + cut tests,
`probe.py` / `fronts.py` / `particles.py` / `longrun.py` mechanism probes,
`baselines.py` and `restart_ca.py` hand-made reference rules,
`aggregate.py` → `results/summary.csv`.

MIT licence.
