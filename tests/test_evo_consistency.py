"""evo.Evaluator dynamics == lookup-table simulation in verify_dlca (random genomes)."""
import sys, random, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "py"))
import numpy as np
from evo import Genome, Evaluator, make_tasks, table_from_genome
from verify_dlca import Sim, correct

for seed in range(3):
    g = Genome(5, 60, random.Random(seed))
    tab = table_from_genome(g)
    n, steps = 20, 40
    # evolve with Evaluator internals: single row, no cut
    ev = Evaluator([([(0, 1, n)], [(steps, 0)])], 5)
    k, R, W = 5, ev.R, ev.W
    alive = ev.alive0.copy()
    bits = [~alive] + [np.zeros((R, W), bool) for _ in range(k - 1)]
    wc = [np.ones((R, 1), bool)] + [np.zeros((R, 1), bool)] * (k - 1)
    for t in range(steps):
        left = [np.concatenate([wc[j], bits[j][:, :-1]], 1) for j in range(k)]
        right = [np.concatenate([bits[j][:, 1:], wc[j]], 1) for j in range(k)]
        outs = g.run_circuit(left + bits + right)
        bits = [~alive] + [o & alive for o in outs]
    ints = sum(bits[j].astype(np.uint16) << j for j in range(k))[0]
    al = np.zeros((1, W), bool); al[0, 1:n + 1] = True
    s = Sim(tab, k).run(np.where(al, 0, 1).astype(np.uint16), al, steps)[0]
    print(seed, "agree", bool((s == ints).all()))
ev = Evaluator(make_tasks(True), 6)
g = Genome(6, 80, random.Random(1))
t = time.time(); [ev.fitness(g.mutate(random.Random(i))) for i in range(10)]
print("ms per eval (cuts, k=6):", round((time.time() - t) * 100, 1), "rows", ev.R, "steps", ev.T)

# numba evaluator == numpy evaluator
from evo_fast import FastEvaluator
for cuts in (False, True):
    rows = make_tasks(cuts)
    e1, e2 = Evaluator(rows, 6), FastEvaluator(rows, 6)
    diffs = []
    for s in range(30):
        g = Genome(6, 80, random.Random(100 + s))
        for _ in range(s * 20):
            g = g.mutate(random.Random(s))
        diffs.append(abs(e1.fitness(g) - e2.fitness(g)))
    print("cuts", cuts, "max |diff|", max(diffs))
    t = time.time(); [e2.fitness(Genome(6, 80, random.Random(i))) for i in range(200)]
    print("fast ms per eval:", round((time.time() - t) * 5, 2))
