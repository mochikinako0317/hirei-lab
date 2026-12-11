"""Scatter: does a rule work at any size (x) and does it redraw after a cut (y)?
One point per trained rule, grouped by how it was trained; hand-made rules as stars.
Writes results/tradeoff.png."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PAL = ["#2f63b0", "#d0442a", "#2a8a5c", "#b8860b", "#7a4fb0"]


def group(r):
    n = r["name"]
    if n.startswith(("K_", "L_")):
        return "cuts + large tissues"
    if n.startswith(("C_", "H_")):
        return "trained with cuts"
    if n.startswith(("G_", "G2_")):
        return "fine-tuned with cuts"
    if float(r["p"]) == 1.0:
        return "synchronous"
    return "asynchronous"


def main():
    rows = [r for r in csv.DictReader(open(ROOT / "results" / "summary.csv"))
            if r["regen_48"] and r["acc_8to21x"] and not r["name"].startswith(("I_", "Q_", "E2_", "E3_"))]
    groups = ["synchronous", "asynchronous", "trained with cuts", "fine-tuned with cuts", "cuts + large tissues"]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    marks = ["o", "s", "^", "D", "P"]  # shape repeats the group, so colour is not the only cue
    for g, col, mk in zip(groups, PAL, marks):
        pts = [(float(r["acc_8to21x"]), float(r["regen_48"])) for r in rows if group(r) == g]
        if pts:
            ax.scatter(*zip(*pts), s=46, marker=mk, color=col, edgecolor="white", linewidth=1.5,
                       label=f"{g} ({len(pts)})", zorder=3)
    ax.scatter([1.0], [1.0], marker="*", s=260, color="#222", zorder=4,
               label="hand-made restart rule (sync)")
    ax.scatter([0.978], [0.908], marker="*", s=200, facecolor="none", edgecolor="#222",
               linewidth=1.4, zorder=4, label="hand-made restart rule (async)")
    ax.set_xlabel("accuracy on tissues 8–21× the training size")
    ax.set_ylabel("accuracy after a cut (n = 48)")
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(0.3, 1.02)
    ax.grid(color="#ddd", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title("Scaling (x) versus repair (y) for every learned rule", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "tradeoff.png", dpi=110)


if __name__ == "__main__":
    main()
