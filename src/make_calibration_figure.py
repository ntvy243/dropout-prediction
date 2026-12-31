"""Reliability diagram (one-vs-rest, per class) from pooled out-of-fold probabilities of the first CV repeat (every student once)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import RESULTS
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
d = pd.read_csv(RESULTS / "calibration_oof_repeat1.csv")
STY = {"Benchmark XGBoost": ("#D55E00", "-", "o"), "Ensemble, no class weights": ("#999999", "--", "^"), "Proposed v1": ("#56B4E9", "-", "s"), "Proposed v2": ("#0072B2", "-", "D")}
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.5), sharey=True, gridspec_kw=dict(wspace=0.12))
edges = np.linspace(0, 1, 11)
for c, (ax, name) in enumerate(zip(axes, ["Dropout", "Enrolled", "Graduate"])):
    ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=1, zorder=1)
    for m, (col, ls, mk) in STY.items():
        g = d[d.model == m]; p = g[f"p{c}"].to_numpy(); o = (g.y.to_numpy() == c).astype(float)
        b = np.clip(np.digitize(p, edges[1:-1]), 0, 9); xs, ys = [], []
        for k in range(10):
            msk = b == k
            if msk.sum() >= 15: xs.append(p[msk].mean()); ys.append(o[msk].mean())
        ax.plot(xs, ys, ls, color=col, marker=mk, ms=4, lw=1.6, label=m, zorder=3)
    ax.set_title(f"({'abc'[c]}) {name}", fontsize=10, fontweight="bold"); ax.set_aspect("equal"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Mean predicted probability")
    ax.grid(color="#E6E6E6", lw=0.6)
axes[0].set_ylabel("Observed frequency")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=4, frameon=False)
fig.subplots_adjust(bottom=0.24, left=0.07, right=0.99, top=0.9); fig.savefig(RESULTS / "fig_calibration.png", dpi=300, bbox_inches="tight"); print("ok")
