"""Charts for the README, from the result tables of the seminar paper (Becker 2021, Tables 1 and 2).

    python scripts/make_figures.py
"""
import matplotlib.pyplot as plt
import numpy as np

STAT, ML, GREY = "#8c97a3", "#2f5f98", "#555555"
SOURCE = "Source: Becker (2021), seminar paper, Tables 1 and 2 · 100 SKUs, 8 test weeks each, rolling one-step forecast"

# Table 1: mean RMSSE per method (lower is better)
rmsse = {"GBT": 0.676, "ADIDA": 0.818, "MLP": 0.821, "SVR": 0.825, "RF": 0.838, "Croston": 0.945,
         "KNN": 1.729, "SES": 2.589, "iMAPA": 2.707, "MA-opt": 2.878}
is_ml = {"GBT", "MLP", "SVR", "RF", "KNN"}

fig, ax = plt.subplots(figsize=(9, 4.6))
fig.subplots_adjust(top=0.74, left=0.1, right=0.97, bottom=0.16)
names = list(rmsse)
x = np.arange(len(names))
ax.bar(x, rmsse.values(), color=[ML if n in is_ml else STAT for n in names], width=0.66)
for i, v in enumerate(rmsse.values()):
    ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=9.5)
ax.axhline(1, color="#bbbbbb", lw=1, ls="--")
ax.text(len(names) - 0.4, 1.06, "naive forecast = 1", ha="right", fontsize=8.5, color="#888888") if False else ax.text(-0.45, 1.06, "naive forecast = 1", ha="left", fontsize=8.5, color="#888888")
ax.set_xticks(x, names)
ax.set_ylim(0, 3.3)
ax.set_ylabel("RMSSE (lower is better)", color=GREY)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.text(0.0, 2.25, "Machine learning", color=ML, weight="bold", fontsize=10.5)
ax.text(0.0, 2.0, "Statistical", color=STAT, weight="bold", fontsize=10.5)
fig.text(0.01, 0.965, "The method family does not decide: both sides of the naive forecast",
         fontsize=12.5, weight="bold", va="top")
fig.text(0.01, 0.905, "Mean RMSSE per method, 100 intermittent pharmacy products. GBT is best; ADIDA matches MLP and SVR;\n"
         "SES, iMAPA, MA-opt and KNN are worse than the naive forecast (RMSSE above 1).",
         fontsize=9.5, color=GREY, va="top")
fig.text(0.01, 0.01, SOURCE, fontsize=7.5, color="#888888")
fig.savefig("figures/1_rmsse_by_method.png", dpi=160)
plt.close(fig)

# Table 2: RMSSE by ADI group
groups = ["ADI 1.33–1.5\n(49 products)", "ADI 1.5–2\n(32 products)", "ADI above 2\n(19 products)"]
series = {"SES": ([1.892, 2.26, 5.767], STAT), "KNN": ([1.571, 1.669, 2.958], ML),
          "Croston": ([0.871, 0.974, 1.087], STAT), "ADIDA": ([0.774, 0.83, 0.923], STAT),
          "GBT": ([0.648, 0.665, 0.765], ML)}
fig, ax = plt.subplots(figsize=(9, 4.8))
fig.subplots_adjust(top=0.78, left=0.1, right=0.86, bottom=0.2)
for n, (v, c) in series.items():
    ax.plot(range(3), v, marker="o", color=c, lw=2.6 if n == "GBT" else 1.8, ls="-" if c == ML else "-")
    ly = {"SES": 5.77, "KNN": 2.96, "Croston": 1.75, "ADIDA": 1.15, "GBT": 0.5}[n]
    ax.annotate(f"{n}  {v[2]:.2f}", xy=(2, v[2]), xytext=(2.08, ly), va="center", fontsize=9.5, color=c,
                weight="bold" if n == "GBT" else "normal",
                arrowprops=dict(arrowstyle="-", color="#cccccc", lw=0.8))
ax.axhline(1, color="#bbbbbb", lw=1, ls="--")
ax.text(-0.12, 1.08, "naive forecast = 1", fontsize=8.5, color="#888888")
ax.set_xticks(range(3), groups)
ax.set_xlim(-0.15, 2.0)
ax.set_ylim(0, 6.3)
ax.set_ylabel("RMSSE (lower is better)", color=GREY)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.text(0.01, 0.965, "The more intermittent the demand, the more methods fall behind – GBT barely moves",
         fontsize=12.5, weight="bold", va="top")
fig.text(0.01, 0.905, "Mean RMSSE by average demand interval (ADI). SES triples (1.89 → 5.77), "
         "GBT rises by 18 % (0.65 → 0.77); GBT is best in every group.",
         fontsize=9.5, color=GREY, va="top")
fig.text(0.01, 0.01, SOURCE, fontsize=7.5, color="#888888")
fig.savefig("figures/2_rmsse_by_intermittency.png", dpi=160)
plt.close(fig)
