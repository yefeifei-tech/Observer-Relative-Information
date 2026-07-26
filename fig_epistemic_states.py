"""
fig_epistemic_states.py  --  HERO FIGURE (Fig. 1)
=================================================
The epistemic state of an observer as a single vertical axis: the Observer
Advantage A_M. Above the ignorance baseline (A_M = 0) lies knowledge, capped by
the ceiling A_M = I_Shannon <= log N; below it lies negative knowledge,
unbounded. The figure is the asymmetry theorem made visible: the capacity to
know is finite, the capacity to err is not.

Decluttered layout: no left-hand marker column; all descriptors sit to the
right of the axis; the asymmetry is stated as two short notes (bounded above /
unbounded below). Pure matplotlib schematic; illustrative bit values.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

I_SH = 1.0          # ceiling (I_Shannon = log N), illustrative bits
Y_BOT = -1.95       # bottom of the drawn (not the true) negative range
AX_X = 1.55         # x-position of the vertical A_M axis
R = 9.8             # right edge for zone lines / right-aligned notes

GREEN = "#27AE60"; RED = "#E74C3C"; GRAY = "#444444"

fig, ax = plt.subplots(figsize=(8.0, 5.6), dpi=150)

# ---- zones (full-width faint bands) ----
ax.axhspan(0, I_SH, color=GREEN, alpha=0.10, zorder=0)
ax.axhspan(Y_BOT, 0, color=RED, alpha=0.09, zorder=0)

# ---- the vertical A_M axis: capped at the ceiling, unbounded below ----
ax.plot([AX_X, AX_X], [Y_BOT + 0.42, I_SH], color=GRAY, lw=2.2, zorder=3)
ax.annotate("", xy=(AX_X, Y_BOT - 0.02), xytext=(AX_X, Y_BOT + 0.44),
            arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.4), zorder=3)

# ---- baseline + ceiling (from the axis rightward) ----
ax.plot([AX_X - 0.10, R], [0, 0], color=GRAY, lw=1.8, zorder=2)
ax.plot([AX_X - 0.10, R], [I_SH, I_SH], color=GREEN, lw=1.4, ls="--",
        alpha=0.85, zorder=2)
# one anchor marker: the transition-ignorant observer sits at the baseline
ax.plot([AX_X], [0.0], "o", color=GRAY, ms=10, mec="black", mew=1.2, zorder=5)

# ---- zone descriptors (right of the axis) ----
LX = AX_X + 0.35
ax.text(LX, 0.55, "KNOWLEDGE", fontsize=15, color=GREEN, fontweight="bold",
        va="center", ha="left")
ax.text(LX, 0.40, r"$A_M > 0$", fontsize=11, color=GREEN, va="center", ha="left")

ax.text(LX, 0.115, r"IGNORANCE baseline   $A_M = 0$", fontsize=12,
        color=GRAY, fontweight="bold", va="bottom", ha="left")
ax.text(LX, -0.10, "transition-ignorant observer  (recovers Shannon MI)",
        fontsize=9.5, color=GRAY, style="italic", va="center", ha="left")

ax.text(LX, -0.92, "NEGATIVE KNOWLEDGE", fontsize=15, color=RED,
        fontweight="bold", va="center", ha="left")
ax.text(LX, -1.10, r"$A_M < 0$  —  worse than having learned nothing",
        fontsize=11, color=RED, va="center", ha="left")

# ---- the asymmetry, as two short notes ----
ax.text(R, I_SH + 0.05, r"bounded above:  $A_M = I_{\mathrm{Shannon}} \leq \log N$",
        fontsize=10.5, color=GREEN, va="bottom", ha="right")
ax.text(R, Y_BOT + 0.18, "unbounded below", fontsize=11, color=RED,
        fontweight="bold", va="center", ha="right")

# ---- axis cosmetics ----
ax.set_ylabel(r"Observer Advantage  $A_M$  (bits)", fontsize=12.5, labelpad=8)
ax.set_xlim(0, 10)
ax.set_ylim(Y_BOT - 0.10, I_SH + 0.34)
ax.set_xticks([])
ax.set_yticks([])
for s in ["top", "right", "bottom", "left"]:
    ax.spines[s].set_visible(False)

plt.tight_layout()
plt.savefig("fig_epistemic_states.png", dpi=150, bbox_inches="tight")
plt.savefig("fig_epistemic_states.pdf", bbox_inches="tight")
print("Saved fig_epistemic_states.png / .pdf  (hero: decluttered three-state axis)")
