"""
fig_rc_tradeoff.py
==================
The R_C trade-off: attainable advantage is bounded above by the ceiling
I_Shannon = H(Y) - R_C (a green triangle that shrinks as R_C grows), while
attainable damage is unbounded below for EVERY R_C (a red band with no floor).
Low-R_C (sharp) systems are the double-edged case: high ceiling AND deep drop.
Two example systems---sharp (low R_C) and diffuse (high R_C)---are marked as
vertical slices. The green/red area contrast itself carries the asymmetry
theorem A_M in (-inf, I_Shannon], so it is not separately annotated.
Strictly valid on a slice of FIXED H(Y) (a different state description changes
both H(Y) and R_C). Illustrative values.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HY    = 1.32          # marginal entropy H(Y), held fixed for this slice
YMIN  = -0.95         # visual floor (the true floor is -inf; arrows show it continues)
RC_S  = 0.22 * HY     # sharp   system: low  R_C
RC_D  = 0.72 * HY     # diffuse system: high R_C

GREEN = "#27AE60"; RED = "#E74C3C"; GRAY = "#444444"; DARK = "#222222"

Rc = np.linspace(0, HY, 400)
ceiling = HY - Rc                     # I_Shannon = H(Y) - R_C

fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)

# ---- regions: green triangle (attainable knowledge), red unbounded band (attainable error)
ax.fill_between(Rc, 0, ceiling, color=GREEN, alpha=0.22, linewidth=0)
ax.fill_between(Rc, YMIN, 0, color=RED, alpha=0.16, linewidth=0)

# ---- ceiling and baseline
ax.plot(Rc, ceiling, color=DARK, lw=2.2, zorder=5)
ax.axhline(0, color=GRAY, lw=1.2, ls=(0, (5, 4)), zorder=4)

# ---- two example systems as vertical slices
for rc, name, sub in [(RC_S, "sharp", "low $R_C$"), (RC_D, "diffuse", "high $R_C$")]:
    cy = HY - rc
    ax.plot([rc, rc], [YMIN, cy], color=GRAY, lw=1.1, ls=(0, (2, 3)), zorder=3)
    ax.plot(rc, cy, "o", color=DARK, ms=6, zorder=6)

# ---- downward arrows in the red band: "no floor", for every R_C
for xf in np.linspace(0.10 * HY, 0.90 * HY, 5):
    ax.annotate("", xy=(xf, YMIN + 0.02), xytext=(xf, -0.14),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6, alpha=0.85))

# ---- labels
ax.text(0.24 * HY, 0.52 * HY, "attainable\nknowledge", color="#1E7A45",
        ha="center", va="center", fontsize=12, fontweight="bold")
ax.text(0.52 * HY, -0.52, "attainable error", color="#B03A2E",
        ha="center", va="center", fontsize=12, fontweight="bold")
ax.text(0.52 * HY, -0.74, r"(no floor for any $R_C$)", color="#B03A2E",
        ha="center", va="center", fontsize=9.5)
ax.text(0.62 * HY, 0.86 * HY, r"ceiling  $I_{\mathrm{Shannon}} = H(Y) - R_C$",
        color=DARK, ha="left", va="center", fontsize=10.5, rotation=-31,
        rotation_mode="anchor")
ax.text(0.015 * HY, 0.045, "ignorance baseline", color=GRAY,
        ha="left", va="bottom", fontsize=9)

# ---- fixed-H(Y) caveat, in-figure
ax.text(0.985, 0.965, r"slice at fixed $H(Y)$", transform=ax.transAxes,
        ha="right", va="top", fontsize=9, color=GRAY,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRAY, lw=0.7, alpha=0.9))

# ---- -infinity marker at the bottom
ax.text(-0.055 * HY, YMIN + 0.03, r"$-\infty$", ha="right", va="bottom",
        fontsize=12, color=RED)

# ---- axes cosmetics
ax.set_xlim(-0.02 * HY, HY * 1.02)
ax.set_ylim(YMIN - 0.04, HY * 1.06)
ax.set_xlabel(r"constraint residual  $R_C = H(Y \mid X)$", fontsize=11.5)
ax.set_ylabel(r"observer advantage  $A_M$", fontsize=11.5)

ax.set_xticks([0, RC_S, RC_D, HY])
ax.set_xticklabels(["0", "sharp\n(low $R_C$)", "diffuse\n(high $R_C$)", "$H(Y)$"],
                   fontsize=9.5)
ax.set_yticks([0, HY])
ax.set_yticklabels(["0", "$H(Y)$"], fontsize=10)

for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color(GRAY)
ax.spines["bottom"].set_color(GRAY)

fig.tight_layout()
fig.savefig("fig_rc_tradeoff.png", bbox_inches="tight")
fig.savefig("fig_rc_tradeoff.pdf", bbox_inches="tight")
print("saved fig_rc_tradeoff.png / .pdf")
print(f"H(Y)={HY}  ceiling(sharp R_C={RC_S:.3f})={HY-RC_S:.3f}  "
      f"ceiling(diffuse R_C={RC_D:.3f})={HY-RC_D:.3f}")
