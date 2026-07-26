"""
fig_epistemic_profile.py
========================
Two observers on a 3-state chain (uniform pi) with the SAME average advantage
A_M = 0.5 bits, hence identical cross-entropy, but different epistemic profiles:
one uniformly positive (knowledge everywhere), one with localized negative
knowledge at a single state. Visualizes "cross-entropy returns the average
height; ORI returns the shape" (Sec. 3.5).

Static profile {A_M(i)} only -- not the per-state recovery trajectory, which
the paper defers to future work.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EMDASH = "—"

states = np.array([0, 1, 2])
labels = [r"$S_1$", r"$S_2$", r"$S_3$"]
alpha_prof = np.array([0.5, 0.5, 0.5])    # Observer alpha: uniform knowledge
beta_prof = np.array([1.5, 1.5, -1.5])    # Observer beta: localized neg. knowledge

BLUE = "#2c6fbb"
RED = "#e74c3c"

fig, (axL, axR) = plt.subplots(1, 2, figsize=(10, 4.5), dpi=150, sharey=True)


def draw(ax, prof, title, shade_negative):
    xd = np.linspace(states[0], states[-1], 600)      # densify for continuous fill
    yd = np.interp(xd, states, prof)
    if shade_negative:
        ax.fill_between(xd, yd, 0, where=(yd < 0), interpolate=True,
                        color=RED, alpha=0.3, zorder=1)
    ax.plot(states, prof, "-", color=BLUE, lw=2, zorder=2)
    ax.plot(states, prof, "o", color=BLUE, ms=8, zorder=3)
    ax.axhline(0, color="0.5", ls="--", lw=1.2, zorder=0)
    ax.set_xticks(states)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_xlim(-0.35, 2.35)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)


draw(axL, alpha_prof, "Observer $\\alpha$ " + EMDASH + " uniform knowledge", False)
draw(axR, beta_prof, "Observer $\\beta$ " + EMDASH + " localized negative knowledge", True)

axL.set_ylabel(r"$A_M(i)$ [bits]", fontsize=12)
axL.set_ylim(-2.0, 2.5)

axR.annotate("ignorance baseline", xy=(2.3, 0), xytext=(2.3, 0.18),
             fontsize=9, color="0.4", ha="right", va="bottom")

fig.text(0.5, 0.015,
         "$A_M = 0.5$ bits for both " + EMDASH +
         " same cross-entropy, different epistemic state",
         ha="center", fontsize=11)

fig.tight_layout(rect=[0, 0.06, 1, 1])
fig.savefig("fig_epistemic_profile.png", dpi=150, bbox_inches="tight")
fig.savefig("fig_epistemic_profile.pdf", bbox_inches="tight")
print("saved fig_epistemic_profile.png / .pdf")
print(f"  check: mean(alpha)={alpha_prof.mean():.3f}  mean(beta)={beta_prof.mean():.3f}")
