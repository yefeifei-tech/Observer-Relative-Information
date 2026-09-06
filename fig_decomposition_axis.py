"""
fig_decomposition_axis.py
=========================
The triple decomposition H(Y) = A_M + I_ORI + R_C, drawn on the conditional
cross-entropy axis (lower = better). Three anchors---R_C (floor, perfect
model), H_cross (current model), H(Y) (ignorance baseline)---turn the three
quantities into three visible segments, and put negative knowledge to the
right of the ignorance baseline. Illustrative values.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RC   = 0.60   # floor: perfect model, H_cross = conditional entropy
HX   = 0.92   # current (helping) model
HY   = 1.32   # ignorance baseline, H_cross = H(Y)
XMAX = 1.90   # end of drawn negative-knowledge region

GREEN = "#27AE60"; RED = "#E74C3C"; GRAY = "#444444"; BLUE = "#2C6FBB"

fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=150)
Y = 0.0  # axis height

# ---- zones ----
ax.axvspan(RC, HY, ymin=0.42, ymax=0.52, color=GREEN, alpha=0.12)
ax.axvspan(HY, XMAX, ymin=0.42, ymax=0.52, color=RED, alpha=0.12)

# ---- main axis with arrow (worse to the right) ----
ax.annotate("", xy=(XMAX + 0.05, Y), xytext=(RC - 0.18, Y),
            arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=2.0))
ax.text(XMAX + 0.02, -0.055, "worse", color=GRAY, fontsize=9, ha="right", va="top", style="italic")

# ---- anchor markers ----
for x, col in [(RC, GREEN), (HX, BLUE), (HY, GRAY)]:
    ax.plot([x, x], [Y - 0.028, Y + 0.028], color=col, lw=2.0, zorder=4)
ax.plot([HX], [Y], "o", color=BLUE, ms=11, mec="black", mew=1.2, zorder=5)          # current model
ax.plot([1.66], [Y], "o", color=RED, ms=10, mec="black", mew=1.2, zorder=5)          # a wrong model

# ---- anchor labels (below) ----
ax.text(RC, -0.052, r"$R_C$", color=GREEN, fontsize=13, ha="center", va="top", fontweight="bold")
ax.text(RC, -0.105, "perfect model\n$P_M=P_{\\mathrm{true}}$", color=GREEN, fontsize=8.5, ha="center", va="top")
ax.text(HX, -0.052, r"$H_{\mathrm{cross}}$", color=BLUE, fontsize=13, ha="center", va="top", fontweight="bold")
ax.text(HX, -0.105, "current\nmodel", color=BLUE, fontsize=8.5, ha="center", va="top")
ax.text(HY, -0.052, r"$H(Y)$", color=GRAY, fontsize=13, ha="center", va="top", fontweight="bold")
ax.text(HY, -0.105, "ignorance baseline\n$P_M=P(Y)$", color=GRAY, fontsize=8.5, ha="center", va="top")
ax.text(1.66, -0.052, "wrong model", color=RED, fontsize=8.5, ha="center", va="top", fontweight="bold")
ax.text(1.66, -0.093, r"$A_M<0$", color=RED, fontsize=9, ha="center", va="top")

# ---- brackets (above): draw a span with end-ticks + centered label ----
def bracket(x0, x1, y, label, color, lab_dy=0.028):
    ax.plot([x0, x1], [y, y], color=color, lw=1.8)
    for x in (x0, x1):
        ax.plot([x, x], [y - 0.012, y + 0.012], color=color, lw=1.8)
    ax.text((x0 + x1) / 2, y + lab_dy, label, color=color, fontsize=11.5,
            ha="center", va="bottom", fontweight="bold")

bracket(RC, HX, 0.055, r"$I_{\mathrm{ORI}}$", BLUE)                 # current -> floor
bracket(HX, HY, 0.055, r"$A_M$", GREEN)                            # current -> ignorance
bracket(RC, HY, 0.135, r"$I_{\mathrm{Shannon}} = A_M + I_{\mathrm{ORI}}$", GRAY)  # total

# ---- region caption ----
ax.text((HY + XMAX) / 2, 0.052, "negative\nknowledge", color=RED, fontsize=9,
        ha="center", va="center", style="italic", alpha=0.85)

# ---- cosmetics ----
ax.set_xlim(RC - 0.30, XMAX + 0.12)
ax.set_ylim(-0.19, 0.20)
ax.set_yticks([]); ax.set_xticks([])
for s in ["top", "right", "left", "bottom"]:
    ax.spines[s].set_visible(False)
ax.set_title(r"Conditional cross-entropy $H_{\mathrm{cross}}(P_{\mathrm{true}},P_M\mid S_t)$  (bits; lower is better)",
             fontsize=11.5, pad=10)

plt.tight_layout()
plt.savefig("fig_decomposition_axis.png", dpi=150, bbox_inches="tight")
plt.savefig("fig_decomposition_axis.pdf", bbox_inches="tight")
print("saved fig_decomposition_axis.png / .pdf")
print("check: A_M + I_ORI =", round((HY-HX)+(HX-RC),4), " I_Shannon =", round(HY-RC,4))
