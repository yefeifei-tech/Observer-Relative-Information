"""
Observer Advantage vs. log-loss during recovery.
Shows that A_M is the model's log-loss (cross-entropy) CALIBRATED to the
canonical ignorance baseline H(Y): raw log-loss falls smoothly, but only
against the baseline does "worse than ignorance" (negative knowledge) become
visible; A_M = H(Y) - H_cross makes the baseline the zero and the crossing the
recovery threshold n* = alpha*c.

Dependencies: numpy, matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt

# ---- system (same 2-state weather model as the other experiments) ----
T = np.array([[0.8, 0.2], [0.4, 0.6]])
N = 2
evals, evecs = np.linalg.eig(T.T)
pi = np.real(evecs[:, np.argmin(np.abs(evals - 1.0))]); pi = pi / pi.sum()
P_marg = pi @ T

def log2(x):
    return np.log2(np.clip(x, 1e-15, None))

H_Y = -np.sum(P_marg * log2(P_marg))                 # ignorance baseline log-loss
R_C = -np.sum([pi[i] * np.sum(T[i] * log2(T[i])) for i in range(N)])  # perfect-model floor
I_SHANNON = H_Y - R_C

def H_cross(P_M):                                    # model expected log-loss
    return -np.sum([pi[i] * np.sum(T[i] * log2(P_M[i])) for i in range(N)])

def bayes(P_M0, alpha, n):
    P = np.zeros_like(T)
    for i in range(N):
        num = n * pi[i] * T[i] + alpha * P_M0[i]
        P[i] = num / num.sum()
    return P

P_M0 = np.array([[0.2, 0.8], [0.8, 0.2]])            # fully reversed (negative knowledge)
alpha = 10.0
ns = np.arange(0, 121)
Hc = np.array([H_cross(bayes(P_M0, alpha, n)) for n in ns])
A_M = H_Y - Hc

# recovery threshold: smallest n with A_M >= 0
n_star = int(ns[np.argmax(A_M >= 0)])

print("=" * 60)
print("Observer Advantage vs. log-loss during recovery")
print("=" * 60)
print(f"H(Y) ignorance baseline log-loss = {H_Y:.4f} bits")
print(f"R_C perfect-model floor          = {R_C:.4f} bits")
print(f"I_Shannon                        = {I_SHANNON:.4f} bits")
print(f"alpha = {alpha:g}, fully-reversed prior")
print(f"recovery threshold n* (A_M crosses 0) = {n_star}")
print(f"  log-loss at n*: {H_cross(bayes(P_M0, alpha, n_star)):.4f}  (= H(Y))")

# ---- plot ----
RED = '#E74C3C'; GREEN = '#27AE60'; GRAY = '#555555'; BLUE = '#2C6FBB'
fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5.2))

# (a) log-loss view
axL.fill_between(ns, H_Y, Hc, where=(Hc > H_Y), color=RED, alpha=0.10)
axL.plot(ns, Hc, color=BLUE, lw=2.6, label=r'model log-loss  $H_{\mathrm{cross}}(n)$')
axL.axhline(H_Y, color=GRAY, ls='--', lw=1.8, label=r'ignorance baseline  $H(Y)$')
axL.axhline(R_C, color=GREEN, ls=':', lw=1.5, label=r'perfect-model floor  $R_C$')
axL.plot([n_star], [H_Y], 'o', color=BLUE, ms=9, mec='black', mew=1.3, zorder=6)
axL.axvline(n_star, color=BLUE, ls=':', lw=1.2, alpha=0.7)
axL.text((n_star) / 2, H_Y + 0.012, 'worse than ignorance', color=RED,
         fontsize=10, ha='center', fontweight='bold')
axL.set_xlabel('Evidence  $n$', fontsize=12)
axL.set_ylabel('Log-loss (bits)', fontsize=12)
axL.set_title('(a) Log-loss falls smoothly;\nthe baseline crossing is invisible without it',
              fontsize=12, fontweight='bold')
axL.legend(fontsize=9.5, loc='upper right')
axL.set_xlim(0, 120); axL.grid(True, alpha=0.3)

# (b) Observer-Advantage view (calibrated)
axR.axhspan(A_M.min() * 1.1, 0, color=RED, alpha=0.08)
axR.axhspan(0, I_SHANNON * 1.5, color=GREEN, alpha=0.10)
axR.plot(ns, A_M, color=BLUE, lw=2.6)
axR.axhline(0, color=GRAY, lw=1.6)
axR.axhline(I_SHANNON, color=GREEN, ls='--', lw=1.2, alpha=0.8)
axR.plot([n_star], [0], 'o', color=BLUE, ms=9, mec='black', mew=1.3, zorder=6)
axR.axvline(n_star, color=BLUE, ls=':', lw=1.2, alpha=0.7)
axR.annotate(rf'recovery threshold  $n^{{*}}={n_star}=\alpha c$',
             xy=(n_star, 0), xytext=(n_star + 8, -0.30),
             fontsize=10.5, color=BLUE, fontweight='bold', ha='left', va='center',
             arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.3))
axR.text(19, -0.72, 'negative\nknowledge', color=RED, fontsize=10,
         ha='center', va='center', fontweight='bold')
axR.text(96, I_SHANNON * 0.55, 'knowledge', color=GREEN, fontsize=10,
         ha='center', va='center', fontweight='bold')
axR.text(2, I_SHANNON + 0.03, r'$A_M = I_{\mathrm{Shannon}}$', color=GREEN, fontsize=9.5)
axR.set_xlabel('Evidence  $n$', fontsize=12)
axR.set_ylabel(r'Observer Advantage  $A_M = H(Y) - H_{\mathrm{cross}}$', fontsize=12)
axR.set_title('(b) $A_M$ calibrates log-loss to the baseline:\nzero = ignorance, sign = epistemic state',
              fontsize=12, fontweight='bold')
axR.set_xlim(0, 120); axR.set_ylim(A_M.min() * 1.1, I_SHANNON * 1.7)
axR.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('exp8_am_vs_crossentropy.png', dpi=150, bbox_inches='tight')
print("\nSaved exp8_am_vs_crossentropy.png")
