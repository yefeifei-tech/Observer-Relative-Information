"""
Experiment 2: Negative Knowledge (Observer Disadvantage)
=========================================================
Directly exhibits the phenomenon I_ORI > I_Shannon -- a state that the
Shannon framework cannot express.

Core finding: when an observer's model is worse than complete ignorance,
the Observer Advantage A_M < 0, i.e. the observer is at a disadvantage.

System: 2-state weather model (Sunny/Rainy)
Observers: several models ranging from ignorance to extreme error
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. Define the system (same as Experiment 1)
# ============================================================

T = np.array([
    [0.8, 0.2],   # Sunny -> Sunny 0.8, Sunny -> Rainy 0.2
    [0.4, 0.6]    # Rainy -> Sunny 0.4, Rainy -> Rainy 0.6
])
state_names = ['Sunny', 'Rainy']
N = 2

# stationary distribution
eigenvalues, eigenvectors = np.linalg.eig(T.T)
idx = np.argmin(np.abs(eigenvalues - 1.0))
pi = np.real(eigenvectors[:, idx])
pi = pi / pi.sum()

# marginal distribution
P_marginal = pi @ T

# ============================================================
# 2. Core computation functions
# ============================================================

def kl_divergence(p, q):
    """D_KL(p || q)"""
    result = 0.0
    for pi_val, qi_val in zip(p, q):
        if pi_val > 1e-15:
            if qi_val < 1e-15:
                return float('inf')
            result += pi_val * np.log2(pi_val / qi_val)
    return result

def compute_I_CET(T_true, P_M, pi):
    """I_CET = E[D_KL(P_true || P_M)]"""
    I = 0.0
    for s in range(len(pi)):
        dkl = kl_divergence(T_true[s], P_M[s])
        if dkl == float('inf'):
            return float('inf')
        I += pi[s] * dkl
    return I

# I_Shannon
P_M_ignorant = np.tile(P_marginal, (N, 1))
I_shannon = compute_I_CET(T, P_M_ignorant, pi)

# ============================================================
# 3. Define five observers
# ============================================================

observers = {
    'Perfect\n(A)': {
        'P_M': T.copy(),
        'color': '#2ecc71',
        'desc': 'P_M = P_true'
    },
    'Partial\nLearner (B)': {
        'P_M': np.array([
            [0.7, 0.3],   # knows Sunny->Sunny is more likely, but imprecise
            [0.35, 0.65]
        ]),
        'color': '#3498db',
        'desc': '90% correct direction'
    },
    'Transition\nIgnorant (C)': {
        'P_M': np.tile(P_marginal, (N, 1)),
        'color': '#f39c12',
        'desc': 'P_M = marginal'
    },
    'Reversed\n(D)': {
        'P_M': np.array([
            [0.2, 0.8],   # reversed the Sunny->Sunny tendency
            [0.6, 0.4]    # reversed the Rainy->Rainy tendency
        ]),
        'color': '#e74c3c',
        'desc': 'Reversed transitions'
    },
    'Extreme\nWrong (E)': {
        'P_M': np.array([
            [0.05, 0.95],  # extremely wrong
            [0.95, 0.05]
        ]),
        'color': '#8e44ad',
        'desc': 'Extreme reversal'
    }
}

# ============================================================
# 4. Compute I_CET and A_M for each observer
# ============================================================

print("=" * 70)
print("Experiment 2: Negative Knowledge (Observer Disadvantage)")
print("=" * 70)
print(f"\nI_Shannon = {I_shannon:.6f} bits (fixed baseline)\n")
print(f"{'Observer':<20s} | {'I_ORI':>10s} | {'A_M':>10s} | {'A_M < 0?':>10s} | Description")
print("-" * 85)

names = []
I_CET_vals = []
A_M_vals = []
colors = []

for name, obs in observers.items():
    i_cet = compute_I_CET(T, obs['P_M'], pi)
    a_m = I_shannon - i_cet

    names.append(name)
    I_CET_vals.append(i_cet)
    A_M_vals.append(a_m)
    colors.append(obs['color'])

    flag = "YES <-" if a_m < -1e-8 else "no"
    clean_name = name.replace('\n', ' ')
    print(f"{clean_name:<20s} | {i_cet:10.6f} | {a_m:+10.6f} | {flag:>10s} | {obs['desc']}")

print(f"\n{'I_Shannon':<20s} | {I_shannon:10.6f} | {'':>10s} | {'':>10s} | Baseline (transition-ignorant)")

# ============================================================
# 5. Plot
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# --- Panel 1: I_CET bar chart ---
ax1 = axes[0]
x = np.arange(len(names))
bars1 = ax1.bar(x, I_CET_vals, color=colors, width=0.6, edgecolor='black', linewidth=0.8)
ax1.axhline(y=I_shannon, color='red', linestyle='--', linewidth=2,
            label=r'$I_{Shannon}$ (ignorance baseline)')

# label values on the bars
for i, (val, am) in enumerate(zip(I_CET_vals, A_M_vals)):
    ax1.text(i, val + 0.01, f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax1.set_xticks(x)
ax1.set_xticklabels(names, fontsize=9)
ax1.set_ylabel(r'$I_{ORI}$ (bits)', fontsize=13)
ax1.set_title(r'$I_{ORI}$: Observer-Relative Information', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11, loc='upper left')
ax1.grid(True, axis='y', alpha=0.3)

# annotate the negative-knowledge region
ax1.annotate('Negative Knowledge\nRegion', xy=(3, I_CET_vals[3]),
             xytext=(2.5, max(I_CET_vals) * 0.85),
             arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
             fontsize=10, color='red', fontweight='bold', ha='center')

# --- Panel 2: A_M bar chart ---
ax2 = axes[1]
bar_colors_am = ['#2ecc71' if v >= 0 else '#e74c3c' for v in A_M_vals]
bars2 = ax2.bar(x, A_M_vals, color=bar_colors_am, width=0.6, edgecolor='black', linewidth=0.8)
ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax2.axhline(y=I_shannon, color='blue', linestyle='--', linewidth=1.5, alpha=0.5,
            label=r'$I_{Shannon}$ (maximum $A_M$)')

# label values on the bars (semi-transparent white box to avoid overlap with dashed lines/region labels)
for i, val in enumerate(A_M_vals):
    offset = 0.012 if val >= 0 else -0.018
    va = 'bottom' if val >= 0 else 'top'
    ax2.text(i, val + offset, f'{val:+.4f}', ha='center', va=va, fontsize=9, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.75, edgecolor='none'))

ax2.set_xticks(x)
ax2.set_xticklabels(names, fontsize=9)
ax2.set_ylabel(r'$A_M$ (Observer Advantage, bits)', fontsize=13)
ax2.set_title(r'$A_M = I_{Shannon} - I_{ORI}$: Observer Advantage', fontsize=14, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, axis='y', alpha=0.3)

# annotate regions (moved to empty space, darker color + white box to avoid overlap with bars/value labels)
ymin = min(A_M_vals) * 1.2
ymax = I_shannon * 1.3
ax2.fill_between([-0.5, len(names)-0.5], 0, ymin, alpha=0.05, color='red')
ax2.fill_between([-0.5, len(names)-0.5], 0, ymax, alpha=0.05, color='green')
ax2.text(1.5, ymin * 0.5, 'Disadvantage\n(Negative Knowledge)',
         ha='center', va='center', fontsize=10, color='#c0392b', fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='#c0392b', linewidth=0.8))
ax2.text(3.0, ymax * 0.55, 'Advantage',
         ha='center', va='center', fontsize=10, color='#27ae60', fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='#27ae60', linewidth=0.8))

plt.tight_layout()
plt.savefig('exp2_negative_knowledge.png', dpi=150, bbox_inches='tight')
plt.savefig('exp2_negative_knowledge.pdf', bbox_inches='tight')
print(f"\nFigure saved: exp2_negative_knowledge.png / .pdf")
plt.show()

# ============================================================
# 6. Summary of the core argument
# ============================================================

print("\n" + "=" * 70)
print("Core argument")
print("=" * 70)
print("""
In the Shannon framework:
  I(X;Y) is an objective property of the system, independent of the observer.
  Every observer facing the same system sees the same I(X;Y).

In the Observer-Relative Information framework:
  I_ORI is a property of the system-observer relationship.
  On the same system, different observers measure different I_ORI:
""")

for name, i_cet, a_m in zip(names, I_CET_vals, A_M_vals):
    clean_name = name.replace('\n', ' ')
    status = "advantage" if a_m > 0 else ("baseline" if abs(a_m) < 1e-8 else "DISADVANTAGE")
    print(f"  {clean_name:<20s}: I_ORI = {i_cet:.4f} bits, A_M = {a_m:+.4f} ({status})")

print(f"\n  I_Shannon (fixed)   : {I_shannon:.4f} bits (same for all observers)")
print(f"""
Key finding:
  Observers D and E have I_ORI > I_Shannon.
  This means their models are worse than complete ignorance.
  Shannon mutual information cannot express this state.
  Observer Advantage A_M < 0 = negative knowledge.
""")
