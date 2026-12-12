"""
Experiment 1: Observer Spectrum
================================
Shows that I_ORI varies continuously with observer-model quality while
I_Shannon stays fixed.

System: 2-state weather model (Sunny/Rainy)
T = [[0.8, 0.2],
     [0.4, 0.6]]

Observer: constructed via an interpolation parameter lambda
P_M^(lambda) = lambda * P_true + (1-lambda) * P_marginal
lambda = 1.0  -> perfect observer
lambda = 0.0  -> transition-ignorant (Shannon baseline)
lambda < 0    -> worse than ignorance (negative-knowledge region)
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. Define the system
# ============================================================

# Transition matrix T[i,j] = P(S_{t+1}=j | S_t=i)
T = np.array([
    [0.8, 0.2],   # Sunny -> Sunny 0.8, Sunny -> Rainy 0.2
    [0.4, 0.6]    # Rainy -> Sunny 0.4, Rainy -> Rainy 0.6
])

state_names = ['Sunny', 'Rainy']
N = len(state_names)

# ============================================================
# 2. Compute the stationary distribution pi
# ============================================================

# pi*T = pi, i.e. pi is the eigenvector of T^T for eigenvalue 1
eigenvalues, eigenvectors = np.linalg.eig(T.T)
# pick the eigenvalue closest to 1
idx = np.argmin(np.abs(eigenvalues - 1.0))
pi = np.real(eigenvectors[:, idx])
pi = pi / pi.sum()  # normalize

print("=" * 60)
print("System parameters")
print("=" * 60)
print(f"Transition matrix T:")
for i in range(N):
    row = ", ".join([f"P({state_names[i]}->{state_names[j]})={T[i,j]:.1f}" for j in range(N)])
    print(f"  {row}")
print(f"Stationary distribution pi: {dict(zip(state_names, [f'{p:.4f}' for p in pi]))}")

# ============================================================
# 3. Compute the marginal distribution P(S_{t+1})
# ============================================================

P_marginal = pi @ T  # P(S_{t+1}) = sum_i pi(i) * T[i,:]
print(f"Marginal distribution P(S_{{t+1}}): {dict(zip(state_names, [f'{p:.4f}' for p in P_marginal]))}")

# ============================================================
# 4. Core computation functions
# ============================================================

def kl_divergence(p, q):
    """D_KL(p || q), handling the p=0 case"""
    result = 0.0
    for pi_val, qi_val in zip(p, q):
        if pi_val > 1e-15:  # contribution is 0 when p=0
            if qi_val < 1e-15:  # D_KL -> inf when q->0 while p>0
                return float('inf')
            result += pi_val * np.log2(pi_val / qi_val)
    return result


def compute_I_CET(T_true, P_M, pi):
    """
    I_CET = E_{S_t}[D_KL(P_true(.|s) || P_M(.|s))]
    = sum_s pi(s) * D_KL(P_true(.|s) || P_M(.|s))
    """
    I = 0.0
    for s in range(len(pi)):
        dkl = kl_divergence(T_true[s], P_M[s])
        if dkl == float('inf'):
            return float('inf')
        I += pi[s] * dkl
    return I


def compute_I_Shannon(T_true, pi, P_marginal):
    """
    I_Shannon = I(S_t; S_{t+1})
    = E_{S_t}[D_KL(P_true(.|s) || P(S_{t+1}))]

    i.e. the value of I_CET when P_M = P_marginal
    """
    P_M_ignorant = np.tile(P_marginal, (len(pi), 1))  # every row is the marginal
    return compute_I_CET(T_true, P_M_ignorant, pi)

# ============================================================
# 5. Compute I_Shannon (fixed value)
# ============================================================

I_shannon = compute_I_Shannon(T, pi, P_marginal)
print(f"\nI_Shannon = {I_shannon:.6f} bits")

# Verify via the standard formula I = H(S_{t+1}) - H(S_{t+1}|S_t)
H_marginal = -np.sum(P_marginal * np.log2(P_marginal + 1e-15))
H_conditional = np.sum(pi[s] * (-np.sum(T[s] * np.log2(T[s] + 1e-15))) for s in range(N))
I_shannon_verify = H_marginal - H_conditional
print(f"I_Shannon (check) = H(S_{{t+1}}) - H(S_{{t+1}}|S_t) = {H_marginal:.4f} - {H_conditional:.4f} = {I_shannon_verify:.6f} bits")

# ============================================================
# 6. Observer spectrum: lambda from -0.5 to 1.0
# ============================================================

alphas = np.linspace(-0.5, 1.0, 301)
I_CET_values = []
I_acquired_values = []

for alpha in alphas:
    # P_M^(alpha) = alpha * P_true + (1-alpha) * P_marginal
    P_M = np.zeros_like(T)
    for s in range(N):
        P_M[s] = alpha * T[s] + (1 - alpha) * P_marginal
        # keep probabilities non-negative (can go negative for alpha < 0)
        P_M[s] = np.clip(P_M[s], 1e-10, None)
        P_M[s] = P_M[s] / P_M[s].sum()  # renormalize

    i_cet = compute_I_CET(T, P_M, pi)
    i_acq = I_shannon - i_cet

    I_CET_values.append(i_cet)
    I_acquired_values.append(i_acq)

I_CET_values = np.array(I_CET_values)
I_acquired_values = np.array(I_acquired_values)

# ============================================================
# 7. Print key points
# ============================================================

print("\n" + "=" * 60)
print("I_ORI at key observers")
print("=" * 60)

key_alphas = [1.0, 0.75, 0.5, 0.25, 0.0, -0.25, -0.5]
for a in key_alphas:
    idx = np.argmin(np.abs(alphas - a))
    label = {
        1.0: "perfect observer",
        0.75: "75% learned",
        0.5: "50% learned",
        0.25: "25% learned",
        0.0: "transition-ignorant (Shannon baseline)",
        -0.25: "negative knowledge (mild)",
        -0.5: "negative knowledge (severe)"
    }[a]
    marker = " <- I_ORI = I_Shannon" if abs(a) < 0.01 else ""
    marker = " <- I_ORI = 0" if abs(a - 1.0) < 0.01 else marker
    marker = " <- I_ORI > I_Shannon (negative knowledge!)" if a < 0 else marker
    print(f"  lambda={a:+.2f}  {label:40s}  I_ORI={I_CET_values[idx]:.6f}  A_M={I_acquired_values[idx]:+.6f}{marker}")

print(f"\n  I_Shannon (fixed) = {I_shannon:.6f} bits")

# ============================================================
# 8. Plot
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# --- Panel 1: I_ORI vs lambda ---
ax1 = axes[0]
ax1.plot(alphas, I_CET_values, 'b-', linewidth=2.5, label=r'$I_{ORI}(\lambda)$')
ax1.axhline(y=I_shannon, color='r', linestyle='--', linewidth=1.5,
            label=r'$I_{Shannon}$ (fixed)')
ax1.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
ax1.axvline(x=0, color='gray', linestyle=':', linewidth=1, alpha=0.5)

# mark key points
ax1.plot(1.0, 0, 'go', markersize=10, zorder=5, label='Perfect observer')
ax1.plot(0.0, I_shannon, 'rs', markersize=10, zorder=5, label='Transition ignorance')

# shade the negative-knowledge region
ax1.fill_between(alphas, I_shannon, I_CET_values,
                  where=(I_CET_values > I_shannon),
                  alpha=0.15, color='red', label='Negative knowledge region')

ax1.set_xlabel(r'Observer quality $\lambda$', fontsize=13)
ax1.set_ylabel('Information (bits)', fontsize=13)
ax1.set_title(r'$I_{ORI}(\lambda)$ vs. $I_{Shannon}$', fontsize=14, fontweight='bold')
ax1.legend(loc='upper right', fontsize=10)
ax1.set_xlim(-0.55, 1.05)
ax1.grid(True, alpha=0.3)

# annotations
ax1.annotate(r'$\lambda=0$: $I_{ORI} = I_{Shannon}$',
             xy=(0, I_shannon), xytext=(0.15, I_shannon * 1.5),
             arrowprops=dict(arrowstyle='->', color='black'),
             fontsize=10, ha='left')
ax1.annotate(r'$\lambda=1$: $I_{ORI} = 0$',
             xy=(1.0, 0), xytext=(0.65, I_shannon * 0.3),
             arrowprops=dict(arrowstyle='->', color='black'),
             fontsize=10, ha='left')

# --- Panel 2: A_M vs lambda ---
ax2 = axes[1]
ax2.plot(alphas, I_acquired_values, 'g-', linewidth=2.5, label=r'$A_M(\lambda)$')
ax2.axhline(y=I_shannon, color='r', linestyle='--', linewidth=1.5,
            label=r'$I_{Shannon}$ (maximum)')
ax2.axhline(y=0, color='gray', linestyle='-', linewidth=1)
ax2.axvline(x=0, color='gray', linestyle=':', linewidth=1, alpha=0.5)

# shade the negative-knowledge region
ax2.fill_between(alphas, 0, I_acquired_values,
                  where=(I_acquired_values < 0),
                  alpha=0.15, color='red', label='Negative knowledge')

ax2.set_xlabel(r'Observer quality $\lambda$', fontsize=13)
ax2.set_ylabel('Information (bits)', fontsize=13)
ax2.set_title(r'$A_M = I_{Shannon} - I_{ORI}$', fontsize=14, fontweight='bold')
ax2.legend(loc='lower right', fontsize=10)
ax2.set_xlim(-0.55, 1.05)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('exp1_observer_spectrum.png', dpi=150, bbox_inches='tight')
plt.savefig('exp1_observer_spectrum.pdf', bbox_inches='tight')
print(f"\nFigure saved: exp1_observer_spectrum.png / .pdf")
plt.show()

# ============================================================
# 9. Core verification: is I_ORI exactly I_Shannon at lambda=0?
# ============================================================

print("\n" + "=" * 60)
print("Core verification: degeneracy theorem")
print("=" * 60)
idx_zero = np.argmin(np.abs(alphas - 0.0))
print(f"  I_ORI(lambda=0) = {I_CET_values[idx_zero]:.10f}")
print(f"  I_Shannon       = {I_shannon:.10f}")
print(f"  difference      = {abs(I_CET_values[idx_zero] - I_shannon):.2e}")
print(f"  degeneracy check: {'PASS' if abs(I_CET_values[idx_zero] - I_shannon) < 1e-8 else 'FAIL'}")

# ============================================================
# 10. Data table for the paper
# ============================================================

print("\n" + "=" * 60)
print("Paper table data")
print("=" * 60)
print(f"{'lambda':>6s} | {'I_ORI':>10s} | {'A_M':>12s} | {'I_Shannon':>10s} | {'I_ORI > I_Sh?':>14s}")
print("-" * 62)
for a in [1.0, 0.75, 0.5, 0.25, 0.0, -0.1, -0.25, -0.5]:
    idx = np.argmin(np.abs(alphas - a))
    flag = "YES (neg. know.)" if I_CET_values[idx] > I_shannon + 1e-8 else "NO"
    print(f"{a:+6.2f} | {I_CET_values[idx]:10.6f} | {I_acquired_values[idx]:+12.6f} | {I_shannon:10.6f} | {flag:>14s}")
