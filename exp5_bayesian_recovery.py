"""
Experiment 5: Bayesian Learning Dynamics (Recovery from Negative Knowledge)
============================================================================
Shows how an observer starting from a wrong belief gradually recovers via
Bayesian updating.

Core findings:
  - the deeper the initial error (the more negative A_M(0)), the more data
    needed to recover
  - the more stubborn the prior (larger alpha), the slower the recovery
  - there is a critical amount of evidence n* such that A_M(n*) = 0

System: 2-state weather model (same as Experiments 1-2)
Method: Dirichlet-Multinomial conjugacy, computed exactly via expected counts
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. System definition (same as Experiments 1-2)
# ============================================================

T = np.array([
    [0.8, 0.2],
    [0.4, 0.6]
])
N = 2

# stationary distribution
eigenvalues, eigenvectors = np.linalg.eig(T.T)
idx = np.argmin(np.abs(eigenvalues - 1.0))
pi = np.real(eigenvectors[:, idx])
pi = pi / pi.sum()

# marginal distribution
P_marginal = pi @ T

# I_Shannon
def kl_divergence(p, q):
    result = 0.0
    for pi_val, qi_val in zip(p, q):
        if pi_val > 1e-15:
            if qi_val < 1e-15:
                return float('inf')
            result += pi_val * np.log2(pi_val / qi_val)
    return result

def compute_A_M(T_true, P_M, pi, P_marginal):
    """A_M = sum pi(i) sum T_ij log2(P_M(j|i) / P_marginal(j))"""
    a_m = 0.0
    for i in range(len(pi)):
        for j in range(len(pi)):
            if T_true[i, j] > 1e-15:
                if P_M[i, j] < 1e-15:
                    return float('-inf')
                a_m += pi[i] * T_true[i, j] * np.log2(P_M[i, j] / P_marginal[j])
    return a_m

def compute_I_ORI(T_true, P_M, pi):
    """I_ORI = E[D_KL(P_true || P_M)]"""
    I = 0.0
    for s in range(len(pi)):
        dkl = kl_divergence(T_true[s], P_M[s])
        if dkl == float('inf'):
            return float('inf')
        I += pi[s] * dkl
    return I

P_M_ignorant = np.tile(P_marginal, (N, 1))
I_shannon = compute_I_ORI(T, P_M_ignorant, pi)

print("=" * 65)
print("Experiment 5: Bayesian Learning Dynamics")
print("=" * 65)
print(f"System: T = [[0.8, 0.2], [0.4, 0.6]]")
print(f"pi = ({pi[0]:.4f}, {pi[1]:.4f})")
print(f"P_marginal = ({P_marginal[0]:.4f}, {P_marginal[1]:.4f})")
print(f"I_Shannon = {I_shannon:.6f} bits")

# ============================================================
# 2. Bayesian update function
# ============================================================

def bayesian_update(T_true, pi, P_M_0, alpha, n):
    """
    Bayesian update (exact, using expected observation counts)

    P_M^(n)(j|i) = (E[n_ij] + alpha * P_M^(0)(j|i)) / (sum_k E[n_ik] + alpha)
    E[n_ij] = n * pi(i) * T_ij
    """
    P_M_n = np.zeros_like(T_true)
    for i in range(T_true.shape[0]):
        for j in range(T_true.shape[1]):
            E_nij = n * pi[i] * T_true[i, j]
            numerator = E_nij + alpha * P_M_0[i, j]
            denominator = sum(n * pi[i] * T_true[i, k] + alpha * P_M_0[i, k]
                            for k in range(T_true.shape[1]))
            P_M_n[i, j] = numerator / denominator
    return P_M_n

def find_n_star(T_true, pi, P_marginal, P_M_0, alpha, n_max=1000):
    """find n*, the first n at which A_M crosses zero"""
    for n in range(n_max + 1):
        P_M_n = bayesian_update(T_true, pi, P_M_0, alpha, n)
        a_m = compute_A_M(T_true, P_M_n, pi, P_marginal)
        if a_m >= 0:
            return n
    return None  # did not cross within n_max

# ============================================================
# 3. Left panel: varying initial error depth, fixed alpha=10
# ============================================================

alpha_fixed = 10
n_range = np.arange(0, 301)

initial_models = {
    'Shallow\n(uniform)': {
        'P_M_0': np.array([[0.5, 0.5], [0.5, 0.5]]),
        'color': '#3498db',
        'linestyle': '-',
        'desc': 'Absolute ignorance'
    },
    'Medium\n(slightly reversed)': {
        'P_M_0': np.array([[0.4, 0.6], [0.6, 0.4]]),
        'color': '#f39c12',
        'linestyle': '-',
        'desc': 'Slightly reversed'
    },
    'Deep\n(fully reversed)': {
        'P_M_0': np.array([[0.2, 0.8], [0.8, 0.2]]),
        'color': '#e74c3c',
        'linestyle': '-',
        'desc': 'Fully reversed'
    }
}

print(f"\n--- Left panel: varying initial error depth, alpha = {alpha_fixed} ---")

left_data = {}
for name, config in initial_models.items():
    A_M_curve = []
    for n in n_range:
        P_M_n = bayesian_update(T, pi, config['P_M_0'], alpha_fixed, n)
        a_m = compute_A_M(T, P_M_n, pi, P_marginal)
        A_M_curve.append(a_m)

    n_star = find_n_star(T, pi, P_marginal, config['P_M_0'], alpha_fixed)
    left_data[name] = {
        'curve': np.array(A_M_curve),
        'n_star': n_star,
        'A_M_0': A_M_curve[0],
        'config': config
    }

    clean_name = name.replace('\n', ' ')
    print(f"  {clean_name:<30s}: A_M(0) = {A_M_curve[0]:+.4f}, n* = {n_star}")

# ============================================================
# 4. Right panel: varying prior strength, initial model = fully reversed
# ============================================================

P_M_0_fixed = np.array([[0.2, 0.8], [0.8, 0.2]])

prior_strengths = {
    'alpha = 5\n(easily persuaded)': {
        'alpha': 5,
        'color': '#2ecc71',
        'linestyle': '-'
    },
    'alpha = 20\n(moderate)': {
        'alpha': 20,
        'color': '#f39c12',
        'linestyle': '-'
    },
    'alpha = 50\n(very stubborn)': {
        'alpha': 50,
        'color': '#e74c3c',
        'linestyle': '-'
    }
}

print(f"\n--- Right panel: varying prior strength, P_M(0) = fully reversed ---")

right_data = {}
n_range_right = np.arange(0, 301)

for name, config in prior_strengths.items():
    A_M_curve = []
    for n in n_range_right:
        P_M_n = bayesian_update(T, pi, P_M_0_fixed, config['alpha'], n)
        a_m = compute_A_M(T, P_M_n, pi, P_marginal)
        A_M_curve.append(a_m)

    n_star = find_n_star(T, pi, P_marginal, P_M_0_fixed, config['alpha'], n_max=500)
    right_data[name] = {
        'curve': np.array(A_M_curve),
        'n_star': n_star,
        'config': config
    }

    clean_name = name.replace('\n', ' ')
    n_star_str = str(n_star) if n_star is not None else ">500"
    print(f"  {clean_name:<30s}: alpha = {config['alpha']}, n* = {n_star_str}")

# ============================================================
# 5. Plot
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# --- Left panel: varying initial error depth ---
ax1 = axes[0]

for k, (name, data) in enumerate(left_data.items()):
    config = data['config']
    ax1.plot(n_range, data['curve'], color=config['color'], linestyle=config['linestyle'],
             linewidth=2.5, label=name.replace('\n', ' '))

    # annotate n* (the three markers are close: use long arrows to place the
    # labels in the lower-right white space, staggered, to avoid the curves)
    if data['n_star'] is not None and data['n_star'] <= 300:
        ax1.plot(data['n_star'], 0, 'o', color=config['color'], markersize=10,
                 markeredgecolor='black', markeredgewidth=1.5, zorder=5)
        ax1.annotate(f"n*={data['n_star']}",
                     xy=(data['n_star'], 0),
                     xytext=(55 + 38 * k, -0.30 - 0.16 * k),
                     fontsize=10, color=config['color'], fontweight='bold',
                     ha='left', va='center',
                     arrowprops=dict(arrowstyle='->', color=config['color'],
                                     lw=1.5, shrinkA=3, shrinkB=4))

# reference lines
ax1.axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
ax1.axhline(y=I_shannon, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax1.text(290, I_shannon + 0.005, f'$I_{{Shannon}}$ = {I_shannon:.4f}',
         fontsize=9, ha='right', va='bottom', color='gray')
ax1.text(290, 0.005, 'zero point', fontsize=9, ha='right', va='bottom', color='black', alpha=0.7)

# negative-knowledge region
ax1.fill_between(n_range, min(left_data['Deep\n(fully reversed)']['curve']) * 1.1, 0,
                  alpha=0.05, color='red')
ax1.text(5, min(left_data['Deep\n(fully reversed)']['curve']) * 0.5,
         'Negative\nKnowledge', fontsize=10, color='red', alpha=0.5, fontweight='bold')

ax1.set_xlabel('Number of observations $n$', fontsize=12)
ax1.set_ylabel('$A_M$ (Observer Advantage, bits)', fontsize=12)
ax1.set_title('Deeper initial error -> more data needed', fontsize=13, fontweight='bold')
ax1.legend(fontsize=9, loc='lower right')
ax1.set_xlim(-5, 305)
ax1.grid(True, alpha=0.3)

# --- Right panel: varying prior strength ---
ax2 = axes[1]

for name, data in right_data.items():
    config = data['config']
    ax2.plot(n_range_right, data['curve'], color=config['color'], linestyle=config['linestyle'],
             linewidth=2.5, label=name.replace('\n', ' '))

    # annotate n*
    if data['n_star'] is not None and data['n_star'] <= 300:
        ax2.plot(data['n_star'], 0, 'o', color=config['color'], markersize=10,
                 markeredgecolor='black', markeredgewidth=1.5, zorder=5)
        ax2.annotate(f"n*={data['n_star']}",
                     xy=(data['n_star'], 0),
                     xytext=(data['n_star'] + 15, -0.03),
                     fontsize=9, color=config['color'], fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color=config['color'], lw=1.5))

# reference lines
ax2.axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
ax2.axhline(y=I_shannon, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax2.text(290, I_shannon + 0.005, f'$I_{{Shannon}}$ = {I_shannon:.4f}',
         fontsize=9, ha='right', va='bottom', color='gray')
ax2.text(290, 0.005, 'zero point', fontsize=9, ha='right', va='bottom', color='black', alpha=0.7)

# negative-knowledge region
ax2.fill_between(n_range_right, min(right_data['alpha = 50\n(very stubborn)']['curve']) * 1.1, 0,
                  alpha=0.05, color='red')

ax2.set_xlabel('Number of observations $n$', fontsize=12)
ax2.set_ylabel('$A_M$ (Observer Advantage, bits)', fontsize=12)
ax2.set_title('Stronger prior -> slower recovery', fontsize=13, fontweight='bold')
ax2.legend(fontsize=9, loc='lower right')
ax2.set_xlim(-5, 305)
ax2.grid(True, alpha=0.3)

plt.suptitle('Experiment 5: Recovery from Negative Knowledge', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('exp5_bayesian_recovery.png', dpi=150, bbox_inches='tight')
plt.savefig('exp5_bayesian_recovery.pdf', bbox_inches='tight')
print(f"\nFigure saved: exp5_bayesian_recovery.png / .pdf")
plt.show()

# ============================================================
# 6. Core conclusions
# ============================================================

print("\n" + "=" * 65)
print("Core conclusions")
print("=" * 65)

# extract data (avoid backslashes inside f-strings)
shallow = left_data['Shallow\n(uniform)']
medium = left_data['Medium\n(slightly reversed)']
deep = left_data['Deep\n(fully reversed)']
alpha5 = right_data['alpha = 5\n(easily persuaded)']
alpha20 = right_data['alpha = 20\n(moderate)']
alpha50 = right_data['alpha = 50\n(very stubborn)']

print(f"""
Left panel (varying initial error depth, alpha = {alpha_fixed}):
  Shallow (uniform prior):  A_M(0) = {shallow['A_M_0']:+.4f}, n* = {shallow['n_star']}
  Medium (slightly rev.):   A_M(0) = {medium['A_M_0']:+.4f}, n* = {medium['n_star']}
  Deep (fully reversed):    A_M(0) = {deep['A_M_0']:+.4f}, n* = {deep['n_star']}

  -> the deeper the initial error, the more data needed to climb back to zero.

Right panel (varying prior strength, initial model = fully reversed):
  alpha = 5  (easily persuaded): n* = {alpha5['n_star']}
  alpha = 20 (moderate):         n* = {alpha20['n_star']}
  alpha = 50 (very stubborn):    n* = {alpha50['n_star']}

  -> the stronger (more stubborn) the prior, the slower the recovery.

Physical meaning:
  Negative knowledge is not only a static measure; it has dynamic
  consequences: recovering from it requires evidence (data). The recovery
  speed depends on two factors:
    1. the depth of the initial error (how deep the pit is)
    2. the strength of the prior (how thick the wall is)
  n* is "the minimum evidence needed to recover from a wrong belief."
""")
