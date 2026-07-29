"""
Experiment 3: Constraint Discovery via R_C
============================================
Shows that R_C (conditional entropy) can identify which variables carry
real constraint structure.

System: 10 binary variables
  - x1, x2, x3: mutually coupled (have constraint structure)
  - x4, ..., x10: independent noise (no constraint structure)

Method: add variables to the conditioning set one at a time and watch
the R_C descent curve.
  when a constraint variable is added: R_C drops sharply
  when a noise variable is added:      R_C is unchanged

This shows R_C can serve as a constraint-discovery tool.
"""

import numpy as np
import matplotlib.pyplot as plt
from itertools import product

# ============================================================
# 1. Define the coupled transition of the constraint variables
# ============================================================

# x1, x2, x3 each take {0, 1}
# Transition rule (ring coupling):
#   x1' depends on (x1, x2): tends to output 1 when equal, 0 when different
#   x2' depends on (x2, x3): same
#   x3' depends on (x3, x1): same

def p_next(x_self, x_neighbor, bias_same=0.85, bias_diff=0.2):
    """P(x'=1 | x_self, x_neighbor)"""
    if x_self == x_neighbor:
        return bias_same
    else:
        return bias_diff

# Build the 3-variable joint transition table
# state = (x1, x2, x3), 8 states in total
constraint_states = list(product([0, 1], repeat=3))  # all (x1,x2,x3) combinations

# T_constraint[s][s'] = P(x1',x2',x3' | x1,x2,x3)
# Since x1', x2', x3' are conditionally independent (given their dependencies),
# the joint probability is a product
n_constraint = len(constraint_states)
T_constraint = np.zeros((n_constraint, n_constraint))

for i, (x1, x2, x3) in enumerate(constraint_states):
    for j, (x1p, x2p, x3p) in enumerate(constraint_states):
        # P(x1'|x1,x2) * P(x2'|x2,x3) * P(x3'|x3,x1)
        p1 = p_next(x1, x2)  # P(x1'=1|x1,x2)
        p2 = p_next(x2, x3)  # P(x2'=1|x2,x3)
        p3 = p_next(x3, x1)  # P(x3'=1|x3,x1)

        prob = 1.0
        prob *= p1 if x1p == 1 else (1 - p1)
        prob *= p2 if x2p == 1 else (1 - p2)
        prob *= p3 if x3p == 1 else (1 - p3)

        T_constraint[i, j] = prob

# check the row sums
assert np.allclose(T_constraint.sum(axis=1), 1.0), "transition matrix rows do not sum to 1"

# compute the stationary distribution
eigenvalues, eigenvectors = np.linalg.eig(T_constraint.T)
idx = np.argmin(np.abs(eigenvalues - 1.0))
pi_constraint = np.real(eigenvectors[:, idx])
pi_constraint = pi_constraint / pi_constraint.sum()

print("=" * 60)
print("Experiment 3: Constraint Discovery via R_C")
print("=" * 60)
print(f"\nConstraint variables (x1, x2, x3): ring coupling")
print(f"  x1' depends on (x1, x2), x2' depends on (x2, x3), x3' depends on (x3, x1)")
print(f"  when equal: P(x'=1) = 0.85; when different: P(x'=1) = 0.20")
print(f"\nNoise variables (x4, ..., x10): independent Bernoulli(0.5), no temporal structure")
print(f"\nNumber of constraint-variable states: {n_constraint}")

# ============================================================
# 2. Conditional-entropy computation functions
# ============================================================

def entropy(probs):
    """H(X) = -sum p log2 p"""
    probs = probs[probs > 1e-15]
    return -np.sum(probs * np.log2(probs))

def conditional_entropy_constraint(T, pi):
    """H(X'|X) for the constraint variables"""
    h = 0.0
    for i in range(len(pi)):
        h += pi[i] * entropy(T[i])
    return h

# ============================================================
# 3. Compute baseline values
# ============================================================

# marginal distribution of the constraint variables
P_marginal_constraint = pi_constraint @ T_constraint

# various entropies of the constraint variables
H_constraint_marginal = entropy(P_marginal_constraint)
H_constraint_conditional = conditional_entropy_constraint(T_constraint, pi_constraint)
I_constraint = H_constraint_marginal - H_constraint_conditional

# noise variables: each is independent Bernoulli(0.5), no temporal structure
# H(xk') = 1 bit, H(xk'|anything) = 1 bit
H_noise_per_var = 1.0  # bit
n_noise = 7

print(f"\n--- Baseline values ---")
print(f"H(constraint vars next)           = {H_constraint_marginal:.4f} bits")
print(f"H(constraint vars next | all 3)   = {H_constraint_conditional:.4f} bits")
print(f"I(constraint) = Shannon MI        = {I_constraint:.4f} bits")
print(f"H(each noise var)                 = {H_noise_per_var:.4f} bits (irreducible)")
print(f"H(all 7 noise vars)               = {n_noise * H_noise_per_var:.4f} bits (irreducible)")
print(f"H(full S_{{t+1}})                   = {H_constraint_marginal + n_noise:.4f} bits")

# ============================================================
# 4. Add variables one at a time, compute conditional entropy
# ============================================================

def compute_H_given_partial_constraint(T, pi, known_indices):
    """
    Compute H(x1',x2',x3' | a known subset of constraint variables)

    known_indices: indices of the known constraint variables (0=x1, 1=x2, 2=x3)
    """
    if len(known_indices) == 0:
        # no constraint variable known -> H(x1',x2',x3') = marginal entropy
        return H_constraint_marginal

    if len(known_indices) == 3:
        # all constraint variables known -> H(x1',x2',x3'|x1,x2,x3)
        return H_constraint_conditional

    # partially known: for each value of the known variables, compute the
    # conditional next-state distribution, then average over the marginal of
    # the known variables

    n_known_states = 2 ** len(known_indices)
    unknown_indices = [i for i in range(3) if i not in known_indices]

    H_total = 0.0

    # loop over all possible values of the known variables
    for known_vals in product([0, 1], repeat=len(known_indices)):
        # compute P(known variables = known_vals)
        p_known = 0.0
        # P(next | specific value of known variables) marginalizes over unknowns
        p_next_given_known = np.zeros(n_constraint)

        for full_state_idx, full_state in enumerate(constraint_states):
            # check whether the known variables match
            match = all(full_state[k] == v for k, v in zip(known_indices, known_vals))
            if match:
                p_known += pi_constraint[full_state_idx]
                p_next_given_known += pi_constraint[full_state_idx] * T_constraint[full_state_idx]

        if p_known > 1e-15:
            p_next_given_known /= p_known  # normalize
            H_total += p_known * entropy(p_next_given_known)

    return H_total

# ============================================================
# 5. Experiment A: add in order (constraints first, then noise)
# ============================================================

print(f"\n{'='*60}")
print("Experiment A: add variables in order (x1 -> x2 -> x3 -> x4 -> ... -> x10)")
print(f"{'='*60}")

steps_ordered = []
labels_ordered = []
H_values_ordered = []

# step 0: unconditional
H_full_marginal = H_constraint_marginal + n_noise * H_noise_per_var
steps_ordered.append(0)
labels_ordered.append('(none)')
H_values_ordered.append(H_full_marginal)
print(f"  Step 0: conditioning set = empty    H = {H_full_marginal:.4f} bits")

# steps 1-3: add constraint variables
for k in range(1, 4):
    known = list(range(k))
    H_c = compute_H_given_partial_constraint(T_constraint, pi_constraint, known)
    H_total = H_c + n_noise * H_noise_per_var
    steps_ordered.append(k)
    var_name = f"x1..x{k}"
    labels_ordered.append(var_name)
    H_values_ordered.append(H_total)
    delta = H_values_ordered[-2] - H_total
    print(f"  Step {k}: conditioning set = {{{var_name}}}    H = {H_total:.4f} bits  (dH = -{delta:.4f}) <- constraint variable")

# steps 4-10: add noise variables
for k in range(4, 11):
    # noise variables have no temporal structure; adding them does not change
    # the prediction of any future variable
    H_c = H_constraint_conditional  # all constraint variables already known
    # noise part: can the added noise variables predict their own future?
    # No! because noise is i.i.d., H(xk'|xk) = H(xk') = 1 bit
    H_total = H_c + n_noise * H_noise_per_var
    steps_ordered.append(k)
    var_name = f"x1..x{k}"
    labels_ordered.append(var_name)
    H_values_ordered.append(H_total)
    delta = H_values_ordered[-2] - H_total
    print(f"  Step {k}: conditioning set = {{{var_name}}}   H = {H_total:.4f} bits  (dH = -{delta:.4f}) <- noise variable")

# ============================================================
# 6. Experiment B: shuffled order (noise first, then constraints)
# ============================================================

print(f"\n{'='*60}")
print("Experiment B: shuffled order (x7 -> x4 -> x10 -> x1 -> x5 -> x2 -> x8 -> x3 -> x6 -> x9)")
print(f"{'='*60}")

# define a mixed order
shuffled_order = [6, 3, 9, 0, 4, 1, 7, 2, 5, 8]  # 0-indexed: x7,x4,x10,x1,x5,x2,x8,x3,x6,x9
shuffled_names = [f'x{i+1}' for i in shuffled_order]

steps_shuffled = [0]
labels_shuffled = ['(none)']
H_values_shuffled = [H_full_marginal]

constraint_so_far = []  # indices of constraint variables added so far (0,1,2)

print(f"  Step 0: conditioning set = empty    H = {H_full_marginal:.4f} bits")

for step, var_idx in enumerate(shuffled_order, 1):
    is_constraint = var_idx < 3
    if is_constraint:
        constraint_so_far.append(var_idx)

    H_c = compute_H_given_partial_constraint(T_constraint, pi_constraint, constraint_so_far)
    H_total = H_c + n_noise * H_noise_per_var

    steps_shuffled.append(step)
    labels_shuffled.append(f'+{shuffled_names[step-1]}')
    H_values_shuffled.append(H_total)

    delta = H_values_shuffled[-2] - H_total
    tag = "<- constraint variable!" if is_constraint else "   noise"
    print(f"  Step {step:2d}: +{shuffled_names[step-1]:>3s}  H = {H_total:.4f} bits  (dH = -{delta:.4f}) {tag}")

# ============================================================
# 7. Compute marginal contributions (dH at each step)
# ============================================================

delta_ordered = [0] + [H_values_ordered[i] - H_values_ordered[i+1] for i in range(len(H_values_ordered)-1)]
delta_shuffled = [0] + [H_values_shuffled[i] - H_values_shuffled[i+1] for i in range(len(H_values_shuffled)-1)]

# ============================================================
# 8. Plot
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 11))

# --- Panel 1 (top-left): R_C curve, ordered addition ---
ax1 = axes[0, 0]
ax1.plot(steps_ordered, H_values_ordered, 'b-o', linewidth=2.5, markersize=8, zorder=5)

# shade the constraint region and the noise region
ax1.axvspan(-0.5, 3.5, alpha=0.1, color='green', label='Constraint variables (x1-x3)')
ax1.axvspan(3.5, 10.5, alpha=0.1, color='red', label='Noise variables (x4-x10)')

# mark the final R_C
ax1.axhline(y=H_values_ordered[-1], color='gray', linestyle=':', linewidth=1, alpha=0.5)

ax1.set_xlabel('Number of conditioning variables', fontsize=12)
ax1.set_ylabel(r'$H(S_{t+1} \,|\, \mathrm{conditioning\;set})$ (bits)', fontsize=12)
ax1.set_title('(a) Ordered: constraints first, then noise', fontsize=13, fontweight='bold')
ax1.set_xticks(steps_ordered)
ax1.set_xticklabels(['0'] + [f'x1..{k}' for k in range(1, 11)], fontsize=8, rotation=45)
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# --- Panel 2 (top-right): marginal contributions, ordered ---
ax2 = axes[0, 1]
bar_colors = ['gray'] + ['#2ecc71']*3 + ['#e74c3c']*7
ax2.bar(steps_ordered, delta_ordered, color=bar_colors, width=0.6, edgecolor='black', linewidth=0.8)
ax2.set_xlabel('Variable added at this step', fontsize=12)
ax2.set_ylabel(r'$\Delta H$ (marginal contribution, bits)', fontsize=12)
ax2.set_title('(b) Marginal contribution of each variable', fontsize=13, fontweight='bold')
ax2.set_xticks(steps_ordered)
ax2.set_xticklabels(['(none)'] + [f'x{k}' for k in range(1, 11)], fontsize=9)
ax2.grid(True, axis='y', alpha=0.3)

# annotations
ax2.annotate('Constraint\nvariables', xy=(2, delta_ordered[2]), xytext=(2, max(delta_ordered)*0.8),
             fontsize=10, color='green', fontweight='bold', ha='center')
ax2.annotate('Noise variables\n(zero contribution)', xy=(7, 0), xytext=(7, max(delta_ordered)*0.4),
             arrowprops=dict(arrowstyle='->', color='red'),
             fontsize=10, color='red', fontweight='bold', ha='center')

# --- Panel 3 (bottom-left): R_C curve, shuffled order ---
ax3 = axes[1, 0]
# mark which steps added a constraint variable
constraint_steps = [i+1 for i, idx in enumerate(shuffled_order) if idx < 3]
noise_steps = [i+1 for i, idx in enumerate(shuffled_order) if idx >= 3]

ax3.plot(steps_shuffled, H_values_shuffled, 'b-o', linewidth=2, markersize=6, zorder=3)

# use different colors to mark constraint-variable vs noise-variable additions
for s in constraint_steps:
    ax3.plot(s, H_values_shuffled[s], 'go', markersize=12, zorder=5,
             markeredgecolor='black', markeredgewidth=1.5)
for s in noise_steps:
    ax3.plot(s, H_values_shuffled[s], 'rs', markersize=8, zorder=4,
             markeredgecolor='black', markeredgewidth=1)

ax3.plot([], [], 'go', markersize=10, label='Constraint variable added')
ax3.plot([], [], 'rs', markersize=8, label='Noise variable added')

ax3.set_xlabel('Step', fontsize=12)
ax3.set_ylabel(r'$H(S_{t+1} \,|\, \mathrm{conditioning\;set})$ (bits)', fontsize=12)
ax3.set_title('(c) Shuffled order: drops only when constraint var added', fontsize=13, fontweight='bold')
ax3.set_xticks(steps_shuffled)
ax3.set_xticklabels(['0'] + [f'+{n}' for n in shuffled_names], fontsize=8, rotation=45)
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)

# --- Panel 4 (bottom-right): marginal contributions, shuffled ---
ax4 = axes[1, 1]
bar_colors_shuffled = ['gray']
for idx in shuffled_order:
    bar_colors_shuffled.append('#2ecc71' if idx < 3 else '#e74c3c')
ax4.bar(steps_shuffled, delta_shuffled, color=bar_colors_shuffled, width=0.6,
        edgecolor='black', linewidth=0.8)
ax4.set_xlabel('Variable added at this step', fontsize=12)
ax4.set_ylabel(r'$\Delta H$ (marginal contribution, bits)', fontsize=12)
ax4.set_title('(d) Shuffled: constraint vars contribute regardless of order', fontsize=13, fontweight='bold')
ax4.set_xticks(steps_shuffled)
ax4.set_xticklabels(['(-)'] + [f'+{n}' for n in shuffled_names], fontsize=8, rotation=45)
ax4.grid(True, axis='y', alpha=0.3)

# legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#2ecc71', edgecolor='black', label='Constraint variable'),
                   Patch(facecolor='#e74c3c', edgecolor='black', label='Noise variable')]
ax4.legend(handles=legend_elements, fontsize=9)

plt.suptitle('Experiment 3: Constraint Discovery via $R_C$', fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('exp3_constraint_discovery.png', dpi=150, bbox_inches='tight')
plt.savefig('exp3_constraint_discovery.pdf', bbox_inches='tight')
print(f"\nFigure saved: exp3_constraint_discovery.png / .pdf")
plt.show()

# ============================================================
# 9. Core conclusions
# ============================================================

print("\n" + "=" * 60)
print("Core conclusions")
print("=" * 60)

total_drop_constraint = H_values_ordered[0] - H_values_ordered[3]
total_drop_noise = H_values_ordered[3] - H_values_ordered[-1]

print(f"""
Ordered addition:
  Adding x1, x2, x3 (constraint variables): H drops {total_drop_constraint:.4f} bits
  Adding x4-x10 (noise variables):          H drops {total_drop_noise:.4f} bits

Shuffled order:
  R_C drops only when a constraint variable is added, regardless of order.
  Noise variables contribute zero whenever they are added.

Conclusion:
  A variable's marginal contribution to R_C = the amount of constraint
  information it carries.
  dH ~ 0 -> the variable is not part of the constraint structure (noise).
  dH > 0 -> the variable is part of the constraint structure (carries prediction).

  R_C can serve as a constraint-discovery tool: add variables one at a time,
  watch dH, and identify which variables belong to the real constraint structure.
""")
