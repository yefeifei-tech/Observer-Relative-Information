"""
exp9_sgd_recovery.py
====================
Does the recovery scaling law survive a learner that is NOT Bayesian?

The recovery scaling law n* = alpha * c (exp5b) is derived for Bayesian
updating with a Dirichlet-Multinomial conjugate prior. Here we test whether
recovery from negative knowledge is an artifact of that update rule, using a
learner that performs no Bayesian updating at all: a tabular softmax model
trained by online stochastic gradient descent (SGD) on the cross-entropy loss
(gradient = softmax - onehot).

Same two-state system as the scaling-law section. The observer is initialised
in negative knowledge -- its logits set to a scaled copy of the fully-reversed
model, theta = s * log(P_reversed), the scale s controlling how confidently
wrong it is -- and then sees samples from the true transition kernel. We record
n*, the number of true samples at which the Observer Advantage A_M first
returns to zero, averaged over several random seeds, and check its dependence
on the initial error depth |A_M(0)|.

Result: n* is LINEAR in |A_M(0)| (R^2 ~ 0.998). The linear backbone of the
recovery law is reproduced by a non-Bayesian learner; the proportionality
constant, unlike the Bayesian c, is set by the learning dynamics, and there is
a small positive startup intercept absent in the Bayesian case.

Units: bits (base-2), matching the paper. Unlike exp1-exp6 this experiment is
STOCHASTIC (sampled SGD); it is seeded and averaged over seeds, so the reported
means are reproducible across runs on the same platform.
"""

import numpy as np

EPS = 1e-12
LOG2 = np.log(2.0)

# ----------------------------------------------------------------------
# Two-state system (same chain as exp5 / exp5b)
# ----------------------------------------------------------------------
T = np.array([[0.8, 0.2],
              [0.4, 0.6]])
N, K = T.shape

evals, evecs = np.linalg.eig(T.T)
pi = np.real(evecs[:, np.argmin(np.abs(evals - 1.0))])
pi = pi / pi.sum()
P_marginal = pi @ T
H_Y = float(-np.sum(P_marginal * np.log(P_marginal + EPS)) / LOG2)   # ignorance baseline (bits)

# fully-reversed belief: the "systematically wrong" model of the scaling-law section
Q_reversed = np.array([[0.2, 0.8],
                       [0.8, 0.2]])
log_Qrev = np.log(Q_reversed + EPS)


def softmax_rows(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    e = np.exp(Z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(Q):
    """Expected cross-entropy E_x E_{y|x}[-log Q] under the true system (bits)."""
    return float(-np.sum(pi[:, None] * T * np.log(Q + EPS)) / LOG2)


def A_M(Q):
    """Observer Advantage, bits. Negative = negative knowledge."""
    return H_Y - cross_entropy(Q)


def sample(n, rng):
    x = rng.choice(N, size=n, p=pi)
    u = rng.random(n)
    y = (u[:, None] < np.cumsum(T[x], axis=1)).argmax(axis=1)
    return x, y


def recover(theta, lr, batch, rng, max_samples=3_000_000, eval_every=3):
    """Train from an initial (wrong) theta on true samples; return n* = number
    of true samples at which A_M first crosses >= 0 (linear-interpolated)."""
    seen, step, prev = 0, 0, None
    while seen < max_samples:
        x, y = sample(batch, rng)
        Q = softmax_rows(theta)
        grad = Q[x].copy()
        grad[np.arange(batch), y] -= 1.0            # d(cross-entropy)/d(logits) = softmax - onehot
        G = np.zeros_like(theta)
        np.add.at(G, x, grad)
        theta = theta - lr * (G / batch)
        seen += batch
        step += 1
        if step % eval_every == 0:
            am = A_M(softmax_rows(theta))
            if am >= 0:
                if prev is not None and prev[1] < 0 <= am:
                    n0, a0 = prev
                    return n0 + (0.0 - a0) / (am - a0 + EPS) * (seen - n0)
                return float(seen)
            prev = (seen, am)
    return np.nan


def recover_trajectory(theta, lr, batch, rng, max_samples=3_000_000, eval_every=3):
    """Like recover(), but return the full A_M(n) trajectory until A_M > 0.03."""
    seen, step, tr = 0, 0, []
    while seen < max_samples:
        x, y = sample(batch, rng)
        Q = softmax_rows(theta)
        grad = Q[x].copy()
        grad[np.arange(batch), y] -= 1.0
        G = np.zeros_like(theta)
        np.add.at(G, x, grad)
        theta = theta - lr * (G / batch)
        seen += batch
        step += 1
        if step % eval_every == 0:
            am = A_M(softmax_rows(theta))
            tr.append((seen, am))
            if am > 0.03:
                break
    return np.array(tr)


def linfit(x, y):
    x, y = np.asarray(x), np.asarray(y)
    A = np.vstack([x, np.ones_like(x)]).T
    (slope, intercept), *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - np.sum((y - (slope * x + intercept)) ** 2) / (np.sum((y - y.mean()) ** 2) + EPS)
    return slope, intercept, r2


LR, BATCH = 0.10, 8
s_grid = [0.25, 0.4, 0.6, 0.85, 1.2, 1.7, 2.4, 3.3, 4.5, 6.0]
SEEDS = list(range(8))

print("=" * 66)
print("exp9: recovery scaling under a non-Bayesian (SGD) learner")
print("=" * 66)
print(f"pi          = ({pi[0]:.4f}, {pi[1]:.4f})")
print(f"H_Y (bits)  = {H_Y:.5f}   (ignorance baseline)")
print(f"A_M(Q_reversed) = {A_M(Q_reversed):.5f} bits")
print()
print(f"{'s':>5} | {'|A_M(0)| bits':>13} | {'n*_mean':>9} | {'n*_sd':>7}")
print("-" * 44)

depth, nm, sd = [], [], []
for s in s_grid:
    am0 = A_M(softmax_rows(s * log_Qrev))
    ns = [recover(s * log_Qrev.copy(), LR, BATCH,
                  np.random.default_rng(13 + 1000 * int(s * 100) + k)) for k in SEEDS]
    depth.append(abs(am0)); nm.append(np.nanmean(ns)); sd.append(np.nanstd(ns))
    print(f"{s:>5.2f} | {abs(am0):>13.5f} | {np.nanmean(ns):>9.1f} | {np.nanstd(ns):>7.1f}")

depth, nm, sd = map(np.array, (depth, nm, sd))
slope, intercept, r2 = linfit(depth, nm)
print()
print(f"fit: n* = {slope:.1f} * |A_M(0)| + {intercept:.1f}    (R^2 = {r2:.4f})")
print("-> linear in the initial error depth; the constant is learner-specific")
print("   (not the Bayesian c = 3.305), with a small positive startup intercept.")

# recovery trajectories for three depths
traj_s = [0.6, 1.7, 4.5]
trajs = [(abs(A_M(softmax_rows(s * log_Qrev))),
          recover_trajectory(s * log_Qrev.copy(), LR, BATCH, np.random.default_rng(2024)))
         for s in traj_s]

# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.7))

ax[0].errorbar(depth, nm, yerr=sd, fmt='o', color='#2980b9', capsize=3, ms=6,
               label='SGD learner (8 seeds)')
xx = np.linspace(0, depth.max() * 1.03, 100)
ax[0].plot(xx, slope * xx + intercept, 'r-', lw=1.8,
           label=rf'$n^*={slope:.0f}\,|A_M(0)|+{intercept:.0f}$  ($R^2={r2:.3f}$)')
ax[0].set_xlabel(r'initial error depth $|A_M(0)|$  (bits)')
ax[0].set_ylabel(r'recovery $n^*$  (true samples)')
ax[0].set_title('(a) recovery $n^*$ is linear in initial error depth')
ax[0].legend(fontsize=8, loc='upper left'); ax[0].grid(alpha=.3)
ax[0].set_xlim(left=0); ax[0].set_ylim(bottom=0)

cols = ['#16a085', '#8e44ad', '#c0392b']
for (d0, tr), c in zip(trajs, cols):
    ax[1].plot(tr[:, 0], tr[:, 1], color=c, lw=1.4, label=rf'$|A_M(0)|={d0:.2f}$ bits')
ax[1].axhline(0, color='k', lw=.9)
ax[1].axhspan(ax[1].get_ylim()[0], 0, color='red', alpha=.05)
ax[1].set_xlabel(r'true samples $n$'); ax[1].set_ylabel(r'$A_M(n)$  (bits)')
ax[1].set_title('(b) recovery trajectories cross the ignorance baseline')
ax[1].legend(fontsize=8, loc='lower right'); ax[1].grid(alpha=.3)
ax[1].text(0.02, 0.06, 'negative knowledge', transform=ax[1].transAxes,
           color='#c0392b', fontsize=8)

plt.suptitle('Recovery scaling survives gradient learning (two-state system)',
             fontweight='bold')
plt.tight_layout()
plt.savefig('exp9_sgd_recovery.png', dpi=150, bbox_inches='tight')
plt.savefig('exp9_sgd_recovery.pdf', bbox_inches='tight')
print("\nSaved: exp9_sgd_recovery.png / exp9_sgd_recovery.pdf")
