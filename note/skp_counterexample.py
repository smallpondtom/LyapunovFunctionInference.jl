"""
Counterexample: the cubic stability radius of Sawant, Kramer, Peherstorfer (2023), Eq. (18),
does not guarantee Vdot < 0 on its sublevel set, while the corrected radius does.

System:    xdot = A x + K (x ⊗ x ⊗ x)
Lyapunov:  V(x) = x' P x,   A'P + PA = -L L',   sigma = sigma_min(L)

SKP Eq. (18):   Vdot < 0 on {V < c_skp},   c_skp  = sigma^2 / (2 ||K||)
Corrected:      Vdot < 0 on {V < c_cert},  c_cert = c_skp * sqrt(lambda_min(P) / ||P||)
"""
import numpy as np

# --- system -------------------------------------------------------------------------
P = np.diag([1.0, 100.0])
A = np.diag([-0.5, -0.005])                    # Hurwitz
print("Checking Lyapunov equation A'P + PA = -L L' ...")
print(A.T @ P + P @ A) # negative definite
assert np.allclose(A.T @ P + P @ A, -np.eye(2))  # L = I, so sigma = 1
sigma = 1.0

u = np.array([1.0, 0.1]) / np.linalg.norm([1.0, 0.1])
v = np.array([0.1, 1.0]) / np.linalg.norm([0.1, 1.0])
K = np.outer(v, np.kron(np.kron(u, u), u))     # K(x⊗x⊗x) = (u·x)^3 v, 2x8
print("What does K look like...")
print(K)

normK = np.linalg.norm(K)                      # Frobenius = spectral = 1 (rank one)
normP = np.linalg.norm(P, 2)                   # spectral; Frobenius gives the same conclusion
lmin = np.linalg.eigvalsh(P).min()


def f(x):
    return A @ x + K @ np.kron(np.kron(x, x), x)


def Vdot(x):
    return 2 * x @ P @ f(x)


# --- the two levels -----------------------------------------------------------------------
c_skp = sigma**2 / (2 * normK)
c_cert = c_skp * np.sqrt(lmin / normP)
print(f"SKP level       c_skp  = {c_skp:.4f}")
print(f"corrected level c_cert = {c_cert:.4f}\n")

# --- 1) a single point inside the SKP set with Vdot > 0 -----------------------------------
x0 = np.array([0.45, 0.045])
print(f"x0 = {x0}:  V(x0) = {x0 @ P @ x0:.3f} < c_skp = {c_skp:.3f},  Vdot(x0) = {Vdot(x0):+.3f}\n")


# --- 2) sample both sublevel sets densely -------------------------------------------------
def sample_sublevel(c, n_theta=1000, n_level=200):
    """Points x = sqrt(t c) P^{-1/2} (cos, sin) covering {0 < V <= c}, with Vdot/|x|^2 at each.
    Dividing by |x|^2 keeps the value away from zero near the origin."""
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    dirs = np.stack([np.cos(theta), np.sin(theta)]) / np.sqrt(np.diag(P))[:, None]
    X = np.hstack([np.sqrt(t * c) * dirs for t in np.linspace(1 / n_level, 1, n_level) ** 2])
    vals = np.array([Vdot(x) / (x @ x) for x in X.T])
    return X, vals
 
 
X_skp, vd_skp = sample_sublevel(c_skp)
X_cert, vd_cert = sample_sublevel(c_cert)
for name, vd in [("c_skp ", vd_skp), ("c_cert", vd_cert)]:
    print(f"max Vdot/|x|^2 on {{V <= {name}}} = {vd.max():+.4f}   -> {'FAILS' if vd.max() > 0 else 'ok'}")
 
# --- 3) plot: sampled points colored by Vdot/|x|^2 (blue < 0, red > 0), both level sets ---
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
 
th = np.linspace(0, 2 * np.pi, 400)
ell = lambda c: np.sqrt(c) * np.stack([np.cos(th), np.sin(th)]) / np.sqrt(np.diag(P))[:, None]
norm = TwoSlopeNorm(vmin=vd_skp.min(), vcenter=0.0, vmax=vd_skp.max())
 
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
panels = [(X_skp, vd_skp, c_skp, "SKP set  $\\{V \\leq c_{\\mathrm{skp}}\\}$"),
          (X_cert, vd_cert, c_cert, "Corrected set  $\\{V \\leq c_{\\mathrm{cert}}\\}$ (zoom)")]
for ax, (X, vd, c, title) in zip(axes, panels):
    sc = ax.scatter(X[0], X[1], c=vd, cmap="coolwarm", norm=norm, s=4, linewidths=0, rasterized=True)
    ax.plot(*ell(c_skp), color="k", lw=2, ls="--", label=f"SKP level $c_{{\\mathrm{{skp}}}}={c_skp:.2f}$")
    ax.plot(*ell(c_cert), color="k", lw=2, label=f"corrected level $c_{{\\mathrm{{cert}}}}={c_cert:.2f}$")
    lim = 1.15 * ell(c).max(axis=1)
    ax.set_xlim(-lim[0], lim[0]); ax.set_ylim(-lim[1], lim[1])
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title(f"{title}:  max $\\dot V/\\|x\\|^2$ = {vd.max():+.2f}")
axes[0].plot(*x0, "k*", ms=12, label="$x_0$")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
fig.colorbar(sc, ax=axes, label="$\\dot V / \\|x\\|^2$  (blue: decreasing, red: increasing)")
fig.savefig("skp_counterexample.png", dpi=160)
print("saved skp_counterexample.png")
plt.show()
 