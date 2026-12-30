"""Gaussian-process model, weights, criteria, sequential designs and scores.

One Matern covariance is used for both the selection of the points and the prediction.
The criteria are evaluated on a finite set E of points; the weight function is computed
from the current model and held fixed when candidate designs are compared.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import gamma, kv, ndtr, owens_t

T = 0.85                       # threshold
PARAMS = (0.4, 0.7, 0.7)       # sigma, nu, kappa: default (Example 2 and random fields)
PARAMS1 = (0.3, 0.7, 0.4)      # Example 1
PARAMS_NS = (0.7, 0.7, 0.2)    # non-sequential designs


# ---------------------------------------------------------------- model
def grid(N):
    """Centres of the N x N cells of [0,1]^2; index = i_y * N + i_x."""
    c = (np.arange(N) + 0.5) / N
    X, Y = np.meshgrid(c, c)
    return np.column_stack([X.ravel(), Y.ravel()])


def matern(D, params):
    """2^(1-nu)/Gamma(nu) sigma^2 r^nu K_nu(r), r = sqrt(2 nu) D / kappa."""
    s, nu, kappa = params
    r = np.sqrt(2 * nu) * np.asarray(D, float) / kappa
    if nu == 0.5:
        return s**2 * np.exp(-r)
    if nu == 1.5:
        return s**2 * (1 + r) * np.exp(-r)
    if nu == 2.5:
        return s**2 * (1 + r + r**2 / 3) * np.exp(-r)
    r = np.maximum(r, 1e-10)
    return s**2 * np.where(r < 1e-9, 1.0, 2 ** (1 - nu) / gamma(nu) * r**nu * kv(nu, r))


class Kernel:
    """Matern covariance with a dense interpolation table, for speed (error < 1e-6 sigma^2)."""

    def __init__(self, params, dmax=3.0, m=400_001):
        self.params = params
        # nodes in t = d^(1/4): resolves the cusp of the kernel at 0
        self.h = dmax**0.25 / (m - 1)
        self.t = matern((np.arange(m) * self.h) ** 4, params)

    def __call__(self, A, B):
        u = np.sqrt(np.sqrt(cdist(A, B))) / self.h
        i = np.minimum(u.astype(np.int64), len(self.t) - 2)
        f = u - i
        return (1 - f) * self.t[i] + f * self.t[i + 1]


def posterior_mean(kernel, Xd, zd, X, mu0=T, tau2=0.0):
    K = kernel(Xd, Xd) + (tau2 + 1e-10) * np.eye(len(Xd))
    return mu0 + kernel(X, Xd) @ cho_solve(cho_factor(K), zd - mu0)


def posterior_cov(kernel, Xd, X, tau2=0.0):
    K = kernel(X, X)
    if len(Xd) == 0:
        return K
    Kd = kernel(Xd, Xd) + (tau2 + 1e-10) * np.eye(len(Xd))
    k = kernel(X, Xd)
    return K - k @ cho_solve(cho_factor(Kd), k.T)


def fit_ml(Xd, zd, nu, start, mu0=T, tau2=0.0):
    """Maximum likelihood for (sigma, kappa); nu and the constant mean are fixed."""
    D, r = cdist(Xd, Xd), zd - mu0

    def nll(th):
        s, k = np.exp(th)
        try:
            c = cho_factor(matern(D, (s, nu, k)) + (tau2 + 1e-8) * np.eye(len(r)), lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        return 0.5 * r @ cho_solve(c, r) + np.log(np.diag(c[0])).sum()

    b = [(np.log(0.05), np.log(2.0)), (np.log(0.05), np.log(2.0))]
    best = min((minimize(nll, np.log([start[0], k]), bounds=b, method="L-BFGS-B")
                for k in (0.15, 0.4, 1.0)), key=lambda o: o.fun)
    s, k = np.exp(best.x)
    return float(s), nu, float(k)


# ---------------------------------------------------------------- weights
def w_ls(mu, v):
    return 2 * ndtr(-np.abs(mu - T) / np.sqrt(np.maximum(v, 1e-12)))


def w_exc(mu, v):
    return ndtr((mu - T) / np.sqrt(np.maximum(v, 1e-12)))


def w_pich(mu, v):
    """Picheny et al. (2010); sigma_eps = 5% of the range of the current mean."""
    s2 = v + max((mu.max() - mu.min()) / 20, 1e-3) ** 2
    return np.exp(-(mu - T) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)


def w_one(mu, v):
    return np.ones_like(v)


def standardized(mu, v):
    """Not a weight: (mu - T) / standard deviation, used by the SUR criterion."""
    return (mu - T) / np.sqrt(np.maximum(v, 1e-12))


WEIGHT = {"R": standardized, "ls": w_ls, "W": w_pich, "exc": w_exc, "1": w_one}


def rule(name, n_added):
    """(selection rule, weight) of a strategy; 'HYB5' = GRls for 5 stages, then ICls; 'HMC5' = MCls, then ICls."""
    if name.startswith("HYB"):
        name = "GRls" if n_added < int(name[3:]) else "ICls"
    if name.startswith("HMC"):
        name = "MCls" if n_added < int(name[3:]) else "ICls"
    return name[:2], WEIGHT[name[2:]]


# ---------------------------------------------------------------- selection
def best_point(kind, w, C, tau2=0.0, block=500):
    """Exhaustive minimisation of MC or IC over one additional point of E, or greedy rule."""
    v = np.diag(C)
    den = v + tau2
    out = np.full(len(v), np.inf)
    ok = np.flatnonzero(v > 1e-9)
    if kind == "GR":                       # greedy rule of Algorithm 2: largest current w(x) Var(x)
        return int(np.argmax(w * v))
    if kind == "JC":                       # sum over x, x' of w(x) w(x') Cov(x, x')^2, up to a constant
        B = np.sqrt(w)[:, None] * C        # weighted covariance matrix: M = B W^(1/2)
        A = B.T @ B                        # C W C
        lin = np.einsum("ij,ij->j", A, w[:, None] * C)        # c_j' W C W c_j
        out[ok] = (np.diag(A)[ok] / den[ok]) ** 2 - 2 * lin[ok] / den[ok]
    elif kind == "SU":                     # SUR: expected sum of p(1-p), p = P(y(x) > T) after the observation
        x = np.flatnonzero((v > 1e-9) & (np.abs(w) < 6))      # w is the standardized distance to T
        for b in range(0, len(ok), block):
            j = ok[b:b + block]
            v1 = np.maximum(v[x, None] - C[np.ix_(x, j)] ** 2 / den[j], 0)
            out[j] = 2 * owens_t(w[x, None], np.sqrt(v1 / (2 * v[x, None] - v1))).sum(0)
    elif kind == "IC":
        out[ok] = (w * v).sum() - (w @ (C[:, ok] ** 2)) / den[ok]
    else:
        for b in range(0, len(ok), block):
            j = ok[b:b + block]
            out[j] = ((v[None] - C[j] ** 2 / den[j, None]) * w).max(1)
        # MC is often constant over a large set of candidates (the maximum is then reached far
        # from the new point). Among the minimisers, take the largest current w(x) Var(x).
        tie = out <= out.min() * (1 + 1e-6)
        return int(np.argmax(np.where(tie, w * v, -1.0)))
    return int(np.argmin(out))


def add_point(C, j, tau2=0.0):
    c = C[:, j].copy()
    return C - np.outer(c, c) / (c[j] + tau2 + 1e-10)


def sequential(f, E, start, strategy, n_max, params=PARAMS, mu0=T, batch=1, tau=0.0,
               refit_from=None, rng=None):
    """Sequential (batch=1) or group-sequential design.

    f: response function on points. start: indices in E. tau: standard deviation of the
    observation noise (then the model uses the true tau). refit_from: number of points from
    which sigma and kappa are re-estimated at each stage. Yields (design, z, kernel).
    """
    d = [int(i) for i in start]
    obs = lambda i: float(f(E[i:i + 1])[0]) + (tau * rng.normal() if tau else 0.0)
    z = [obs(i) for i in d]
    ker = Kernel(params, dmax=1.01 * np.sqrt(E.shape[1]))
    n0, C = len(d), None
    while True:
        if refit_from is not None and len(d) >= refit_from:
            params = fit_ml(E[d], np.array(z), params[1], params, mu0, tau**2)
            ker, C = Kernel(params, dmax=1.01 * np.sqrt(E.shape[1])), None
        yield list(d), np.array(z), ker
        if len(d) >= n_max:
            return
        if C is None:
            C = posterior_cov(ker, E[d], E, tau**2)
        kind, weight = rule(strategy, len(d) - n0)
        mu = posterior_mean(ker, E[d], np.array(z), E, mu0, tau**2)
        new = []
        for _ in range(min(batch, n_max - len(d))):
            # inside a group the mean cannot be updated, only the variance (as for d-dagger)
            j = best_point(kind, weight(mu, np.maximum(np.diag(C), 0)), C, tau**2)
            new.append(j)
            C = add_point(C, j, tau**2)
        d += new
        z += [obs(j) for j in new]


# ---------------------------------------------------------------- level sets and scores
def level_set(y, N):
    """Discrete level set: of two adjacent grid points on opposite sides of T, the closest to T."""
    g = np.asarray(y).reshape(N, N) - T
    idx = np.arange(N * N).reshape(N, N)
    out = []
    for a, b, ia, ib in ((g[:, :-1], g[:, 1:], idx[:, :-1], idx[:, 1:]),
                         (g[:-1], g[1:], idx[:-1], idx[1:])):
        m = (a > 0) != (b > 0)
        out.append(np.where(np.abs(a) <= np.abs(b), ia, ib)[m])
    return np.unique(np.concatenate(out))


def scores(y, yhat, N, P, L=None):
    """Q_value, Q_dist, Q_area and sizes of the two discrete level sets."""
    L = level_set(y, N) if L is None else L
    H = level_set(yhat, N)
    q = dict(Qarea=float(np.mean((y > T) != (yhat > T))), nL=len(L), nLhat=len(H))
    if len(H) == 0:
        return dict(q, Qvalue=np.nan, Qdist=np.nan)
    q["Qvalue"] = 0.5 * (np.abs(y[H] - T).mean() + np.abs(yhat[L] - T).mean())
    q["Qdist"] = 0.5 * (cKDTree(P[H]).query(P[L])[0].mean() + cKDTree(P[L]).query(P[H])[0].mean())
    return q
