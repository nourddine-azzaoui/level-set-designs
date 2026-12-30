"""Non-sequential designs, efficiency factors and choice of the number of iterations M.

Usage: python -m stpa.nonsequential [--quick]. Writes results/efficiency.csv,
results/nonsequential_designs.json and results/iterations.csv.
The weight function is computed once from the prior model and is common to all designs.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import qmc

from . import core as c
from . import functions as fn
from .experiments import OUT

E = c.grid(50)
MU = fn.example1(E)                       # prior mean
K = c.posterior_cov(c.Kernel(c.PARAMS_NS), [], E)
V0 = np.full(len(E), c.PARAMS_NS[0] ** 2)
CRIT = ["MCexc", "ICexc", "MCls", "ICls"]
W = {k: c.WEIGHT[k](MU, V0) for k in ("exc", "ls")}


@njit(cache=True)
def score(d, w, K, is_max):
    """MC or IC of design d, by Cholesky factorization of K_d."""
    n, N = len(d), K.shape[0]
    A = np.empty((n, N))
    L = np.zeros((n, n))
    v = np.empty(N)
    for x in range(N):
        v[x] = K[x, x]
    for i in range(n):
        for j in range(i + 1):
            s = K[d[i], d[j]] + (1e-10 if i == j else 0.0)
            for k in range(j):
                s -= L[i, k] * L[j, k]
            L[i, j] = np.sqrt(s) if i == j else s / L[j, j]
        A[i] = K[d[i]]
        for k in range(i):
            A[i] -= L[i, k] * A[k]
        A[i] /= L[i, i]
        v -= A[i] * A[i]
    r = w * v
    return r.max() if is_max else r.sum()


@njit(cache=True, fastmath=True)
def _remove(d, i, K, A, v):
    """Design d without its i-th point: rows A with K(.,.|d) = K - A'A, and conditional variances v."""
    N, m = K.shape[0], 0
    for x in range(N):
        v[x] = K[x, x]
    for j in range(len(d)):
        if j == i:
            continue
        x = d[j]
        a = A[m]
        a[:] = K[x]
        for k in range(m):
            t = A[k, x]
            for y in range(N):
                a[y] -= t * A[k, y]
        q = 1 / np.sqrt(v[x] + 1e-10)
        for y in range(N):
            a[y] *= q
            v[y] -= a[y] * a[y]
        m += 1


@njit(cache=True, fastmath=True)
def _swap(x, m, w, K, A, v, c, is_max):
    """Criterion after adding x to the reduced design described by the first m rows of A."""
    N = K.shape[0]
    c[:] = K[x]
    for k in range(m):
        t = A[k, x]
        for y in range(N):
            c[y] -= t * A[k, y]
    q, r = 1 / (v[x] + 1e-10), 0.0
    if is_max:
        for y in range(N):
            r = max(r, w[y] * (v[y] - c[y] * c[y] * q))
    else:
        for y in range(N):
            r += w[y] * (v[y] - c[y] * c[y] * q)
    return r


@njit(cache=True)
def exchange(d, w, K, is_max, M, seed):
    """Algorithm 1; returns the design and the criterion after each iteration."""
    np.random.seed(seed)
    d = d.copy()
    n, N = len(d), K.shape[0]
    cur = score(d, w, K, is_max)
    path = np.empty(M)
    A, v, c = np.empty((n, n, N)), np.empty((n, N)), np.empty(N)
    fresh = np.zeros(n, np.bool_)             # is the design without its i-th point up to date?
    for m in range(M):
        i, x = np.random.randint(n), np.random.randint(N)
        if not np.any(d == x):
            if not fresh[i]:
                _remove(d, i, K, A[i], v[i])
                fresh[i] = True
            s = _swap(x, n - 1, w, K, A[i], v[i], c, is_max)
            if s < cur:
                d[i], cur = x, s
                keep = fresh[i]
                fresh[:] = False
                fresh[i] = keep               # removing the i-th point does not depend on it
        path[m] = cur
    return d, path


def dagger(n, crit):
    """Algorithm 2: the mean is kept, the variance and the weight are updated."""
    C, d = K.copy(), []
    for _ in range(n):
        v = np.maximum(np.diag(C), 0)
        d.append(int(np.argmax(c.WEIGHT[crit[2:]](MU, v) * v)))
        C = c.add_point(C, d[-1])
    return np.array(d)


def nearest(X):
    i = np.minimum((X * 50).astype(int), 49)
    return i[:, 1] * 50 + i[:, 0]


def distinct(make):
    """First design with n distinct grid points."""
    for a in range(100):
        d = make(a)
        if len(set(d)) == len(d):
            return np.array(d)
    raise RuntimeError


def space_filling(kind, n, rep):
    r = np.random.default_rng([rep, n])
    if kind == "Random":
        return r.choice(len(E), n, replace=False)
    if kind == "Halton":
        return distinct(lambda a: nearest(qmc.Halton(2, seed=1000 * a + rep).random(n)))
    if kind == "Sobol":
        return distinct(lambda a: nearest(qmc.Sobol(2, seed=1000 * a + rep).random(2 ** int(np.ceil(np.log2(n))))[:n]))
    # Maximin / Minimax: random exchange on the corresponding distance criterion
    d = r.choice(len(E), n, replace=False)
    D2 = lambda A: ((A[:, None] - A[None]) ** 2).sum(2) + 9 * np.eye(len(A))
    crit = ((lambda q: -D2(E[q]).min()) if kind == "Maximin"
            else (lambda q: ((E[:, None] - E[q][None]) ** 2).sum(2).min(1).max()))
    cur = crit(d)
    for _ in range(1500):
        q = d.copy()
        q[r.integers(n)] = r.integers(len(E))
        s = crit(q)
        if len(set(q)) == n and s < cur:
            d, cur = q, s
    return d


def _start(a):
    n, crit, rep, M = a
    d, p = exchange(np.random.default_rng([7, rep, n]).choice(len(E), n, replace=False), W[crit[2:]], K, crit[0] == "M", M, rep)
    return p[-1], d, p[np.array([m for m in MS if m <= M]) - 1]


def _sf(a):
    kind, n, rep = a
    d = space_filling(kind, n, rep)
    return [float(score(d, W[k[2:]], K, k[0] == "M")) for k in CRIT]


MS = [100, 300, 1000, 3000, 10000, 30000]


def _path(a):
    crit, nm, r, d0, M = a
    return crit, nm, r, exchange(d0, W[crit[2:]], K, crit[0] == "M", M, 100 + r)[1]


def main():
    q = "--quick" in sys.argv
    out = OUT / "quick" if q else OUT
    out.mkdir(parents=True, exist_ok=True)
    rows, des, its = [], {}, []
    with Pool(int(os.environ.get("STPA_WORKERS", os.cpu_count() or 1))) as pool:
        for n in (3, 10, 20):
            t = time.time()
            nstart, nrep = (8, 8) if q else ((1000, 1000) if n == 10 else (200, 200))
            sf = {k: np.array(pool.map(_sf, [(k, n, r) for r in range(nrep)], chunksize=4))
                  for k in ("Random", "Halton", "Sobol", "Maximin", "Minimax")}
            for i, crit in enumerate(CRIT):
                mx, w = crit[0] == "M", W[crit[2:]]
                dag = dagger(n, crit)
                star, path = exchange(dag, w, K, mx, 10000, 1)
                res = pool.map(_start, [(n, crit, r, 10000) for r in range(nstart)], chunksize=2)
                best = min(min(r[0] for r in res), path[-1])
                add = lambda m, s, r=0: rows.append(dict(n=n, criterion=crit, method=m, rep=r, value=s, efficiency=best / s))
                add("dagger", score(dag, w, K, mx))
                add("star", path[-1])
                for r, x in enumerate(res):
                    add("exchange from random", x[0], r)
                for k, v in sf.items():
                    for r, s in enumerate(v[:, i]):
                        add(k, s, r)
                des[f"{crit}_{n}"] = dict(dagger=E[dag].tolist(), star=E[star].tolist())
                if n == 10:                    # choice of M
                    jobs = [(crit, nm, r, d0, 1000 if q else MS[-1]) for r in range(4 if q else 30)
                            for nm, d0 in (("dagger", dag), ("random", np.random.default_rng([8, r]).choice(len(E), n, replace=False)))]
                    for _, nm, r, p in pool.imap(_path, jobs):
                        its += [dict(criterion=crit, start=nm, rep=r, M=m, efficiency=best / p[m - 1]) for m in MS if m <= len(p)]
            # saved after each n
            pd.DataFrame(rows).to_csv(out / "efficiency.csv", index=False, float_format="%.6g")
            pd.DataFrame(its).to_csv(out / "iterations.csv", index=False, float_format="%.6g")
            (out / "nonsequential_designs.json").write_text(json.dumps(des))
            print(f"n={n}: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
