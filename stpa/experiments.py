"""All sequential experiments. Usage: python -m stpa.experiments [name ...] [--quick]

Each experiment writes results/<name>.csv (one row per run and per number of points).
Everything is deterministic given the seeds below.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.spatial.distance import pdist
from scipy.stats import qmc

from . import core as c
from . import functions as fn

OUT = Path(__file__).resolve().parent.parent / "results"
ALL = ["MCls", "ICls", "MCW", "ICW", "GRls", "GRW", "IC1", "HYB5"]   # GR: greedy rule; IC1: unweighted
N_EVAL = 150
PAPER_START = {"ex1": [[.25, .25], [.75, .25], [.25, .75], [.75, .75]],
               "ex2": [[.21, .67], [.87, .67], [.51, .11]]}
_cache = {}


def fun(name):
    if name == "ex1":
        return fn.example1
    if name == "ex2":
        return fn.example2
    if name.startswith("field"):
        return fn.Field(int(name[5:]))
    h = {"hart3": fn.hartmann3, "hart6": fn.hartmann6}[name]
    dim = int(name[-1])
    q = np.quantile(h(qmc.Sobol(dim, seed=0).random(2**14)), 0.85)  # 15% of the domain exceeds T
    return lambda x: c.T * h(x) / q


def reference(name):
    return c.PARAMS1 if name == "ex1" else c.PARAMS


def truth(name):
    """Response on the evaluation set, level set and components of {y > T} (area >= 1%)."""
    if name not in _cache:
        f = fun(name)
        if name.startswith("hart"):
            P = qmc.Sobol(int(name[-1]), seed=1).random(2**14)
            _cache[name] = f, P, f(P), None, None
        else:
            P = c.grid(N_EVAL)
            y = f(P)
            lab = label((y > c.T).reshape(N_EVAL, N_EVAL))[0].ravel()
            comp = [np.flatnonzero(lab == k) for k in range(1, lab.max() + 1)]
            comp = [k for k in comp if len(k) >= 0.01 * len(y)]
            _cache[name] = f, P, y, c.level_set(y, N_EVAL), comp
    return _cache[name]


def start_design(name, rep, n0, E):
    """rep 0: regular design displayed in the maps; otherwise best of 50 random designs (maximin)."""
    if rep == 0 and name in PAPER_START and n0 == len(PAPER_START[name]):
        X = np.array(PAPER_START[name])
    else:
        r = np.random.default_rng([rep, n0, E.shape[1]])
        X = max((r.random((n0, E.shape[1])) for _ in range(50)), key=lambda x: pdist(x).min())
    return [int(np.argmin(((E - x) ** 2).sum(1))) for x in X]


def run(job):
    name, strat, rep, o = job
    f, P, y, L, comp = truth(name)
    dim = P.shape[1]
    E = c.grid(o.get("N", 50)) if dim == 2 else qmc.Sobol(dim, seed=2).random(o["ncand"])
    s0 = start_design(name, rep, o["n0"], E)
    rows, last = [], None
    it = c.sequential(f, E, s0, strat, o["nmax"], params=o.get("params", reference(name)), mu0=o.get("mu0", c.T),
                      batch=o.get("batch", 1), tau=o.get("tau", 0.0), refit_from=o.get("refit"),
                      rng=np.random.default_rng([rep, 99]))
    for d, z, ker in it:
        yh = c.posterior_mean(ker, E[d], z, P, o.get("mu0", c.T), o.get("tau", 0.0) ** 2)
        if dim == 2:
            q = c.scores(y, yh, N_EVAL, P, L)
            q["ndet"] = sum((yh[k] > c.T).mean() >= 0.25 for k in comp)
            q["ncomp"] = len(comp)
        else:
            q = dict(Qarea=float(np.mean((y > c.T) != (yh > c.T))))
        rows.append(dict(func=name, strategy=strat, rep=rep, setting=o.get("setting", ""), n=len(d),
                         sigma=ker.params[0], kappa=ker.params[2], **q))
        last = d
    return rows, dict(func=name, strategy=strat, rep=rep, setting=o.get("setting", ""), design=E[last].round(6).tolist())


def experiments(quick):
    R = lambda n: range(2 if quick else n)
    e = {}
    e["example1"] = [("ex1", s, r, dict(n0=4, nmax=20)) for r in R(30) for s in ALL]
    e["example2"] = [("ex2", s, r, dict(n0=3, nmax=40)) for r in R(30) for s in ALL]
    e["fields"] = [(f"field{100 + r}", s, r + 1, dict(n0=3, nmax=30)) for r in R(50) for s in ALL]
    # hybrid strategy with MCls for 5 stages, then ICls
    e["hybrid"] = ([("ex2", "HMC5", r, dict(n0=3, nmax=40)) for r in R(30)]
                   + [(f"field{100 + r}", "HMC5", r + 1, dict(n0=3, nmax=30)) for r in R(50)])
    def cov(f):
        s, _, k = reference(f)
        return {"known": {}, "kappa=0.2": dict(params=(s, .7, .2)), "nu=1.5": dict(params=(s, 1.5, k)),
                "ML, nu=0.7": dict(refit=6), "ML, nu=1.5": dict(refit=6, params=(s, 1.5, k))}
    e["covariance"] = [(f, s, r, dict(n0=4 if f == "ex1" else 3, nmax=20, setting=k, **v))
                       for f in ("ex1", "ex2") for r in R(20) for k, v in cov(f).items() for s in ("MCls", "GRls", "ICls", "ICW", "IC1")]
    e["noise"] = [("ex2", s, r, dict(n0=3, nmax=30, tau=t, setting=f"tau={t}"))
                  for r in R(30) for t in (0.0, 0.05, 0.1) for s in ("GRls", "ICls", "ICW")]
    e["group"] = [("ex2", s, r + 1, dict(n0=4, nmax=20, batch=b, setting=f"{b}"))
                  for r in R(30) for b in (1, 2, 4, 8, 16) for s in ("GRls", "ICls", "ICW")]
    e["prior"] = [("ex2", s, r, dict(n0=3, nmax=20, mu0=c.T + m, setting=f"{m:+.1f}"))
                  for r in R(30) for m in (-0.4, -0.2, 0.0, 0.2) for s in ("GRls", "ICls", "ICW")]
    e["grid"] = [(f, s, r, dict(n0=4 if f == "ex1" else 3, nmax=20, N=N, setting=f"{N}"))
                 for f in ("ex1", "ex2") for r in R(10) for N in (25, 50, 75) for s in ("GRls", "ICls")]
    e["dimension"] = [(f, s, r + 1, dict(n0=n0, nmax=nm, ncand=1024, refit=1, params=(.4, 1.5, .4)))
                      for f, n0, nm in (("hart3", 12, 45), ("hart6", 24, 80)) for r in R(20) for s in ALL]
    # criteria that use the conditional covariances: JCls (all pairs of points) and SUR
    J = ("JCls", "SUR")
    e["joint"] = ([(f, s, r, dict(n0=n0, nmax=nm, setting="known")) for f, n0, nm in (("ex1", 4, 20), ("ex2", 3, 40)) for r in R(30) for s in J]
                  + [(f"field{100 + r}", s, r + 1, dict(n0=3, nmax=30, setting="known")) for r in R(50) for s in J])
    e["joint_ml"] = [(f, s, r, dict(n0=4 if f == "ex1" else 3, nmax=20, setting=k, **v))
                     for f in ("ex1", "ex2") for r in R(20) for k, v in cov(f).items() if k != "known" for s in J]
    e["joint_dim"] = [(f, s, r + 1, dict(n0=n0, nmax=nm, ncand=1024, refit=1, params=(.4, 1.5, .4)))
                      for f, n0, nm in (("hart3", 12, 45), ("hart6", 24, 80)) for r in R(20) for s in J]
    return e


def main():
    quick = "--quick" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = OUT / "quick" if quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    todo = experiments(quick)
    with Pool(int(os.environ.get("STPA_WORKERS", os.cpu_count() or 1))) as pool:
        for k in names or todo:
            t = time.time()
            rows, des = [], []
            for a, b in pool.imap(run, todo[k]):
                rows += a
                des.append(b)
            pd.DataFrame(rows).to_csv(out / f"{k}.csv", index=False, float_format="%.6g")
            (out / f"{k}_designs.json").write_text(json.dumps(des))
            print(f"{k}: {len(todo[k])} runs, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
