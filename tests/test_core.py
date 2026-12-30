import numpy as np
from scipy.special import ndtr
from stpa import core as c, functions as fn

E = c.grid(12)
K = c.Kernel(c.PARAMS)


def test_kernel_table():
    d = np.random.default_rng(0).uniform(0, 1.4, (500, 1))
    assert np.abs(K(d, np.zeros((1, 1))) - c.matern(d, c.PARAMS)).max() < 1e-6


def test_rank_one_update_equals_direct_formula():
    C = c.posterior_cov(K, E[[3, 50]], E)
    assert np.allclose(c.add_point(C, 100), c.posterior_cov(K, E[[3, 50, 100]], E), atol=1e-7)


def test_best_point_is_exhaustive_minimum():
    C = c.posterior_cov(K, E[[3, 50]], E)
    w = np.random.default_rng(1).random(len(E))
    for kind, agg in (("IC", np.sum), ("MC", np.max)):
        crit = [agg(w * np.diag(c.posterior_cov(K, E[[3, 50, j]], E))) if j not in (3, 50) else np.inf
                for j in range(len(E))]
        assert np.isclose(crit[c.best_point(kind, w, C)], min(crit), atol=1e-6)


def test_interpolation_and_zero_variance():
    d = [3, 50, 100]
    z = np.array([.2, .9, 1.1])
    assert np.allclose(c.posterior_mean(K, E[d], z, E[d]), z, atol=1e-6)
    assert np.abs(np.diag(c.posterior_cov(K, E[d], E))[d]).max() < 1e-6


def test_weights():
    assert np.isclose(c.w_ls(np.array([c.T]), np.array([.3]))[0], 1)
    assert np.isclose(c.w_exc(np.array([c.T + .5]), np.array([.25]))[0], ndtr(1))


def test_level_set_and_scores():
    P = c.grid(60)
    y = fn.example1(P)
    L = c.level_set(y, 60)
    assert len(L) and np.abs(y[L] - c.T).max() < 0.02
    q = c.scores(y, y, 60, P)
    assert q["Qarea"] == 0 and q["Qdist"] == 0


def test_group_and_sequential_reach_n():
    for b in (1, 4):
        d = [x for x, _, _ in c.sequential(fn.example1, E, [0, 143], "ICls", 10, batch=b)][-1]
        assert len(d) == 10 == len(set(d))


def test_example2_is_the_archived_field():
    y = fn.example2(c.grid(150))
    assert np.allclose(y, fn._Y2.ravel())
    i = np.arange(50) * 3 + 1                       # centres of the 50 x 50 grid are nodes of the fine grid
    assert np.allclose(fn.example2(c.grid(50)), fn._Y2[np.ix_(i, i)].ravel())


def test_joint_criterion_and_sur_match_direct_computation():
    """One-step formulas of JC and SUR against a direct update of the model."""
    E = c.grid(9)
    ker = c.Kernel((0.4, 0.7, 0.7))
    d = [10, 40, 66]
    z = np.array([0.7, 1.0, 0.8])
    C = c.posterior_cov(ker, E[d], E)
    mu, v = c.posterior_mean(ker, E[d], z, E), np.maximum(np.diag(C), 0)
    w = c.w_ls(mu, v)
    jc, sur = [], []
    u, q = np.polynomial.hermite_e.hermegauss(80)
    q = q / q.sum()
    for j in range(len(E)):
        if v[j] < 1e-9:
            jc.append(np.inf), sur.append(np.inf)
            continue
        C1 = c.add_point(C, j)
        jc.append(w @ (C1 ** 2) @ w)
        v1 = np.diag(C1)
        k = v1 > 1e-7
        p = c.ndtr((mu[k, None] + C[k, j, None] / np.sqrt(v[j]) * u - c.T) / np.sqrt(v1[k, None]))
        sur.append(((p * (1 - p)) @ q).sum())
    assert c.best_point("JC", w, C) == np.argmin(jc)
    assert c.best_point("SU", c.standardized(mu, v), C) == np.argmin(sur)
