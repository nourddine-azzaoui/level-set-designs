"""Test functions on the continuous domain."""
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def example1(x):
    return np.exp(-np.sqrt((x[:, 0] - 1) ** 2 + 3 * (x[:, 1] - 0.5) ** 2) / 3)


def trend2(x):
    r = lambda a, b, c=1.0: np.sqrt((x[:, 0] - a) ** 2 + c * (x[:, 1] - b) ** 2)
    return (1.5 * np.exp(-r(1, 0.5, 3) / 1.5) + 1.3 * np.exp(-r(0, 0) / 0.5)
            + 0.9 * np.exp(-r(0, 1) / 0.5) - 0.7)


class RandomField:
    """Centred Matern field s*sqrt(2/M)*sum cos(omega_j.x + phi_j) (spectral simulation).

    omega_j are drawn from the spectral distribution of the Matern covariance (nu, kappa),
    i.e. a multivariate Student distribution with 2 nu degrees of freedom, scale 1/kappa.
    """

    def __init__(self, seed, s=0.12, nu=0.7, kappa=0.2, M=1000):
        r = np.random.default_rng(seed)
        g = r.normal(size=(M, 2))
        u = r.chisquare(2 * nu, size=(M, 1)) / (2 * nu)
        self.om, self.ph, self.a = g / np.sqrt(u) / kappa, r.uniform(0, 2 * np.pi, M), s * np.sqrt(2 / M)

    def __call__(self, x):
        return self.a * np.cos(x @ self.om.T + self.ph).sum(1)


_G = (np.arange(150) + 0.5) / 150
_Y2 = np.loadtxt(Path(__file__).parent / "data" / "example2.csv", delimiter=",")
_f2 = RegularGridInterpolator((_G, _G), _Y2)


def example2(x):
    """Original field of Example 2: values on the 150 x 150 grid, bilinear interpolation elsewhere."""
    return _f2(np.clip(x[:, ::-1], _G[0], _G[-1]))


class Field:
    """Additional random fields: explicit trend plus one realization of a Matern field."""

    def __init__(self, seed):
        self.field = RandomField(seed)

    def __call__(self, x):
        return trend2(x) + self.field(x)


def _hartmann(x, A, P):
    al = np.array([1.0, 1.2, 3.0, 3.2])
    return sum(al[i] * np.exp(-(A[i] * (x - P[i]) ** 2).sum(1)) for i in range(4))


def hartmann3(x):
    return _hartmann(x, np.array([[3, 10, 30], [.1, 10, 35], [3, 10, 30], [.1, 10, 35]]),
                     1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]]))


def hartmann6(x):
    A = np.array([[10, 3, 17, 3.5, 1.7, 8], [.05, 10, 17, .1, 8, 14], [3, 3.5, 1.7, 10, 17, 8], [17, 8, .05, 10, .1, 14]])
    P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                         [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
    return _hartmann(x, A, P)
