"""Benchmark objective functions shared by the test suite.

Non-vectorized functions take a 1-D vector ``x`` of shape ``(d,)`` and return a float.
"""

import numpy as np


def sphere(x):
    x = np.asarray(x, dtype=float)
    return float(np.sum(x**2))


def sphere_vectorized(X):
    X = np.asarray(X, dtype=float)
    return np.sum(X**2, axis=1)


def rastrigin(x):
    x = np.asarray(x, dtype=float)
    return float(10.0 * x.size + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x)))


def ackley(x, a=20.0, b=0.2, c=2.0 * np.pi):
    x = np.asarray(x, dtype=float)
    term1 = -a * np.exp(-b * np.sqrt(np.mean(x**2)))
    term2 = -np.exp(np.mean(np.cos(c * x)))
    return float(term1 + term2 + a + np.e)


def bump_1d(x):
    """Global maximum ~1.954 at x ~0.3946 and global minimum ~-1.954 at x ~-0.3946 on [-2, 2]."""
    x = float(np.asarray(x, dtype=float).reshape(-1)[0])
    return float((np.sin(5 * x) + 1.5 * np.sin(2 * x)) * np.exp(-0.1 * x**2))


# Heat exchanger design: maximize the effectiveness (epsilon-NTU method).
HX_U = 500.0  # W/(m^2 K)
HX_CP = 4180.0  # J/(kg K), water
HEAT_EXCHANGER_BOUNDS = [
    (0.01, 0.05),  # D_i, internal diameter (m)
    (0.015, 0.06),  # D_o, external diameter (m)
    (1.0, 10.0),  # L, length (m)
    (0.05, 0.5),  # m_h, hot mass flow rate (kg/s)
    (0.05, 0.5),  # m_c, cold mass flow rate (kg/s)
]


def heat_exchanger(x):
    _, d_o, length, m_h, m_c = np.asarray(x, dtype=float)
    c_h = m_h * HX_CP
    c_c = m_c * HX_CP
    c_min = max(min(c_h, c_c), 1e-6)
    c_max = max(max(c_h, c_c), 1e-6)
    area = np.pi * d_o * length
    ntu = HX_U * area / c_min
    cr = c_min / c_max
    with np.errstate(all="ignore"):
        eff = (1 - np.exp(-ntu * (1 - cr))) / (1 - cr * np.exp(-ntu * (1 - cr)))
    if not np.isfinite(eff):
        return 0.0
    return float(eff)
