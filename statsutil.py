"""Small statistical helpers, from scratch, stdlib only.

- Normal CDF / survival function via math.erf.
- Chi-square survival function via the regularized upper incomplete
  gamma function (series + continued fraction, Numerical Recipes style).
"""
from __future__ import annotations

import math


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_sf(x):
    """P(Z > x) for Z ~ N(0, 1)."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def _gamma_p_series(a, x):
    # Regularized lower incomplete gamma P(a, x), series representation.
    if x <= 0:
        return 0.0
    ap = a
    total = 1.0 / a
    delta = total
    for _ in range(1000):
        ap += 1.0
        delta *= x / ap
        total += delta
        if abs(delta) < abs(total) * 1e-15:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gamma_q_cf(a, x):
    # Regularized upper incomplete gamma Q(a, x), continued fraction.
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def gamma_q(a, x):
    """Regularized upper incomplete gamma Q(a, x) = Gamma(a, x) / Gamma(a)."""
    if x < 0 or a <= 0:
        raise ValueError("gamma_q requires a > 0 and x >= 0")
    if x == 0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - _gamma_p_series(a, x)
    return _gamma_q_cf(a, x)


def chi2_sf(x, df):
    """P(X > x) for X ~ chi-square with df degrees of freedom."""
    if df <= 0:
        raise ValueError("df must be positive")
    if x <= 0:
        return 1.0
    return gamma_q(df / 2.0, x / 2.0)


def mean(xs):
    return sum(xs) / len(xs)


def sample_var(xs):
    """Sample variance with ddof=1 (0.0 for fewer than 2 points)."""
    n = len(xs)
    if n < 2:
        return 0.0
    m = mean(xs)
    return sum((v - m) ** 2 for v in xs) / (n - 1)


def sample_std(xs):
    return math.sqrt(sample_var(xs))
