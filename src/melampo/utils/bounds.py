"""The bounds of a proportion, one copy for every measure (29 November 2026).

Until then the same bounds were written five times (the linking bench, ``scripts/external_check.py``, the selective
calibration, the encoder bench, the ontology import, the procedure frames), with small differences at the edges.
Here once:

* ``binomial_cdf``: P(Bin(n, p) <= k), summed in log space so that n in the thousands stays exact;
* ``upper_error_bound``: the exact one-sided Clopper-Pearson upper bound of an error rate, the bound Melampo's
  criteria use (each error under 2% with the 95% bound);
* ``wilson_interval`` / ``wilson_lower``: the Wilson score interval of a proportion, sensible at small n and at 0
  or 1 (Wilson 1927); with no observation it is the whole of [0, 1], which is what nothing observed says.
"""

from __future__ import annotations

import math

Z_95 = 1.96


def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(Bin(n, p) <= k), summed in log space."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(k + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                          + i * log_p + (n - i) * log_q)
    return min(1.0, total)


def upper_error_bound(errors: int, n: int, confidence: float = 0.95) -> float:
    """The exact one-sided (Clopper-Pearson) upper bound of the error rate among ``n``, at ``confidence``."""
    if n <= 0:
        return 1.0
    if errors <= 0:
        return 1 - (1 - confidence) ** (1 / n)
    if errors >= n:
        return 1.0
    delta = 1 - confidence
    lo, hi = errors / n, 1.0
    for _ in range(60):                       # bisection on the binomial tail
        mid = (lo + hi) / 2
        if binomial_cdf(errors, n, mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def wilson_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """The Wilson score interval of a proportion; [0, 1] when nothing was observed."""
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def wilson_lower(successes: int, total: int, z: float = Z_95) -> float:
    """The lower end of the Wilson interval; 0 when nothing was observed."""
    return wilson_interval(successes, total, z)[0] if total > 0 else 0.0


__all__ = ["Z_95", "binomial_cdf", "upper_error_bound", "wilson_interval", "wilson_lower"]
