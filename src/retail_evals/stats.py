"""Small statistics helpers: Cohen's kappa for rater agreement, and bootstrap intervals."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> dict[str, Any]:
    """Agreement between two raters labelling the same items, corrected for chance.

    kappa = (p_observed - p_chance) / (1 - p_chance), where p_chance is the agreement two raters
    would reach by labelling at random with their own label frequencies. 1 = perfect agreement,
    0 = no better than chance, < 0 = worse than chance.

    Raw agreement alone misleads: if 90% of answers are correct, a judge that always says "pass"
    agrees 90% of the time yet tells you nothing; its kappa is 0.
    """
    if len(a) != len(b):
        raise ValueError("raters must label the same items")
    n = len(a)
    if n == 0:
        return {"n": 0, "kappa": None, "agreement": None, "confusion": {}}
    p_obs = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    p_chance = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if p_chance == 1:  # both raters used one and the same label for everything
        kappa = None
    else:
        kappa = (p_obs - p_chance) / (1 - p_chance)
    confusion = Counter(f"{x}/{y}" for x, y in zip(a, b, strict=True))
    return {"n": n, "kappa": None if kappa is None else round(kappa, 4),
            "agreement": round(p_obs, 4), "confusion": dict(sorted(confusion.items()))}


def interpret_kappa(kappa: float | None) -> str:
    """Landis & Koch (1977) bands, the usual reading of kappa."""
    if kappa is None:
        return "undefined (both raters gave every item the same label)"
    for upper, label in ((0.0, "poor"), (0.20, "slight"), (0.40, "fair"), (0.60, "moderate"),
                         (0.80, "substantial")):
        if kappa <= upper:
            return label
    return "almost perfect"


def bootstrap_ci(items: Sequence[Any], statistic: Callable[[Sequence[Any]], float | None],
                 n_resamples: int = 2000, level: float = 0.95, seed: int = 0
                 ) -> tuple[float | None, float | None]:
    """Percentile bootstrap interval: resample items with replacement, recompute the statistic.

    The spread of the recomputed values shows how much the statistic could move if the same
    evaluation were run on a different sample of questions.
    """
    if not items:
        return None, None
    rng = random.Random(seed)
    values = []
    for _ in range(n_resamples):
        v = statistic([items[rng.randrange(len(items))] for _ in items])
        if v is not None:
            values.append(v)
    if not values:
        return None, None
    values.sort()
    lo = values[int((1 - level) / 2 * (len(values) - 1))]
    hi = values[int((1 + level) / 2 * (len(values) - 1))]
    return round(lo, 4), round(hi, 4)


def kappa_ci(a: Sequence[Any], b: Sequence[Any], **kw: Any) -> tuple[float | None, float | None]:
    pairs = list(zip(a, b, strict=True))
    return bootstrap_ci(pairs, lambda s: cohen_kappa([x for x, _ in s], [y for _, y in s])["kappa"],
                        **kw)
