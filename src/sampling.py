"""Subsample existing POCC tile lists and evaluate a two-pass screen."""

import numpy as np

from .efa import efa


def draw(weights, energies, size, seed):
    """Draw tiles without replacement, preserving their original degeneracies."""
    index = np.random.default_rng(seed).choice(len(weights), size, replace=False)
    return np.mean(efa(np.asarray(weights)[index], np.asarray(energies)[index]))


def convergence(weights, energies, sizes, tag=1, draws=200):
    """Mean absolute relative errors and percentiles in percent (Fig. 6d-f)."""
    reference = np.mean(efa(weights, energies))
    for j, size in enumerate(sizes):
        if size == len(weights):
            yield size, 0.0, 0.0, 0.0
            continue
        trials = [draw(weights, energies, size, [tag, j, s]) for s in range(draws)]
        errors = 100 * np.abs(np.array(trials) / reference - 1)
        yield size, errors.mean(), *np.percentile(errors, [10, 90])


def recovery(reference, estimates, counts, fraction, budget, k=55):
    """Fraction of the true top k recovered within a tile budget.

    fraction and budget are in (0, 1]. The second pass reuses the tiles
    evaluated in the first pass. Inputs must share a composition order.
    """
    ref, est, counts = map(np.asarray, (reference, estimates, counts))
    if ref.ndim != 1 or ref.shape != est.shape or ref.shape != counts.shape:
        raise ValueError("Expected aligned one-dimensional arrays")
    if not 0 < fraction <= budget <= 1 or not 0 < k <= len(ref) or np.any(counts <= 0):
        raise ValueError("Invalid budget, sample size or tile counts")
    top = np.argsort(-ref, kind="stable")[:k]
    order = np.argsort(-est, kind="stable")
    first = np.floor(fraction * counts).astype(int)
    cost = first.sum() + np.cumsum((counts - first)[order])
    affordable = np.searchsorted(cost, budget * counts.sum(), side="right")
    if affordable < k:
        raise ValueError("This budget cannot fully evaluate k compositions")
    return np.isin(order[:affordable], top).sum() / k
