"""Entropy forming ability for the configurations of one composition."""

import numpy as np


def efa(degeneracies, energies):
    """Return inverse spread per model in (eV/atom)^-1.

    energies has shape (tiles,) or (tiles, models). Input values are eV/atom.
    Degeneracies count equivalent configurations, so the variance divisor is
    the total degeneracy minus one. A zero spread has infinite inverse.
    """
    w = np.asarray(degeneracies, dtype=float)
    h = np.asarray(energies, dtype=float)
    if w.ndim != 1 or h.ndim not in (1, 2) or len(w) != len(h) or len(w) < 2:
        raise ValueError("Expected at least two tiles and one weight for each row")
    if not np.isfinite(h).all() or not np.isfinite(w).all() or (w <= 0).any() or w.sum() <= 1:
        raise ValueError("Energies must be finite and degeneracies positive with sum above one")
    centered = h - np.average(h, axis=0, weights=w)
    variance = np.dot(w, centered**2) / (w.sum() - 1)
    with np.errstate(divide="ignore"):
        return 1 / np.sqrt(variance)
