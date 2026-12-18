"""ML-EFA of (CaCoMnV)2Tc2O6I from 6,536 tiles and its convergence under random subsampling."""

import numpy as np

from src.data import DATA, records
from src.efa import efa
from src.sampling import convergence

SIZES = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 6536]


def main():
    rows = list(records(DATA / "example/pyrochlore.csv.gz"))
    weights = np.array([float(r["DG"]) for r in rows])
    energies = np.array([[float(r[f"energy_{s}"]) for s in range(10)] for r in rows])
    values = efa(weights, energies)  # one EFA per model; the ensemble value is their mean
    db = records(DATA / "database/pyrochlores_544.csv")
    row = next(r for r in db if r["comp"] == "CaCoIMnOTcV")
    np.testing.assert_allclose(values, [float(row[f"EFA_{s}"]) for s in range(10)], atol=1e-8)
    print(f"{len(rows):,} tiles, total degeneracy {weights.sum():,.0f}")
    print(f"ML-EFA = {values.mean():.4f} +/- {values.std(ddof=1):.4f} (eV/atom)^-1, matches the database")
    print(" tiles  mean error (%)   10th   90th")
    for n, avg, lo, hi in convergence(weights, energies, SIZES):
        print(f"{n:6}  {avg:14.3f} {lo:6.2f} {hi:6.2f}")


if __name__ == "__main__":
    main()
