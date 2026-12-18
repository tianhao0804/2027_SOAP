"""Reproduce the N = 504 SOAP selection. Use --compute to recompute three distances with DScribe."""

import argparse

import numpy as np

from src.data import TRAIN, EVAL, records
from src.soap_selection import pool, select, soap_distances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute", action="store_true", help="Recompute the first three distances with DScribe")
    args = parser.parse_args()
    ids, d, eligible = pool()
    expected = (TRAIN / "ids.txt").read_text().splitlines()
    indices = select(d, eligible, 759.7931)
    np.testing.assert_array_equal(ids[indices], expected)
    for row in records(TRAIN / "thresholds.csv"):
        n = np.count_nonzero(eligible & (d < float(row["threshold"])))
        np.testing.assert_equal(n, int(row["N"]))
    print(f"{len(ids):,} candidates, {eligible.sum():,} eligible")
    print(f"All {len(indices)} selected IDs match in order at threshold 759.7931.")
    if args.compute:
        training = list(records(TRAIN / "structures.jsonl.gz"))
        targets = [r for r in records(EVAL / "structures.jsonl.gz") if r["set"] == "A"]
        computed = soap_distances(training[:3], targets)
        np.testing.assert_allclose(computed, d[indices[:3]], rtol=1e-6)
        print("First three recomputed distances", computed)


if __name__ == "__main__":
    main()
