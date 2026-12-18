"""Select ordered structures using distances to the disordered targets."""

import numpy as np

from .data import TRAIN, records


def pool():
    rows = records(TRAIN / "pool.tsv.gz")
    ids, distances, eligible = zip(*((r["id"], float(r["dmin"]), r["eligible"] == "1") for r in rows))
    return np.asarray(ids), np.asarray(distances), np.asarray(eligible)


def select(distances, eligible, threshold):
    """Return row indices in increasing distance order, breaking ties by input order."""
    d = np.asarray(distances, dtype=float)
    keep = np.flatnonzero(np.asarray(eligible, dtype=bool) & (d < threshold))
    return keep[np.argsort(d[keep], kind="stable")]


def random_selection(eligible, n, seed):
    """Permute the original pool before skipping ineligible rows."""
    eligible = np.asarray(eligible, dtype=bool)
    if not 0 < n <= eligible.sum():
        raise ValueError("Invalid selection size")
    order = np.random.default_rng([20261203, 1, seed]).permutation(len(eligible))
    return order[eligible[order]][:n]


def farthest_points(vectors, n, seed):
    """FPS on eligible rows of a dense or sparse SOAP matrix in pool order."""
    from scipy.sparse import csr_matrix

    x = csr_matrix(vectors, dtype=float)
    if not 0 < n <= x.shape[0]:
        raise ValueError("Invalid selection size")
    xc = x.tocsc()
    norm = np.asarray(x.multiply(x).sum(axis=1)).ravel()
    index = int(np.random.default_rng([20261203, 1, seed]).integers(x.shape[0]))
    chosen = np.empty(n, dtype=int)
    nearest = np.full(x.shape[0], np.inf)
    for k in range(n):
        chosen[k] = index
        row = x.getrow(index)
        product = xc[:, row.indices] @ row.data
        distance = np.sqrt(np.maximum(norm + norm[index] - 2 * product, 0))
        np.minimum(nearest, distance, out=nearest)
        nearest[index] = -1
        index = int(np.argmax(nearest))
    return chosen


def soap_distances(candidates, targets, batch_size=16):
    """Compute the minimum Euclidean distance to a target for each candidate.

    Use a common species basis. Absent species contribute only zero columns.
    The archived pool distances avoid reconstructing the full descriptor matrix.
    """
    from ase import Atoms
    from dscribe.descriptors import SOAP

    if not candidates or not targets or batch_size < 1:
        raise ValueError("Provide candidates, targets and a positive batch size")
    elements = sorted({s for group in (candidates, targets) for r in group for s in r["species"]})
    descriptor = SOAP(species=elements, r_cut=6.0, n_max=6, l_max=6,
                      periodic=True, average="inner", sparse=False)

    def vectors(group):
        systems = [Atoms(r["species"], scaled_positions=r["frac_coords"],
                         cell=r["lattice"], pbc=True) for r in group]
        return np.atleast_2d(descriptor.create(systems))

    target = vectors(targets)
    norm = np.sum(target**2, axis=1)
    chunks = []
    for start in range(0, len(candidates), batch_size):
        x = vectors(candidates[start:start + batch_size])
        d2 = np.sum(x**2, axis=1)[:, None] + norm - 2 * (x @ target.T)
        chunks.append(np.sqrt(np.maximum(d2.min(axis=1), 0)))
    return np.concatenate(chunks)
