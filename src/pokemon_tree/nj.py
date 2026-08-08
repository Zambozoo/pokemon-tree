"""Neighbour-joining, vectorised.

The active submatrix is kept in the top-left corner of a preallocated array and
shrunk in place. A boolean mask would instead force an O(m^2) fancy-index copy
every iteration and never shrink the working set.
"""

from __future__ import annotations

import numpy as np

from .tree import Tree, from_parent


def neighbour_join(distances: np.ndarray, labels: tuple[str, ...]) -> Tree:
    """Unrooted tree with a trifurcating root: ``2n-2`` nodes, ``2n-3`` edges."""
    n = len(labels)
    if n < 3:
        raise ValueError("neighbour-joining needs at least 3 taxa")
    if distances.shape != (n, n):
        raise ValueError(f"distances {distances.shape} does not match {n} labels")

    d = np.array(distances, float, copy=True)
    scratch = np.empty_like(d)
    slot_node = np.arange(n)

    n_nodes = 2 * n - 2
    root = n_nodes - 1
    parent = np.full(n_nodes, -1, np.int64)
    lengths = np.zeros(n_nodes)

    m = n
    next_node = n
    while m > 3:
        active = d[:m, :m]
        totals = active.sum(1)

        q = scratch[:m, :m]
        np.multiply(active, m - 2, out=q)
        q -= totals[:, None]
        q -= totals[None, :]
        np.fill_diagonal(q, np.inf)

        i, j = divmod(int(np.argmin(q)), m)
        if i > j:
            i, j = j, i

        pair = d[i, j]
        limb_i = 0.5 * pair + (totals[i] - totals[j]) / (2 * (m - 2))
        node = next_node
        next_node += 1
        parent[slot_node[i]] = node
        parent[slot_node[j]] = node
        lengths[slot_node[i]] = limb_i
        lengths[slot_node[j]] = pair - limb_i

        merged = 0.5 * (d[:m, i] + d[:m, j] - pair)
        d[:m, i] = merged
        d[i, :m] = merged
        d[i, i] = 0.0
        slot_node[i] = node

        # i < j always, so slot j is the only one that can be the last slot.
        last = m - 1
        if j != last:
            tail = d[:m, last].copy()
            d[:m, j] = tail
            d[j, :m] = tail
            d[j, j] = 0.0
            slot_node[j] = slot_node[last]
        m -= 1

    a, b, c = (int(x) for x in slot_node[:3])
    ab, ac, bc = d[0, 1], d[0, 2], d[1, 2]
    for node, length in (
        (a, (ab + ac - bc) / 2),
        (b, (ab + bc - ac) / 2),
        (c, (ac + bc - ab) / 2),
    ):
        parent[node] = root
        lengths[node] = length

    return from_parent(parent, lengths, labels, n)
