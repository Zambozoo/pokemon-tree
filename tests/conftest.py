from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokemon_tree.tree import Tree, from_parent  # noqa: E402


def random_tree(n: int, rng: np.random.Generator, scale: float = 1.0) -> Tree:
    """Random unrooted topology with a trifurcating root and positive lengths.

    Built by repeatedly splitting a random edge, which reaches every topology.
    """
    n_nodes = 2 * n - 2
    root = n_nodes - 1
    parent = np.full(n_nodes, -1, np.int64)
    parent[0] = parent[1] = parent[2] = root

    next_internal = n
    for leaf in range(3, n):
        # Split a random existing edge, i.e. any node that already has a parent.
        attached = [v for v in range(n_nodes) if parent[v] >= 0 and v != root]
        below = attached[int(rng.integers(0, len(attached)))]
        internal = next_internal
        next_internal += 1
        parent[internal] = parent[below]
        parent[below] = internal
        parent[leaf] = internal

    lengths = rng.uniform(0.05, 1.0, n_nodes) * scale
    lengths[root] = 0.0
    labels = tuple(f"t{i}" for i in range(n))
    return from_parent(parent, lengths, labels, n)


def splits(tree: Tree) -> frozenset[frozenset[str]]:
    """Leaf bipartitions as label sets, canonicalised by the side excluding
    the alphabetically first label, so they survive a Newick round trip."""
    from pokemon_tree.wls import leaf_sets

    sets = leaf_sets(tree)
    everything = set(tree.labels)
    reference = min(everything)
    out = set()
    for v in range(tree.n_nodes):
        if v == tree.root or v < tree.n_leaves:
            continue
        side = {tree.labels[int(x)] for x in sets[v]}
        other = everything - side
        if not side or not other:
            continue
        out.add(frozenset(side if reference not in side else other))
    return frozenset(out)
