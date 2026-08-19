from __future__ import annotations

import numpy as np
import pytest
from conftest import random_tree, splits

from pokemon_tree.tree import (
    from_newick,
    ladderize,
    midpoint_root,
    reorder_leaves,
    to_newick,
)
from pokemon_tree.wls import patristic


@pytest.mark.parametrize("n", [4, 7, 12, 40])
def test_newick_round_trip(n):
    tree = random_tree(n, np.random.default_rng(n))
    again = from_newick(to_newick(tree))
    assert splits(again) == splits(tree)

    # Parsing may renumber the leaves, so compare distances by label.
    order = [again.labels.index(name) for name in tree.labels]
    assert np.allclose(patristic(again)[np.ix_(order, order)], patristic(tree), atol=1e-8)


@pytest.mark.parametrize("n", [4, 7, 12, 40])
def test_parsing_numbers_the_root_last(n):
    """Every non-root node must index an edge, so the fit reads nodes 0..n_nodes-2
    as the edge set and would run off the end if the root sat anywhere else."""
    tree = from_newick(to_newick(random_tree(n, np.random.default_rng(n))))
    assert tree.root == tree.n_nodes - 1


@pytest.mark.parametrize("n", [4, 7, 12, 40])
def test_reorder_leaves_renumbers_without_changing_the_tree(n):
    rng = np.random.default_rng(n)
    tree = random_tree(n, rng)
    parsed = from_newick(to_newick(tree))  # renumbered by parse order
    target = tuple(rng.permutation(np.array(tree.labels[:n])).tolist())

    moved = reorder_leaves(parsed, target)
    assert moved.labels[:n] == target
    assert splits(moved) == splits(parsed)

    order = [parsed.labels.index(name) for name in target]
    assert np.allclose(patristic(moved), patristic(parsed)[np.ix_(order, order)], atol=1e-8)


def test_reorder_leaves_refuses_a_different_taxon_set():
    tree = from_newick("((a:1,b:2):3,(c:4,d:5):6);")
    with pytest.raises(ValueError, match="leaf labels do not match"):
        reorder_leaves(tree, ("a", "b", "c", "e"))


def test_newick_parses_a_known_string():
    tree = from_newick("((a:1,b:2):3,(c:4,d:5):6);")
    assert set(tree.labels) == {"a", "b", "c", "d"}
    distances = patristic(tree)
    index = {name: i for i, name in enumerate(tree.labels)}
    assert distances[index["a"], index["b"]] == pytest.approx(3.0)
    assert distances[index["c"], index["d"]] == pytest.approx(9.0)
    assert distances[index["a"], index["d"]] == pytest.approx(1 + 3 + 6 + 5)


def test_deep_tree_survives_recursion_limits():
    """A caterpillar of 1252 leaves is ~1250 deep, past sys.getrecursionlimit()."""
    n = 1252
    n_nodes = 2 * n - 2
    parent = np.full(n_nodes, -1, np.int64)
    parent[0] = parent[1] = parent[2] = n_nodes - 1
    spine = n_nodes - 1
    for leaf in range(3, n):
        internal = n + leaf - 3
        parent[internal] = spine
        parent[leaf] = internal
        parent[2 if leaf == 3 else leaf - 1] = internal
        spine = internal
    from pokemon_tree.tree import from_parent

    tree = from_parent(parent, np.ones(n_nodes), tuple(f"t{i}" for i in range(n)), n)
    assert len(to_newick(tree)) > n
    assert len(tree.preorder()) == n_nodes


@pytest.mark.parametrize("n", [5, 9, 16, 31])
def test_midpoint_root_halves_the_longest_path(n):
    tree = random_tree(n, np.random.default_rng(500 + n))
    rooted = midpoint_root(tree)

    # Pairwise distances must be unchanged by re-rooting.
    assert np.allclose(patristic(rooted), patristic(tree), atol=1e-9)

    # The two deepest leaves either side of the root are equidistant from it.
    depth = np.zeros(rooted.n_nodes)
    for v in rooted.preorder():
        v = int(v)
        if v != rooted.root:
            depth[v] = depth[rooted.parent[v]] + rooted.lengths[v]
    reach = []
    for child in rooted.children[rooted.root]:
        below = [
            v
            for v in range(rooted.n_leaves)
            if _is_below(rooted, v, child)
        ]
        reach.append(max(depth[v] for v in below))
    assert len(reach) == 2
    assert reach[0] == pytest.approx(reach[1], abs=1e-9)
    assert max(reach) == pytest.approx(patristic(tree).max() / 2, abs=1e-9)


def _is_below(tree, node, ancestor):
    while node != -1:
        if node == ancestor:
            return True
        node = int(tree.parent[node])
    return False


def test_ladderize_preserves_topology():
    tree = random_tree(20, np.random.default_rng(3))
    tidy = ladderize(tree)
    assert splits(tidy) == splits(tree)
    sizes = tidy.subtree_sizes()
    for kids in tidy.children:
        ordered = [sizes[c] for c in kids]
        assert ordered == sorted(ordered)
