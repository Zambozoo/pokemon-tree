"""Fitch-Margoliash weighted least squares on a fixed topology.

Minimises ``SSQ = sum_{i<j} w_ij (d_ij - p_ij)^2`` over branch lengths, where
``p_ij`` is the patristic distance and ``w_ij = 1/d_ij^2`` (FM power 2).

The design matrix is never formed: dense it is ~16 GB, and sparse its size
depends on how balanced the tree is (a caterpillar degenerates). Instead both
``r = A'Wd`` and ``N = A'WA`` are written as cross-sums between disjoint
subtrees, following Bryant & Waddell (1998). Those recurrences assume nothing
about the weights, so they hold for 1/d^2.

With the tree rooted at its last node, edge ``v`` is the edge above node ``v``,
so edges are exactly nodes ``0..B-1`` for ``B = 2n-3``.

Writing ``S_u`` for the leaves under ``u``:

    r_u      = sum_{i in S_u, j not in S_u} w_ij d_ij
    M[u,v]   = sum_{i in S_u, j in S_v} w_ij
    N[u,v]   = M[P,R], where deleting edges u and v splits the leaves P | Q | R

Both M and its weighted-distance twin T are built by post-order row additions,
independent of tree shape.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tree import Tree


def weights(distances: np.ndarray, floor: float = 0.0) -> np.ndarray:
    """``1/d^2`` with a zero diagonal.

    A non-zero ``floor`` makes the criterion FM-power-2 in the bulk and
    constant-scale in the tail; leave it at 0 for literal Fitch-Margoliash.
    """
    safe = np.maximum(distances, floor) if floor else distances
    with np.errstate(divide="ignore"):
        w = 1.0 / (safe * safe)
    np.fill_diagonal(w, 0.0)
    if not np.isfinite(w).all():
        raise ValueError(
            "zero distance between distinct taxa; collapse duplicates or pass a floor"
        )
    return w


@dataclass
class Fit:
    """A solved topology, plus the intermediates an incremental move needs."""

    tree: Tree
    lengths: np.ndarray  # per edge, indexed by node id
    ssq: float
    normal: np.ndarray  # N = A'WA
    inverse: np.ndarray  # N^-1
    rhs: np.ndarray  # r = A'Wd
    cross_w: np.ndarray  # M
    cross_wd: np.ndarray  # T
    sub_w: np.ndarray  # sub_w[u, i] = sum_{k in S_u} w_ik
    sub_wd: np.ndarray  # sub_wd[u, i] = sum_{k in S_u} w_ik d_ik
    col_w: np.ndarray  # col_w[u] = sum_{all i, k in S_u} w_ik
    row_wd: np.ndarray  # row_wd[u] = sum_{i in S_u, all j} w_ij d_ij

    def as_tree(self) -> Tree:
        """The topology carrying the fitted lengths, padded at the rootless edge."""
        full = np.zeros(self.tree.n_nodes)
        full[: self.tree.n_nodes - 1] = self.lengths
        return self.tree.with_lengths(full)


class LeastSquares:
    def __init__(self, distances: np.ndarray, weight: np.ndarray) -> None:
        self.distances = distances
        self.weight = weight
        self.weighted_d = weight * distances
        # Constant across topologies, so SSQ* = dWd - b.r needs it only once.
        # With unfloored 1/d^2 weights this is exactly the number of pairs.
        self.dwd = 0.5 * float((weight * distances * distances).sum())
        self._leaf_row_wd = self.weighted_d.sum(1)

    def _subtree_sums(self, tree: Tree) -> tuple[np.ndarray, np.ndarray]:
        n, n_edges = tree.n_leaves, tree.n_nodes - 1
        sub_w = np.zeros((n_edges, n))
        sub_wd = np.zeros((n_edges, n))
        sub_w[:n] = self.weight
        sub_wd[:n] = self.weighted_d
        for v in tree.postorder():
            v = int(v)
            if v >= n_edges or not tree.children[v]:
                continue
            kids = tree.children[v]
            np.sum(sub_w[list(kids)], axis=0, out=sub_w[v])
            np.sum(sub_wd[list(kids)], axis=0, out=sub_wd[v])
        return sub_w, sub_wd

    @staticmethod
    def _cross(tree: Tree, subtree: np.ndarray) -> np.ndarray:
        """``out[u,v] = sum_{i in S_u} subtree[v,i]`` by post-order row addition."""
        n, n_edges = tree.n_leaves, tree.n_nodes - 1
        out = np.zeros((n_edges, n_edges))
        out[:n] = subtree.T
        for v in tree.postorder():
            v = int(v)
            if v >= n_edges or not tree.children[v]:
                continue
            np.sum(out[list(tree.children[v])], axis=0, out=out[v])
        return out

    @staticmethod
    def _assemble(tree: Tree, cross_w: np.ndarray, col_w: np.ndarray) -> np.ndarray:
        n_edges = tree.n_nodes - 1
        first, last = tree.intervals()
        first, last = first[:n_edges], last[:n_edges]
        # ancestor[u,v]: S_v is contained in S_u (u == v included).
        ancestor = (first[:, None] <= first[None, :]) & (first[None, :] <= last[:, None])
        normal = np.where(
            ancestor,
            col_w[None, :] - cross_w,
            np.where(ancestor.T, col_w[:, None] - cross_w, cross_w),
        )
        return normal

    def _system(self, tree: Tree) -> tuple[np.ndarray, np.ndarray, dict]:
        n_edges = tree.n_nodes - 1
        sub_w, sub_wd = self._subtree_sums(tree)
        cross_w = self._cross(tree, sub_w)
        cross_wd = self._cross(tree, sub_wd)

        col_w = sub_w.sum(1)
        row_wd = np.zeros(n_edges)
        row_wd[: tree.n_leaves] = self._leaf_row_wd
        for v in tree.postorder():
            v = int(v)
            if v >= n_edges or not tree.children[v]:
                continue
            row_wd[v] = sum(row_wd[c] for c in tree.children[v])

        rhs = row_wd - np.diagonal(cross_wd)
        normal = self._assemble(tree, cross_w, col_w)
        return normal, rhs, {
            "cross_w": cross_w,
            "cross_wd": cross_wd,
            "sub_w": sub_w,
            "sub_wd": sub_wd,
            "col_w": col_w,
            "row_wd": row_wd,
        }

    def fit(self, tree: Tree, ridge: float = 0.0) -> Fit:
        normal, rhs, extra = self._system(tree)
        inverse = _invert(normal, ridge)
        lengths = inverse @ rhs
        return Fit(
            tree=tree,
            lengths=lengths,
            ssq=self.dwd - float(lengths @ rhs),
            normal=normal,
            inverse=inverse,
            rhs=rhs,
            **extra,
        )

    def score(self, tree: Tree) -> float:
        """The same optimal SSQ as ``fit``, skipping the explicit inverse.

        A shortlisted rearrangement only needs the number; ``N^-1`` is 50 MB at
        full scale and is wanted only once the move has been accepted.
        """
        normal, rhs, _ = self._system(tree)
        try:
            lengths = np.linalg.solve(normal, rhs)
        except np.linalg.LinAlgError:
            lengths = np.linalg.lstsq(normal, rhs, rcond=None)[0]
        return self.dwd - float(lengths @ rhs)

    def brute_ssq(self, tree: Tree, lengths: np.ndarray) -> float:
        """Reference implementation, summing over every pair explicitly."""
        gap = self.distances - patristic(tree, lengths)
        return 0.5 * float((self.weight * gap * gap).sum())


def _invert(normal: np.ndarray, ridge: float) -> np.ndarray:
    if ridge:
        normal = normal + ridge * np.eye(len(normal))
    try:
        return np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        fallback = 1e-10 * np.trace(normal) / len(normal)
        return np.linalg.inv(normal + fallback * np.eye(len(normal)))


def leaf_sets(tree: Tree) -> list[np.ndarray]:
    """Leaf indices under each node."""
    sets: list[np.ndarray] = [np.empty(0, np.int64)] * tree.n_nodes
    for v in range(tree.n_leaves):
        sets[v] = np.array([v], np.int64)
    for v in tree.postorder():
        v = int(v)
        if tree.children[v]:
            sets[v] = np.concatenate([sets[c] for c in tree.children[v]])
    return sets


def patristic(tree: Tree, lengths: np.ndarray | None = None) -> np.ndarray:
    """All-pairs leaf distances.

    Every pair is written exactly once, at its lowest common ancestor, so the
    total work is O(n^2) regardless of tree shape.
    """
    if lengths is None:
        lengths = tree.lengths
    depth = np.zeros(tree.n_nodes)
    for v in tree.preorder():
        v = int(v)
        if v != tree.root:
            depth[v] = depth[tree.parent[v]] + lengths[v]

    sets = leaf_sets(tree)
    leaf_depth = depth[: tree.n_leaves]
    out = np.zeros((tree.n_leaves, tree.n_leaves))
    for v in tree.postorder():
        v = int(v)
        kids = tree.children[v]
        for a in range(len(kids)):
            for b in range(a + 1, len(kids)):
                left, right = sets[kids[a]], sets[kids[b]]
                block = (
                    leaf_depth[left][:, None] + leaf_depth[right][None, :] - 2 * depth[v]
                )
                out[np.ix_(left, right)] = block
                out[np.ix_(right, left)] = block.T
    return out
