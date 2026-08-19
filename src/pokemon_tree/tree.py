"""Array-backed tree.

Leaves are nodes ``0..n_leaves-1``; internal nodes follow. ``lengths[v]`` is the
length of the edge above ``v``, so every non-root node indexes exactly one edge.

Neighbour-joining produces an *unrooted* tree, represented here with a
trifurcating root (the root has three children). That form has ``2n-3`` edges,
which is what the least-squares fit expects. ``midpoint_root`` converts it to a
bifurcating rooted tree for display only.

All traversals are iterative: a caterpillar-shaped tree of 1252 leaves is ~1250
deep, well past the default recursion limit.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Tree:
    n_leaves: int
    parent: np.ndarray
    children: tuple[tuple[int, ...], ...]
    lengths: np.ndarray
    labels: tuple[str, ...]
    root: int

    @property
    def n_nodes(self) -> int:
        return len(self.parent)

    @property
    def is_unrooted(self) -> bool:
        return len(self.children[self.root]) == 3

    def preorder(self) -> np.ndarray:
        """Parents before children, with every subtree contiguous."""
        order = np.empty(self.n_nodes, np.int64)
        stack = [self.root]
        i = 0
        while stack:
            v = stack.pop()
            order[i] = v
            i += 1
            stack.extend(self.children[v])
        return order

    def postorder(self) -> np.ndarray:
        return self.preorder()[::-1]

    def subtree_sizes(self) -> np.ndarray:
        """Number of leaves at or below each node."""
        sizes = np.zeros(self.n_nodes, np.int64)
        sizes[: self.n_leaves] = 1
        for v in self.postorder():
            if self.children[v]:
                sizes[v] = sum(sizes[c] for c in self.children[v])
        return sizes

    def intervals(self) -> tuple[np.ndarray, np.ndarray]:
        """``(first, last)`` preorder positions, so ``v`` is a descendant-or-self of
        ``u`` iff ``first[u] <= first[v] <= last[u]``."""
        order = self.preorder()
        first = np.empty(self.n_nodes, np.int64)
        first[order] = np.arange(self.n_nodes)
        last = first.copy()
        for v in self.postorder():
            for c in self.children[v]:
                if last[c] > last[v]:
                    last[v] = last[c]
        return first, last

    def with_lengths(self, lengths: np.ndarray) -> Tree:
        return replace(self, lengths=np.asarray(lengths, float))

    def clamped(self) -> Tree:
        """Negative branch lengths set to zero, for rendering only."""
        return self.with_lengths(np.maximum(self.lengths, 0.0))


def from_parent(
    parent: np.ndarray, lengths: np.ndarray, labels: tuple[str, ...], n_leaves: int
) -> Tree:
    parent = np.asarray(parent, np.int64)
    kids: list[list[int]] = [[] for _ in range(len(parent))]
    roots = []
    for v, p in enumerate(parent):
        if p < 0:
            roots.append(v)
        else:
            kids[p].append(v)
    if len(roots) != 1:
        raise ValueError(f"expected exactly one root, got {len(roots)}")
    return Tree(
        n_leaves=n_leaves,
        parent=parent,
        children=tuple(tuple(k) for k in kids),
        lengths=np.asarray(lengths, float),
        labels=labels,
        root=roots[0],
    )


def ladderize(tree: Tree, ascending: bool = True) -> Tree:
    """Order each node's children by subtree size, which tidies the rim ordering."""
    sizes = tree.subtree_sizes()
    children = tuple(
        tuple(sorted(kids, key=lambda c: (sizes[c], c), reverse=not ascending))
        for kids in tree.children
    )
    return replace(tree, children=children)


def _adjacency(tree: Tree) -> list[list[tuple[int, float]]]:
    adj: list[list[tuple[int, float]]] = [[] for _ in range(tree.n_nodes)]
    for v in range(tree.n_nodes):
        if v == tree.root:
            continue
        p = int(tree.parent[v])
        length = float(tree.lengths[v])
        adj[v].append((p, length))
        adj[p].append((v, length))
    return adj


def _sweep(adj: list[list[tuple[int, float]]], source: int, n_leaves: int):
    n = len(adj)
    dist = np.full(n, -1.0)
    prev = np.full(n, -1, np.int64)
    dist[source] = 0.0
    stack = [source]
    while stack:
        v = stack.pop()
        for u, length in adj[v]:
            if dist[u] < 0:
                dist[u] = dist[v] + length
                prev[u] = v
                stack.append(u)
    farthest = int(np.argmax(dist[:n_leaves]))
    return farthest, dist, prev


def midpoint_root(tree: Tree) -> Tree:
    """Root at the midpoint of the longest leaf-to-leaf path.

    Uses a double sweep, which is exact for trees with non-negative edge weights,
    so callers should clamp first.
    """
    adj = _adjacency(tree)
    start, _, _ = _sweep(adj, 0, tree.n_leaves)
    end, dist, prev = _sweep(adj, start, tree.n_leaves)

    path = []
    v = end
    while v != -1:
        path.append(v)
        v = int(prev[v])
    path.reverse()

    half = dist[end] / 2.0
    walked = 0.0
    lower, upper, offset, span = path[0], path[1], 0.0, 0.0
    for a, b in zip(path, path[1:]):
        span = next(length for u, length in adj[a] if u == b)
        if walked + span >= half:
            lower, upper, offset = a, b, half - walked
            break
        walked += span

    new_root = tree.n_nodes
    adj.append([])
    adj[lower] = [(u, length) for u, length in adj[lower] if u != upper]
    adj[upper] = [(u, length) for u, length in adj[upper] if u != lower]
    adj[lower].append((new_root, offset))
    adj[upper].append((new_root, span - offset))
    adj[new_root] = [(lower, offset), (upper, span - offset)]

    n_nodes = tree.n_nodes + 1
    parent = np.full(n_nodes, -1, np.int64)
    lengths = np.zeros(n_nodes)
    seen = np.zeros(n_nodes, bool)
    seen[new_root] = True
    stack = [new_root]
    while stack:
        v = stack.pop()
        for u, length in adj[v]:
            if not seen[u]:
                seen[u] = True
                parent[u] = v
                lengths[u] = length
                stack.append(u)

    return from_parent(parent, lengths, tree.labels, tree.n_leaves)


def to_newick(tree: Tree) -> str:
    parts: dict[int, str] = {}
    for v in tree.postorder():
        v = int(v)
        if tree.children[v]:
            body = "(" + ",".join(parts.pop(c) for c in tree.children[v]) + ")"
        else:
            body = tree.labels[v]
        parts[v] = body if v == tree.root else f"{body}:{tree.lengths[v]:.10g}"
    return parts[tree.root] + ";"


def from_newick(text: str) -> Tree:
    text = text.strip().rstrip(";")
    labels: list[str] = []
    parent_of: dict[int, int] = {}
    length_of: dict[int, float] = {}
    order: list[int] = []
    internal: list[int] = []
    stack: list[int] = []
    next_internal = -1
    i = 0

    def emit(node: int) -> None:
        order.append(node)
        if stack:
            parent_of[node] = stack[-1]

    pending: int | None = None
    while i < len(text):
        ch = text[i]
        if ch == "(":
            next_internal -= 1
            internal.append(next_internal)
            stack.append(next_internal)
            i += 1
        elif ch in ",)":
            if ch == ")":
                pending = stack.pop()
                emit(pending)
            i += 1
        elif ch == ":":
            j = i + 1
            while j < len(text) and text[j] not in ",)":
                j += 1
            if pending is None:
                raise ValueError("branch length with no node")
            length_of[pending] = float(text[i + 1 : j])
            pending = None
            i = j
        else:
            j = i
            while j < len(text) and text[j] not in "(),:":
                j += 1
            name = text[i:j].strip()
            if name:
                node = len(labels)
                labels.append(name)
                emit(node)
                pending = node
            i = j

    n_leaves = len(labels)
    # Parens are numbered as they open, which puts the root first; the fit needs
    # it last so that nodes 0..n_nodes-2 are exactly the edges.
    internal.sort(key=lambda node: node in parent_of, reverse=True)
    remap = {node: n_leaves + k for k, node in enumerate(internal)}
    n_nodes = n_leaves + len(internal)
    parent = np.full(n_nodes, -1, np.int64)
    lengths = np.zeros(n_nodes)
    for node in order:
        v = remap.get(node, node)
        if node in parent_of:
            parent[v] = remap[parent_of[node]]
        lengths[v] = length_of.get(node, 0.0)
    return from_parent(parent, lengths, tuple(labels), n_leaves)


def reorder_leaves(tree: Tree, labels: tuple[str, ...]) -> Tree:
    """Renumber leaves so leaf ``i`` is ``labels[i]``, keeping the topology.

    Leaf index doubles as the distance-matrix row throughout the fit, so a tree
    parsed from Newick -- where leaves are numbered in the order they happen to
    appear in the string -- has to be permuted before it can be refitted against
    a given matrix.
    """
    if tree.labels == labels:
        return tree
    if sorted(tree.labels[: tree.n_leaves]) != sorted(labels):
        missing = set(labels) - set(tree.labels[: tree.n_leaves])
        extra = set(tree.labels[: tree.n_leaves]) - set(labels)
        raise ValueError(
            f"leaf labels do not match: {len(missing)} missing, {len(extra)} unexpected"
            + (f"; e.g. missing {sorted(missing)[0]!r}" if missing else "")
            + (f"; e.g. unexpected {sorted(extra)[0]!r}" if extra else "")
        )

    destination = {name: i for i, name in enumerate(labels)}
    permuted = np.arange(tree.n_nodes)
    permuted[: tree.n_leaves] = [destination[name] for name in tree.labels[: tree.n_leaves]]

    parent = np.full(tree.n_nodes, -1, np.int64)
    lengths = np.zeros(tree.n_nodes)
    for v in range(tree.n_nodes):
        p = int(tree.parent[v])
        parent[permuted[v]] = permuted[p] if p >= 0 else -1
        lengths[permuted[v]] = tree.lengths[v]
    padded = labels + tree.labels[tree.n_leaves :]
    return from_parent(parent, lengths, padded, tree.n_leaves)
