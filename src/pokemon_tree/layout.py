"""Phylogram geometry, radial and rectangular.

Computed here rather than in the browser: the tree already lives on this side,
branch lengths must be honoured (which the usual JS cluster layouts ignore), and
precomputing makes the output deterministic and testable.

Every branch is emitted into a single SVG path string. 2500 subpaths in one DOM
node keeps zooming a pure GPU composite.

Both views come off the same rooted, ladderized tree and share one leaf ordering,
so a leaf has the same index in either and the page can switch between them
without recomputing anything.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .tree import Tree, ladderize, midpoint_root

ROW = 14.0  # vertical pitch per leaf in the rectangular view


@dataclass
class Rectangular:
    branches: str
    leaders: str
    x: list[float]
    y: list[float]
    width: float
    height: float
    sprite: float


@dataclass
class Layout:
    branches: str  # one path covering every edge
    leaders: str  # tip-to-rim guide lines
    angle: list[float]
    radius: list[float]
    parent: list[int]
    leaves: list[dict]  # {"node", "name", "id"}
    rim: float
    sprite: float
    rect: Rectangular


def _polar(r: float, a: float) -> tuple[float, float]:
    return r * math.cos(a), r * math.sin(a)


def _rectangular(
    rooted: Tree, depth: np.ndarray, order: list[int], width: float
) -> Rectangular:
    """Elbow phylogram: x is cumulative branch length, y is leaf order."""
    n_nodes, n_leaves = rooted.n_nodes, rooted.n_leaves
    scale = width / max(depth[order].max(), 1e-12)
    x = depth * scale

    y = np.zeros(n_nodes)
    for position, leaf in enumerate(order):
        y[leaf] = (position + 0.5) * ROW
    for v in rooted.postorder():
        v = int(v)
        if rooted.children[v]:
            spread = [y[c] for c in rooted.children[v]]
            y[v] = 0.5 * (min(spread) + max(spread))

    branches: list[str] = []
    leaders: list[str] = []
    for v in range(n_nodes):
        if v == rooted.root:
            continue
        p = int(rooted.parent[v])
        # Vertical at the parent's depth, then horizontal out to the child.
        branches.append(f"M{x[p]:.1f} {y[p]:.1f}V{y[v]:.1f}H{x[v]:.1f}")
        if v < n_leaves and width - x[v] > 2.0:
            leaders.append(f"M{x[v]:.1f} {y[v]:.1f}H{width:.1f}")

    return Rectangular(
        branches="".join(branches),
        leaders="".join(leaders),
        x=[round(float(value), 1) for value in x],
        y=[round(float(value), 1) for value in y],
        width=width,
        height=n_leaves * ROW,
        sprite=min(48.0, 0.92 * ROW),
    )


def compute_layout(
    tree: Tree, sprite_ids: dict[str, int], rim: float = 1500.0
) -> Layout:
    rooted = ladderize(midpoint_root(tree.clamped()))
    n_nodes, n_leaves = rooted.n_nodes, rooted.n_leaves

    depth = np.zeros(n_nodes)
    for v in rooted.preorder():
        v = int(v)
        if v != rooted.root:
            depth[v] = depth[rooted.parent[v]] + rooted.lengths[v]

    order = [int(v) for v in rooted.preorder() if v < n_leaves]
    angle = np.zeros(n_nodes)
    for position, leaf in enumerate(order):
        angle[leaf] = 2 * math.pi * (position + 0.5) / n_leaves
    for v in rooted.postorder():
        v = int(v)
        if rooted.children[v]:
            spread = [angle[c] for c in rooted.children[v]]
            angle[v] = 0.5 * (min(spread) + max(spread))

    scale = rim / max(depth[order].max(), 1e-12)
    radius = depth * scale

    branches: list[str] = []
    leaders: list[str] = []
    for v in range(n_nodes):
        if v == rooted.root:
            continue
        p = int(rooted.parent[v])
        r_p, a_p, r_c, a_c = radius[p], angle[p], radius[v], angle[v]
        x_end, y_end = _polar(r_c, a_c)
        if r_p < 0.5:
            branches.append(f"M0 0L{x_end:.1f} {y_end:.1f}")
        else:
            x0, y0 = _polar(r_p, a_p)
            x1, y1 = _polar(r_p, a_c)
            large = 1 if abs(a_c - a_p) > math.pi else 0
            sweep = 1 if a_c > a_p else 0
            branches.append(
                f"M{x0:.1f} {y0:.1f}"
                f"A{r_p:.1f} {r_p:.1f} 0 {large} {sweep} {x1:.1f} {y1:.1f}"
                f"L{x_end:.1f} {y_end:.1f}"
            )
        if v < n_leaves and rim - r_c > 2.0:
            x_rim, y_rim = _polar(rim, a_c)
            leaders.append(f"M{x_end:.1f} {y_end:.1f}L{x_rim:.1f} {y_rim:.1f}")

    # Leaves are evenly spaced, so the rim gives each one this much arc.
    sprite = min(48.0, 0.92 * 2 * math.pi * rim / n_leaves)

    return Layout(
        branches="".join(branches),
        leaders="".join(leaders),
        angle=[round(float(a), 5) for a in angle],
        radius=[round(float(r), 1) for r in radius],
        parent=[int(p) for p in rooted.parent],
        leaves=[
            {
                "node": leaf,
                "name": rooted.labels[leaf],
                "id": sprite_ids.get(rooted.labels[leaf], 0),
            }
            for leaf in order
        ],
        rim=rim,
        sprite=sprite,
        rect=_rectangular(rooted, depth, order, rim),
    )
