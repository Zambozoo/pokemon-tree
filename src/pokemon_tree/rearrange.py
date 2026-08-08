"""Topology search under the Fitch-Margoliash criterion.

A nearest-neighbour interchange at internal edge ``v`` changes **exactly one
split**: every other edge still separates the same leaves. So only row/column
``v`` of ``N = A'WA`` changes, and only entry ``v`` of ``r``. That makes the
update rank 2:

    N' = N + U C U',    U = [e_v, delta],    C = [[-delta_v, 1], [1, 0]]

Woodbury then gives the refitted branch lengths from one matrix-vector product
per candidate, and those batch into a single GEMM across every candidate in the
pass. An exact full NNI pass therefore costs O(n B^2), not the O(n^2 B^2) a
naive refit-per-candidate would.

Woodbury drifts on an ill-conditioned N, so it is used for *evaluation only*:
every accepted move triggers a full rebuild. That is what lets us say each
accepted move strictly decreases the true criterion.

Subtree pruning and regrafting generalises this. Moving a subtree past k edges
changes exactly k splits, so N changes in k rows and columns and the update is
rank 2k -- the same Woodbury identity with a 2k x 2k middle matrix instead of
2 x 2. Every edge's new leaf set is ``S[base] + sign * S[A]`` for the moving
subtree A, which makes each changed column an O(B) read off the cached
cross-sums. Restricting the regraft distance to a small radius keeps the
candidate count at O(B) rather than O(B^2), and the whole batch is again one
GEMM.

So there is no ranking heuristic anywhere: every candidate that is considered is
scored exactly. (An earlier version ranked candidates by the Desper-Gascuel
minimum-evolution delta and scored only a shortlist. Measured against exhaustive
exact evaluation, that ranking was uninformative for 1/d^2 weights -- Spearman
correlation +0.09 at n=40 -- which is the expected consequence of those O(1)
formulas needing the criterion to decompose into subtree averages.)
"""

from __future__ import annotations

import json
import logging
import os
import signal
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .tree import Tree, to_newick
from .wls import Fit, LeastSquares

log = logging.getLogger(__name__)

# Improvement below this is treated as noise, which also guarantees termination:
# SSQ strictly decreases and is bounded below.
TOLERANCE = 1e-10


def _improves(candidate: float, current: float) -> bool:
    """Mostly relative, but with an absolute floor so an exact fit -- where SSQ
    lands on zero give or take rounding -- cannot chase its own noise forever."""
    return candidate < current - TOLERANCE * max(abs(current), 1.0)


@dataclass(frozen=True)
class Move:
    """Swap child ``child`` of internal node ``node`` with ``sibling``."""

    node: int
    child: int
    sibling: int
    other: int  # the child of `node` that stays

    @property
    def touched(self) -> frozenset[int]:
        return frozenset({self.node, self.child, self.sibling, self.other})


def nni_candidates(tree: Tree) -> list[Move]:
    """The two alternative topologies at every internal edge."""
    moves: list[Move] = []
    for node in range(tree.n_leaves, tree.n_nodes):
        if node == tree.root:
            continue
        kids = tree.children[node]
        if len(kids) != 2:
            continue
        parent = int(tree.parent[node])
        siblings = [x for x in tree.children[parent] if x != node]
        if len(siblings) == 1:
            # Swapping either child with the sibling gives the two alternatives.
            moves.append(Move(node, kids[0], siblings[0], kids[1]))
            moves.append(Move(node, kids[1], siblings[0], kids[0]))
        else:
            # Parent is the trifurcating root: hold one child fixed, or the two
            # swaps would name the same topology twice.
            for sibling in siblings:
                moves.append(Move(node, kids[1], sibling, kids[0]))
    return moves


def apply_move(tree: Tree, move: Move) -> Tree:
    parent = tree.parent.copy()
    kids = [list(k) for k in tree.children]
    node, child, sibling = move.node, move.child, move.sibling
    above = int(tree.parent[node])
    kids[node] = [sibling if x == child else x for x in kids[node]]
    kids[above] = [child if x == sibling else x for x in kids[above]]
    parent[child] = above
    parent[sibling] = node
    return replace(tree, parent=parent, children=tuple(tuple(k) for k in kids))


def _deltas(fit: Fit, moves: list[Move]) -> tuple[np.ndarray, np.ndarray]:
    """Column ``k`` is ``N'[v] - N[v]`` for move ``k``; also the new ``r_v``."""
    tree = fit.tree
    n_edges = tree.n_nodes - 1
    first, last = tree.intervals()
    cross_w, cross_wd = fit.cross_w, fit.cross_wd
    col_w, row_wd, normal = fit.col_w, fit.row_wd, fit.normal
    edge_first, edge_last = first[:n_edges], last[:n_edges]

    deltas = np.empty((n_edges, len(moves)))
    new_rhs = np.empty(len(moves))

    for k, move in enumerate(moves):
        v, other, sibling = move.node, move.other, move.sibling
        above = int(tree.parent[v])

        # S'_v = S_other + S_sibling, so the new cross-sums are plain row sums.
        row = cross_w[other] + cross_w[sibling]
        row[v] = (
            cross_w[other, other] + cross_w[sibling, sibling] + 2 * cross_w[other, sibling]
        )
        new_col = col_w[other] + col_w[sibling]
        new_diag_wd = (
            cross_wd[other, other]
            + cross_wd[sibling, sibling]
            + 2 * cross_wd[other, sibling]
        )
        new_rhs[k] = row_wd[other] + row_wd[sibling] - new_diag_wd

        # Contained in the new S'_v, or containing it, judged on the old tree.
        inside = ((edge_first >= first[other]) & (edge_first <= last[other])) | (
            (edge_first >= first[sibling]) & (edge_first <= last[sibling])
        )
        outside = (edge_first <= first[above]) & (first[above] <= edge_last)

        new_row = np.where(
            inside, col_w - row, np.where(outside, new_col - row, row)
        )
        new_row[v] = new_col - row[v]
        deltas[:, k] = new_row - normal[v]

    return deltas, new_rhs


def score_moves(engine: LeastSquares, fit: Fit, moves: list[Move]) -> np.ndarray:
    """Exact refitted SSQ for every move, via one batched Woodbury update."""
    if not moves:
        return np.empty(0)

    deltas, new_rhs = _deltas(fit, moves)
    inverse, lengths, rhs = fit.inverse, fit.lengths, fit.rhs
    nodes = np.array([m.node for m in moves])

    projected = inverse @ deltas  # the one GEMM
    shift = new_rhs - rhs[nodes]  # r' = r + shift * e_v

    inv_vv = inverse[nodes, nodes]
    proj_v = projected[nodes, np.arange(len(moves))]
    delta_v = deltas[nodes, np.arange(len(moves))]
    delta_dot_b = deltas.T @ lengths
    delta_dot_proj = np.einsum("ik,ik->k", deltas, projected)

    base = float(lengths @ rhs)
    # x = N^-1 r' = b + shift * N^-1 e_v
    x_at_v = lengths[nodes] + shift * inv_vv
    delta_dot_x = delta_dot_b + shift * proj_v
    x_dot_rhs = base + 2 * shift * lengths[nodes] + shift * shift * inv_vv

    # (C^-1 + U' N^-1 U), with C^-1 = [[0, 1], [1, delta_v]]
    a11 = inv_vv
    a12 = proj_v + 1.0
    a22 = delta_dot_proj + delta_v
    det = a11 * a22 - a12 * a12

    with np.errstate(divide="ignore", invalid="ignore"):
        k0 = (a22 * x_at_v - a12 * delta_dot_x) / det
        k1 = (a11 * delta_dot_x - a12 * x_at_v) / det
        # y.r' == x_at_v and z.r' == delta_dot_x
        fitted = x_dot_rhs - x_at_v * k0 - delta_dot_x * k1
        ssq = engine.dwd - fitted

    ssq[~np.isfinite(ssq)] = np.inf
    return ssq


@dataclass(frozen=True)
class Regraft:
    """Prune the subtree at ``subtree`` and reattach it on the edge above ``target``."""

    subtree: int
    target: int


def apply_regraft(tree: Tree, move: Regraft) -> Tree:
    parent = tree.parent.copy()
    kids = [list(k) for k in tree.children]
    s, t = move.subtree, move.target
    p = int(parent[s])
    above = int(parent[p])
    sibling = next(x for x in kids[p] if x != s)

    kids[above] = [sibling if x == p else x for x in kids[above]]
    parent[sibling] = above

    target_parent = int(parent[t])
    kids[target_parent] = [p if x == t else x for x in kids[target_parent]]
    parent[p] = target_parent
    kids[p] = [t, s]
    parent[t] = parent[s] = p

    return replace(tree, parent=parent, children=tuple(tuple(k) for k in kids))


def regraft_targets(tree: Tree, subtree: int, radius: int) -> list[int]:
    """Nodes whose edge is 1..``radius`` edges from where ``subtree`` hangs now.

    Distance is measured in the *pruned* tree, where the subtree's parent has
    been suppressed and its two neighbouring edges merged into one. Distance 1
    is exactly an NNI.
    """
    p = int(tree.parent[subtree])
    above = int(tree.parent[p])
    sibling = next(x for x in tree.children[p] if x != subtree)

    def kids(v: int) -> tuple[int, ...]:
        if v == above:
            return tuple(sibling if x == p else x for x in tree.children[v])
        return tree.children[v]

    def up(v: int) -> int:
        return above if v == sibling else int(tree.parent[v])

    seen = {sibling}
    frontier = [sibling]
    out: list[int] = []
    for _ in range(radius):
        following = []
        for v in frontier:
            parent_v = up(v)
            adjacent = list(kids(v))
            if parent_v != tree.root:
                adjacent.append(parent_v)
            adjacent.extend(x for x in kids(parent_v) if x != v)
            for u in adjacent:
                if u not in seen:
                    seen.add(u)
                    following.append(u)
                    out.append(u)
        frontier = following
    return out


def regraft_candidates(tree: Tree, radius: int) -> list[Regraft]:
    """Every regraft within ``radius`` edges of where each subtree hangs now."""
    moves: list[Regraft] = []
    for subtree in range(tree.n_nodes - 1):
        parent = int(tree.parent[subtree])
        # Pruning a child of the trifurcating root would leave it with degree 2.
        if parent == tree.root or len(tree.children[parent]) != 2:
            continue
        moves.extend(
            Regraft(subtree, target) for target in regraft_targets(tree, subtree, radius)
        )
    return moves


def _changed_edges(
    tree: Tree, first: np.ndarray, last: np.ndarray, move: Regraft
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which edges change, and how, when ``move`` is applied.

    Edge ``g``'s new leaf set is ``S[base[g]] + sign[g] * S[subtree]``: every
    edge either sheds the moving subtree, adopts it, or keeps the set it had.
    The pruned subtree's own parent edge is the one exception -- it lands
    somewhere new entirely -- so its base is the regraft target.
    """
    s, t = move.subtree, move.target
    p = int(tree.parent[s])
    n_edges = tree.n_nodes - 1

    ancestor_of_s = (first[:n_edges] <= first[s]) & (first[s] <= last[:n_edges])
    ancestor_of_t = (first[:n_edges] <= first[t]) & (first[t] <= last[:n_edges])
    strictly_above_t = ancestor_of_t.copy()
    strictly_above_t[t] = False
    inside = (first[s] <= first[:n_edges]) & (first[:n_edges] <= last[s])

    sign = np.where(ancestor_of_s & ~strictly_above_t, -1, 0)
    sign = np.where(strictly_above_t & ~ancestor_of_s, 1, sign)
    sign[inside] = 0
    sign[p] = 0

    edges = np.flatnonzero(sign)
    base = np.append(edges, t)
    sign = np.append(sign[edges], 0 if ancestor_of_s[t] else 1)
    return np.append(edges, p), base, sign.astype(float)


def _regraft_columns(
    fit: Fit,
    first: np.ndarray,
    last: np.ndarray,
    move: Regraft,
    changed: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """``(N'[:, edges], r'[edges])`` for one regraft.

    Every quantity ``N`` is assembled from -- cross-sums, column sums, and the
    ancestry test -- is an O(1) read once the new leaf set is written as
    ``S[base] + sign * S[A]``, so the changed columns cost O(B) each rather than
    a full O(nB) rebuild.
    """
    tree = fit.tree
    s = move.subtree
    p = int(tree.parent[s])
    n_edges = tree.n_nodes - 1
    edge_first, edge_last = first[:n_edges], last[:n_edges]
    cross_w, cross_wd = fit.cross_w, fit.cross_wd
    col_w, row_wd = fit.col_w, fit.row_wd

    edges, base, sign = changed
    # The subtree and its old parent edge both hang below the new attachment.
    moving = (first[s] <= edge_first) & (edge_first <= last[s])
    moving[p] = True

    new_col = col_w.copy()
    new_col[edges] = col_w[base] + sign * col_w[s]

    columns = np.empty((len(edges), n_edges))
    below = np.empty((len(edges), n_edges), bool)
    for j, (g, b, sg) in enumerate(zip(edges, base, sign)):
        down = (first[b] <= edge_first) & (edge_first <= last[b])
        if g == p or sg > 0:
            down |= moving
        else:
            down &= ~moving
        below[j] = down
        up = (edge_first <= first[b]) & (first[b] <= edge_last)
        cross = cross_w[b] + sg * cross_w[s]
        cross[edges] = (
            cross_w[b, base]
            + sign * cross_w[b, s]
            + sg * cross_w[s, base]
            + sg * sign * cross_w[s, s]
        )
        columns[j] = np.where(
            down, new_col[:n_edges] - cross, np.where(up, new_col[g] - cross, cross)
        )

    # Within the changed block the ancestry test must be read off the new tree
    # both ways round, since both endpoints may have moved.
    block_down = below[:, edges]
    block = np.empty((len(edges), len(edges)))
    for j in range(len(edges)):
        cross = (
            cross_w[base[j], base]
            + sign * cross_w[base[j], s]
            + sign[j] * cross_w[s, base]
            + sign[j] * sign * cross_w[s, s]
        )
        block[j] = np.where(
            block_down[j],
            new_col[edges] - cross,
            np.where(block_down[:, j], new_col[edges[j]] - cross, cross),
        )
    columns[:, edges] = block

    diag_wd = (
        cross_wd[base, base] + 2 * sign * cross_wd[base, s] + sign**2 * cross_wd[s, s]
    )
    return columns.T, row_wd[base] + sign * row_wd[s] - diag_wd


def _woodbury_regrafts(
    engine: LeastSquares,
    fit: Fit,
    index: np.ndarray,
    delta: np.ndarray,
    shift: np.ndarray,
) -> np.ndarray:
    """Refitted SSQ for a batch of regrafts sharing the same number of changed edges.

    ``N' = N + U C U'`` with ``U = [delta, E]`` and ``C^-1 = [[E'delta, I], [I, 0]]``,
    ``E`` the columns of the identity picking out the changed edges. Everything
    but the single ``N^-1 delta`` product is 2k x 2k.
    """
    n_cand, k, n_edges = delta.shape
    inverse, lengths, rhs = fit.inverse, fit.lengths, fit.rhs

    projected = inverse @ delta.reshape(n_cand * k, n_edges).T  # the one GEMM
    projected = projected.T.reshape(n_cand, k, n_edges)

    rows = np.arange(n_cand)[:, None, None]
    cols = np.arange(k)[None, None, :]
    picked = index[:, :, None]
    delta_block = delta[rows, cols, picked]
    proj_block = projected[rows, cols, picked]
    inverse_block = inverse[index[:, :, None], index[:, None, :]]

    lengths_at = lengths[index]
    y_at = lengths_at + np.einsum("cij,cj->ci", inverse_block, shift)
    delta_dot_y = delta @ lengths + np.einsum("cij,ci->cj", proj_block, shift)

    eye = np.eye(k)
    middle = np.empty((n_cand, 2 * k, 2 * k))
    middle[:, :k, :k] = delta_block + np.einsum("cim,cjm->cij", delta, projected)
    middle[:, :k, k:] = eye + proj_block.transpose(0, 2, 1)
    middle[:, k:, :k] = eye + proj_block
    middle[:, k:, k:] = inverse_block
    vector = np.concatenate([delta_dot_y, y_at], axis=1)

    quadratic = (
        float(lengths @ rhs)
        + 2 * (lengths_at * shift).sum(1)
        + np.einsum("ci,cij,cj->c", shift, inverse_block, shift)
    )

    ssq = np.full(n_cand, np.inf)
    try:
        correction = np.linalg.solve(middle, vector[..., None])[..., 0]
        ssq = engine.dwd - (quadratic - (vector * correction).sum(1))
    except np.linalg.LinAlgError:
        for c in range(n_cand):
            try:
                correction = np.linalg.solve(middle[c], vector[c])
            except np.linalg.LinAlgError:
                continue
            ssq[c] = engine.dwd - (quadratic[c] - float(vector[c] @ correction))
    ssq[~np.isfinite(ssq)] = np.inf
    return ssq


def score_regrafts(
    engine: LeastSquares, fit: Fit, moves: list[Regraft], chunk: int = 512
) -> np.ndarray:
    """Exact refitted SSQ for every regraft, with no ranking heuristic anywhere.

    Candidates are grouped by how many edges they change, since that fixes the
    rank of the update, and each group is scored a chunk at a time so the dense
    ``B x k`` blocks never all exist at once.
    """
    if not moves:
        return np.empty(0)

    first, last = fit.tree.intervals()
    grouped: dict[int, list[tuple[int, Regraft, tuple]]] = {}
    for position, move in enumerate(moves):
        changed = _changed_edges(fit.tree, first, last, move)
        grouped.setdefault(len(changed[0]), []).append((position, move, changed))

    ssq = np.full(len(moves), np.inf)
    done, announced = 0, time.monotonic()
    for group in grouped.values():
        for start in range(0, len(group), chunk):
            batch = group[start : start + chunk]
            delta, shift = [], []
            for _, move, changed in batch:
                edges = changed[0]
                columns, new_rhs = _regraft_columns(fit, first, last, move, changed)
                delta.append((columns - fit.normal[:, edges]).T)
                shift.append(new_rhs - fit.rhs[edges])
            ssq[[item[0] for item in batch]] = _woodbury_regrafts(
                engine,
                fit,
                np.stack([item[2][0] for item in batch]),
                np.stack(delta),
                np.stack(shift),
            )
            done += len(batch)
            now = time.monotonic()
            if now - announced > 2.0:
                announced = now
                log.info("    scored %d/%d regrafts", done, len(moves))
    return ssq


def _accept_batch(moves: list[Move], ssq: np.ndarray, current: float) -> list[Move]:
    """Greedily take improving moves that touch disjoint nodes."""
    order = np.argsort(ssq)
    chosen: list[Move] = []
    claimed: set[int] = set()
    for k in order:
        if not _improves(ssq[k], current):
            break
        move = moves[k]
        if claimed & move.touched:
            continue
        claimed |= move.touched
        chosen.append(move)
    return chosen


class _Interrupt:
    """First Ctrl-C finishes the pass and checkpoints; second exits immediately."""

    def __init__(self) -> None:
        self.requested = False
        self._previous = None

    def __enter__(self) -> _Interrupt:
        def handler(signum, frame):
            if self.requested:
                signal.signal(signal.SIGINT, signal.SIG_DFL)
                raise KeyboardInterrupt
            self.requested = True
            log.warning("interrupt received; finishing this pass then stopping")

        self._previous = signal.signal(signal.SIGINT, handler)
        return self

    def __exit__(self, *exc: object) -> None:
        signal.signal(signal.SIGINT, self._previous)


def _checkpoint(path: Path, payload: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload))
    os.replace(temp, path)


def _nni_pass(engine: LeastSquares, fit: Fit) -> tuple[Fit | None, int, int]:
    moves = nni_candidates(fit.tree)
    ssq = score_moves(engine, fit, moves)
    chosen = _accept_batch(moves, ssq, fit.ssq)
    if not chosen:
        return None, len(moves), 0

    candidate = fit.tree
    for move in chosen:
        candidate = apply_move(candidate, move)
    proposed = engine.fit(candidate)

    if not _improves(proposed.ssq, fit.ssq):
        # Individually-improving swaps can interact. Fall back to the single
        # best, which the batched score guarantees is an improvement.
        proposed = engine.fit(apply_move(fit.tree, moves[int(np.argmin(ssq))]))
        chosen = chosen[:1]
        if not _improves(proposed.ssq, fit.ssq):
            return None, len(moves), 0
    return proposed, len(moves), len(chosen)


def _spr_pass(engine: LeastSquares, fit: Fit, radius: int) -> tuple[Fit | None, int, int]:
    moves = regraft_candidates(fit.tree, radius)
    log.info("  spr radius %d: scoring %d regrafts exactly", radius, len(moves))
    ssq = score_regrafts(engine, fit, moves)
    if not len(ssq):
        return None, 0, 0

    first, last = fit.tree.intervals()
    order = np.argsort(ssq)
    chosen: list[Regraft] = []
    claimed: set[int] = set()
    for k in order:
        if not _improves(ssq[k], fit.ssq):
            break
        move = moves[k]
        edges, _, _ = _changed_edges(fit.tree, first, last, move)
        # Two regrafts stay independent as long as neither touches an edge the
        # other moves, prunes from, or lands on.
        touched = set(edges.tolist()) | {move.subtree, move.target}
        if claimed & touched:
            continue
        claimed |= touched
        chosen.append(move)

    if not chosen:
        return None, len(moves), 0

    candidate = fit.tree
    for move in chosen:
        candidate = apply_regraft(candidate, move)
    proposed = engine.fit(candidate)

    if not _improves(proposed.ssq, fit.ssq):
        proposed = engine.fit(apply_regraft(fit.tree, moves[int(order[0])]))
        chosen = chosen[:1]
        if not _improves(proposed.ssq, fit.ssq):
            return None, len(moves), 0
    return proposed, len(moves), len(chosen)


def optimise(
    engine: LeastSquares,
    tree: Tree,
    *,
    checkpoint: Path | None = None,
    verify: bool = False,
    spr: bool = True,
    spr_radius: int = 3,
) -> Fit:
    """NNI to convergence, then a round of SPR; repeat while SPR keeps helping."""
    fit = engine.fit(tree)
    started = time.monotonic()
    step = 0
    log.info("initial SSQ %.10g", fit.ssq)

    with _Interrupt() as interrupt:
        while True:
            kind = "nni"
            proposed, considered, accepted = _nni_pass(engine, fit)
            if proposed is None:
                if not spr:
                    break
                kind = "spr"
                proposed, considered, accepted = _spr_pass(engine, fit, spr_radius)
                if proposed is None:
                    break

            if verify:
                reference = engine.brute_ssq(proposed.tree, proposed.lengths)
                if abs(reference - proposed.ssq) > 1e-9 * max(1.0, abs(reference)):
                    raise AssertionError(
                        f"SSQ identity disagrees with brute force: "
                        f"{proposed.ssq!r} vs {reference!r}"
                    )

            step += 1
            log.info(
                "pass %-4d %s  cands %-6d accepted %-4d  SSQ %.10g -> %.10g  "
                "rel %.3e  neg %-5d %5.1fs",
                step,
                kind,
                considered,
                accepted,
                fit.ssq,
                proposed.ssq,
                (fit.ssq - proposed.ssq) / max(abs(fit.ssq), 1e-300),
                int((proposed.lengths < 0).sum()),
                time.monotonic() - started,
            )
            fit = proposed

            if checkpoint:
                _checkpoint(
                    checkpoint,
                    {
                        "pass": step,
                        "kind": kind,
                        "ssq": fit.ssq,
                        "accepted": accepted,
                        "elapsed": time.monotonic() - started,
                        "newick": to_newick(fit.as_tree()),
                    },
                )

            if interrupt.requested:
                log.warning("stopping early at SSQ %.10g", fit.ssq)
                break

    log.info("converged after %d passes, SSQ %.10g", step, fit.ssq)
    return fit
