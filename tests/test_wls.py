from __future__ import annotations

import numpy as np
import pytest
from conftest import random_tree, splits

from pokemon_tree.nj import neighbour_join
from pokemon_tree.rearrange import (
    apply_move,
    apply_regraft,
    nni_candidates,
    optimise,
    regraft_candidates,
    regraft_targets,
    score_moves,
    score_regrafts,
)
from pokemon_tree.wls import LeastSquares, patristic, weights


def _engine(distances):
    return LeastSquares(distances, weights(distances))


@pytest.mark.parametrize("n", [4, 5, 8, 13, 21, 30])
def test_neighbour_joining_recovers_additive_topology(n):
    rng = np.random.default_rng(n)
    truth = random_tree(n, rng)
    distances = patristic(truth)
    recovered = neighbour_join(distances, truth.labels)
    assert splits(recovered) == splits(truth)
    assert np.allclose(patristic(recovered), distances, atol=1e-9)


@pytest.mark.parametrize("n", [4, 6, 9, 15, 24])
def test_ssq_identity_matches_brute_force(n):
    """SSQ* = d'Wd - b.r must agree with summing over every pair explicitly.

    This is the guard against a silent error in the M / N assembly.
    """
    rng = np.random.default_rng(1000 + n)
    tree = random_tree(n, rng)
    distances = patristic(tree) * rng.uniform(0.7, 1.3, (n, n))
    distances = np.triu(distances, 1)
    distances = distances + distances.T

    engine = _engine(distances)
    fit = engine.fit(tree)
    reference = engine.brute_ssq(tree, fit.lengths)
    assert fit.ssq == pytest.approx(reference, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("n", [5, 8, 12, 18])
def test_fitted_lengths_are_the_least_squares_optimum(n):
    """Perturbing any branch must increase the sum of squares."""
    rng = np.random.default_rng(2000 + n)
    tree = random_tree(n, rng)
    distances = patristic(tree) + rng.uniform(0, 0.2, (n, n))
    distances = np.triu(distances, 1)
    distances = distances + distances.T

    engine = _engine(distances)
    fit = engine.fit(tree)
    for edge in range(0, tree.n_nodes - 1, max(1, (tree.n_nodes - 1) // 6)):
        for step in (-1e-4, 1e-4):
            nudged = fit.lengths.copy()
            nudged[edge] += step
            assert engine.brute_ssq(tree, nudged) > fit.ssq


@pytest.mark.parametrize("n", [5, 7, 11, 16])
def test_exact_distances_are_fitted_perfectly(n):
    rng = np.random.default_rng(3000 + n)
    tree = random_tree(n, rng)
    distances = patristic(tree)
    engine = _engine(distances)
    fit = engine.fit(tree)
    assert fit.ssq == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(fit.lengths, tree.lengths[: tree.n_nodes - 1], atol=1e-8)


@pytest.mark.parametrize("n", [5, 8, 12, 17])
def test_woodbury_nni_score_matches_full_refit(n):
    """Every batched candidate score must equal an independent full refit."""
    rng = np.random.default_rng(4000 + n)
    tree = random_tree(n, rng)
    distances = patristic(tree) * rng.uniform(0.6, 1.4, (n, n))
    distances = np.triu(distances, 1)
    distances = distances + distances.T

    engine = _engine(distances)
    fit = engine.fit(tree)
    moves = nni_candidates(tree)
    assert moves

    scored = score_moves(engine, fit, moves)
    for move, predicted in zip(moves, scored):
        exact = engine.fit(apply_move(tree, move)).ssq
        assert predicted == pytest.approx(exact, rel=1e-7, abs=1e-10)


def test_nni_candidates_enumerate_distinct_topologies():
    rng = np.random.default_rng(7)
    tree = random_tree(12, rng)
    seen = {splits(apply_move(tree, m)) for m in nni_candidates(tree)}
    original = splits(tree)
    assert original not in seen
    # Each internal edge contributes exactly two alternatives.
    internal_edges = sum(
        1
        for v in range(tree.n_leaves, tree.n_nodes)
        if v != tree.root and len(tree.children[v]) == 2
    )
    assert len(seen) == 2 * internal_edges


@pytest.mark.parametrize("n", [8, 14, 20])
def test_optimise_decreases_ssq_monotonically(n):
    rng = np.random.default_rng(5000 + n)
    labels = tuple(f"t{i}" for i in range(n))
    distances = rng.uniform(0.5, 1.0, (n, n))
    distances = np.triu(distances, 1)
    distances = distances + distances.T

    engine = _engine(distances)
    seed = neighbour_join(distances, labels)
    start = engine.fit(seed).ssq
    best = optimise(engine, seed, verify=True)

    assert best.ssq <= start
    assert best.ssq == pytest.approx(
        engine.brute_ssq(best.tree, best.lengths), rel=1e-9
    )
    # Converged means nothing left to improve.
    remaining = score_moves(engine, best, nni_candidates(best.tree))
    assert remaining.min() >= best.ssq * (1 - 1e-9)


@pytest.mark.parametrize("n", [6, 9, 15, 24])
def test_regrafts_are_valid_distinct_topologies(n):
    tree = random_tree(n, np.random.default_rng(900 + n))
    original = splits(tree)

    moves = regraft_candidates(tree, radius=3)
    assert moves
    for move in moves:
        moved = apply_regraft(tree, move)
        # Still one tree: same node count, same leaves, root still trifurcating.
        assert moved.n_nodes == tree.n_nodes
        assert sorted(moved.preorder()) == list(range(tree.n_nodes))
        assert len(moved.children[moved.root]) == 3
        assert splits(moved) != original
        assert len(splits(moved)) == len(original)


def test_regrafts_never_prune_into_their_own_subtree():
    tree = random_tree(18, np.random.default_rng(901))
    first, last = tree.intervals()
    for move in regraft_candidates(tree, radius=4):
        assert not (first[move.subtree] <= first[move.target] <= last[move.subtree])
        assert move.target != tree.parent[move.subtree]


@pytest.mark.parametrize("n", [6, 9, 14, 22])
def test_radius_one_regrafts_are_exactly_the_nni_neighbourhood(n):
    """SPR at distance 1 *is* an NNI, so the two enumerations must agree. That
    also means the SPR pass subsumes the NNI pass rather than complementing it."""
    tree = random_tree(n, np.random.default_rng(950 + n))
    by_regraft = {splits(apply_regraft(tree, m)) for m in regraft_candidates(tree, 1)}
    by_swap = {splits(apply_move(tree, m)) for m in nni_candidates(tree)}
    assert by_regraft == by_swap


@pytest.mark.parametrize("radius", [1, 2, 3])
@pytest.mark.parametrize("n", [6, 9, 14, 22, 31])
def test_rank_2k_regraft_score_matches_full_refit(n, radius):
    """The batched SPR score is exact, not a ranking: every candidate must equal
    an independent refit of the rearranged topology."""
    rng = np.random.default_rng(8000 + n)
    tree = random_tree(n, rng)
    distances = patristic(tree) * rng.uniform(0.6, 1.4, (n, n))
    distances = np.triu(distances, 1)
    distances = distances + distances.T

    engine = _engine(distances)
    fit = engine.fit(tree)
    moves = regraft_candidates(tree, radius)
    assert moves

    for move, predicted in zip(moves, score_regrafts(engine, fit, moves)):
        exact = engine.score(apply_regraft(tree, move))
        assert predicted == pytest.approx(exact, rel=1e-7, abs=1e-10)


def test_regraft_targets_grow_with_radius_and_never_repeat():
    tree = random_tree(20, np.random.default_rng(951))
    subtree = next(
        v
        for v in range(tree.n_nodes - 1)
        if int(tree.parent[v]) != tree.root
        and len(tree.children[int(tree.parent[v])]) == 2
    )
    reached = [regraft_targets(tree, subtree, r) for r in (1, 2, 3)]
    for targets in reached:
        assert len(set(targets)) == len(targets)
    assert set(reached[0]) < set(reached[1]) < set(reached[2])


def test_score_matches_fit():
    tree = random_tree(16, np.random.default_rng(902))
    rng = np.random.default_rng(903)
    distances = np.triu(rng.uniform(0.5, 1.0, (16, 16)), 1)
    engine = _engine(distances + distances.T)
    assert engine.score(tree) == pytest.approx(engine.fit(tree).ssq, rel=1e-9)


@pytest.mark.parametrize("n", [10, 17, 25])
def test_spr_reaches_at_least_as_good_a_tree_as_nni_alone(n):
    rng = np.random.default_rng(6000 + n)
    labels = tuple(f"t{i}" for i in range(n))
    distances = np.triu(rng.uniform(0.4, 1.0, (n, n)), 1)
    distances = distances + distances.T

    engine = _engine(distances)
    seed = neighbour_join(distances, labels)
    nni_only = optimise(engine, seed, spr=False)
    with_spr = optimise(engine, seed, spr=True, verify=True)

    assert with_spr.ssq <= nni_only.ssq * (1 + 1e-12)
    assert with_spr.ssq == pytest.approx(
        engine.brute_ssq(with_spr.tree, with_spr.lengths), rel=1e-9
    )
    # Converged means no regraft in the searched radius helps either.
    for move in regraft_candidates(with_spr.tree, radius=2):
        assert engine.score(apply_regraft(with_spr.tree, move)) >= with_spr.ssq * (
            1 - 1e-9
        )


@pytest.mark.parametrize("n", [6, 11])
def test_an_exactly_fitted_tree_terminates_instead_of_chasing_rounding(n):
    """Additive distances fit perfectly, so SSQ lands on zero give or take
    rounding, and a purely relative accept test would never stop."""
    truth = random_tree(n, np.random.default_rng(700 + n))
    distances = patristic(truth)
    engine = _engine(distances)
    best = optimise(engine, neighbour_join(distances, truth.labels))
    assert abs(best.ssq) < 1e-12
    assert splits(best.tree) == splits(truth)
