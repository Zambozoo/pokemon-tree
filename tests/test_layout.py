from __future__ import annotations

import json
import math

import numpy as np
import pytest
from conftest import random_tree

from pokemon_tree.layout import compute_layout
from pokemon_tree.render import render
from pokemon_tree.sprites import PLACEHOLDER
from pokemon_tree.tree import from_newick


def test_three_leaf_layout_is_what_you_would_draw_by_hand():
    tree = from_newick("(a:1,b:1,c:2);")
    layout = compute_layout(tree, {"a": 1, "b": 2, "c": 3}, rim=100.0)

    assert {leaf["name"] for leaf in layout.leaves} == {"a", "b", "c"}

    angles = sorted(layout.angle[leaf["node"]] for leaf in layout.leaves)
    assert angles == pytest.approx(
        [2 * math.pi * (i + 0.5) / 3 for i in range(3)], abs=1e-4
    )

    # The deepest tip sits exactly on the rim; nothing goes past it.
    radii = [layout.radius[leaf["node"]] for leaf in layout.leaves]
    assert max(radii) == pytest.approx(100.0)
    assert min(radii) > 0.0


def test_layout_covers_every_edge_and_every_leaf():
    tree = random_tree(24, np.random.default_rng(11))
    layout = compute_layout(tree, {name: i for i, name in enumerate(tree.labels)})

    assert len(layout.leaves) == 24
    assert {leaf["name"] for leaf in layout.leaves} == set(tree.labels)
    assert len(layout.parent) == len(layout.angle) == len(layout.radius)
    # One "M" per edge; a rooted 24-leaf tree has n_nodes - 1 edges.
    assert layout.branches.count("M") == len(layout.parent) - 1


def test_radii_increase_away_from_the_root():
    tree = random_tree(30, np.random.default_rng(12))
    layout = compute_layout(tree, {})
    for node, parent in enumerate(layout.parent):
        if parent >= 0:
            assert layout.radius[node] >= layout.radius[parent] - 1e-6


def test_sprites_never_overlap_on_the_rim():
    tree = random_tree(40, np.random.default_rng(13))
    layout = compute_layout(tree, {}, rim=1500.0)
    arc = 2 * math.pi * layout.rim / len(layout.leaves)
    assert layout.sprite <= arc


def test_unknown_labels_fall_back_to_sprite_zero():
    tree = from_newick("(a:1,b:1,c:2);")
    layout = compute_layout(tree, {"a": 7})
    ids = {leaf["name"]: leaf["id"] for leaf in layout.leaves}
    assert ids == {"a": 7, "b": 0, "c": 0}


def test_render_writes_one_self_contained_file(tmp_path):
    tree = from_newick("(a:1,b:1,c:2);")
    layout = compute_layout(tree, {"a": 1, "b": 2, "c": 3}, rim=100.0)
    destination = render(
        layout,
        {1: "data:image/png;base64,AAA", 2: "data:image/png;base64,BBB"},
        tmp_path / "out.html",
        title="T",
        subtitle="S",
    )

    html = destination.read_text()
    assert list(tmp_path.iterdir()) == [destination]  # no .tmp left behind
    for token in ("__PAYLOAD__", "__SPRITES__", "__PLACEHOLDER__", "__TITLE__", "__SUBTITLE__"):
        assert token not in html
    assert "data:image/png;base64,AAA" in html
    assert PLACEHOLDER in html  # id 3 had no sprite
    assert "<h1>T</h1>" in html


def test_render_cannot_be_made_to_close_the_script_tag(tmp_path):
    tree = from_newick("(a:1,b:1,</script>:2);")
    layout = compute_layout(tree, {})
    html = render(layout, {}, tmp_path / "out.html").read_text()
    assert html.count("</script>") == 1
    assert "\\u003c/script>" in html


def test_payload_is_valid_json(tmp_path):
    tree = random_tree(12, np.random.default_rng(14))
    layout = compute_layout(tree, {})
    html = render(layout, {}, tmp_path / "out.html").read_text()
    line = next(l for l in html.splitlines() if l.startswith("const DATA = "))
    payload = json.loads(line.removeprefix("const DATA = ").removesuffix(";"))
    assert payload["leaves"] and payload["branches"]
