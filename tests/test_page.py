"""Run the emitted page's script for real, under a DOM stub in node.

The rest of the suite checks the geometry Python computes. This checks the half
that runs in the browser, where the failure mode is silent: one exception during
initialisation aborts the whole script, so the listeners registered after it are
never attached and the page loads looking fine but ignores the mouse.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import random_tree

from pokemon_tree.layout import compute_layout
from pokemon_tree.render import render

HARNESS = Path(__file__).parent / "run_page.js"
node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


@node
def test_the_page_initialises_and_answers_the_mouse(tmp_path):
    tree = random_tree(40, np.random.default_rng(21))
    layout = compute_layout(tree, {name: i + 1 for i, name in enumerate(tree.labels)})
    page = render(
        layout,
        {i + 1: "data:image/png;base64,AAA" for i in range(40)},
        tmp_path / "tree.html",
    )

    result = subprocess.run(
        ["node", str(HARNESS), str(page)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
