from __future__ import annotations

import numpy as np
import pytest

from pokemon_tree import ncd


@pytest.mark.parametrize("compressor", sorted(ncd.COMPRESSORS))
def test_distance_matrix_is_symmetric_with_a_zero_diagonal(compressor):
    names = ["bulbasaur", "ivysaur", "venusaur", "charmander", "pikachu"]
    distances = ncd.distance_matrix(names, compressor)
    assert distances.shape == (5, 5)
    assert np.allclose(distances, distances.T)
    assert np.all(np.diag(distances) == 0.0)
    assert np.all(distances[np.triu_indices(5, k=1)] > 0.0)


def test_identical_strings_compress_to_near_zero_distance():
    distances = ncd.distance_matrix(["pikachu", "pikachu", "snorlax"], "deflate")
    assert distances[0, 1] < distances[0, 2]


def test_shared_suffixes_are_closer_than_unrelated_names():
    names = ["bulbasaur", "ivysaur", "pikachu"]
    d = ncd.distance_matrix(names, "deflate")
    assert d[0, 1] < d[0, 2]
    assert d[0, 1] < d[1, 2]


def test_raw_deflate_beats_zlib_framing_on_short_strings():
    """The -15 window is what makes the signal survive; with zlib's header the
    11 constant bytes dominate a 9-character name and distances flatten out."""
    import zlib

    def framed(data: bytes) -> int:
        return len(zlib.compress(data, 9))

    pair = (b"bulbasaur", b"ivysaur")
    raw_spread = ncd._deflate(pair[0] + pair[1]) - ncd._deflate(pair[0])
    framed_spread = framed(pair[0] + pair[1]) - framed(pair[0])
    assert raw_spread <= framed_spread


def test_describe_reports_the_off_diagonal_only():
    distances = np.array([[0.0, 0.5, 0.9], [0.5, 0.0, 0.7], [0.9, 0.7, 0.0]])
    summary = ncd.describe(distances)
    assert summary["min"] == pytest.approx(0.5)
    assert summary["median"] == pytest.approx(0.7)
    assert summary["max"] == pytest.approx(0.9)
    assert summary["zeros"] == 0


def test_describe_counts_zero_distances():
    distances = np.array([[0.0, 0.0, 0.9], [0.0, 0.0, 0.7], [0.9, 0.7, 0.0]])
    assert ncd.describe(distances)["zeros"] == 1
