"""Normalized Compression Distance over short strings.

NCD(x,y) = (C(xy) - min(C(x),C(y))) / max(C(x),C(y))
"""

from __future__ import annotations

import bz2
import lzma
import zlib
from collections.abc import Callable, Sequence

import numpy as np


def _deflate(data: bytes) -> int:
    # wbits=-15 selects raw deflate. zlib's 11-byte header/trailer would otherwise
    # dwarf the signal in a 5-20 character name.
    compressor = zlib.compressobj(9, zlib.DEFLATED, -15)
    return len(compressor.compress(data) + compressor.flush())


def _bzip2(data: bytes) -> int:
    return len(bz2.compress(data, 9))


_LZMA_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]


def _lzma(data: bytes) -> int:
    return len(lzma.compress(data, format=lzma.FORMAT_RAW, filters=_LZMA_FILTERS))


COMPRESSORS: dict[str, Callable[[bytes], int]] = {
    "deflate": _deflate,
    "bz2": _bzip2,
    "lzma": _lzma,
}


def distance_matrix(strings: Sequence[str], compressor: str = "deflate") -> np.ndarray:
    """Symmetric NCD matrix, symmetrized as min(NCD(x,y), NCD(y,x))."""
    compress = COMPRESSORS[compressor]
    data = [s.encode() for s in strings]
    n = len(data)
    alone = [float(compress(b)) for b in data]

    distances = np.zeros((n, n))
    for i in range(n):
        left, c_left = data[i], alone[i]
        row = distances[i]
        for j in range(i + 1, n):
            right, c_right = data[j], alone[j]
            if c_left < c_right:
                low, high = c_left, c_right
            else:
                low, high = c_right, c_left
            forward = (compress(left + right) - low) / high
            backward = (compress(right + left) - low) / high
            row[j] = distances[j, i] = forward if forward < backward else backward
    return distances


def describe(distances: np.ndarray) -> dict[str, float]:
    """Summary of the off-diagonal distances.

    Weighting by 1/d^2 only misbehaves if this shows near-zero entries, so the
    caller reports it before deciding whether any flooring is warranted.
    """
    upper = distances[np.triu_indices_from(distances, k=1)]
    return {
        "min": float(upper.min()),
        "median": float(np.median(upper)),
        "max": float(upper.max()),
        "zeros": int((upper == 0.0).sum()),
    }
