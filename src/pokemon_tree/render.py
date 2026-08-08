"""Emit the interactive page as a single self-contained file."""

from __future__ import annotations

import json
import os
from importlib import resources
from pathlib import Path

from .layout import Layout
from .sprites import PLACEHOLDER


def _json(value: object) -> str:
    # Injected into a <script>; a stray "<" must not be able to close it.
    return json.dumps(value, separators=(",", ":")).replace("<", "\\u003c")


def render(
    layout: Layout,
    sprite_uris: dict[int, str],
    destination: Path,
    *,
    title: str = "Pokemon Tree",
    subtitle: str = "",
) -> Path:
    template = resources.files(__package__).joinpath("template.html").read_text()
    payload = {
        "branches": layout.branches,
        "leaders": layout.leaders,
        "angle": layout.angle,
        "radius": layout.radius,
        "parent": layout.parent,
        "leaves": layout.leaves,
        "rim": layout.rim,
        "sprite": round(layout.sprite, 2),
        "rect": {
            "branches": layout.rect.branches,
            "leaders": layout.rect.leaders,
            "x": layout.rect.x,
            "y": layout.rect.y,
            "width": layout.rect.width,
            "height": layout.rect.height,
            "sprite": round(layout.rect.sprite, 2),
        },
    }
    html = (
        template.replace("__PAYLOAD__", _json(payload))
        .replace("__SPRITES__", _json({str(k): v for k, v in sprite_uris.items()}))
        .replace("__PLACEHOLDER__", PLACEHOLDER)
        .replace("__TITLE__", title)
        .replace("__SUBTITLE__", subtitle)
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(destination.suffix + ".tmp")
    temp.write_text(html, encoding="utf-8")
    os.replace(temp, destination)
    return destination
