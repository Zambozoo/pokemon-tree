"""Pokemon IDs to base64 sprite data URIs, so the rendered HTML is self-contained."""

from __future__ import annotations

import base64
import logging
from pathlib import Path

from .fetch import FetchError, Fetcher, NotFound

log = logging.getLogger(__name__)

HOST = "raw.githubusercontent.com"
PATH = "/PokeAPI/sprites/master/sprites/pokemon/{id}.png"

# One shared constant so N misses cost one string rather than N.
PLACEHOLDER = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(
        b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
        b'<circle cx="8" cy="8" r="7" fill="#3a3a3a"/>'
        b'<text x="8" y="12" font-size="11" fill="#999" text-anchor="middle">?</text>'
        b"</svg>"
    ).decode()
)


def _data_uri(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def fetch_sprites(
    ids: list[int],
    *,
    cache_dir: Path | None = None,
    refresh: bool = False,
    workers: int = 8,
    rps: float = 20.0,
    timeout: float = 10.0,
    max_attempts: int = 5,
    progress=None,
) -> dict[int, str]:
    sprite_dir = cache_dir / "sprites" if cache_dir else None
    uris: dict[int, str] = {}
    missing = list(ids)

    if sprite_dir and not refresh:
        missing = []
        for pokemon_id in ids:
            path = sprite_dir / f"{pokemon_id}.png"
            if path.exists():
                uris[pokemon_id] = _data_uri(path.read_bytes())
            else:
                missing.append(pokemon_id)
        if not missing:
            log.info("sprites: %d from cache", len(ids))
            return uris
        if progress:
            for _ in range(len(ids) - len(missing)):
                progress()

    if sprite_dir:
        sprite_dir.mkdir(parents=True, exist_ok=True)

    with Fetcher(
        HOST, rps=rps, timeout=timeout, max_attempts=max_attempts
    ) as fetcher:
        paths = [PATH.format(id=i) for i in missing]
        for path, result in fetcher.map(paths, workers=workers):
            pokemon_id = int(path.rsplit("/", 1)[1].removesuffix(".png"))
            if isinstance(result, NotFound):
                log.warning("no sprite for id %d, using placeholder", pokemon_id)
                uris[pokemon_id] = PLACEHOLDER
            elif isinstance(result, FetchError):
                raise result
            else:
                uris[pokemon_id] = _data_uri(result)
                if sprite_dir:
                    (sprite_dir / f"{pokemon_id}.png").write_bytes(result)
            if progress:
                progress()

    return {i: uris[i] for i in ids if i in uris}
