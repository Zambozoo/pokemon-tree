"""Pokemon IDs to the distilled record we cluster on."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, NamedTuple

from .fetch import FetchError, Fetcher, NotFound

log = logging.getLogger(__name__)

HOST = "pokeapi.co"
BASE_IDS = range(1, 1026)
FORM_IDS = range(10100, 10327)


def pokemon_ids(limit: int | None = None) -> list[int]:
    ids = [*BASE_IDS, *FORM_IDS]
    return ids[:limit] if limit else ids


class Record(NamedTuple):
    """A Pokemon's label and the text its distance to others is measured on."""

    name: str
    text: str


# A constant token every member of a form shares, and the only thing some of them
# have in common. Compressed together it reads as similarity between Pokemon that
# are otherwise unrelated, so it is stripped from the text NCD sees. Record.name
# keeps it, so the page still labels charizard-gmax as charizard-gmax.
FORM_TOKEN = re.compile(r"-(?:mega|gmax)")


def _learning(move: dict[str, Any]) -> str:
    """One move as ``name=method:level,method:level``.

    ``version_group_details`` repeats each move once per game, which is where the
    bulk of a response goes. The game is bookkeeping about which cartridge a
    Pokemon appeared on, not about the Pokemon, so the version groups collapse
    away and only the distinct ways of learning the move survive.
    """
    ways = sorted(
        {
            (detail["move_learn_method"]["name"], detail["level_learned_at"])
            for detail in move["version_group_details"]
        }
    )
    return move["move"]["name"] + "=" + ",".join(f"{m}:{level}" for m, level in ways)


def distil(payload: dict[str, Any]) -> str:
    """The semantic content of a response, as compact text.

    A response is ~400 KB, of which ~99% is API URLs and version-group
    bookkeeping that is byte-identical for every Pokemon. Compressing that
    verbatim measures the boilerplate, not the Pokemon: on a known evolution
    pair it separates relatives from strangers by 0.001, against 0.448 for the
    ~1 KB kept here. It also overflows deflate's 32 KB window.

    Everything is sorted so that two Pokemon with the same move pool produce
    byte-identical runs, which is the redundancy NCD actually reads.
    """

    def names(items: list[dict[str, Any]], key: str) -> list[str]:
        return [item[key]["name"] for item in items]

    stats = " ".join(
        f"{stat['stat']['name']}={stat['base_stat']}" for stat in payload["stats"]
    )
    sections = [
        FORM_TOKEN.sub("", payload["name"]),
        f"species {payload['species']['name']}",
        "forms "
        + " ".join(FORM_TOKEN.sub("", form["name"]) for form in payload["forms"]),
        "types " + " ".join(names(payload["types"], "type")),
        "abilities " + " ".join(names(payload["abilities"], "ability")),
        f"stats {stats}",
        f"height={payload['height']} weight={payload['weight']} "
        f"base-experience={payload['base_experience']}",
        "items " + " ".join(names(payload["held_items"], "item")),
        "moves " + " ".join(sorted(_learning(move) for move in payload["moves"])),
    ]
    return "\n".join(sections)


def fetch_records(
    ids: list[int],
    *,
    cache_dir: Path | None = None,
    refresh: bool = False,
    workers: int = 8,
    rps: float = 20.0,
    timeout: float = 10.0,
    max_attempts: int = 5,
    progress=None,
) -> dict[int, Record]:
    """Distilled records for ``ids``, from cache when it covers all of them.

    Only the distilled text is ever written to disk; the ~400 KB responses are
    parsed and dropped as they stream in.
    """
    cache_file = cache_dir / "records.json" if cache_dir else None
    if cache_file and cache_file.exists() and not refresh:
        cached = {
            int(k): Record(v["name"], v["text"])
            for k, v in json.loads(cache_file.read_text()).items()
        }
        if not set(ids) - cached.keys():
            log.info("records: %d from cache", len(ids))
            return {i: cached[i] for i in ids}

    records: dict[int, Record] = {}
    paths = [f"/api/v2/pokemon/{i}" for i in ids]
    with Fetcher(
        HOST, rps=rps, timeout=timeout, max_attempts=max_attempts
    ) as fetcher:
        for path, result in fetcher.map(paths, workers=workers):
            pokemon_id = int(path.rsplit("/", 1)[1])
            if isinstance(result, NotFound):
                log.warning("no such pokemon: id %d", pokemon_id)
            elif isinstance(result, FetchError):
                raise result
            else:
                payload = json.loads(result)
                records[pokemon_id] = Record(payload["name"], distil(payload))
            if progress:
                progress()

    ordered = {i: records[i] for i in ids if i in records}
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {i: r._asdict() for i, r in ordered.items()}, indent=0, sort_keys=True
            )
        )
    return ordered
