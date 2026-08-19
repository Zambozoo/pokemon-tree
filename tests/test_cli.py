from __future__ import annotations

import base64
import json
import re

import pytest

from pokemon_tree.cli import DEFAULT_EXCLUDE, build_parser, main
from pokemon_tree.pokeapi import distil
from pokemon_tree.tree import from_newick

# A 1x1 transparent PNG, enough to prove the cache path is taken.
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)

NAMES = [
    "bulbasaur", "ivysaur", "venusaur", "charmander", "charmeleon", "charizard",
    "squirtle", "wartortle", "blastoise", "caterpie", "metapod", "butterfree",
    "weedle", "kakuna", "beedrill", "pidgey", "pidgeotto", "pidgeot",
]


TYPES = ["grass", "fire", "water", "bug", "normal", "flying", "poison"]
MOVES = ["tackle", "growl", "vine-whip", "ember", "bubble", "gust", "sleep-powder",
         "string-shot", "quick-attack", "sand-attack", "harden", "leech-seed"]


def payload(index: int, name: str) -> dict:
    """A response shaped like PokeAPI's, minus the ~400 KB of URL boilerplate."""
    return {
        "name": name,
        "species": {"name": name.split("-")[0]},
        "forms": [{"name": name}],
        "types": [{"type": {"name": TYPES[index % len(TYPES)]}}],
        "abilities": [{"ability": {"name": f"ability-{index % 5}"}}],
        "stats": [
            {"stat": {"name": stat}, "base_stat": 30 + (index * (i + 3)) % 90}
            for i, stat in enumerate(["hp", "attack", "defense", "speed"])
        ],
        "height": 5 + index % 11,
        "weight": 60 + index * 7,
        "base_experience": 60 + index,
        "held_items": [],
        "moves": [
            {
                "move": {"name": MOVES[(index + i) % len(MOVES)]},
                "version_group_details": [
                    {
                        "level_learned_at": (index + i) % 40,
                        "move_learn_method": {"name": "level-up"},
                        "version_group": {"name": f"g{v}"},
                    }
                    for v in range(3)
                ],
            }
            for i in range(4 + index % 5)
        ],
    }


@pytest.fixture
def cache(tmp_path):
    """A fully populated cache, so nothing in the pipeline reaches the network."""
    directory = tmp_path / "cache"
    (directory / "sprites").mkdir(parents=True)
    directory.joinpath("records.json").write_text(
        json.dumps(
            {
                str(i + 1): {"name": name, "text": distil(payload(i, name))}
                for i, name in enumerate(NAMES)
            }
        )
    )
    for i in range(len(NAMES)):
        (directory / "sprites" / f"{i + 1}.png").write_bytes(PIXEL)
    return directory


def test_end_to_end_from_cache(tmp_path, cache, caplog):
    output = tmp_path / "tree.html"
    newick = tmp_path / "tree.nwk"
    code = main(
        [
            "--cache-dir", str(cache),
            "--limit", str(len(NAMES)),
            "-o", str(output),
            "--newick", str(newick),
            "--verify",
        ]
    )
    assert code == 0

    html = output.read_text()
    assert html.startswith("<!DOCTYPE html>")
    assert "data:image/png;base64," in html
    assert f"{len(NAMES)} taxa" in html

    tree = from_newick(newick.read_text())
    assert set(tree.labels) == set(NAMES)


def test_output_directory_is_created_and_nothing_else_is_left(tmp_path, cache):
    output = tmp_path / "nested" / "deeper" / "tree.html"
    args = ["--cache-dir", str(cache), "--limit", "8", "-o", str(output)]
    assert main([*args, "--no-checkpoint"]) == 0
    assert list(output.parent.iterdir()) == [output]

    # On by default, the checkpoint is the only extra file, and it lands beside
    # the output even though render creates that directory much later.
    assert main(args) == 0
    assert sorted(p.name for p in output.parent.iterdir()) == ["tree.ckpt.json", "tree.html"]


def test_duplicate_names_are_refused(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()
    directory.joinpath("records.json").write_text(
        json.dumps(
            {
                str(i + 1): {"name": name, "text": distil(payload(i, name))}
                for i, name in enumerate(["pikachu", "pikachu", "raichu", "pichu"])
            }
        )
    )
    with pytest.raises(SystemExit, match="duplicate names"):
        main(["--cache-dir", str(directory), "--limit", "4", "-o", str(tmp_path / "o.html")])


def test_checkpoints_track_the_best_tree_so_far(tmp_path, cache):
    checkpoint = tmp_path / "ckpt.json"
    main(
        [
            "--cache-dir", str(cache),
            "--limit", str(len(NAMES)),
            "-o", str(tmp_path / "tree.html"),
            "--checkpoint", str(checkpoint),
        ]
    )
    state = json.loads(checkpoint.read_text())
    assert state["ssq"] > 0
    assert from_newick(state["newick"]).n_leaves == len(NAMES)
    assert not list(tmp_path.glob("*.tmp"))


def test_the_default_checkpoint_is_enough_to_resume(tmp_path, cache):
    """The whole point of defaulting it on: a run nobody thought to make resumable
    still leaves something --resume can read."""
    output = tmp_path / "tree.html"
    common = ["--cache-dir", str(cache), "--limit", str(len(NAMES))]
    assert main([*common, "-o", str(output)]) == 0

    default = tmp_path / "tree.ckpt.json"
    assert default.exists()
    assert main([*common, "-o", str(tmp_path / "b.html"), "--resume", str(default)]) == 0


def test_resuming_from_a_converged_checkpoint_holds_the_same_ssq(tmp_path, cache):
    """The checkpoint's leaves are numbered by Newick parse order, not matrix row,
    so a botched permutation would refit against the wrong distances and show up
    here as a worse SSQ."""
    checkpoint = tmp_path / "ckpt.json"
    common = ["--cache-dir", str(cache), "--limit", str(len(NAMES))]
    assert main([*common, "-o", str(tmp_path / "a.html"), "--checkpoint", str(checkpoint)]) == 0
    converged = json.loads(checkpoint.read_text())["ssq"]

    assert main([*common, "-o", str(tmp_path / "b.html"), "--resume", str(checkpoint)]) == 0
    resumed = float(re.search(r"SSQ ([\d.e+-]+)", (tmp_path / "b.html").read_text()).group(1))
    assert resumed == pytest.approx(converged, rel=1e-6)


def test_resuming_with_mismatched_taxa_is_refused(tmp_path, cache):
    checkpoint = tmp_path / "ckpt.json"
    main(
        [
            "--cache-dir", str(cache),
            "--limit", str(len(NAMES)),
            "-o", str(tmp_path / "a.html"),
            "--checkpoint", str(checkpoint),
        ]
    )
    with pytest.raises(SystemExit, match="cannot resume"):
        main(
            [
                "--cache-dir", str(cache),
                "--limit", str(len(NAMES) - 2),
                "-o", str(tmp_path / "b.html"),
                "--resume", str(checkpoint),
            ]
        )


@pytest.mark.parametrize("compressor", ["deflate", "bz2", "lzma"])
def test_every_compressor_runs(tmp_path, cache, compressor):
    output = tmp_path / f"{compressor}.html"
    assert main(
        [
            "--cache-dir", str(cache),
            "--limit", "10",
            "--compressor", compressor,
            "-o", str(output),
        ]
    ) == 0
    assert output.stat().st_size > 0


def test_parser_defaults_match_the_documented_cli():
    args = build_parser().parse_args([])
    assert str(args.output) == "pokemon_tree.html"
    assert (args.concurrency, args.rps, args.timeout, args.max_retries) == (8, 20.0, 10.0, 5)
    assert args.compressor == "deflate"
    assert args.weight_floor == 0.0
    assert args.spr and args.spr_radius == 3
    assert args.radius == 1500.0
    assert args.cache_dir is None and not args.refresh
    assert args.exclude == list(DEFAULT_EXCLUDE)


def test_the_default_exclusions_are_precise_about_which_taxa_they_drop():
    """.*-mega.* must not swallow meganium or yanmega; the hyphen is the whole
    reason these are regexes and not substrings."""
    pattern = re.compile("|".join(f"(?:{p})" for p in DEFAULT_EXCLUDE))
    dropped = [
        "charizard-mega-x", "absol-mega-z", "zeraora-mega", "charizard-gmax",
        "snorlax-gmax", "koraidon-limited-build", "miraidon-glide-mode",
    ]
    kept = ["meganium", "yanmega", "charizard", "vulpix-alola", "wooper-paldea"]
    assert all(pattern.fullmatch(name) for name in dropped)
    assert not any(pattern.fullmatch(name) for name in kept)


def test_excluding_nothing_is_possible():
    """--exclude with no arguments keeps every taxon, including the forms."""
    assert build_parser().parse_args(["--exclude"]).exclude == []
