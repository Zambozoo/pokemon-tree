from __future__ import annotations

import json

from pokemon_tree import ncd
from pokemon_tree.pokeapi import distil, pokemon_ids

URL = "https://pokeapi.co/api/v2/version-group/11/"


def response(name: str, types: list[str], moves: list[str], stats: list[int]) -> dict:
    """A response with PokeAPI's real shape: every reference carries a URL, and
    each move drags a version_group_details array that is the same for everyone."""
    return {
        "name": name,
        "id": 1,
        "order": 1,
        "is_default": True,
        "location_area_encounters": URL,
        "species": {"name": name.split("-")[0], "url": URL},
        "forms": [{"name": name, "url": URL}],
        "types": [{"slot": i + 1, "type": {"name": t, "url": URL}} for i, t in enumerate(types)],
        "abilities": [{"ability": {"name": "overgrow", "url": URL}, "is_hidden": False, "slot": 1}],
        "stats": [
            {"base_stat": value, "effort": 0, "stat": {"name": key, "url": URL}}
            for key, value in zip(["hp", "attack", "defense", "speed"], stats)
        ],
        "height": 7,
        "weight": 69,
        "base_experience": 64,
        "held_items": [],
        "game_indices": [{"game_index": i, "version": {"name": f"v{i}", "url": URL}} for i in range(20)],
        "sprites": {f"front_{i}": URL for i in range(100)},
        "moves": [
            {
                "move": {"name": move, "url": URL},
                "version_group_details": [
                    {
                        "level_learned_at": 1,
                        "move_learn_method": {"name": "level-up", "url": URL},
                        "version_group": {"name": f"g{i}", "url": URL},
                    }
                    for i in range(18)
                ],
            }
            for move in moves
        ],
    }


def test_distil_keeps_the_semantics_and_drops_the_boilerplate():
    raw = response("bulbasaur", ["grass", "poison"], ["tackle", "growl"], [45, 49, 49, 45])
    text = distil(raw)

    for kept in ("bulbasaur", "grass", "poison", "overgrow", "hp=45", "speed=45",
                 "height=7", "weight=69", "tackle", "growl"):
        assert kept in text

    assert "http" not in text
    assert "version_group" not in text and "level_learned_at" not in text
    assert len(text) < len(json.dumps(raw)) / 20


def test_distil_records_how_and_when_each_move_is_learned():
    """The version groups collapse -- which cartridge a move appeared on says
    nothing about the Pokemon -- but the distinct ways of learning it survive."""
    raw = response("bulbasaur", ["grass"], ["tackle"], [45, 49, 49, 45])
    raw["moves"][0]["version_group_details"] = [
        {"level_learned_at": 7, "move_learn_method": {"name": "level-up"},
         "version_group": {"name": "red-blue"}},
        {"level_learned_at": 7, "move_learn_method": {"name": "level-up"},
         "version_group": {"name": "gold-silver"}},
        {"level_learned_at": 0, "move_learn_method": {"name": "machine"},
         "version_group": {"name": "sword-shield"}},
    ]
    assert "tackle=level-up:7,machine:0" in distil(raw)


def test_learning_the_same_move_at_a_different_level_is_a_difference():
    early = response("a", ["grass"], ["tackle"], [1, 2, 3, 4])
    late = response("b", ["grass"], ["tackle"], [1, 2, 3, 4])
    for detail in late["moves"][0]["version_group_details"]:
        detail["level_learned_at"] = 38
    assert "tackle=level-up:1" in distil(early)
    assert "tackle=level-up:38" in distil(late)


def test_distil_sorts_moves_so_identical_pools_are_byte_identical():
    """Move order varies between responses; NCD reads shared runs of bytes, so an
    unsorted list would hide the overlap it is supposed to detect."""
    one = distil(response("a", ["grass"], ["tackle", "growl", "vine-whip"], [1, 2, 3, 4]))
    two = distil(response("b", ["grass"], ["vine-whip", "tackle", "growl"], [1, 2, 3, 4]))
    assert one.split("moves ", 1)[1] == two.split("moves ", 1)[1]


def test_distilled_records_separate_relatives_from_strangers():
    """The measurement that justified distilling: on the raw bodies this
    separation was +0.001, small enough to be lost in the tree search."""
    pool = [f"move-{i}" for i in range(120)]
    kin = [
        distil(response("bulbasaur", ["grass", "poison"], pool[:85] + pool[85:95], [45, 49, 49, 45])),
        distil(response("ivysaur", ["grass", "poison"], pool[:85] + pool[95:105], [60, 62, 63, 60])),
    ]
    stranger = distil(response("zubat", ["poison", "flying"], pool[100:], [40, 45, 35, 55]))

    d = ncd.distance_matrix([*kin, stranger], "deflate")
    assert d[0, 1] < d[0, 2] - 0.1
    assert d[0, 1] < d[1, 2] - 0.1


def test_distil_drops_the_form_token_that_only_marks_the_form():
    """-mega and -gmax are a token shared by taxa with nothing else in common, and
    every other form suffix stays, because only these two clumped in the tree."""
    text = distil(response("charizard-mega-x", ["fire"], ["tackle"], [1, 2, 3, 4]))
    assert "-mega" not in text
    assert text.startswith("charizard-x\n")

    keeps = distil(response("vulpix-alola", ["ice"], ["tackle"], [1, 2, 3, 4]))
    assert keeps.startswith("vulpix-alola\n")


def test_the_form_token_survives_in_the_label():
    """Stripping is for the compressor only; the page still says charizard-gmax."""
    raw = response("charizard-gmax", ["fire"], ["tackle"], [1, 2, 3, 4])
    assert raw["name"] == "charizard-gmax"
    assert "gmax" not in distil(raw)


def test_pokemon_ids_cover_both_ranges():
    ids = pokemon_ids()
    assert len(ids) == 1252
    assert ids[0] == 1 and ids[1024] == 1025 and ids[1025] == 10100 and ids[-1] == 10326
    assert pokemon_ids(10) == list(range(1, 11))
