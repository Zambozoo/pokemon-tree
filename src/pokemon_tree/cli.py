"""Fetch, cluster, fit, render."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

from . import ncd
from .layout import compute_layout
from .nj import neighbour_join
from .pokeapi import fetch_records, pokemon_ids
from .rearrange import optimise
from .render import render
from .sprites import fetch_sprites
from .tree import from_newick, reorder_leaves, to_newick
from .wls import LeastSquares, weights

log = logging.getLogger("pokemon_tree")

# Ride forms are a handful of near-identical records differing only by a suffix,
# which drives 1/d^2 weights up on distances that carry no information. Mega and
# Gigantamax forms are the same species as their base with no semantics of their
# own, and they clumped: 30 of 34 gmax landed in one run against 0.9 adjacent
# pairs expected by chance. The hyphen matters -- meganium and yanmega stay.
DEFAULT_EXCLUDE = ("koraidon-.*", "miraidon-.*", ".*-mega.*", ".*-gmax.*")


class Progress:
    def __init__(self, label: str, total: int) -> None:
        self.label, self.total, self.done = label, total, 0
        self.last = 0.0

    def __call__(self) -> None:
        self.done += 1
        now = time.monotonic()
        if now - self.last < 0.1 and self.done < self.total:
            return
        self.last = now
        sys.stderr.write(f"\r  {self.label} {self.done}/{self.total}")
        sys.stderr.flush()
        if self.done >= self.total:
            sys.stderr.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pokemon-tree",
        description="Phylogenetic tree of Pokemon names by Normalized Compression "
        "Distance, fitted with Fitch-Margoliash weighted least squares.",
    )
    parser.add_argument("-o", "--output", type=Path, default=Path("pokemon_tree.html"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="persist names and sprites here; without it nothing touches disk "
        "except the output file and the checkpoint",
    )
    parser.add_argument("--refresh", action="store_true", help="ignore cached data")
    parser.add_argument("--limit", type=int, help="use only the first N ids")
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=list(DEFAULT_EXCLUDE),
        metavar="REGEX",
        help="drop taxa whose name fully matches any of these; pass --exclude with "
        "no arguments to keep everything",
    )
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--rps", type=float, default=20.0)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument(
        "--compressor", choices=sorted(ncd.COMPRESSORS), default="deflate"
    )
    parser.add_argument(
        "--weight-floor",
        type=float,
        default=0.0,
        help="clamp small distances before forming 1/d^2 weights; only needed if "
        "the distance summary shows near-zero entries",
    )
    parser.add_argument(
        "--no-spr",
        dest="spr",
        action="store_false",
        help="stop at NNI convergence instead of also trying subtree moves",
    )
    parser.add_argument(
        "--spr-radius",
        type=int,
        default=3,
        help="how far a subtree may move in one step; every regraft within this "
        "many edges is scored exactly, so raising it costs time, not accuracy",
    )
    parser.add_argument("--radius", type=float, default=1500.0)
    parser.add_argument("--newick", type=Path, help="also write the fitted tree")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="best-so-far tree, per pass; defaults to the output name with a "
        ".ckpt.json suffix",
    )
    parser.add_argument(
        "--no-checkpoint",
        dest="checkpointing",
        action="store_false",
        help="do not write a checkpoint, leaving an interrupted run unresumable",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        metavar="CHECKPOINT",
        help="start from the tree in this checkpoint instead of neighbour-joining; "
        "the taxa must match, so pass the same --limit and --exclude as the run "
        "that wrote it",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="cross-check every pass against a brute-force sum over all pairs",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )

    checkpoint = None
    if args.checkpointing:
        checkpoint = args.checkpoint or args.output.with_suffix(".ckpt.json")
        # The first pass writes long before render creates the output directory.
        checkpoint.parent.mkdir(parents=True, exist_ok=True)

    ids = pokemon_ids(args.limit)
    fetch = {
        "cache_dir": args.cache_dir,
        "refresh": args.refresh,
        "workers": args.concurrency,
        "rps": args.rps,
        "timeout": args.timeout,
        "max_attempts": args.max_retries,
    }

    log.info("fetching %d pokemon from pokeapi.co", len(ids))
    records = fetch_records(ids, progress=Progress("records", len(ids)), **fetch)

    if args.exclude:
        pattern = re.compile("|".join(f"(?:{p})" for p in args.exclude))
        dropped = [r.name for r in records.values() if pattern.fullmatch(r.name)]
        records = {i: r for i, r in records.items() if not pattern.fullmatch(r.name)}
        if dropped:
            log.info("excluded %d taxa: %s", len(dropped), ", ".join(sorted(dropped)))

    labels = tuple(records[i].name for i in ids if i in records)
    if len(set(labels)) != len(labels):
        raise SystemExit("duplicate names would give zero distances; cannot proceed")
    sprite_ids = {record.name: pokemon_id for pokemon_id, record in records.items()}

    texts = [records[i].text for i in ids if i in records]
    log.info(
        "computing %d NCD pairs (%s) over %.1f KB mean records",
        len(labels) * (len(labels) - 1) // 2,
        args.compressor,
        sum(len(t.encode()) for t in texts) / len(texts) / 1024,
    )
    distances = ncd.distance_matrix(texts, args.compressor)
    summary = ncd.describe(distances)
    log.info(
        "  distances: min %.4f  median %.4f  max %.4f  zeros %d",
        summary["min"], summary["median"], summary["max"], summary["zeros"],
    )

    engine = LeastSquares(distances, weights(distances, args.weight_floor))
    if args.resume:
        state = json.loads(args.resume.read_text())
        try:
            seed = reorder_leaves(from_newick(state["newick"]), labels)
        except ValueError as error:
            raise SystemExit(f"cannot resume from {args.resume}: {error}") from error
        log.info(
            "resuming from %s: pass %d, SSQ %.10g",
            args.resume, state["pass"], state["ssq"],
        )
    else:
        log.info("neighbour-joining %d taxa", len(labels))
        seed = neighbour_join(distances, labels)
    log.info("optimising under Fitch-Margoliash weighted least squares")
    if checkpoint:
        log.info("  checkpointing to %s; --resume it if this run is cut short", checkpoint)
    fit = optimise(
        engine,
        seed,
        checkpoint=checkpoint,
        verify=args.verify,
        spr=args.spr,
        spr_radius=args.spr_radius,
    )

    fitted = fit.as_tree()
    negatives = int((fit.lengths < 0).sum())
    if negatives:
        log.info(
            "  %d of %d branches are negative; clamped to zero for display only",
            negatives, len(fit.lengths),
        )
    if args.newick:
        args.newick.write_text(to_newick(fitted) + "\n")
        log.info("wrote %s", args.newick)

    log.info("fetching %d sprites", len(labels))
    sprite_uris = fetch_sprites(
        [sprite_ids[name] for name in labels],
        progress=Progress("sprites", len(labels)),
        **fetch,
    )

    log.info("rendering")
    layout = compute_layout(fitted, sprite_ids, rim=args.radius)
    destination = render(
        layout,
        sprite_uris,
        args.output,
        title="Pokemon Tree",
        subtitle=f"{len(labels)} taxa &middot; NCD ({args.compressor}) "
        f"&middot; Fitch-Margoliash SSQ {fit.ssq:.6g}",
    )
    size = destination.stat().st_size / 1e6
    log.info("wrote %s (%.1f MB)", destination, size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
