# Pokémon Tree


A repository that applies the [Normalized Compression Distance](https://en.wikipedia.org/wiki/Normalized_compression_distance) and the [Fitch-Margoliash Method](https://en.wikipedia.org/wiki/Distance_matrices_in_phylogeny#Fitch%E2%80%93Margoliash_method) to [PokéAPI](https://pokeapi.co/) data to generate a phylogenetic tree.
Each API response is distilled to a ~2 KB record — name, species, forms, types,
abilities, base stats, height, weight, held items, and every move together with how and at
what level it is learned — and the tree clusters those records by how well they compress
together. Bulbasaur, Ivysaur and Venusaur
should end up as a clade; so should the `-mega` and `-gmax` forms. Output is one
self-contained, mouse-navigable HTML file with every sprite embedded.

## Install and run

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pokemon-tree
```

That fetches all 1252 Pokémon (ids `1..1025` and `10100..10326`), builds the tree, and
writes `pokemon_tree.html`. Nothing else is left on disk.

```
pokemon-tree [-o pokemon_tree.html] [--cache-dir DIR] [--refresh] [--limit N]
             [--exclude REGEX ...]
             [--concurrency 8] [--rps 20] [--timeout 10] [--max-retries 5]
             [--compressor {deflate,bz2,lzma}] [--weight-floor 0.0]
             [--no-spr] [--spr-radius 3] [--radius 1500]
             [--newick FILE] [--checkpoint FILE] [--no-checkpoint]
             [--resume FILE] [--verify] [-v]
```

- `--cache-dir DIR` persists only the distilled artifacts — `records.json` (~1.2 MB) and
  `sprites/{id}.png` (~2 MB) — which satisfies PokéAPI's request that callers cache, makes
  reruns instant, and lets everything downstream of the fetch run offline. The ~400 KB
  responses themselves are parsed and dropped as they stream in; ~490 MB never lands.
- `--limit N` uses the first N ids, which gives a fast development loop.
- `--exclude REGEX ...` drops taxa whose name fully matches. The default drops 91 of the
  1252 — Koraidon and Miraidon's ride forms, and every Mega and Gigantamax form — for the
  reason in *Which taxa* below. Pass `--exclude` with no arguments to keep everything.
- `--verify` cross-checks every accepted move against a brute-force sum over all 783,126
  pairs. It is cheap, and it is the only real defense against a silent error in the
  matrix assembly.
- `--checkpoint FILE` writes the best tree so far after every pass, via a temp file and
  `os.replace`, so an interrupted run never leaves a truncated Newick string. It is **on by
  default**, beside the output as `pokemon_tree.ckpt.json`, because the runs worth resuming
  are the unattended ones where nobody thought to ask for it. `--no-checkpoint` turns it
  off. The first Ctrl-C finishes the pass in flight, checkpoints, and renders what it has;
  a second exits at once.
- `--resume FILE` seeds the search from a checkpoint instead of neighbour-joining, so a run
  that was killed — Ctrl-C, a crash, a power cut — picks up where it stopped:

  ```
  pokemon-tree --spr-radius 100                                  # dies at pass 40
  pokemon-tree --spr-radius 100 --resume pokemon_tree.ckpt.json  # carries on from 40
  ```

  The taxa have to match, which means passing the same `--limit` and `--exclude` as the run
  that wrote the file; a mismatch is refused rather than quietly refitted. Only the topology
  search is skipped — the NCD matrix is recomputed on resume.

`numpy` is the only runtime dependency. The fetch layer is stdlib `http.client`.

## How it works

**Fetch.** One persistent HTTPS connection per worker thread, 8 threads, a token-bucket
rate ceiling, and `Accept-Encoding: gzip` — which matters, because the responses are
100–300 KB each (the `moves` array dominates) and we want 1252 short strings out of them.
Retries use full jitter, `sleep = uniform(0, min(30, 0.5 * 2**attempt))`, capped at 5
attempts. 429, 5xx and transport errors retry; 400/401/404 do not. A bare 403 is fatal,
but a 403 carrying `Retry-After` or `X-RateLimit-Remaining: 0` is retried, since that is
how `raw.githubusercontent.com` signals throttling.

**What gets compared.** Not the raw response. About 99% of a `/pokemon/{id}` body is API
URLs and `version_group_details` bookkeeping that is byte-identical for every Pokémon, so
compressing it verbatim measures the boilerplate rather than the Pokémon. Measured on a
synthetic evolution pair — same types, 85 of 95 moves shared — against an unrelated third:

| input | compressor | d(related) | d(unrelated) | separation | 783k pairs |
| --- | --- | --- | --- | --- | --- |
| raw body, 395 KB | deflate | 0.9655 | 0.9666 | +0.0011 | 1.7 h |
| raw body, 395 KB | bz2 | 0.7316 | 0.7704 | +0.0388 | 19.4 h |
| distilled, 2 KB | deflate | 0.2453 | 0.7339 | **+0.4886** | 48 s |

Two things break the raw body. The shared boilerplate dominates the compressed size, so
every pair looks alike and the real signal is a rounding error on top. And deflate's
32 KB window cannot span two 395 KB documents at all, so it finds no cross-document
redundancy and every distance collapses towards 1.

A denser encoding does not fix this, which is worth stating because it is the obvious
thing to try. Stripping every key from the JSON — better than msgpack, which still writes
each key string out in full — halves the raw body to 182 KB and leaves separation at
+0.0001. Deflate had already crushed the repetition to 3.3 KB, so the keys were costing
almost nothing *compressed*, and NCD only ever sees compressed sizes. The problem is not
encoding overhead; it is that the content itself is shared. Dropping the URLs, a semantic
judgement rather than a syntactic one, is what moves the number.

Everything kept is sorted, so two Pokémon with the same move pool produce byte-identical
runs, which is the redundancy NCD actually reads. Each move carries how and at what level
it is learned (`bullet-seed=level-up:13,machine:0`), with the version groups collapsed —
which cartridge a move appeared on describes the game, not the Pokémon. That detail costs
about 1 KB per record and is worth it: on the pair above it moves separation from +0.4325
to +0.4886, tightening the relatives rather than merely pushing the stranger away.

The name is kept, minus `-mega` and `-gmax`, which are a constant token shared by taxa that
have nothing else in common. Only the text the compressor sees is stripped — the page still
labels the leaf `charizard-gmax`. Under the default `--exclude` those taxa are gone anyway;
the stripping matters only if you widen the filter to keep them.

**Which taxa.** 1161 of the 1252, by default. Two groups are dropped, and the second was
found by measuring the output rather than by taste. Reading the tree back out of a finished
run and counting how often each form suffix sits next to itself along the rim:

| suffix | n | adjacent pairs | by chance | longest run | MRCA radius / rim |
| --- | --- | --- | --- | --- | --- |
| `-gmax` | 34 | 32 | 0.9 | 30 | 0.74 |
| `-mega` | 49 | 46 | 1.9 | 34 | 0.29 |
| `-galar` | 20 | 5 | 0.3 | 3 | 0.00 |
| `-alola` | 16 | 4 | 0.2 | 3 | 0.02 |
| `-hisui` | 16 | 2 | 0.2 | 2 | 0.00 |

Only Mega and Gigantamax clump; the regional forms, whose names carry the same kind of
suffix, scatter with their MRCA at the root. So it is not the name — it is that these forms
are the same species as their base with no semantics of their own, and their records land
in a band 1.2% of the rim wide (mean radius 1451.9, sd 17.7, against sd 186.1 for ordinary
Pokémon). Near-identical records under 1/d² weights are exactly what the ride forms were
dropped for, so they go the same way.

Dropping only the `moves` section from those forms is the tempting cheaper fix and it makes
things worse: it takes a record from ~3700 bytes to ~171, and what remains is mostly the
section scaffolding that every record shares. On synthetic forms belonging to deliberately
unrelated families, mean distance within the shortened group was 0.417 against 0.728 for
ordinary pairs — NCD reads shortness itself as kinship. Record length is a signal here, so
any rule that shortens one subset will gather that subset into a clade of its own.

**Distance.** `NCD(x,y) = (C(xy) - min(C(x),C(y))) / max(C(x),C(y))`, symmetrized as
`min(NCD(x,y), NCD(y,x))`. The default compressor is *raw* deflate
(`zlib.compressobj(9, DEFLATED, -15)`); the `-15` window size suppresses zlib's ~11-byte
header, which would otherwise be pure noise added to every measurement. `bz2` and `lzma`
are available and give the same ordering at roughly 3x and 12x the cost.

**Seed topology.** Standard Q-matrix neighbour-joining, vectorized, shrinking the active
submatrix in place rather than masking.

**Branch lengths.** Fitch-Margoliash weighted least squares: minimise
`SSQ = sum_{i<j} w_ij (d_ij - p_ij)^2` with `w_ij = 1/d_ij^2` over the branch lengths of a
fixed topology. The design matrix is never formed — dense it is about 16 GB. Instead both
`r = A'Wd` and `N = A'WA` are written as cross-sums between disjoint subtrees, following
Bryant & Waddell (1998), and built by post-order row additions whose cost does not depend
on how balanced the tree is. Those recurrences assume nothing about the weights, so they
are valid for `1/d^2`.

**Scoring a topology.** At the least-squares optimum `SSQ* = d'Wd - b.r`, and `d'Wd` does
not depend on the topology. So comparing topologies costs `O(B)` once the branch lengths
are known, and the 783,126 residuals are never formed.

**Search.** An NNI at internal edge `v` changes exactly one split, so `N` changes only in
row and column `v` — a rank-2 update, and every candidate in the pass batches into a
single GEMM. An SPR that moves a subtree past `k` edges changes exactly `k` splits, so it
is a rank-2k update; each edge's new leaf set is `S[base] + sign * S[A]` for the moving
subtree `A`, which makes every changed column an `O(B)` read off the cached cross-sums.
Restricting the regraft distance to a small radius keeps the candidate count at `O(B)`
instead of `O(B^2)`, and that batch is again one GEMM.

**Every candidate that is considered is scored exactly.** There is no ranking heuristic
anywhere in the search. Woodbury does drift on an ill-conditioned `N`, so it is used for
evaluation only: every accepted move triggers a full rebuild and refactorisation, and a
move is accepted only if it strictly decreases the true criterion. SSQ therefore decreases
monotonically and is bounded below, which is what makes the uncapped search terminate.

Negative branch lengths are *not* clamped during the search. The `SSQ*` identity and the
Woodbury updates both assume the unconstrained optimum, and clamping would break the
monotonicity the accept test depends on. PHYLIP's `FITCH` permits negatives by default
too. They are clamped once, for rendering only, and the count is reported.

**Layout and render.** Midpoint rooting, then ladderize. The radial layout is computed in
Python rather than JS: `d3.cluster` ignores branch lengths, and precomputing means no
Newick parser in the browser and a deterministic, unit-testable result. All ~2500 branches
are emitted as subpaths of a *single* `<path>` element, and zoom writes one `transform` on
one `<g>`, so the DOM is never touched during interaction. Leaves are hit-tested with
`atan2` against the inverted zoom transform rather than with 1252 hitboxes.

### A negative result worth recording

The first implementation ranked SPR candidates by the Desper–Gascuel `O(1)` minimum-evolution
insertion delta and scored only a shortlist exactly. Measured against exhaustive exact
evaluation of every legal regraft, that ranking turned out to be uninformative for `1/d^2`
weights: Spearman correlation between proxy rank and exact rank was **+0.09** at n=40 and
**-0.04** at n=60, and the single best regraft sat at proxy rank 4063 of 5260. The top 64
by proxy contained fewer improving moves than a random sample of 64.

This is the expected consequence of those formulas needing the criterion to decompose into
subtree averages, which general `1/d^2` weights do not do — the plan had flagged the risk,
and the measurement confirmed it. The proxy was deleted in favour of the exact rank-2k
update described above.

## Measurements

At the full 1252 taxa, on 14 cores, with synthetic records of realistic size (1.63 KB mean):

| stage | time |
| --- | --- |
| 783,126 NCD pairs | 48 s |
| neighbour-joining | 1.7 s |
| NNI pass (2498 candidates) | ~0.2 s |
| SPR pass, radius 3 (~30k candidates) | ~5 s |

Peak RSS is 1.3 GB. Search quality, from the same neighbour-joining seed, with `brute`
recomputed over all 783,126 pairs and agreeing at every radius:

| search | final SSQ | vs NNI only | search time |
| --- | --- | --- | --- |
| NNI only | 498.09 | — | 5 s |
| NNI + SPR radius 2 | 464.65 | -6.71 % | 81 s |
| NNI + SPR radius 3 | 371.05 | **-25.51 %** | 208 s |
| NNI + SPR radius 4 | 364.55 | -26.81 % | 445 s |

For reference, the deleted proxy-ranked SPR reached only 0.17% below the NNI-only optimum
on comparable data.

`--spr-radius` defaults to 3, and the curve above is why. Radius 2 barely beats NNI,
radius 3 is where nearly all the gain is, and radius 4 buys a further 1.3 points for
another four minutes. Raising it never costs accuracy — every regraft inside the radius is
scored exactly and only accepted if it strictly decreases the criterion — so the parameter
trades wall clock against quality and nothing else. Note this is random synthetic data,
where the neighbour-joining seed is poor and SPR has unusually much to repair; on data with
real structure expect a better seed and smaller gains.

## Tests

```sh
.venv/bin/pytest
```

120 tests, all synthetic, no network. The ones that matter:

- Distilling drops every URL and every `version_group_details` entry, keeps the semantic
  fields, and on a synthetic evolution pair puts the relatives more than 0.1 closer to
  each other than either is to a stranger.
- Move names come out sorted, so two identical pools are byte-identical.
- Neighbour-joining recovers the true topology from patristic distances of random trees.
- `SSQ*` from the identity matches a brute-force `sum w (d - p)^2` over every pair.
- Fitted branch lengths really are the optimum: nudging any branch either way increases SSQ.
- Every batched NNI score equals an independent full refit.
- Every batched rank-2k SPR score equals an independent full refit, at radius 1, 2 and 3.
- Radius-1 regrafts enumerate exactly the NNI neighbourhood, which cross-checks the two
  otherwise independent move generators against each other.
- Exactly-additive distances fit to SSQ 0 and the search terminates instead of chasing
  rounding noise.
- Fetch retry, backoff and `Retry-After` handling against a stub connection.
- A full offline pipeline run from a populated cache, leaving nothing behind.
- The page's own script, executed under a DOM stub in node (`tests/run_page.js`, skipped if
  node is missing): it initialises, a wheel event moves the transform, a hover strokes a
  lineage, and switching views redraws and moves the active marker. This exists because the
  browser half fails silently — one exception during initialisation aborts the script, so
  every listener registered after it is never attached and the page loads looking correct
  while ignoring the mouse. That is exactly the bug it caught.
