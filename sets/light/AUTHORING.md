# Writing a measure for the light set

A measure is a YAML definition (`measures/<name>.yaml`) and a recipe (`recipes/<file>.py`). The recipe runs in one
registered image (`images.yaml`) and is called by hicrun (`hic measure` / `hicrun.measure`). There is no plan or
compile step. A verified query (`queries/<name>.yaml` + `.py`) composes measures in plain Python.

## Recipe protocol

```python
from _hic import read_job, write_result, select_chroms, arms_view, gc_track, regions_with_values, name_map, Timer
job, out = read_job()          # job['inputs'], job['params'], job['references'], job['nproc'], job['tmp'], out = output dir
...                            # call the standard tool (cooltools, cooler, hicexplorer, ...) on the inputs
write_result(job, tables={'<output name>': out / 'x.tsv'}, files={'plot': out / 'x.png'}, facts={...}, notes=[...])
```

- `inputs`:
  - a per-sample measure gets `map` (a cooler URI `file.mcool::/resolutions/N`) and any other declared input as a
    file path;
  - a group measure gets `maps` or `tracks` as `[{label, path, group}]` (group = the sample's condition), and dicts
    `{name: path}` as given.
  - an input whose description starts with `named files` (for example signal tracks or BED annotations used by every
    sample) gets the dict `{name: path}` as given, in every job; any other dict given to a per-sample measure is
    one file per sample label. An input whose description says `optional` may be left out.
- `facts`: what a reader must know to trust the numbers, for example dropped regions, weights, axis choices or
  tool versions. `notes`: the same facts as short sentences. They appear under "Facts to read" in the card.
- Write tables as TSV with a header. A per-sample summary table has one row, and its columns are listed under
  `summary.columns`. hicrun merges those columns into `values.tsv` (one row per sample) for `compare`.
- No verdict words in tables or notes (no "significant", "changed", "stronger"). Comparisons belong to
  `hicrun.compare`: it tests over independent units, uses the registry's strata and pairs, and gives each p with its
  floor. A measure gives values per sample, or per group when the definition is a group quantity.
- Fail loudly. If a step cannot give a correct number, raise with the reason and what would fix it. Never return a
  silently partial result. A region the tool cannot use (for example an arm without GC) is skipped and listed in the
  facts.
- Shared helpers: `_hic.py` and `_stats.py` are owned by the coordinator. A family's helpers go in `_<family>.py`.

## Definition fields

```yaml
name: <measure>
title: <plain title>
says: <what it computes, in one paragraph: the quantity, the unit, the direction of the scale>
read_first: [<at most two cautions an analyst must know before using the numbers>]
robust: <which reading does not move with what>
user_says: [<phrases a user would use>]
per: sample | group
recipe: <file>.py
image: custardpy-3.6.1            # a key of images.yaml
inputs: {map: ..., <other>: ...}
references: [gc, arms]            # assembly tables the recipe reads (optional)
outputs: {<table>: {file: ..., columns: {...}}}
summary: {table: <table>, columns: [...]}   # per-sample values merged into values.tsv (or null)
cost: {cores: N, minutes_per_sample_100kb: M}
parameters:
  <name>:
    default: <value>
    type: int | float | str | list | bool
    choices: [...]                # optional
    level: locked | convention | question    # locked = part of what is measured; convention = has an outside source,
                                              # changeable with a reason; question = the caller chooses for the question
    source: <paper (author year, where) or tool (name version, where) or library reason>
    alternatives: {<value>: <source and when to use it>}
limits: [<what the number does not measure, known biases>]
depth_sensitive:                  # optional: the numbers follow sequencing depth (counts or sets of called features)
  draws: 1                        # equal-depth draws by default when the compared depths differ (0 = on request only)
  source: <why: tool docs, method paper, or the old library's default>
  why_off: <when draws is 0: why full depth is the default>
p_counts: {<p or q column>: <what it counts: units, bins, genes, regions, circular shifts>}   # when not units
depth_line: false                 # optional: no Depth line (map_depth, map_draw themselves)
inputs_at: {<input>: {<input param>: <own param>}}   # optional: the measure owns that setting of a given result; {param: <own>, grid: resolution} rounds to the input's bin grid
sources: [<papers and tools>]
migrated_from: {file: sets/core/measures/<old>.yaml, tag: compile-final-20261126, changes: [<each change from the old default or logic, with the reason>]}
golden: [<reference directory>]   # the direct standard-tool run this measure is checked against
```

`golden` entries are paths relative to the lab's golden-reference root (for example
`graduation/core-set/C/references/<name>` or `post-release/decompile-plan/migration/golden/<measure>`). The root is
lab-side: the lab's runs repository records where it is, and `HICAGENT_GOLDEN` names it in a lab shell. hicrun does
not read `golden`; it tells a maintainer where the reference run lives. Write no absolute lab path in a measure.

Runtime conventions (hicrun, not the recipe):
- `resolution` may default to `finest` (finest shared layer, `finest.min`), `coarsest`, or `nearest` with
  `nearest: {target: <bp>}` (the shared layer nearest the target); the card states what it resolved to.
- Every measure that reads maps gets a first-screen `Depth` line (map_depth: total and cis contacts, map resolution,
  depth ratio) and `cis_contacts` in values.tsv; do not count contacts in the recipe for that.
- `depth_sensitive` with `draws: 1` makes hicrun redo the measure on maps drawn to the lowest cis contacts
  (map_draw) when the compared depths differ, and add `<column>_equal_depth` beside the summary columns. A recipe
  that wants the same draw inside one job can call `_maps.equal_depth_maps`.
- `inputs_at` makes hicrun redo a given result whose setting differs from the measure's own (for example insulation
  tracks at another window), as the same jobs of the same measure, so they are cached and shared; the first screen
  says what was made again and how to compare at the given setting. The recipe still checks tables given as paths.
- Units: group inputs carry `unit` and `unit_basis` per sample; with no unit registered each library is a unit and
  `unit_basis` says so. A recipe that tests over units writes `p_counts` (what n counts) beside its p.
- A p or q that counts bins, genes, regions or shifts is declared in `p_counts`; the card prints it.

## Migrating an old measure

Follow `decompile-plan/migration/MIGRATION.md`:
1. Read the old logic: the old measure, its fragment and its operators at tag `compile-final-20261126`.
2. Read the history: the golden-replay row, the reference directory, `eval-archive/measures/<name>.md`, and the
   decisions that changed the measure.
3. Settle the defaults. The old default is the baseline. A change needs a recorded decision, an error by the default's
   own source, or evidence that it misleads.
4. Implement the measure.
5. Check it against the golden reference. To run it on the golden inputs, write a registry
   `migration/golden/<measure>/registry.yaml` with the same layout as the coverage-wave registries. Record the outcome
   in `migration/MIGRATION-<family>.tsv`.
