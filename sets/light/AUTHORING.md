# Writing a measure for the light set

A measure is a YAML definition (`measures/<name>.yaml`) and a recipe (`recipes/<file>.py`). The recipe runs in one
registered image (`images.yaml`) and is called by hicrun (`hic measure` / `hicrun.measure`). There is no plan or
compile step. A verified query (`queries/<name>.yaml` + `.py`) composes measures in plain Python.

Why a measure looks the way it does (the design rules, the goal each serves, what they have measurably bought and
what is still open) is explained in [MEASURE-DESIGN.md](MEASURE-DESIGN.md).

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
  tool versions. `notes`: the same facts as short sentences. They appear under "Facts" in the call's run log entry
  (merged across samples when only numbers and sample names differ) and under "Facts to read" on the measure card.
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
robust: <which reading does not move with what>   # older measures; readings replaces it (Decisions below)
readings:                         # optional: the main reading and the readings beside it (Decisions below)
  change: true                    # optional: the readings are signed changes; each fork is sign-compared with its base
  main: {column: <col>, table: <output>, where: {<col>: <value>}, answers: <what it answers>}
  beside: [{column: <col>, table: <output>, answers: <what it answers>, differs_by: <the choice it differs by>}]
problems: [{kind: validity, when: <summary-column condition>, object: <regions, samples...>, count: <col>, facts: [<summary cols>], means: <text>, action: <registered value, column or call>}]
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
    alternatives: {<value>: <source and when to use it>}   # a value with no text takes the shared text
    says: <optional: a caution about this parameter in this measure>
    decision: <optional: a key decision: why this default, what the other value does, when to change it>
    auto: {rule: ..., source: ..., needs: [<inputs or references>], fallback: <value>, fallback_means: ..., scope: ...}  # default auto only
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
methods: [<method note>]          # optional: the cross-cutting decisions (methods/) this measure applies
```

Parameters are explained where the caller reads them: `hic describe` prints the question-level parameters first,
each with its source and the text of every value it accepts. A name that means the same in every measure (`chroms`,
`weight`, `resolution`, `view`, ...) is explained once in `parameters.yaml`; describe uses that text wherever a
measure has none of its own, so write your own only where the meaning differs. Declare the values a parameter
accepts (`choices`, or `alternatives` keys; `{NONE: }` takes the shared text) and give each a sentence saying when to
use it and what the wrong choice does to the numbers. A lesson learnt from a wrong default belongs in that sentence; a default that was right for one dataset and wrong
for another is a decision point (Decisions below), not a sentence;
`migrated_from` keeps its history. `checks/check_param_guidance.py` fails on a parameter without a level and on a
declared value without text.

`golden` entries are paths relative to the lab's golden-reference root (for example
`graduation/core-set/C/references/<name>` or `post-release/decompile-plan/migration/golden/<measure>`). The root is
lab-side: the lab's runs repository records where it is, and `HICAGENT_GOLDEN` names it in a lab shell. hicrun does
not read `golden`; it tells a maintainer where the reference run lives. Write no absolute lab path in a measure.

Runtime conventions (hicrun, not the recipe):
- `resolution` may default to `finest` (finest shared layer, `finest.min`), `coarsest`, or `nearest` with
  `nearest: {target: <bp>}` (the shared layer nearest the target); the run log entry states what it resolved to.
- Every measure that reads maps gets the depth ratio in its run log entry's status and a `Depth` line on its measure
  card (map_depth: total and cis contacts, map resolution, depth ratio) and `cis_contacts` in values.tsv; do not count contacts in the recipe for that.
- `depth_sensitive` with `draws: 1` makes hicrun redo the measure on maps drawn to the lowest cis contacts
  (map_draw) when the compared depths differ, and add `<column>_equal_depth` beside the summary columns. A recipe
  that wants the same draw inside one job can call `_maps.equal_depth_maps`.
- `inputs_at` makes hicrun redo a given result whose setting differs from the measure's own (for example insulation
  tracks at another window), as the same jobs of the same measure, so they are cached and shared; the run log
  entry says what was made again and how to compare at the given setting. The recipe still checks tables given as paths.
- Units: group inputs carry `unit` and `unit_basis` per sample; with no unit registered each library is a unit and
  `unit_basis` says so. A recipe that tests over units writes `p_counts` (what n counts) beside its p.
- A p or q that counts bins, genes, regions or shifts is declared in `p_counts`; the run log entry prints it. Where
  such a p is the only one a call can give (one comparison of two conditions, as a per-gene change), list it as a
  beside reading whose `answers` say what it compares and that it is not a test between the conditions; the call
  result then prints it there instead of raising a design problem on every call.
- Intervals: write a reading's interval as `<column>_low/_high`, `<column>_block_low/_high` or `<column>_ci_low/_high`
  (or with the column's initials: `md_block_low` for `median_difference`); in a table with one value per row,
  `block_low/high`, `ci_low/high` or `pair_min/max` (with `n_pairs`). The runtime prints the main reading with it,
  the block interval first, and counts a fork's sign as a direction only where it excludes 0 (a null range such as
  `perm_low/high` is not an interval; a range over fewer than three library pairs, or fewer than three values a
  side, is no spread). Counts a query sets against each other under two choices need a stated test of the same
  kind (compartment_comparison: a two-sided binomial test of A->B against B->A switches).

## Decisions

Some choices inside a measure change the conclusion. Write them by how they are settled
([MEASURE-DESIGN.md](MEASURE-DESIGN.md) 3.15 says why):

- **Settled by the literature**: the default with its `source`, as for every parameter. Add `decision:` (one or two
  sentences: why this value, what the other value does to the numbers, when to change it) only to a parameter whose
  wrong value has changed a conclusion in a recorded analysis. `hic describe` prints these together as the measure's
  key decisions; the call result lists their values.
- **Settled by the data with a published rule**: `default: auto` with an `auto:` block: the `rule`, its `source`, the
  inputs it reads (`needs`: data inputs or references of the measure, never a comparison result or a condition), the
  `fallback` value when a need is missing and what that means (`fallback_means`), and the `scope` (per region, per
  sample). The recipe applies the rule and writes what it chose as a fact: `facts.choices.<parameter> = {value: auto,
  rule, chosen: {<value>: <count>}, of: <number of objects>, unit: <what they are>, fallback: true|false, reason: <why it
  fell back, one text for every map>, table: <file listing every object>}`. The runtime renders it and turns a
  fallback into a validity problem.
- **Not settled**: two readings that are both defensible and can differ in sign go side by side, from the same job
  when the recipe can write both. `readings:` names the main one (the field's usual reading, with a source) and the
  others, each with the question it answers. A beside reading that is another way to read the same thing is a fork:
  it says the choice it differs by (`differs_by`), and, when it is a fork of a beside reading rather than of the main
  one, that reading's column (`of: <column>`; for example the near and far bands of a pooled outside count). A beside
  reading with no `differs_by` measures something else and is never sign-compared. A reading can be a column of some
  rows of a table (`where: {reading: vs_flanks}`, `'vs *'` matches a prefix); the runtime compares the sign of a fork
  with its base when both are the same column and table under another `where`, or when `change: true`, and `compare`
  runs the same design on the compared reading's forks. It replaces the `robust` line. A query declares
  them per sub-question (`readings_by_aspect: {<aspect>: {main, beside}}`, each reading with `step:` naming the
  result that holds the table, `values` = its per-sample table, and `also:` for a paired column); its answer block
  writes the main reading first and the beside ones after it. `readings:` itself is the measure form the runtime
  prints and checks.
- **A condition on this call's own counts**: `problems:` with `when` on summary columns, the `object`, what it
  `means` and the `action`, which names only a registered parameter value, a column or a call. A threshold in `when`
  needs a source; without one, give the count (`> 0`) or no condition, and say it in the reading's `answers`. The
  `kind` is `validity`, `left out`, `design` or `depends on choice`; the last names where the data make a choice with
  no settled rule matter (the measure keeps its literature default), with the counts that let the agent judge it,
  and its `action` the other values. The facts to judge a problem by (how large a lead, how many left out) go in its
  `facts: [<summary columns>]`, printed with the problem and this call's values on the rows where it holds; they are
  not readings, so they do not go under `readings:`, where they would read as an answer and as a fork.

`checks/check_decision_fields.py` checks that these fields point at declared columns, inputs and values. Write no
dataset names, question ids or published conclusions in them.

## Method notes

A method note (`methods/<name>.yaml`) settles, once and with its reason, a decision that applies across measures and
that analyses kept re-deciding on their own: which test to read, what the usual test assumes, what to do about it. It
removes the doubt that made each analysis write its own version. Write one when the same question comes up in several
measures and recorded runs answered it differently each time; not for one measure's caution (that is `read_first`)
or one parameter (that is `parameters.yaml`).

```yaml
name: <plain_name>                  # the decision in plain words: genomic_objects_not_independent
title: <the decision in one line>
says: <the problem in one paragraph, in the field's words>
approach: [<the settled approach: the field's usual reading first, what stands beside it, the defaults>]
report: <which reading to report and why, one sentence; the asset definition page prints it>
deviate: [<when the analyst may do otherwise, and what to say then>]
user_says: [<phrases that should reach it in hic find>]
sources: [<papers and tools>]
flag_report: {columns: [<summary columns>], says: <what they say>}   # optional: the number a job's flag asks to report
```

Each measure or query that applies the note declares `methods: [<name>]`; its asset definition page then prints one line
naming the note and the reading to report (what a job finds about it, `facts.method_flags`, becomes a validity
problem; with `flag_report` its `->` says to report those columns of the call's values, so keep them in the measure's
`summary`), and `hic describe <name>` lists who applies
it. `hic find` reaches a note by its name, title and user phrases (not its body), so it does not crowd out the
measures on an analysis question. Keep a note well under a page; no dataset names, question ids or conclusions.

## Families

An analysis family (`families.yaml`) is one kind of analysis as this set has it: its standard sub-questions
(`aspects`), in the order an analyst plans them, with a source for the breakdown and a two- or three-line `guide`.
`hic find` appends the table of the family most of its results belong to (others by name), so an asset that answers another part
of the same analysis is listed even when no word of the question matches it; `hic catalog [family]` prints them all.
The table is built from the assets' own fields, so a new measure joins a family by writing them:

```yaml
family: <family>                    # a key of families.yaml
aspect: <aspect>                    # the sub-question it answers (a query: the list of aspects it runs)
also_in: <family>/<aspect>          # optional, at most one: listed in a second family's table too
question: <one sentence>            # the scientific question it answers and how it differs from its neighbours
not_for: <one sentence>             # what it does not answer, and which asset does
```

- `question` names the question in the field's words, against the assets under the same or neighbouring
  sub-questions; no package names, input formats or implementation (they stay in `says`). `answers` is a query's
  list of example questions and is not this field.
- `not_for` names the nearest thing a reader might expect from it and the asset that does that.
- Assets under one aspect are alternatives for that sub-question; different aspects complement each other. Add an
  aspect to `families.yaml` only when an asset answers it.
- Each line is at most 220 characters and find's page for a family's sub-question texts at most 12,000 characters
  (`checks/check_families.py`): find prints both lines uncut on every hit, and the whole page has to fit what the
  agent's client shows of one call.
- Every query and measure of the set is placed. Give a new one these fields when it is added; extend a family (a new
  aspect) before adding one, and add a family only for an analysis no family has and with more than one asset. An
  asset with none of the fields keeps its old find line and is listed at the end of `hic catalog`.

## Migrating an old measure

Follow `decompile-plan/migration/MIGRATION.md`:
1. Read the old logic: the old measure, its fragment and its operators at tag `compile-final-20261126`.
2. Read the history: the golden-replay row, the reference directory, `eval-archive/measures/<name>.md`, and the
   decisions that changed the measure.
3. Settle what can be settled. The old default is the starting point. A default stays only where the data or a
   source settles it; where changing it would move another query's conclusion, expose it (`decision:`, `problems:`,
   `readings:`) instead. A change needs a source, an error by the default's own source, or evidence that it misleads.
4. Implement the measure.
5. Check it against the golden reference. To run it on the golden inputs, write a registry
   `migration/golden/<measure>/registry.yaml` with the same layout as the coverage-wave registries. Record the outcome
   in `migration/MIGRATION-<family>.tsv`.
