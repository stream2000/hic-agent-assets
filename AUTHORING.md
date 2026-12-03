# Writing a measure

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
    sample) gets the dict `{name: path}` as given, in every job; say in the description how the files are combined
    (each read on its own, merged, shared). Any other dict given to a per-sample measure is one file per sample label.
    An input whose description says `optional` may be left out.
  - an input whose description says `by content` is bound as a copy named by its content (`<work>/content/<sha256>`),
    so a job that reads a file another job wrote (a common mask over a call's maps, given to each map's own job) keeps
    its key while the file holds the same, whatever call wrote it.
  - a group measure's result given as another measure's input is its first declared output table; a per-sample
    measure's result is one table per sample. A measure that reads another output of a given result names it in
    `input_tables: {<input>: <output table>}` (e1_concordance reads the `halves` table of a compartment_split_half
    result as `halves=`); only that file is bound into the job, and a result that has no such table is refused at the
    call. A measure that hands several outputs of the same shape to others (one
    site set per cutoff) writes them as the call's files (`write_result(files=...)`, for example `sites_at/fold<c>.tsv`)
    and says in its parameter text which to pass.
  - a genome input may be a UCSC `.2bit` or a FASTA with its `.fai`; the job reads the file in place.
- `facts`: what a reader must know to trust the numbers, for example dropped regions, weights, axis choices or
  tool versions. `notes`: the same facts as short sentences. They appear under "Facts" in the call's run log entry
  (merged across samples when only numbers and sample names differ) and under "Facts to read" on the measure card.
- `facts.on_these_data` (a sentence or a list): a criterion the job computes on its own data about which reading fits
  it or whether two readings agree (the facts that settle a decision point here: a diagnostic, a share, a size). The
  call result prints it as `On these data: ...` right under the Main line. Write it in the same form in every job, so
  the maps' sentences that differ only in their numbers merge into one line with each number as its range.
- Write tables as TSV with a header. A per-sample summary table has one row, and its columns are listed under
  `summary.columns`. hicrun merges those columns into `values.tsv` (one row per sample) for `compare`.
- No verdict words in tables or notes (no "significant", "changed", "stronger"). Comparisons belong to
  `hicrun.compare`: it tests over independent units, uses the registry's strata and pairs, and gives each p with its
  floor. A measure gives values per sample, or per group when the definition is a group quantity.
- Fail loudly. If a step cannot give a correct number, raise with the reason and what would fix it. Never return a
  silently partial result. A region the tool cannot use (for example an arm without GC) is skipped and listed in the
  facts.
- Shared helpers: `_hic.py` and `_stats.py` serve every family; change them only with the maintainers. A family's
  helpers go in `_<family>.py`. `_stats.block_interval` gives the chromosome-block interval of a value per row (1000
  draws, seed 0, 95 %; none under three chromosomes).
- Images: a recipe runs in the image its definition names. Not every registered image holds cooler (`macs3-3.0.4`
  holds MACS3 and pyBigWig); a recipe there imports only helpers that load without cooler (`_hic`, `_tracks`).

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
  across: [{table: <output>, column: <col>, by: <col of the choice's value>, param: <parameter> | at: <value>, answers: <what it answers>}]
  # optional on any reading (Readings set against each other, below): sense: opposite (a fork), least_difference:
  # <number or column>, test: {binomial: [<a>, <b>]} | {p: <col>} | {rows: {count: <col>, total: <col>}} (each may add
  # blocks: {...}), ranks: <col> (an across reading: or false), against: <parameter>, neutral: <value>, found_when: {column: <col>,
  # at_least: <number or parameter>}, absent: <text>, of: <column> | {column: <col>, where: {...}},
  # why_empty: <col>, defined_where: {<col>: <value or [values]>}, lower_bound: <col> (Cells empty by definition, below)
problems: [{kind: validity, when: <summary-column condition>, object: <regions, samples...>, count: <col>, facts: [<summary cols>], means: <text>, action: <registered value, column or call>}]
refuse: [{when: <parameter condition>, say: <why, and what to pass>}]   # optional: a combination refused at the call
keywords: [<main>, <second>]   # one or two keys of keywords.yaml (Keywords below)
question: <one sentence>        # what it answers, against its neighbours (Keywords below)
not_for: <one sentence>         # what it does not answer, and which asset does
per: sample | group
recipe: <file>.py
image: custardpy-3.6.1            # a key of images.yaml
inputs: {map: ..., <other>: ...}
references: [gc, arms]            # assembly tables the recipe reads (optional)
outputs: {<table>: {file: ..., columns: {...}, id_columns: [...]}}   # id_columns optional: the columns that name a row (other text columns are facts of it)
input_tables: {<input>: <output table>}   # optional: the table of a given result an input reads (default its first)
summary: {table: <table>, columns: [...]}   # per-sample values merged into values.tsv (or null)
pools: <summary column>           # optional: the count of windows (loops, sites) each value averages (Readings, below)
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
limits: [<what the number does not measure, known biases; not a repeat of read_first: the page prints both as one list>]
depth_sensitive:                  # optional: the numbers follow sequencing depth (counts or sets of called features)
  draws: 1                        # equal-depth draws by default when the compared depths differ (0 = on request only)
  source: <why: tool docs or method paper>
  why_off: <when draws is 0: why full depth is the default>
p_counts: {<p or q column>: <what it counts: units, bins, genes, regions, circular shifts>}   # when not units
depth_line: false                 # optional: no Depth line (map_depth, map_draw themselves)
inputs_at: {<input>: {<input param>: <own param>}}   # optional: the measure owns that setting of a given result; {param: <own>, grid: resolution} rounds to the input's bin grid; beside: <own param> also makes it at that value
sources: [<papers and tools>]
reference: <optional: the standard tool and version this measure was compared with, for example `compared with a direct run of cooltools 0.7.0 (image custardpy-3.6.1)`>
methods: [<method note>]          # optional: the cross-cutting decisions (methods/) this measure applies
```

Parameters are explained where the caller reads them: `hic describe` prints the question-level parameters first,
each with its source and the text of every value it accepts. A name that means the same in every measure (`chroms`,
`weight`, `resolution`, `view`, ...) is explained once in `parameters.yaml`; describe uses that text wherever a
measure has none of its own, so write your own only where the meaning differs. Declare the values a parameter
accepts (`choices`, or `alternatives` keys; `{NONE: }` takes the shared text) and give each a sentence saying when to
use it and what the wrong choice does to the numbers. A lesson learnt from a wrong default belongs in that sentence; a default that was right for one dataset and wrong
for another is a decision point (Decisions below), not a sentence. `checks/check_param_guidance.py` fails on a parameter without a level and on a
declared value without text.

A new or changed measure is compared with a reference computed directly by the standard tool on the same inputs.
The maintainers record where each reference run lives, outside the set; `reference:` names the tool and version it
was compared with. hicrun does not read `reference:`. Write no path to a reference run in a measure.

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
  An entry that names `beside: <param>` also makes the input at that parameter's value (0, or the main value, makes
  none), made again on the equal-depth draws too, and hands it to the recipe as `<input>_beside`; the recipe writes a
  `by_<param>` table and declares an across reading along it.
- `refuse: [{when, say}]` refuses a combination of parameter values at the call, before any map is converted or any
  job runs: `when` compares parameters only (as a problem's `when`), `say` gives why and what to pass. Use it where
  every job would fail on that combination; the recipe keeps its own refusal for direct runs.
- `stratum_field` (a parameter, default `auto`): a measure that compares samples with each other gets each sample's
  stratum in its group input. hicrun resolves `auto` as compare does (cohort, batch or series, the first that splits
  the samples; `none` = no strata) and records the field it chose.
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
- Readings set against each other: the runtime sets each fork against its base reading on the rows they share, each
  judged on the call's own evidence (the intervals above, a declared `test`), and reports 'depends on choice' where
  they read otherwise: opposite directions, a change under one and none under the other, a value found under one and
  none under the other (the same row with its cell empty: write the cell empty or NaN when nothing is found, and keep
  the row; a reading with no value on any row was not made in this call and is not set against), or rows in the
  other order. The main reading on maps drawn to equal depth (`depth_sensitive`) is set against the main reading the
  same way, as a fork by depth; it needs no beside reading of its own. Fields a reading may declare:
  - `sense: opposite` (a fork): its change measures the same thing as its base's with the sign read the other way (a
    flatter near-range slope and a lower far/near ratio). Signs are aligned before they are compared, in the
    measure's rows and in compare; the order of rows is turned too.
  - `least_difference: <number or column>`: a difference no larger than this (a bin: `bin_size`) is no direction, as
    an interval that holds 0 (values on a bin grid differ by whole bins, so one bin is the smallest step); also
    between two rows, and for compare's effect when it is a difference (the compared reading's own field).
  - `test`: how the call's own counts set a value apart, at the conventional two-sided 5 % level:
    `{binomial: [<count a>, <count b>]}` (the value is the difference of two counts on its row, or one of them, as
    calls up against calls down: exact binomial at equal odds; the reading's direction is then which count is
    larger), `{p: <column>}` (the row's own p of the value against 0), or `{rows: {count: <col>}}` /
    `{rows: {count: <col>, total: <col>}}` (two rows set against each other: exact binomial of the counts at equal
    odds, or Fisher's exact test of the shares count/total). The counts must be comparable opportunities (two
    classes of one map, two site sets on one loop set); say so in `answers`.
  - `ranks: <key column>`: the question is which rows are larger (two classes, two site sets, the stages). Rows that
    differ only in this column (and in the columns that only follow it, as the one sample of each condition) are
    set against each other: apart when their intervals do not overlap or the `test` of rows sets them apart. The main
    reading's Result line states the order this call settles and the pairs it does not; a fork in the other order
    is 'depends on choice' when both orders are apart, and an order under one choice and none under the other when
    only one is. A value that occurs twice in a group (replicates) is not ranked here: compare those. A fork that
    declares `ranks` prints its own order line, and the pairs past the first three are counted as apart and not
    apart. A fork's line names the reading it is set against (the main reading, or its `of:` reading), and the
    definition page lists the readings set against each other by direction.
  - `test: {..., blocks: {table, block, ...}}`: the evidence over chromosome draws of an item table, where the items
    of one chromosome are not independent (neighbouring sites share anchors). `block` names the table's column of
    blocks (`chrom`), and one of `a:`/`b:` (the items of each count, with `binomial`), `count:` (with `rows: {count,
    total}`; `total:` the items of the total, every item of the row when left out) or `value:` (one value per block,
    with `ranks`). Two rows are then apart only where the interval of their difference over the draws leaves out 0;
    the declared exact test is printed as a description. `nested: rest` sets a set nested in another against the rest
    of it.
  - `against: <parameter>` (with `ranks`): every row is set against the one that parameter names (a negative control,
    the background the question names) first, each with its evidence, apart or not, before the other pairs.
  - `neutral: <value>`: the value the reading's interval is set apart from. An observed/expected ratio declares
    `neutral: 1`: its Result line counts rows `apart from 1`, and a fork between two such readings is read by the
    side of 1 each lies on. A reading that declares none is read against 0. It changes nothing on a reading with no
    interval.
  - `found_when: {column, at_least}`: a value counts as found only where its evidence column reaches the threshold (a
    number, or a parameter at this call's value), so a value under it is not a value found under one reading only.
  - `absent: <text>`: a reading made only under some calls (a parameter given, two samples of a condition) says when
    it is made and what to give. With no value, the Result prints this text instead of its answer.
  - `of: {column, where}` names a reading with `where:` as a fork's base (`of: <column>` names one without).
  - A beside reading that is the same quantity under an estimate the data settle (one known to be biased here) carries
    no `differs_by`: it is printed for reference, not set against the main reading, and the job's `on_these_data` says
    why the main line is the one to read. Two estimates that bound one quantity (an upper and a lower bound) are no
    fork either: print one as the reading and give the bounds and what places the value between them in
    `on_these_data`.
  - Two readings the data cannot settle between (each map's own pixels, or the pixels every map has) are both
    beside, each saying in its `answers` to report a change under both; they are not an across reading.
- A reading along the values of one choice (`readings.across`): when the same reading can be taken at several values
  of one choice (a tail width, a flank width, a distance band, a threshold), the recipe writes one table with a row
  per value (times the usual rows) and the measure declares it under `across`: `{table, column, by, param | at,
  answers}`, with `of`, `where`, `differs_by`, `ranks`, `why_empty`, `defined_where` and `lower_bound` as for a beside
  reading. `by` is the column that holds the value, in the parameter's own units. The table holds a row at the value
  the main reading uses: `param:` names the parameter whose value in the call it is, `at:` names the value when the
  choice is not a parameter value (a word in `by`). Keep that row identical to the main reading (the same rows, the
  same resampling seed, so the same interval). Write the values worth reading, the default among them: the call's
  value and a few around it (a width and its halvings, in whole bins), or the decade bands of distance. compare runs
  its design once per value, and skips an across reading with more than twelve values (saying so). Two methods (a
  statistic, a background, a weighting) stay `beside`; a different question is `also`.

  The rows at two values pair on every text column except `by` and the reading's `where` columns: write a flag that
  differs between values (True/False, a per-value label) as a number (0/1), or the rows of one sample at two values
  do not pair. Where the rows are counts or changes whose sign is compared (`change: true`), write a
  `<column>_block_low/_high` interval per row; without one the runtime compares bare signs, and a difference near
  zero reads as a flip. A level per sample with no direction (an O/E per class) is set against along the choice by
  the order of its conditions within each group of rows. Declare `ranks: false` when the values are other scales or
  subsets (distance ranges, bands, the pairs inside and across domains), not choices of one reading: an order that
  turns along them is what the reading shows, so none is set against, and compare reads the effect at each value
  against the main one.

  When the main reading's value is the call's own choice but that choice is a list (several fit ranges), name its row
  with a word (`fit: range_1`) and use `at:`; leave out a fixed row that would repeat it.
- Cells empty by definition: a reading defined on some rows only says so with `defined_where: {<column>: <value or
  [values]>}`; a recipe that knows why a cell is empty writes the reason in words in a `why_empty` column of the
  reading (or a `not_evaluable` column of the row), empty where the cell has a value; a value that lies beyond the
  window read is said by a `lower_bound` column. None of these is reported as a value found under one reading only.
  A `why_empty` column of a reading read from the summary table is listed in `summary.columns` as well: readings are
  read from values.tsv, which holds the summary columns only.
- `pools: <summary column>`: a measure that averages many windows a row (a pile-up over loops or sites) names the
  column that counts them. The resolution problem then says how many windows each value pools, so a value averaged
  over many sparse windows is not read as one noisy window.
- A query that judges forks of its own (its steps' results set against each other) calls `hicrun.result.admit(rule,
  ...)`, the rule the runtime uses for the measures' readings and compare's forks: `sign` (one row's value under two
  or more choices), `empty` (whether an empty cell is a value not found), `order` (whether two rows are ordered:
  not across registered batches) and `declared` (whether a declared problem is a fork).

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
  them per section of its result answer block (`readings_by_section: {<section>: {main, beside}}`, the section's
  `**<section>**` label in the answer block; each reading with `step:` naming the result that holds the table, `values` = its per-sample table, and `also:` for a paired column); its answer block
  writes the main reading first and the beside ones after it. `readings:` itself is the measure form the runtime
  prints and checks.
- **A condition on this call's own counts**: `problems:` with `when` on summary columns, the `object`, what it
  `means` and the `action`, which names only a registered parameter value, a column or a call. Besides summary
  columns, `when` can read `units_per_condition` (the units of the row's condition in this call) and compare a
  parameter with a value it accepts (`grouping == own and units_per_condition <= 1`). A threshold in `when`
  needs a source; without one, give the count (`> 0`) or no condition, and say it in the reading's `answers`. The
  `kind` is `validity`, `left out`, `design` or `depends on choice`; the last names where the data make a choice with
  no settled rule matter (the measure keeps its literature default), with the counts that let the agent judge it,
  and its `action` the other values. A declared `depends on choice` sets two readings' numbers against each other: a
  `when` that rests only on a parameter's value (`band == None`) is a decision not set, and the runtime writes it on
  that parameter's Choices line, not under Problems; declare the fork as a `beside` or `across` reading. The facts to judge a problem by (how large a lead, how many left out) go in its
  `facts: [<summary columns>]`, printed with the problem and this call's values on the rows where it holds; they are
  not readings, so they do not go under `readings:`, where they would read as an answer and as a fork.
- **A query's own problem**: what only the query sees (its steps' results set against each other, as two halves of
  one map) is `hic.problem(kind, object, text, means, action, n=, of=, unit=, items=, measure=)` in
  `hic.QueryResult(..., problems=[...])`, not a sentence in the answer; it is printed under Problems with its steps'
  ones, before the answer.
- **A query given as records** (the decision page): instead of an answer block, the query returns
  `hic.QueryResult(..., gates=[...], readings=[...], forks=[...], design=, subject=, columns=, more=, detail=,
  compared=(reference, condition))`, and the runtime writes RESULT.md, REPORT.md and steps.tsv from them
  (`docs/interaction-design.md` in the core repository). `hic.gate(kind, object, text, means, action, facts=, table=,
  reads=)` is a problem of a hard kind; `reads=[(kind, object, measure)]` names the step `depends on choice` problems
  it makes moot (an axis choice where every condition sample lost the pattern), which then open no fork.
  `hic.reading(label, value, against=, section=, key=, note=, table=)` is one row of a section's table. `hic.fork(by,
  changes, branches, facts=, choose_by=, status=, section=, key=, reads=, chosen=, why=)` is a reading read two or more
  ways: each branch `(name, value, conclusion)`, the conclusion a direction, a sign or an order; `status='open'` when
  the branches reach other conclusions, `'settled'` when they do but this call's data choose one (`chosen` a branch
  name, `why` the reason with its numbers), `'agree'` when every branch reaches the same (an agree fork whose
  branches name different conclusions is refused). A fork's `reads` takes the step problems it reads both ways out of
  Problems. `compared` names the two conditions the question compares: a step's order that turns along a choice with
  no spread opens a fork only between them and beyond a tie (a difference under 2 % of the value); the other turns are facts of
  the report. A text names another fork as `{F:<key>}`. The section names of the page are `SECTIONS = (...)` and the
  query's compared per-sample columns `METRICS = (...)`, in the query code or a shared `queries/_<family>.py` it loads
  (`check_decision_fields.py` reads both for `readings_by_section`).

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
sources: [<papers and tools>]
flag_report: {columns: [<summary columns>], says: <what they say>}   # optional: the number a job's flag asks to report
```

Each measure or query that applies the note declares `methods: [<name>]`; its asset definition page then prints one line
naming the note and the reading to report (what a job finds about it, `facts.method_flags`, becomes a validity
problem; with `flag_report` its `->` says to report those columns of the call's values, so keep them in the measure's
`summary`), and `hic describe <name> --detail` lists who applies
it. `hic list` lists every note in its last group, and `hic describe <note>` gives its `report`. Keep a note well under a page; no dataset names, question ids or conclusions.

## Keywords and the brief page

An agent finds an asset in three steps: `hic list` (every query and measure, one line each, grouped by analysis
keyword), `hic describe <names>` (the brief entry: what tells a few candidates apart) and `hic describe <name> --detail` (the rest
of the definition page, read before the call).
Nothing is searched or ranked, so an asset is found by its `title` in the list and chosen by its brief entry:

```yaml
keywords: [<main>, <second>]        # one or two keys of keywords.yaml; listed under both
question: <one sentence>            # the scientific question it answers and how it differs from its neighbours
not_for: <one sentence>             # what it does not answer, and which asset does
```

- `keywords.yaml` holds the keyword table (`<id>: <title>`), one entry per kind of analysis this set has; `hic list`
  prints the groups in its order. Add a keyword only for an analysis no keyword covers.
- `title` is the line `hic list` prints: the quantity in the field's words, with the tool where it is the usual name.
- `question` names the question in the field's words, against the neighbouring assets; no package names, input
  formats or implementation (they stay in `says`). `answers` is a query's list of example questions (the full page)
  and is not this field.
- `not_for` names the nearest thing a reader might expect from it and the asset that does that, and a fork that
  changes which asset to choose (two assets that can order samples differently, a reading of another question). A
  fork inside one job (a reading beside the main one, a parameter's decision) is on the full page, not here.
- When a neighbouring standard analysis has no asset, `not_for` says it is not in the library and names the standard
  tool in a registered image (`other loop callers (Mustache, Chromosight) are not in the library: custardpy.3.6.1.sif`).
  Write only what you know the image holds.
- The brief entry of a query adds the measures it runs, taken from the measure names its `steps:` list writes; name
  each step by its measure (`checks/check_keywords.py` checks that every measure the query code calls is named).
- Every query and measure has `keywords`, `question` and `not_for` (`checks/check_keywords.py`).
