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
    `{name: path}` as given. hicrun takes a dict only for an input whose description gives a `{name: ...}` form (or
    starts with `named files`); any other input given a dict is refused at the call, saying what the input takes. A
    per-sample result as an entry of a dict is one sample's table (a result of several samples there is refused).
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
    result as `halves=`), or, when the input takes results of several measures and only some give it in another
    table, by the measure that produced the result: `{<input>: {<producing measure>: <output table>}}`
    (site_track_profile reads the `track` table of a dihmm_domains result as `tracks=`, the first table of any other).
    Only that file is bound into the job, and a result that has no such table is refused at the call. A measure that
    hands several outputs of the same shape to others (one site set per cutoff) writes them as the call's files
    (`write_result(files=...)`, for example `sites_at/fold<c>.tsv`) and says in its parameter text which to pass.
  - an output that declares `label_column: <column>` (loop_calls: `selected_on`) is handed on with the sample's label
    in that column: hicrun writes a copy named by its content with the column added, unless the table already holds
    it (a pooled map's calls name its members). A group measure that reads `maps` and is given such a per-sample
    result reads one sample's table on every map; given several, the call is refused, naming how to unite them (the
    output's `united_by`: `reference_loops (calls= this result)`).
  - a genome input may be a UCSC `.2bit` or a FASTA with its `.fai`; the job reads the file in place.
- `facts`: what a reader must know to trust the numbers, for example dropped regions, weights, axis choices or
  tool versions. `notes`: the same facts as short sentences. They appear under "Facts to read" on the measure card
  (merged across samples when only numbers and sample names differ); the call result shows only `on_these_data` and
  what becomes a problem.
- `facts.on_these_data` (a sentence or a list): a criterion the job computes on its own data about which reading fits
  it or whether two readings agree (the facts that settle a decision point here: a diagnostic, a share, a size). The
  call result prints it as an `on these data` row right under the main reading. Write it in the same form in every job, so
  the maps' sentences that differ only in their numbers merge into one line with each number as its range.
- `facts.chroms`: a measure that makes objects (loops, domains, boundaries, sites) records the chromosomes its job read
  as a list of names. A measure that joins its objects with another call's reads it (`joined_inputs`, below); without
  it the objects count as covering every chromosome. (`facts.chromosomes` is read where `chroms` is missing, for
  results written before; no check enforces either.)
- An object table that later readings may read on the maps that chose it writes a `selected_on` column: per object the
  labels of the maps it was selected on (called, classed, ranked by a change), `;`-joined; `<label>:low` where it was
  chosen on the low side, `<label>_half1@<split>` / `_half2@<split>` for a half of a map (`map_halves`; the split names the draw), `<label>~<share>` for a map
  drawn before the selection; empty for an independent source; `unknown` where the source does not say (a table
  with no such column is unknown). `recipes/_selection.py` parses, joins and reads it against the maps a reading
  reads, and writes the reading's gate (`attach`).
- Write tables as TSV with a header. A per-sample summary table has one row, and its columns are listed under
  `summary.columns`. hicrun merges those columns into `values.tsv` (one row per sample) for `compare`.
- No verdict words in tables or notes (no "significant", "changed", "stronger"). Comparisons belong to
  `hicrun.compare`: it tests over independent units, uses the registry's strata and pairs, and gives each p with its
  floor. A measure gives values per sample, or per group when the definition is a group quantity.
- Fail loudly. If a step cannot give a correct number, raise with the reason and what would fix it. Never return a
  silently partial result. A region the tool cannot use (for example an arm without GC) is skipped and listed in the
  facts.
- Shared helpers: `_hic.py` and `_stats.py` serve every family; change them only with the maintainers. A family's
  helpers go in `_<family>.py`. `_stats.block_interval` is the set's one block sampler: the percentile interval of a
  statistic of per-block sums, chromosomes resampled as blocks (1000 draws, seed 0, 95 %; `strata=` draws within
  each stratum; no interval under three blocks with loci). `share_columns` and `difference_columns` put a share and
  a difference of two shares in that form. Write no other sampler. `_hic.read_job` gives every map of a job the
  chromosome names of the first (`1` and `chr1` are one chromosome; a map that shares none is refused), so a recipe
  takes maps by name without matching names itself. A reading that sums several chromosomes into one number gives the
  autosomes and X a row each where X is read (`_hic.chromosome_parts`, a `parts.tsv`), with each map's X dosage as a
  fact.
- Images: a recipe runs in the image its definition names (Images, below). Not every registered image holds cooler (`macs3-3.0.4`
  holds MACS3 and pyBigWig); a recipe there imports only helpers that load without cooler (`_hic`, `_tracks`).

## Definition fields

```yaml
name: <measure>
title: <plain title>
says: <what it computes, in one paragraph: the quantity, the unit, the direction of the scale>
read_first: [<at most two cautions an analyst must know before using the numbers>]
robust: <which reading does not move with what>   # older measures; readings replaces it (Decisions below)
readings:                         # optional: the main reading and the readings beside it (Decisions below)
  change: true                    # optional: the readings are signed changes (read against 0)
  main: {column: <col>, table: <output>, where: {<col>: <value>}, answers: <what it answers>}
  also: [{column: <col>, answers: <the other comparison it answers>}]    # the main reading of another comparison the call makes
  beside: [{column: <col>, table: <output>, answers: <what it answers>, differs_by: <the choice it differs by>}]
  across: [{table: <output>, column: <col>, by: <col of the choice's value>, param: <parameter> | at: <value>, answers: <what it answers>}]
  # optional on any reading (Readings beside each other, below): of: <column> | {column: <col>, where: {...}},
  # neutral: <value>, basis: [<columns of the row printed beside the value>], absent: <text>, why_empty: <col>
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
outputs: {<table>: {file: ..., columns: {...}, id_columns: [...], side_by_side: {key: <id>, sample_labels: <field>}, label_column: <col>, united_by: <text>}}   # id_columns optional: the columns that name a row (other text columns are facts of it); label_column, united_by: Recipe protocol
input_tables: {<input>: <output table> | {<producing measure>: <output table>}}   # optional: the table of a given result an input reads (default its first)
companion_tables: {<optional input>: {from: <input>, table: <output table>}}
beside_input:                    # optional: a second reading on another input (below)
  input: <input>
  params: [<own parameters>]
  inherit: [<source parameters>]
  inputs: [<shared file inputs>]  # optional
  when: {<param>: <value>}        # optional
  sources:
    <source measure>: {measure: <companion measure>, column: <new column>, given_answers: <question>, answers: <other question>}
compare: {reference_spread: <text>, row_keys: <text>}  # optional explanations
resolution_scope: per_bin        # per_bin (default) or aggregate
summary: {table: <table>, columns: [...]}   # per-sample values merged into values.tsv (or null)
pools: <summary column>           # optional: the count of windows (loops, sites) each value averages (Readings, below)
pooled_by: <parameter>            # optional: the parameter that pools each condition's maps into one job (not pools:)
made_by: {<input>: {measure: <measure>, params: [<parameters>] | all, when: {<param>: <value>}, each: {<param>: <list param>}}}   # optional: an input hicrun makes when it is not given
inputs_when: {<input>: {<param>: <value>}}   # optional: an input bound only under these parameter values
equal_depth_branch: as_given      # optional: a result of this measure is read as it is in another measure's equal-depth branch
joined_inputs: [<input>, <input>]   # optional: inputs whose objects are joined on the chromosomes every one covers
cost: {cores: N, minutes_per_sample_100kb: M, minutes_range_100kb: [P10, P90]}   # M: median minutes of a recorded job at 100 kb (other resolutions scale by sqrt(100 kb / res)); the range: their 10th-90th percentile
parameters:
  <name>:
    default: <value>
    type: int | float | str | list | bool
    layers: {min: <bp>, max: <bp>}  # optional shared layers for a list used by made_by.*.each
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
  reading: <what depth changes in this reading>  # optional on undrawn pile-ups
  why_off: <when draws is 0: why full depth is the default>
  check: {ratio: <x>, facts: {<fact>: <value>}, source: <the calibration>}   # when draws is 0: from which depth ratio of the compared maps a full-depth reading moves with depth; at or over it the Choices line says the data decide
p_counts: {<p or q column>: <what it counts: units, bins, genes, regions, circular shifts>}   # when not units
depth_line: false                 # optional: no Depth line and no resolution problem: values that neither depth nor a bin's contacts change (map_depth, map_draw themselves; library_batches: shares of all contacts)
balanced_trans: [<parameter condition>, ...]   # optional: true, or the calls (one condition holding is enough) that read trans contacts with the map's balancing weights
inputs_at: {<input>: {<input param>: <own param>}}   # optional: the measure owns that setting of a given result; beside: <own param> also makes it at that value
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
for another is a decision point (Decisions below), not a sentence. `tests/definitions/check_param_guidance.py` fails on a parameter without a level and on a
declared value without text.

A new or changed measure is compared with a reference computed directly by the standard tool on the same inputs.
The maintainers record where each reference run lives, outside the set; `reference:` names the tool and version it
was compared with. hicrun does not read `reference:`. Write no path to a reference run in a measure.

### Row identity and comparison

An output table's `id_columns` identify a row within a sample. Give each key a value and keep keys stable across
samples and depth draws. Compare reads a measure result from the selected reading's declared table and aligns the
main and beside values on their shared row keys, carrying the caller's filter to columns the reading can use.
An `also` reading can be selected with `value=` or named by a beside reading's `of:`. Its table and row keys govern
that comparison just as they do for a main reading.

The page groups condition ranges by those identifiers, including numeric ones (for example, a varying
`set` or `site_set`). Without them it uses text columns that distinguish rows within a sample.
`readings.across[].value_notes` maps choice values to short explanations. Compare also reads a group table
with one row per `sample` and choice (e.g. loop strength by caller set). The main row says whether direction
agrees or depends on the choice. `compare.row_keys` explains a multi-key page. `compare.reference_spread`
explains the baseline spread. Both are text only. The same validity rule applies to every measure when the
absolute change in every stratum is at most that spread. In `chromosomes.tsv`, `in_block` is 1 for members,
0 for nonmembers and blank without a block. `block_members.tsv` uses booleans.

`outputs.<table>.side_by_side` can pivot a reading on one of that table's `id_columns`. Set `key` to that column.
Each value of the key becomes a heading and the remaining keys identify rows. The optional `sample_labels` names a
registered per-sample mapping from key values to labels appended in the cells. For example,
`{key: homolog, sample_labels: x_haplotype_activity}` uses contig headings and can show each sample's Xi or Xa labels.

A main ratio can declare additive chromosome blocks for delete-one-chromosome sensitivity in compare. Declare
the block output table, one or two chromosome columns in `keys` and either one additive sum or a pair of columns
`[sum, count]` for each of `numerator` and `denominator`. For a ratio of means, supply both sums and both counts.
Include the main table's row key fields in each block and use the same support as the main ratio. With two
chromosome columns, a cis block can use the same chromosome in both. For example

```yaml
readings:
  main:
    column: enrichment
    table: enrichment
    by_chromosome:
      table: by_chromosome
      keys: [chrom1, chrom2]
      numerator: [within_sum_oe, within_n_pixels]
      denominator: [outside_sum_oe, outside_n_pixels]
```

Runtime conventions (hicrun, not the recipe):
- `resolution` may default to `finest` (finest shared layer, `finest.min`), `coarsest`, or `nearest` with
  `nearest: {target: <bp>}` (the shared layer nearest the target); the call result's Choices state what it resolved to.
- Every measure that reads maps gets a `Depth` line on its measure
  card (map_depth: total and cis contacts, map resolution, depth ratio) and `cis_contacts` in values.tsv; do not count contacts in the recipe for that.
- `depth_sensitive` with `draws: 1` makes hicrun redo the measure on maps drawn to the lowest cis contacts
  (map_draw) when the compared depths differ, and add `<column>_equal_depth` beside the summary columns. A row pairs
  with its drawn counterpart on its registry fields and settings and on the text columns the drawn rows share: a text
  summary column that moves with depth (a count in a sentence) does not keep rows apart. A recipe that wants the same
  draw inside one job can call `_maps.equal_depth_maps`.
  On an undrawn call, `depth_sensitive.reading` explains the printed cis range and ratio beside the
  `depth_draws=1` option. This needs no cutoff. Use `check` only with a calibration.
- `companion_tables` fills an omitted optional input of a group measure from a supplied group result when
  the table exists. For example, `loop_recovery` gets `by_set` from `values`. A path supplies only its own table.
- `beside_input` pairs a per-sample measure's main summary column with a second full-depth reading on a
  direct call across conditions. Give a result as `input`. Each entry in the nonempty `sources` mapping names
  a source measure and an alternative measure, a new column and the questions answered by each input.
  The outer `when` tests this call's parameters, a source's `when` tests its own. A source with `series: true`
  requires two distinct registered times in place of two conditions. The companion takes `inherit` settings
  and shared file `inputs` from the source and `params` from this call. The catalog checks the links and
  parameter names. For example, `compartment_strength` adds `strength_pooled` beside own E1 in a time
  series, or `strength_own` beside a supplied baseline. Queries arrange their own steps. The detail page
  gives historical cost. The card records elapsed minutes for making and reading the companion together
  only when a companion job ran.
- `inputs_at` makes hicrun redo a given result whose setting differs from the measure's own (for example insulation
  tracks at another window), as the same jobs of the same measure, so they are cached and shared; the call
  result says what was made again and how to compare at the given setting. The recipe still checks tables given as paths.
  An entry that names `beside: <param>` also makes the input at that parameter's value (0, or the main value, makes
  none), made again on the equal-depth draws too, and hands it to the recipe as `<input>_beside`; the recipe writes a
  `by_<param>` table and declares an across reading along it.
- `made_by` names an input hicrun makes when the call does not give it: `measure` run on the call's samples with the
  parameters `params` lists, taken from this call (`all`: every parameter the call was given), as ordinary jobs of
  that measure, so every call that makes the same input reuses them (reference_loops: `calls` made by loop_calls with
  `pool`, `caller`, `resolution`, `dots_resolutions` and `chroms`). `when: {<param>: <value>}` makes it only under
  those values. `each: {<param>: <list param>}` (one key) makes it once per value of the list, as a named dict
  `{<value>: <table>}` read by the job of the same sample or condition (loop_calls with dots: one call per layer of
  `dots_resolutions`, the input `layers`); with one value nothing is made. An input made with `each` is made on the
  call's own maps, drawn ones included; any other is made once at full depth and read on the drawn maps too. Given,
  the input is read as it is: the parameters that would make it are not read (no Choices line), and changing one is
  refused. The measure card names what was made; the problems of a made input are printed in full on the call's page,
  since the agent has not seen that call's own page.
- `pooled_by: <parameter>` (a per-sample measure; loop_calls `pool`): when the parameter is not `none`, hicrun runs
  one job per condition, labelled by it, that reads the condition's maps as `maps` (`[{label, path, group}]`); with
  `equal_depth` the conditions deeper than the shallowest get `draw_cis` (the shallowest's cis contacts) in their
  parameters. A condition of one map not drawn runs that sample's own job (the cache of a per-sample call, labelled by
  the sample). No equal-depth branch runs. Not to be confused with `pools:` (Readings, below).
- `inputs_when: {<input>: {<param>: <value>}}`: the input is bound, and enters the job key, only under those values
  (loop_calls binds the sample's `.hic` with `caller: hiccups` only); given under other values it is refused.
  `cost.gpu.when` reads conditions the same way.
- `equal_depth_branch: as_given`: a result of this measure given to another measure stays as it is in that measure's
  equal-depth branch (a fixed set, made once and read at the depth it was made at), instead of being made again on
  the drawn maps. A measure that reads no map and is given nothing to make again runs no equal-depth branch: its
  Choices line says the set is read at the depth it was called at.
- `joined_inputs: [<inputs>]` (two or more): a measure that joins objects of two calls (loops at domain corners, sites
  at loop anchors) gets, in `job['input_chroms']`, the chromosomes each of those inputs' calls read
  (`{<input>: {<job>: {chroms, read}}}`, per job; from `facts.chroms`). The recipe reads the objects on the
  chromosomes every input covers (`_hic.joined_scope`, `joined_chroms`: names compared without `chr`), writes
  `facts.joined_chroms` where the inputs' ranges differ, and puts what it left out in a summary column
  `chroms_left_out` (`_hic.joined_left_out`) that the main reading names in `basis`. A table given as a path counts
  as covering every chromosome.
- `balanced_trans` names the calls that read trans contacts with the map's balancing weights (`true`, or conditions
  on the parameters as a problem's `when`: `'weight != NONE'`, `'axis == trans and weight != NONE'`). Where a map's
  genome-wide ICE did not converge, such a call gets the balance gate; any other call gets a Choices line (cis-only
  weights; cis readings unaffected). hicrun does not guess it from the definition's words: a measure that reads
  balanced trans contacts declares it, one that reads raw trans counts or a table does not.
- `registered_inputs: {<input>: {type, role, missing}}`: an input that takes a set the dataset registers for its
  assembly (a gene annotation: `type: gene_set`, `role: gene_annotation`). Left out, the input is bound to the sole
  registered match; given a registered name, that set. A problem that this input explains names it
  (`registered_input: <input>`): its `means` then says which set was used, and with several registered sets its
  action lists them with a call for one; `missing` is the action where none is registered.
- `refuse: [{when, say}]` refuses a combination of parameter values at the call, before any map is converted or any
  job runs: `when` compares parameters only (as a problem's `when`), `say` gives why and what to pass. Use it where
  every job would fail on that combination; the recipe keeps its own refusal for direct runs.
- `stratum_field` (a parameter, default `auto`): a measure that compares samples with each other gets each sample's
  stratum in its group input. hicrun resolves `auto` as compare does (cohort, batch or series, the first that splits
  the samples; `none` = no strata) and records the field it chose.
- `alignment_stats: true`: each sample's group item carries the path of its registered pipeline QC (the registry's
  `alignment_stats`, which `hic register` records from a CustardPy sample folder's `qc_report/`), as `stratum_field`
  carries the stratum. Only a measure that declares it gets it, so no other job key moves; a sample with none gets
  nothing, and the recipe says which samples had no QC (`library_batches` reads pairtools stats and CustardPy
  `mapping_stats.txt`).
- Units: group inputs carry `unit` and `unit_basis` per sample; with no unit registered each library is a unit and
  `unit_basis` says so. A recipe that tests over units writes `p_counts` (what n counts) beside its p.
- A p or q that counts bins, genes, regions or shifts is declared in `p_counts`; the measure card prints it. Where
  such a p is the only one a call can give (one comparison of two conditions, as a per-gene change), list it as a
  beside reading whose `answers` say what it compares and that it is not a test between the conditions; the call
  result then prints it there instead of raising a design problem on every call.
- Intervals and the basis of a value: the recipe computes them, the runtime prints them; the runtime judges nothing.
  Write a reading's interval as `<column>_low/_high`, `<column>_block_low/_high` or `<column>_ci_low/_high` (or with
  the column's initials: `md_block_low` for `median_difference`); in a table with one value per row, `block_low/high`,
  `ci_low/high` or `pair_min/max` (with `n_pairs`; a range over fewer than three library pairs is not printed). The
  runtime prints the first a row gives, the block interval first, in the row's third column. Every other number a
  value rests on is a column of the row the reading names in `basis: [<columns>]` (a share and its block interval, a
  permutation p and its BH q, the counts behind a share), each printed with its own interval. A test, a share, a q
  over a family, a block interval over chromosomes: compute it in the recipe (`_stats.block_interval`,
  `share_columns`, `difference_columns`), write it as a column, and name it in `basis`. A text column in `basis`
  (`chroms_left_out`) is printed as written, `<column>: <text>`, where it is not empty. Say in the reading's `answers`
  what the interval is over when it is not the obvious one (`within one map`: the chromosomes of one map, not
  replicates).
- Readings beside each other: a beside reading with `differs_by` is another way to read its base (the main reading, or
  the one its `of:` names); one with no `differs_by` answers another question. On the page the first is named
  `<column> (differs by <choice>)`; any other row is named by the first clause of its `answers` (`<column> (main:
  <clause>)` for the main reading), and compare's `not compared` row for a beside reading with no `differs_by` says
  the same clause. So write the first clause of `answers` as what the reading reads, up to its first colon, semicolon
  or full stop. Where both a reading and its base are signed, the runtime writes one fact in the row's third column,
  `opposite sign to <base>` (one row), or `opposite sign to <base> in k of N rows: <rows> (sign_differs.tsv)`. Both
  sides must be signed: `change: true` for the whole block of readings, or a `neutral` on the reading and on its base.
  A `neutral` on one side only gives no fact, so a beside reading and its base whose signs should be set against each
  other declare it on both. A row missing from either reading, with no value or exactly at its neutral value, has no
  sign. To declare two ways to answer one question, give the beside reading `fork:` with text explaining how to
  choose between them. Measure and compare pages can open the declared fork when the shared readings differ in
  direction state. The main reading on maps drawn to equal depth (`depth_sensitive`) stands
  beside the main reading the same way, `differs by depth`; it needs no beside reading of its own. Fields a reading
  may declare:
  - `neutral: <value>`: the value its sign is read against: `1` for an observed/expected ratio, `0.5` for a share of
    two. With `change: true` every reading is read against 0 unless it declares its own. A reading with neither has
    a level on its own scale and no sign fact.
  - `basis: [<columns>]`: the columns of the reading's row printed beside its value (above).
  - `against: {column, label}`: the number the value is read against, printed in the value's own sentence (`0.52 vs
    WT among themselves 0.47`): the same reading among the maps of one condition, or a floor where nothing changed. It
    is the same rule computed where nothing changed, a column of the reading's row; `{column}` in the label takes the
    row's value (`'{set_condition} among themselves'`), and an empty cell prints `<column>_why_empty`.
  - `fork: <text>`: on a beside reading with `differs_by` only, when the two are established readings of one thing
    that can disagree (two denominators of one strength, two backgrounds of one change); the text says what choosing
    between them turns on. Not for a reading that answers another question.
  - `absent: <text>`: a reading made only under some calls (a parameter given, two samples of a condition) says when
    it is made and what to give. With no value, the Result prints this text instead.
  - `why_empty: <column>`: the recipe's reason, in words, for a cell left empty (empty where the cell has a value).
    A `why_empty` column of a reading read from the summary table is listed in `summary.columns` as well: readings
    are read from values.tsv, which holds the summary columns only. Keep the row and leave the cell empty or NaN
    when nothing is found. A `<column>_why_empty` column serves only a reading that declares it; why a column of
    More is empty goes in the facts.
  - `of: {column, where}` names a reading with `where:` as a beside reading's base (`of: <column>` names one without).
  - A beside reading that is the same quantity under an estimate the data settle (one known to be biased here) carries
    no `differs_by`: it is printed for reference, and the job's `on_these_data` says why the main line is the one to
    read. Two estimates that bound one quantity (an upper and a lower bound) are not two readings: print one as the
    reading and give the bounds and what places the value between them in `on_these_data`.
  - Two readings the data cannot settle between (each map's own pixels, or the pixels every map has) are both
    beside, each saying in its `answers` the question it answers; they are not an across reading.
- A reading along the values of one choice (`readings.across`): when the same reading can be taken at several values
  of one choice (a tail width, a flank width, a distance band, a threshold), the recipe writes one table with a row
  per value (times the usual rows) and the measure declares it under `across`: `{table, column, by, param | at,
  answers}`, with `of`, `where`, `differs_by`, `neutral`, `basis` and `why_empty` as for a beside reading. `by` is the
  column that holds the value, in the parameter's own units. The table holds a row at the value the main reading
  uses: `param:` names the parameter whose value in the call it is, `at:` names the value when the choice is not a
  parameter value (a word in `by`). Keep that row identical to the main reading (the same rows, the same resampling
  seed, so the same interval). Write the values worth reading, the default among them: the call's value and a few
  around it (a width and its halvings, in whole bins), or the decade bands of distance. The page gives the reading a
  section of its own, one row per value; compare runs its design once per value, and skips an across reading with
  more than twelve values (saying so). Two methods (a statistic, a background, a weighting) stay `beside`; a different
  question is `also`.
  `direction: true` on a signed across reading (`change: true`, or its own `neutral`): the row of the reading it reads
  along says whether each row's direction holds at every value of the choice (a flank comparison at several widths).

  The rows at two values pair on every text column except `by` and the reading's `where` columns: write a flag that
  differs between values (True/False, a per-value label) as a number (0/1), or the rows of one sample at two values
  do not pair. Where the reading is signed, the rows at a value of the other sign than at the main value get the
  sign fact; write a `<column>_block_low/_high` interval per row, so the third column shows how far each value is
  from neutral (the fact itself compares bare signs).

  When the main reading's value is the call's own choice but that choice is a list (several fit ranges), name its row
  with a word (`fit: range_1`) and use `at:`; leave out a fixed row that would repeat it.
- `resolution_scope: per_bin` (default) checks local features against Rao et al. (2014) map resolution.
  Finer bins raise a resolution problem. Use `aggregate` for P(s), compartments, class sums or pile-ups.
  Both keep `depth.tsv` and the card's Depth line. `pools` names the summary column counting windows.
  An aggregate page prints that count with its column name. A per-bin problem gives the count as context.
- A list parameter used by `made_by.*.each` can declare `layers: {min: 4000, max: 28000}`. Missing defaults
  use the nearest shared layers in that range on a log scale (ties to the finer layer, duplicates removed).
  Choices names the substitution. A single layer fixes the child resolution.
- In a compartment query, `class_set` orders the applicable strength rows and selects the distance-band reading.

## Decisions

Some choices inside a measure change the conclusion. Each is settled in one of four ways, and each way has one place
on the call's page ([MEASURE-DESIGN.md](MEASURE-DESIGN.md) 3.15 says why):

- **Settled by the library**: the default with its `source`, as for every parameter. Not on the page; the definition
  page (`hic describe <name> --detail`) gives the source.
- **Settled by the library, with a reason the agent should see**: add `decision:` (one or two sentences: why this
  value, what the other value does to the numbers, when to change it) only to a parameter whose wrong value has
  changed a conclusion in a recorded analysis. The page lists it in Choices as `<param>=<value> (default, a
  decision)`; the reason is on the definition page only, not printed on every call.
- **Settled by the data**: write the rule that tells the cases apart in the definition, and give one form for one
  thing:
  - with a published rule: `default: auto` with an `auto:` block: the `rule`, its `source`, the inputs it reads
    (`needs`: data inputs or references of the measure, never a comparison result or a condition), the `fallback`
    value when a need is missing and what that means (`fallback_means`), and the `scope` (per region, per sample).
    `needs` names inputs and references only; a parameter the rule also reads (site_pair_contacts' `motif_class`
    reads `strand_column` beside `genome`) is said in the `rule`. The recipe applies the rule and writes what it
    chose as a fact: `facts.choices.<parameter> = {value: auto, rule,
    chosen: {<value>: <count>}, of: <number of objects>, unit: <what they are>, fallback: true|false, reason: <why it
    fell back, one text for every map>, table: <file listing every object>}`. The runtime renders it in Choices and
    turns a fallback into a validity problem;
  - a full-depth reading that moves with depth from some depth ratio of the compared maps on: `check: {ratio, facts,
    source}` under `depth_sensitive` (a measure; `facts` limits it to the jobs whose facts match, such as
    `{grouping: own}`), or `check: {ratio, rerun, source}` on the query's depth parameter (the query passes
    `QueryResult(depth={'ratio': <ratio>, 'what': <what the ratio compares>})`). At or over the ratio the runtime
    prints `depth_draws=0 [maps differ in depth: R×; rerun with depth_draws=1 to read at equal depth] (default, the
    data decide)` and PROBLEMS.md lists it; below it, nothing. The `source` is the calibration that put the ratio
    there;
  - where a reading on the page cannot be read as it is, or the agent is to do something: a gate, `problems:` (below);
  - where the library has already chosen by the data and the reading on the page is the one to read: an `on these
    data` fact (`facts.on_these_data`), or, in a query, a settled fork.
- **Both given**: two readings that are both defensible go side by side, from the same job when the recipe can write
  both. `readings:` names the main one (the field's usual reading, with a source) and the others, each with the
  question it answers; a beside reading that is another way to read the same thing says the choice it differs by
  (`differs_by`), and, when it reads a beside reading rather than the main one, that reading's column (`of:
  <column>`; for example the near and far bands of a pooled outside count). A reading can be a column of some rows of
  a table (`where: {reading: vs_flanks}`, `'vs *'` matches a prefix). `compare` runs the same design on the compared
  reading's other ways to read it. `readings:` replaces the `robust` line.
- **A condition on this call's own counts** (a gate): `problems:` with `when` on summary columns, the `object`, what
  it `means` and the `action`, which names only a registered parameter value, a column or a call. Besides summary
  columns, `when` can read `units_per_condition` (the units of the row's condition in this call) and compare a
  parameter with a value it accepts (`grouping == own and units_per_condition <= 1`). A threshold in `when` needs a
  source (`when_source:` says where its numbers come from, or that none does); without one, give the count (`> 0`)
  or no condition, and say it in the reading's `answers`. The `kind` is `validity`, `left out` or `design`. The page
  prints a gate's `means` whole: keep it to the claim and what it leaves out (the rationale goes in the recipe's
  comment, the columns in the action and `facts`). One unit a condition needs no gate of its own: the runtime raises
  it from the registered design on every call over two or more conditions. The facts
  to judge a problem by (how large a lead, how many left out) go in its `facts: [<summary columns>]`, printed with the
  problem and this call's values on the rows where it holds; they are not readings.
- **A query gives records.** A query's run returns `hic.QueryResult(name, folder, results, gates=[...],
  readings=[...], forks=[...], design=, subject=, columns=, more=, detail=)`, and the runtime writes the page
  (RESULT.md), REPORT.md and steps.tsv from them (`docs/interaction-design.md` in the core repository). It writes no
  text of its own beside them. A query that runs a step on a part of its design (one map pair) declares the step
  gates its own design replaces, `replaces=[{'kind', 'object', 'items'}]`: the runtime does not carry those to the
  query page, and the step's page keeps them. Declare only gates the query's own tests answer (`one unit a condition`
  where the query tests two units a side or more). A query checks its condition names with `ds.check_conditions('<query>',
  reference=..., condition=...)` (the refusal lists every condition with its samples), reads a comparison's row for a
  condition with `hicrun.result.compared_row(comparison, condition)` (the primary row; with none, the first row's
  effect with its p columns left out, so a p and a direction come from a primary row only), and reads a step's
  weights and depth lines from `result.weights_line` and `result.depth_line`. Three kinds of record:
  - `hic.gate(kind, object, text, means, action, n=, of=, unit=, items=, facts=, table=)`: a problem of a hard kind
    that only the query sees (its steps' results set against each other, as two halves of one map); the steps' own
    gates are added by the runtime;
  - `hic.reading(label, value, basis, section=, key=, note=, table=, conclusion=)`: one row of a section's table; its
    `conclusion` is what the row says (a direction, presence, an order), taken from the recipe's columns (an interval
    that leaves out the neutral value, a test the recipe made), empty where the evidence does not settle it;
  - `hic.fork(by, readings=[<keys>], choose_by=, status=, chosen=, why=)`: readings declared as ways to read one
    thing. Open (the default), the page writes it as F<k> only when every reading it names has a conclusion and they
    differ; otherwise the readings stand side by side. Settled (`status='settled'`, `chosen`, `why` with its numbers)
    where this call's data choose one way. Leave the key at its default (`fork:<by>`) and give each fork of a call its
    own `by`.

  A measure declares the same in YAML (readings, `problems:`); a query in records; both land on the same page. The
  form has one boundary: two readings of one thing from two measures can stand side by side only on a query's page,
  since a measure's page holds its own readings. A query names its readings per section of its page
  (`readings_by_section: {<section>: {main, beside, also}}`, each reading with `step:` naming the result that holds
  the table, `values` = its per-sample table, and `also:` for a paired column); `hic describe` prints them. The
  section names of the page are `SECTIONS = (...)` and the query's compared per-sample columns `METRICS = (...)`, in
  the query code or a shared `queries/_<family>.py` it loads (`tests/definitions/check_decision_fields.py` reads both
  for `readings_by_section`).

`tests/definitions/check_decision_fields.py` checks that these fields point at declared columns, inputs and values,
and that a problem's action forwarded into a query's page names the measure call for a `name=` the query does not
take. Write no dataset names, question ids or published conclusions in them.

## Images

A recipe runs in the image its definition names (`image:`, a key of `images.yaml`). Use a registered image where it
holds the tools; register a new one only for a tool no image has. An entry of `images.yaml` has:

- `local`, `sha256`, `size`: the SIF file under the images root (Apptainer) and its checksum and size;
- `python`: the interpreter recipes run with; `contains`: the tools and versions it holds (only what you checked);
- `source`, where the image comes from, in one of two forms:
  - a public image: `docker: <registry>/<repo>@sha256:<manifest digest>`, with `tag` (the tag it was resolved from)
    and `size` (download bytes). Docker and Podman pull it; Apptainer converts it to `local`;
  - an image the project builds: `url` (the SIF, served for download and checked by `sha256`), `build` (the
    Dockerfile under `images/`), and for Docker and Podman `oci_url`, `oci_sha256` (the archive's SHA-256, which
    checks the download), `oci_image` (the configuration ID the engine stores after loading it, which identifies the
    image) and `oci_size` (download bytes). The archives are built for linux/amd64.

**Keys.** A job's key holds the image's registered `sha256` for every way of running the registered image: the SIF,
the pull by the pinned `docker` digest (a SIF converted from it counts as that image) and the loaded archive, under any
engine, so a job computed under Apptainer is reused under Docker. A Docker or Podman build from `build:` is keyed apart
(`build:<sha256 of the Dockerfile and the files it copies>`), because it is not the same bytes. job.json and the ledger
record the digest that ran (`image_digest`, with `image_source` and `engine`). A change of the registered content
changes the key, so its jobs are computed again (the first call that meets them says how many); a change of engine
does not.

**A lighter image that gives the same results.** `custardpy-slim-3.6.1` (1.42 GB SIF; `custardpy-3.6.1` is a 27.6 GB
download, 20.7 GB as a SIF) is built by its Dockerfile from that image pinned by digest,
`docker.io/rnakato/custardpy@sha256:67ad649d…`: it copies the installed packages the recipes use and their
dependencies, so the versions and compiled builds are the same. The measures still name `custardpy-3.6.1`, the
configuration the evaluation ran. The slim entry declares one list, `same_results_as: {image: custardpy-3.6.1,
measures: [...]}` (`compare` names the runtime's compare step), read in two places: with the runtime setting
`prefer_light_images` on (CONFIG.md), a job of a listed measure runs in the slim image, keyed by the slim image's own
`sha256`; and a replay (`hic export`'s `reproduce.sh`) with that setting on may run a recorded `custardpy-3.6.1` job of
a listed measure there. Off, every job runs in the image its measure names.

A measure joins the list only when its outputs are shown equal in content in both images. Run its rows in each image
with `tests/replay.py <tests dir> <work dir> <row id> ...` (the outputs stay in the work dir) and compare what the two
runs wrote: tables byte for byte, Cooler files by their content digest (their HDF5 metadata may differ), facts and JSON
apart from timing fields. Both arms of `scripts/test/integration.sh <images> <core> --references` must pass: as is
(each measure's own image) and with `HICRUN_PREFER_LIGHT_IMAGES=1` (the substitute). Say where the evidence is in a
comment on the entry. A measure not shown equal is not listed and keeps its image (`loop_calls`: its CUDA HiCCUPS
needs nvcc, which the slim image leaves out).

## Tests

A measure is tested by rows of `tests/cases.yaml`: one row per recipe call on a small input under `tests/data/<group>/`,
with its outputs archived under `tests/expected/<id>/`. A measure's row also archives `records.json`: the gates and
readings its definition hands over on those outputs (kind, object, items; per reading its role, columns, `differs_by`,
base, `basis` and the sign fact). To add or change a measure:

1. add its small input under `tests/data/<group>/` and a row (`measure`, the parameters that differ from the
   defaults, the inputs; `raises: <Exception>` for a refusal);
2. compare the recipe's outputs with the standard tool (or a hand computation), keeping the script under
   `tests/references/`;
3. once the reference passes, write the outputs with `scripts/test/integration.sh <images> <core> --record --row
   '<id>'`;
4. last, write the group's line in `tests/references/RECORD.tsv`: it holds the hash of the archived outputs, so
   outputs recorded again without the reference run again turn `test_expected_as_referenced` red.

A change to a definition that moves a gate or a reading changes `records.json`: write the row again with `--record
--row <id>` and say why in the commit message. Run what a change touched by name: `-k '<group or script>'` selects
groups of rows and the scripts of `tests/scripts/` (checks that cannot be rows: queries on stubbed steps, helpers),
`--row <id>` one row. The definition checks (`tests/definitions/`) run on the host. The whole set
(`scripts/test/integration.sh <images> <core>`) is the integration test, run before an evaluation run is launched
and, with `--references` (every reference script of `tests/references/` run again), before a release.

## Figures

A figure draws from the tables a call's jobs wrote. `figures/<name>.yaml` gives `title`, `measure` (one name, or a list when any of them gives the tables, with
`reads: {measure: [files]}`), `look_for` (what to look for in it), `parameters` (each with `level` and `source`, as a
measure's) and, for a figure that draws other measures' tables under its own, `tracks: {measure: {file, column,
label}}`. `figures/<name>.py` defines `draw(jobs, params, plt, read)` (and takes `tracks=` when the definition has
tracks). By default `track_scope: call` uses this call's tracks. `track_scope: session` also finds tracks from
other calls in the same session. Match the dataset and plotted samples. `track_match: [resolution, window]`
requires equality for each setting present on both jobs (boundary profiles). Region panels allow another
E1 grid. Explicit track calls take precedence for their measures. Numbered captions name the sources and
identify samples when lines come from different calls. Standalone folders have only job metadata and paths.
Colour by the registry's conditions
(`job.conditions`). While a figure loads, its folder, `recipes/` and `rules/` are on the path. `figures/_figure.py` gives what
figures share (`number`, `condition_colours`, `DASHES`), and `figures/_mapplot.py` draws shared map panels. `reports/default.yaml` orders the figures a session report draws; the report takes one of each
before a second of any. `tests/definitions/check_figures.py` checks each definition against its measures' outputs and
draws it from a synthetic table set: a new figure needs a fixture there.

Keep plot settings out of recipe inputs. Mark a measure parameter `render_only: true` only if changing it
cannot change a computed value. Use `from_job: shape` on the figure parameter to inherit that setting.
`when` and `unless` select automatic drawings. Set `per_job: true` to draw each job separately and
`job_file: figure` to expose that image through the returned job's `files` mapping.
Save the coordinates and labels needed for a redraw alongside the table. For measures with both depths,
`primary_depth: equal_depth` selects the drawn tables for the main reading and figures. The default is
`full_depth`. Keep each draw separate and use the same rules for the page and its figures.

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
  each step by its measure (`tests/definitions/check_keywords.py` checks that every measure the query code calls is named).
- Every query and measure has `keywords`, `question` and `not_for` (`tests/definitions/check_keywords.py`).
