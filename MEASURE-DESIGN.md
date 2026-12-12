---
title: How the set designs its measures
status: current
source: "AUTHORING.md; parameters.yaml; keywords.yaml; methods/; measures/*.yaml; queries/; tests/; hicrun (USAGE.md, api.py, page.py, result.py, run.py, describe.py, catalog.py)"
---

# How the set designs its measures

This is for someone about to write a measure for the set, or reviewing one, who wants to know why a measure
looks the way it does. It is not a field reference: [AUTHORING.md](AUTHORING.md) lists the fields and the recipe
protocol. Here we explain the reasoning behind them. For each rule we give a real example from the set, the goal
it serves, how (or whether) it is enforced, and what it has measurably bought. Where the evidence is thin, we say so.

## 1. Why measures exist

A strong coding agent can write any Hi-C analysis itself. It knows cooler and cooltools, it has read the papers, and
it rarely makes an arithmetic mistake. Recorded runs show what goes wrong anyway.

**It decides the same cross-cutting choices again on every run.** Which resolution? Should depths be matched? Which
insulation window? Which null for a gene-level association? Each run makes these choices from scratch, and each
choice is plausible. On one development question, six runs of the same agent all called the library's
expression-by-switch measure and then wrote 260–310 lines each to rebuild its classes and add a spatial test. Every run built a different
one: sign flips, a chromosome bootstrap, a block test, a permutation, a model with clustered errors. The effect sizes
agreed. The uncertainty around them did not, and so neither did the weaker conclusions.

**Its own code is large, and most of it is statistics.** In 53 recorded runs with the library available, the agent
still wrote about 33,000 lines of its own scripts, about 620 per run. The largest category, about 10,300 lines in 40
of the 53 runs, was resampling and test code built on top of library tables. The library had given the effect and a
p over genes or bins. Its own card said that p was optimistic. Each run then added a spatial test of its own.

**What is not settled is not reproducible.** Where the library owned the whole reading, including its null, the runs
reproduced exactly. On one question the test was the same cached job, with the same hash, in every run. On another,
the judged reproducibility was 5 of 5 against 1 for the coding agent working alone. Where a reading was left to the
agent, the method moved between runs, and small effects moved with it.

A measure exists to take those choices off the agent and settle them once. The design rules below serve five goals:

1. **Correct by the field's standard.** The number is what the field's standard tool computes, with the field's
   default settings, and it has been compared with a direct run of that tool.
2. **Reproducible across runs.** The same question gives the same intermediate numbers, by the same method, every
   time.
3. **Less own code for settled things.** The agent's code should be glue and interpretation, not re-implementations
   of standard statistics. This does not mean less code overall. On the development questions, runs with the
   library wrote about 73% as many lines as runs without it. The library changed what the code does more than how
   much there is.
4. **Settled once, reusable as an asset.** A decision made with its source is written down in one place and reused by
   every analysis that needs it.
5. **General.** Nothing in a measure is fitted to an evaluation question: no dataset names, no expected answers, no
   thresholds tuned to one result.

## 2. Where a measure sits

The set has three layers, and two kinds of shared text that sit beside them.

- **Computing capability: recipes and images.** A recipe (`recipes/*.py`) is a short program that calls the standard
  tool. It runs in one registered image (`images.yaml`, each image with its sha256). The recipe protocol is simple:
  read the job, call the tool, write tables, facts and notes.
- **Measure definition: `measures/*.yaml`.** One defined quantity. It states its inputs, outputs and parameters, its
  cautions, its sources, and its reference run. The YAML is the single place where the meaning of the measure lives.
  The recipe implements it and `hic describe` prints it as the asset definition page; the measure card only names it.
- **Scientific question: verified queries, `queries/*.yaml` + `.py`.** A query composes measures in plain Python for
  one type of request, for example "how do TAD boundaries differ between two conditions". It writes a `REPORT.md`
  that says what to report.
- **Method notes, `methods/*.yaml`.** A decision that applies across measures, settled once with its reason. Section
  3.13 covers them.
- **Analysis keywords, `keywords.yaml`.** The kinds of analysis the set has, by which `hic list` groups every query
  and measure, so that an agent planning a TAD question sees every asset of it, not only the one its words happened
  to match. Section 3.14 covers them.

The rule that separates the layers: **measures stay general and only lay out the choices; a query is an analysis and
may be decisive about what to run and which reading leads.**

A measure is reused by many questions, so it must not prefer one. `boundary_consensus_retention` computes the
insulation consensus, any other caller's row beside it, a circular-shift null and a held-out check. It does not say
which one is the answer. `boundary_comparison`, the query, does decide. It picks one bin layer for every step
("nearest 40 kb among the layers every sample stores, the finer on a tie"). It runs TADCompare by default because
that is the field's change-class reading. Its page gives, for each section, the main reading and the readings beside
it, with the qualifiers beside them, as records (gates, readings, and the forks it declares, open where their
conclusions differ or settled by the data). A query may be decisive because it serves one request type, and its
choices are visible and sourced on its own page. The runtime judges nothing: it prints the numbers the recipes
computed, and a direction, an order or a presence on a page is the asset's.

## 3. The design rules

### 3.1 One name, one meaning; one field, one job

**The rule.** A parameter name means the same thing in every measure, and its shared meaning is written once, in
`parameters.yaml`. A field does one job. Two results that cannot be compared directly, because they come from another
algorithm, another anchor set or another depth rule, are two measures, not one measure with a switch.

**Example.** `weight` is used by most measures that read maps. Its meaning and the text for each value are written
once:

```yaml
weight:
  says: 'a bins column of the map; read every compared map with the same one (values balanced differently are not comparable)'
  alternatives:
    weight: 'the stored ICE weights (cooler balance; Imakaev et al. 2012)'
    NONE: 'the stored pixel values as they are: for a map whose stored values the authors already normalized ...'
```

A measure writes its own text only where the meaning differs. The same rule decided a field name. A query already had
`answers` (a list of example questions, on its full page). So the one-sentence field saying which scientific
question an asset answers is named `question`, not a second `answers`. The domain callers are separate measures
(`insulation_track`, `dihmm_domains`, `arrowhead_domains`) because their calls are not interchangeable. The boundary
comparison takes another caller's calls as an input and prints them as their own row.

**Goal served.** Reproducibility and reuse. When a word means one thing, a result labelled with it can be compared
with another result labelled the same way. The agent learns a name once.

**Enforcement.** `tests/definitions/check_param_guidance.py` fails on a name in `parameters.yaml` that no measure uses, on
unknown fields in a parameter entry, and on unknown fields in a shared entry. "Another algorithm is another measure"
is a review rule and has no check.

### 3.2 The measure owns its input settings

**The rule.** A setting that changes what is measured belongs to the measure, even when it is a setting of an input:
resolution, depth matching, normalization, window. If the agent passes in an input made with another setting, the
runtime makes it again at the measure's own setting.

**Example.** The boundary comparison measures read domain-scale boundaries at a 500 kb window (Crane et al. 2015), and
`boundary_insulation_change` reads sub-domain insulation at `window_beside` (200 kb) beside it. They declare that they
own the window of the tracks they read:

```yaml
inputs_at: {tracks: {window: {param: window, beside: window_beside}}}   # tracks given at another window are made again at this measure's window; tracks_beside: the same at window_beside
```

If the agent passes 200 kb tracks, hicrun reruns `insulation_track` at 500 kb as ordinary jobs of that measure (the
track recipe puts the window on its bin grid). The jobs are cached and shared, and the call result says what was made again. Resolution works
the same way through `finest`, `coarsest` or `nearest: {target: ...}`, and the card says what the default resolved to.
Depth is owned through `depth_sensitive` (section 3.8).

**Goal served.** Correctness and reproducibility. Before this rule, a boundary count could silently follow whatever
window the agent had used for the tracks, so two runs answering the same question counted different things.

**Enforcement.** The runtime enforces it (`hicrun.api._inputs_at`). The recipe still checks tables given as paths.
Six measures declare `inputs_at` today.

### 3.3 Every parameter has a level and a source, a default only where it is settled, and each value says when to use it

**The rule.** Each parameter carries:

- a `level`:
  - `locked`: part of what is measured; changing it makes another measure;
  - `convention`: has an outside source; changeable with a reason;
  - `question`: the caller chooses it for the question;
- a `source`: a paper, a tool default with its version, or a stated library reason;
- a default;
- for every other accepted value, one sentence saying when to use it and what the wrong choice does to the numbers.

**Example.** From `expression_by_compartment`:

```yaml
  mode: {default: by_compartment, choices: [by_compartment], level: locked, source: this measure}
  classes:
    default: sign
    level: convention
    source: 'A = E1 > 0, B = E1 < 0 (Lieberman-Aiden et al. 2009)'
    alternatives: {labels: 'the labels of a class partition in track_column (for instance subcompartment_states), each against all other labelled genes: when the classes are more than A and B'}
  value_column: {default: value, type: str, level: question, source: "the column of the values table ... TPM, RPKM, log2FoldChange ..."}
  permutations: {default: 1000, type: int, level: convention, source: 'library: 1,000 circular shifts and 1,000 block resamples, ... (regioneR permTest ntimes default is 100); p_perm floor 2/1001'}
```

The last line shows what an honest source looks like when there is no paper: it says "library:", gives the reason,
and names the nearest tool default it differs from. Across the set there are about 366 convention-level, 213
question-level and 63 locked parameter entries.

`hic describe` prints the question-level parameters first, each with its source and the text of every value. An
agent may change any convention. The card then says "changed from default X", and the ledger records the change.

**Goal served.** Correctness: every default can be traced to a source. Reproducibility: a changed parameter is
recorded, not silent. Less doubt: the agent does not have to guess whether a default is a convention or an accident.

**Enforcement.** `tests/definitions/check_param_guidance.py` fails on a parameter with no level and on an accepted value with no
text. It also fails on unknown fields, because an unquoted comma in YAML can cut a source short. Whether a source is
a real source is checked by review, not by the check.

### 3.4 The reference implementation is the standard tool, checked against a direct run

**The rule.** A recipe calls the standard tool, or the lab's published script, inside one registered image. Every new
or changed measure is compared with a reference computed directly by that tool. The reference stores the command,
the image digest, the input hashes, the parameters and the output hashes. The maintainers keep it outside the set,
and the measure names the tool and version under `reference:`.

**Example.** Most measures call cooltools or cooler in `custardpy-3.6.1`. TADCompare runs in its own Bioconductor
image. The position-preserving permutation of section 3.13 is the instructive case. The field's tool for it is
regioneR, but calling regioneR per request took 650–1,820 s per case for 5 × 1,000 draws, against 5–7 s for the whole
recipe. So the permutation is written in Python, and regioneR (`circularRandomizeRegions`, run in its own image) is
the reference:

- observed effects agree to 1e-9;
- every Monte Carlo number agrees within its sampling error.

For TADCompare, the parallel recipe was checked against a direct run of TADCompare 1.20.0. Positions, classes and
labels were identical, and scores agreed within 1.7e-4.

**Goal served.** Correctness by the field's standard, and general use: anyone can rerun the reference with the
standard tool.

**Enforcement.** Partly. 50 of the 81 measures name in `reference:` the tool they were compared with. The reference
runs are kept by the maintainers, outside the set. hicrun does not read `reference:`, and nothing reruns them
automatically on every change. The set's tests (`scripts/test/integration.sh`) run each recipe on small inputs in its
registered image and compare its outputs with outputs archived when they were checked against the standard tool or a
hand computation (`tests/references/`). They guard a recipe against change; they are not reference comparisons on
real data.

### 3.5 Several tools for one analysis

**The rule.** When several tools compute the same quantity and agree within tolerance, the set keeps one measure and
makes the tool an option. When they disagree, the field decides. If the tools are interchangeable, the common one is
the default and the others are options. If they can give different conclusions and the data do not settle which is
right, both readings are given side by side (`readings:`), or two measures are registered and each one's `not_for` names
the other.

**Example.** Boundary calling from an insulation track has a cooltools rule and Crane's original rule. They are one
measure with a `threshold` option:

```yaml
  threshold:
    default: Li
    level: convention
    source: 'cooltools 0.7.0 insulation threshold="Li" ... Crane et al. 2015 Methods call boundaries differently (zero crossings of a delta vector 100 kb each side, boundary strength < 0.1 removed), which is threshold crane_delta. Li stays the default because the boundary strength here is the cooltools prominence of a minimum, on another scale than Crane''s delta difference, so the 0.1 cutoff does not carry over to it ...'
```

Domain callers are another matter. Insulation and DI-HMM disagree in ways that change conclusions: on real data the
two callers rank the classes of shared and specific boundaries differently. So `boundary_consensus_retention` takes
another caller's calls (`calls=`) and gives "one row per caller, side by side". The query runs both callers by default
(`callers: insulation+dihmm`), gives each caller's counts side by side and declares them as ways to read one thing:
its page opens a fork where the callers' conclusions differ. A domain caller's boundary is a region (the gap between
two domains), as Dixon et al. 2012 compared them: two such boundaries match when the gap between their regions is at
most the tolerance, counted once; an insulation call is one bin, so its matching is unchanged.

**Goal served.** Correctness where the tools agree; honesty where they do not. A count that follows the caller is
reported with its caller.

**Enforcement.** Review only.

### 3.6 Defaults follow the literature; unsourced thresholds are information; no verdict words

**The rule.** A default comes from a paper or a tool, and only where that source settles the choice for all data;
otherwise the choice is a decision point (3.15). A threshold the library chose without an outside source is
shown as information, not used to decide anything. Tables and notes carry no verdict words ("significant", "changed",
"stronger"). Comparisons between conditions belong to `hicrun.compare`, which tests over independent units.

**Example.** The boundary comparison's window cites its source down to the method section:

```yaml
  window:
    default: 500000
    level: convention
    source: 'Crane et al. 2015 Methods, "TAD Calling (Insulation Square Analysis)": a 500 kb x 500 kb square ... cworld matrix2insulation default --is 500000. ...'
```

When the measure cards' opening lines were rewritten, readings that came from library rules with no field source left the summary
rows and stayed in the tables. Examples are the block reading in `chromosome_pair_enrichment` and the plateau and
crossing counts in `cis_trans_probability`. A rule that every cross-condition pair must differ more than every
within-condition pair was once a primary verdict. A survey found it in none of 79 published comparisons, so it now
stays only as a described reproducibility reading. The query's warnings fire only on a sign or an order, for example
"the callers rank the classes differently" or "a one-type held-out check is ≤ 0". None of them uses a threshold.

**Goal served.** Correctness by the field's standard, and generality. A threshold tuned on one dataset is a hidden
answer.

**Enforcement.** AUTHORING says it. No check scans for verdict words or unsourced thresholds. It is review.

### 3.7 The original paper's practice is allowed; a newer standard method may replace it, with a reason

**The rule.** If a published analysis made a choice, the measure must not lock it out unless the choice was wrong.
Locking it out makes many real analyses impossible. Allowed does not mean arbitrary: a different approach needs a
reason it fits the question, and either evidence that the conclusion does not hang on it or both readings given
together when it does. A newer standard method, with its
own paper, may be the default when it reaches the same or more scientific conclusions. The older method stays as an
option, and the difference is stated.

**Example.** `threshold: crane_delta` above is the original paper's rule, kept as an option with its locked constants
(`crane_flank_bp: 100000`, `crane_min_strength: 0.1`, "only with threshold crane_delta"). The default window,
500 kb on the bin grid, is the paper's (Crane et al. 2015 Methods; cworld matrix2insulation --is 500000), and 200 kb
stays an alternative with its sentence.

A default needs a source. Changing one needs a source, an error by the default's own source, or evidence that the
default misleads.

**Goal served.** Correctness without false rigour. Real analyses stay possible, and every departure is visible.

**Enforcement.** Review and the comparison with the standard tool.

### 3.8 Equal depth and held-out readings beside the primary, and the `robust` line

**The rule.** Some numbers follow the data's own accidents. Counts of called features rise with sequencing depth. A
value measured at positions chosen on the same map is biased toward the map that chose them. For such a measure, the
definition computes the reading that does not have the accident next to the primary reading, in the same call. It
then says in one `robust` line "which reading does not move with what".

**Example.** `boundary_consensus_retention` is depth-sensitive, with a source:

```yaml
depth_sensitive:
  draws: 1
  source: '... Yardimci et al. 2019 Genome Biol 20:57 (match depth before comparing maps); Forcato et al. 2017 Nat Methods 14:679 (TAD-call reproducibility grows with reads for every caller)'
```

When the compared maps differ in depth, hicrun reruns the measure on maps drawn to the lowest cis contacts. It then
puts `<column>_equal_depth` beside each summary column, and the equal-depth value becomes the main reading. The
measure's held-out check was once its `robust` line; it is now a table (`heldout.tsv`: each condition's specific
calls read on maps that did not select them), and the stricter counts stand beside the main one:

```yaml
- {column: only_lost_A_minus_only_lost_B, table: pairs, where: {caller: insulation}, answers: 'the same difference counting as specific only the boundaries where the other condition''s dip is under the low cut of split_at (1/3) of the own (lost there, not only uncalled)'}
```

The compartment queries hold out the same way. The fixed reference classes are pooled from the reference maps and then
read on them, so each reference map chose part of the classes it is read on. With two reference units or more, the
classes are pooled once more without each reference unit in turn; that unit's maps, and every map of another condition
paired with it, are read on that set, so a pair's two maps share their classes. The held-out change stands beside the
fixed-classes reading, and where the two have opposite signs a validity problem says so.

**Goal served.** Correctness and reproducibility. The agent does not have to remember to match depth or to hold data
out, and every run gets the same robustness reading.

**Where full depth stays the default, the data say when to redraw.** A reading whose expected value depth does not
move by construction keeps full depth with a `why_off`. One that moves only past some depth difference carries a
`check: {ratio, source}` instead: at or over that ratio of the compared maps' depth, the Choices line marks
`depth_draws=0` as a default the data decide, with the ratio and the call to run (`depth_draws=1`). The first is the
saddle strength read on each map's own E1 (`compartment_strength` with `facts: {grouping: own}`, and the
`depth_draws` of `compartment_comparison` and `compartment_segregation`), from 2×. The ratio comes from the library's
own runs: over the 13 compartment questions' equal-depth calls, how far the equal-depth change moved from the
full-depth change grew with the pair's depth ratio (median 7 % below 1.5×, 17 % at 1.5–2×, 37 % at 2–3×, 97 % at
3–4×), while on fixed classes it stayed near a fifth at every ratio from 1.5× (the noise of one draw), so only the
own-E1 reading is checked. Full depth stays the default because the three sources disagree: the papers that match
depth draw down unconditionally, and neither the tools nor the lab pipeline (CustardPy) draw at all.

**Enforcement and honesty.** Fifteen measures declare `depth_sensitive`, and the runtime does the draws. The
`robust` line is the old form: four measures that compare nothing still carry it (`hic_to_cool`, `contact_map`,
`contact_correlation_map`, `compartment_profiles`); every other measure says it in `readings:` (3.15), which the
runtime prints with this call's values. The evidence behind such claims is uneven, and nothing audits them:

- **True by construction.** A held-out reading cannot reuse the noise that selected its positions. This covers
  `boundary_insulation_change` held out and `compartment_split_half`. Selection bias of that kind is a textbook result
  (Kriegeskorte et al. 2009, cited on the measure). The loop readings have no held-out column: a loop set carries the
  maps it was selected on (`selected_on`), and a reading on maps that selected it and maps that did not gets a gate,
  the whole set and each class judged on their own source; use an independent set or a class chosen on one half of every map and read on the other (`map_halves`).
- **Backed by a number.** For example, on sparse maps with one map per condition, recorded analyses found the saddle
  strength read on the map's own eigenvector well above the held-out strength (about twice on the sparsest maps). That finding is why
  `compartment_split_half` exists.
- **Plausible but not measured.** `decay_slope`'s "it barely moves with depth" is reasonable, and the set records no
  measurement of it.

Treat such a line as the author's claim, and add a number to it when you have one.

### 3.9 Design facts are printed, not assumed

**The rule.** Whatever a reader must know to trust a number goes on the card: what a p counts, how deep each map is,
what unit a test is over, and which row is primary. A measure reports values per sample. `compare` tests them over
the registered design.

**Example.** `expression_by_compartment` declares what its p values count:

```yaml
p_counts:
  p: 'genes, taken as independent (the field''s usual test)'
  p_perm: 'circular shifts of the class track along each chromosome (permutations), not biological units'
```

The card prints that line and adds "A p over bins, genes, regions or shifts is not a p over biological units". Every
measure that reads maps gets a `Depth` line with each sample's total and cis contacts, its map resolution, and the
depth ratio. `compare` averages the libraries of one registered unit, such as one donor, before it tests. It uses
strata and registered pairs, marks the primary row, and gives every p with the smallest p the design allows. When the
registry declares a series, the card says how to compare time points inside it. The strata decide which row is
primary, read on the rows before repeats are merged: a registered pair controls a batch only when its two libraries
lie in one (pairs across batches stay blocks, swapped only with an opposite pair across the same batches); where the
two sides share one batch and some units lie outside it, the test inside that batch is primary and the test over all
units stands beside it, the batch not controlled; where they share none, every row describes and a design problem
says the difference is the condition and the batch together. A unit with libraries in two shared batches is left out
of the stratified test and named, and a batch registered for some samples only is a fact on the design line. A call
over two or more conditions where some condition has one unit gets one design gate from the registered design: a
difference between them is a difference between these maps.

A similarity averaged over pairs says how many of those pairs cross a registered stratum (batch, enzyme, cohort) on
each side of a comparison, and gives the pairs within one stratum apart: where the two sides differ in that share,
the difference can be the stratum's. Where every stratum holds one map a condition, `compare` gives the difference
between strata at the reference as the yardstick of the change, and says in how many strata the change exceeds it;
with `pair_by=` it pairs the change by chromosome within each map and says that this interval is within one map. The
set's `recipes/compare.py` computes every number of a comparison (the tests, the yardstick, the paired change with
`_stats.block_interval`); the runtime prints them.

**Goal served.** Correctness, specifically the avoidance of pseudoreplication. Gene-level and unit-level evidence are
told apart on the page itself.

**Enforcement.** The runtime prints the `Depth`, `p and q count` and design lines; the measure supplies `p_counts`. A
p column with no declaration prints as "not declared (read the definition)". That is a visible gap, but not a
failure.

### 3.10 What is said before the call and what is said after it

**The rule.** What can be said before the numbers exist goes on the asset definition page (`hic describe`): a
one-paragraph `says`, at most two `read_first` cautions, the method-note line and the readings, then parameters,
limits and sources. What this call found goes into its call result (`RESULT.md`, one line in `<work>/RUNLOG.md`): the
status, the gates, the choices, the readings with what each rests on. A query's call result gives its readings per
section. The measure card is a record for people and names the definition in one line.

**Why.** Agents read the asset definition page before a call, and most of them read nothing a call printed: queries
ran in the background and most measure calls ran inside the agent's own scripts. In recorded runs the card file was
opened for about 15% of the measures delivered. A line on a page the agent already reads was used: runs quoted a new
per-chromosome line, a per-band value and a contrast as soon as these appeared there. A measure that was only listed by
`find` was often not run. So the set's rule for an addition is to put it on what the agent already reads, or to make it
a step of a query. The design is in the core repository's `docs/interaction-design.md`.

**Goal served.** Reproducibility: every run reads the same caution. Less own code: an agent that sees the robust
reading does not build its own.

**Enforcement.** `hic describe` prints the fields; the runtime writes the call result and the run log line
(`hicrun.page`, `hicrun.runlog`).

### 3.11 Content-keyed job cache

**The rule.** A job's key is the content of what produced it, and nothing else:

- the recipe's hash and its helpers' hashes;
- the image digest;
- the inputs and their file identities;
- the parameters;
- the reference tables.

The same job asked for again is reused. Do not add anything to the key that does not change the result.

**Example.** `hicrun.run.job_key` hashes exactly those fields. Two settings join the key only when a dataset declares
them (nuclear chromosomes, the stored normalization), "so every other key stays as it was". The boundary query took
about 49 minutes cold on 14 maps. A rerun took 0.5 minutes, and a call for another condition reuses every finished
step. When a measure remakes an input at its own window (section 3.2), the remade tracks are jobs of the same
measure, so another measure that needs them finds them.

**Goal served.** Reproducibility (the same job is the same result, by hash) and practical speed for follow-ups and
development.

**Enforcement.** By construction in the runtime.

### 3.12 Cost is stated

**The rule.** A measure states its cost (`cost: {cores, minutes_per_sample_100kb, minutes_range_100kb}`). A query
with slow branches states each branch's measured time on its page and on stderr. The cost is measured, not guessed:
`minutes_per_sample_100kb` is the median of recorded jobs scaled to 100 kb and `minutes_range_100kb` their 10th to
90th percentile (declared minutes were off by up to 20x against the jobs of 67 recorded runs). The definition page
prints it; a call's start line prints it as a range, and an expected end only from jobs timed in the same work
folder.

**Example and lesson.** The first version of the boundary query called DI-HMM "the slow step" and suggested dropping
it for many maps. The agent killed the default call after four minutes. It reran with both DI-HMM and TADCompare
switched off, so the field's change-class reading was lost too. Nothing on the page had said that TADCompare's cost
was separate. The page now gives measured times per branch: insulation tracks 3 min, fixed-set readings 8 min,
TADCompare 12 min per compared condition, DI-HMM 11 min, consensus with the equal-depth draws 14 min (14 maps at
50 kb, 32 cores, cold). It also says that `callers=insulation` "drops DI-HMM only". A skipped branch is named in the
REPORT, with the command that adds it.

**Goal served.** Correctness through completeness. An agent that cannot see the cost of a step guesses, and a guess
in either direction can drop the standard reading.

**Enforcement.** `cost` is a definition field. `tests/scripts/check_boundary_comparison.py` checks the
query's step order and that `callers=insulation` keeps TADCompare.

### 3.13 Method notes for cross-cutting statistics

**The rule.** When the same statistical question comes up in several measures, and recorded runs answered it
differently each time, settle it once in `methods/<name>.yaml`. The note gives the field's usual reading first, what
stands beside it, which one to report, and when to deviate. Each measure that applies it declares
`methods: [<name>]`. Its asset definition page prints one line naming the note and the reading it leads with, and
its call result says what the call found about it (a validity problem).

**Example.** `genomic_objects_not_independent`:

```yaml
says: >-
  Genes, bins, domains and sites on one genome are not independent units. ... A test that counts the objects as
  exchangeable ... therefore has more apparent units than independent ones, and its p is too small when both sides
  follow the genome's layout. Its effect size (median difference, auc, rho) is not wrong; only its uncertainty is.
approach:
  - 'First reading: the test the field reports for the question (Mann-Whitney U over genes or bins, Spearman rho over objects, ...), unchanged, with its one assumption stated: the objects are independent.'
  - 'Beside it: a permutation test preserving genomic position, regioneR-style circular shift ...'
  - 'And: a block-bootstrap interval of the effect, the ENCODE Genome Structure Correction kind, with chromosome arms as the blocks ...'
report: >-
  give the usual p with its effect, and p_perm with the block interval beside it; when they disagree on significance
  report p_perm and say why ... Scope: both read association across positions within these maps, not a test over
  biological replicates; a difference between conditions needs a test over units (hic compare) ...
```

The note is written in the field's words: "the usual test", "regioneR-style circular shift", "Genome Structure
Correction". It does not invent a name such as "spatial null". It keeps the usual test as the first reading,
because that is what papers report and what a reviewer expects. It puts the position-preserving reading beside the
usual test, and it does not replace it. It states its own scope, so that a within-map p is not read as a test over
replicates. Five measures apply it, and they all compute the three readings in one call. "There is nothing to write
by hand."

A job can also attach what it found to the note's line. When whole chromosomes differ on both sides (an off-centre
null), the card appends "In this call: off-centre permutation null ... check the compartment axis ... and report that
shift before the association".

**Goal served.** Less own code, reproducibility, and less doubt. Removing the doubt that made each run write its own
test is itself the goal.

**Enforcement.** `hic describe <note>` lists who applies the note. `hic list` prints the notes in its last group,
after the measures. The note's numbers
are checked against regioneR (section 3.4).

### 3.14 Keywords, `question` and `not_for`: the agent finds every part of the analysis

**The rule.** An analysis question usually has several parts. The agent finds assets in three steps, with no search
or ranking. `hic list` prints every query and measure, one line each (`name: title`), grouped by the analysis
keywords of `keywords.yaml`; an asset names one or two (`keywords: [main, second]`) and is listed under both. `hic
describe a b c` prints, for each candidate, its one-sentence `question` (what it answers, against its
neighbours) and `not_for` (the nearest thing it does not answer, and which asset does; a neighbouring standard analysis
with no asset is said to be not in the library, with the tool in a registered image), and a query's steps. `hic
describe <name> --detail` gives the rest of the page for a chosen one, without what the brief entry gave: parameters, decisions, readings, limits, the call. A fork
that changes which asset to choose is written in `not_for`; a fork inside one job (a beside reading, a parameter's
decision) stays on the full page.

**Example.**

```yaml
keywords: [domains_and_boundaries]
question: 'How many reproducible (replicate-consensus) boundaries are shared between conditions and how many are specific to one, in both directions.'
not_for: 'How a boundary changed (shift, merge, split, strength): tadcompare_boundary_classes; whether insulation weakened: boundary_insulation_change.'
```

**Why.** The set used to have analysis families: `hic find` ranked assets by word overlap and appended
the sub-question table of a family (section 5, "Finding the needed asset"). A recall pilot found two kinds of
miss: the asset was listed but its distinguishing sentence was cut, or it ranked eighth or lower (54 of 140). In six
real runs the family table was where 4 of 52 assets first appeared, one find page was 9 to 11 KB, and the `forks:` line
was cut mid-sentence. One agent described five candidates in one tool call (40.8 KB) and its client cut the output.
A whole list has no rank and no cut, a brief entry lets the agent read a batch of candidates at once, and most of the
families' guides were already in the assets' `not_for` lines (the rest moved there).

**Goal served.** Correctness through completeness: the agent plans each asked part and says why it leaves one out.

**Enforcement.** `tests/definitions/check_keywords.py` requires every query and measure to have one or two keywords of the
table, a `question` and a `not_for`, every keyword to have an asset, and a query's `steps:` to name every measure its
code calls.

### 3.15 Decisions inside a measure: settled by the library, with a reason, by the data, or both given

**The rule.** Every choice inside a measure that can change a conclusion is settled in one of four ways, and each way
has one place where the agent reads it. Settled by the library: the default with its source, on the definition page
only. Settled by the library with a reason the agent should see: the default carries a `decision:` sentence, printed
on the definition page and named on every call's Choices line as `(default, a decision)`. Settled by the data: a
choice the data settles by a published rule that has been checked is `default: auto` with the rule, its source and
the inputs it reads (the recipe applies it and records what it chose, and a rule that cannot apply falls back to a
named value and says so as a validity problem); a condition of the call's own data that stops a reading or asks the
agent to act is a gate (`problems:`, with the counts that let the agent judge it); a choice the library has made by
the data, whose reading on the page is the one to read, is a fact on the page (`on_these_data`, or a query's settled
fork). Both given: a choice nobody can settle is not hidden in a default: the measure gives both readings side by side
(`readings:`), each with the question it answers, and the agent decides and says which reading each conclusion uses.
One thing is said in one form only.

The runtime judges none of this. It prints the readings with the numbers the recipe computed (an interval, a test, a
share and its interval: the reading's `basis`), and between two signed readings one fact, the rows of the other sign.
A fork is opened only where a query declares readings as ways to read one thing and the conclusions it gives them
differ. A replay of 927 calls of one measure found 711 pairs of readings that differed in sign, of which 11 had both
intervals clear of zero; the real forks found by reading recorded runs were a presence under one choice and not under
the other, not a sign. A rule in the runtime that set readings against each other opened mostly false forks; a
conclusion the asset states from its own columns opens only the real ones.

**Example.** `compartment_eigenvector` `axis`: the default stays the leading positive eigenvector by |eigenvalue|
(cooltools). One shape is settled by the data: on an autosome, an axis that fits two blocks (an arm-wide step, a
translocation or a copy-number block, as Lieberman-Aiden et al. 2009 describe) is replaced by the first later positive
vector that does not, where it follows GC more closely (axes.tsv `two_block_action`); where none does, the axis is
kept and the call raises a problem. The rest is facts, not a choice: axes.tsv gives each vector's signed rho with GC
and, with a gene table, with genes per bin (`gc_rho_E<k>`, `gene_rho_E<k>`, `best_*_vector`), with no cutoff.
`axis=genes` takes the vector that follows genes best per region (cooltools `sort_metric=spearmanr` with genes as the
phasing track), a method demonstration rather than a field rule. A rule was tried and withdrawn: taking the larger rho
moved most arms of one cell line on differences of a few hundredths, and a significance test to stop ties had no
checked source for this use; the count of regions where another vector follows genes better went with it. `site_track_profile`
gives a change at a site set against its own flanks (main) and against the same sites shifted along each chromosome
(beside it): the two backgrounds answer different questions (the sites against their surroundings, the sites against
similarly arranged positions across the genome), so a fork opens where their directions differ and they are one
sentence where they agree; the change on the track as supplied and against a named comparison set stand beside, all
from one job. `region_contact_counts` gives a region's contacts pooled over distance (main) and, from the same
pass over the pixels, against the map's own decay at the same separations and per band of separation (beside it): a
pooled count follows a change of P(s), and contacts next to a region and far from it can move in opposite directions.

**Why.** In the recorded analyses the conclusions that changed between runs came from a few such choices: which
eigenvector is the compartment axis, how a switch is counted, which background a regional change is read against,
whether the diagonal counts, which denominator. Where the library fixed a choice, the engine's runs were reproducible,
but where it fixed one the paper did not make, every run was wrong the same way while an analysis written from scratch
sometimes chose right. A default that hides a defensible alternative removes that chance; a reading beside it keeps it
without making the agent rebuild it. A rule may read only the data's structure and the registry, never the comparison
it serves, or it would select the result.

**Goal served.** Correctness and reproducibility together: the same choice every run, the choice the field makes, and
the alternative visible where it is defensible.

**Enforcement.** `tests/definitions/check_decision_fields.py` checks the fields' shape and that they point at declared columns,
inputs and values; a rule's `needs` must be inputs or references. A changed default goes through 3.4 like any other:
a reference computed with the standard tool, and the questions that use the measure compared before and after.
Whether the agent reads and uses these sections is measured in real runs, not assumed.

### 3.16 A choice that moves the reading is read at each of its values in the same call

**The rule.** Where one choice of a measure (a width, a distance range, a denominator, a scale) can turn a
change, or which change is largest, the call reads the measure at several values of that choice, not at one value
fixed in a sentence. Two ways of computing the same thing go side by side (`beside`, 3.15); one reading taken along
the values of one choice is an `across` reading: one table with a row per value, the value the main reading uses
marked. The default stays where the literature puts it; the other values are printed with it, one row each, and
where the reading is signed a value whose rows have the other sign says so in its row.

**Example.** `object_change` writes each object's change on both scales (`change_difference`, `change_log2_ratio`;
`change_scale` names the one `change` holds), and `feature_association` reads the other scale beside the main one
(`spearman_other_scale`): a ratio ranks objects that started low higher than a difference does. Its grouped contrast
(the top against the bottom groups of the change) gives the odds ratio beside the same ratio within five strata of the
starting value (Mantel-Haenszel) and on the other scale, with how many strata hold both groups: groups cut on a
difference can fall in different starting strata, and a stratum with one group alone carries no comparison.
`site_track_profile` reads its change against the own flanks at the flank given and at a half, a quarter and an eighth of it
(`contrast_by_flank.tsv`, across `flank`), since a change that spreads from the sites moves near flanks too.
`site_stripe_profile` reads the stripe's amplitude per decade band of distance (`bands.tsv`, across `band`), with the
farthest band over the nearest (`far_near_*`) in the summary. `compartment_strength` and `compartment_split_half` read
the same saddle at every corner extent (0.1 to 0.5 a side and the call's `corner_fraction`) and on the cis contacts of
each decade band beside all distances; the defaults (0.2, all distances) stay. `library_batches` has the cis fraction
as its main reading and two denominators of one question beside each other: `long_cis_share` (contacts at least
`long_range_bp` apart over the cis contacts) and `long_cis_fraction` (the same over all contacts, the long-range
percentage of the Juicer and 4DN QC); `far_cis.tsv` reads both from every lower limit. A fall of trans contacts raises
the share of all contacts while the share of cis contacts can fall. `decay_slope` writes the combined slope over each
decade and half-decade of 10 kb to 10 Mb beside the call's first range (`slope_by_range.tsv`): a change inside a range
that one line averages shows there.

Pile-ups over loops and site pairs give two readings of the same centre pixels: `center_oe` (over each map's own
expected at that distance, so a change of the contact decay is divided out) and `scaled_contacts` (balanced contacts
with every map scaled to one total of balanced cis contacts, `scaled_total`, so the decay change stays in). They can differ in sign
when the decay moves; both are printed, and each measure's `readings:` says which is its main reading for its
question. On one map `scaled_contacts = center_oe x expected_scaled` (the map's mean expected at those pixels, scaled
the same way); between conditions the two need not decompose so. `loop_strength` reads `center_oe` beside it over the
loops at least 30 bins apart (`center_oe_ge30bins`, the loops Juicer APA reads) and APA's peak to lower left. These
measures declare `pools:`, so the resolution problem says how many windows a value averages. A count
of calls is a value even when it is zero: an empty caller output gives `loop_calls` an `n_loops` of 0, empty length
readings and a validity problem saying what a zero count means.

**Why.** In the recorded analyses, a few such choices moved conclusions between runs: the scale of a change, the
flank width, the distance band, the corner extent, the denominator. A sentence telling the agent to choose one left
each run to choose alone, and nothing in the call showed what the other value would have said. Read at each value in
the same job, the choice costs little (the pixels are read once), the agent sees where the reading turns, and a
conclusion that holds at every value is said so.

**Goal served.** Correctness without a hidden default, and reproducibility: every run sees the same set of values.

**Enforcement.** The runtime refuses a malformed `across:` (its table, its `by` column, one of `param:` or `at:`);
`tests/definitions/check_decision_fields.py` checks the fields point at declared columns. compare runs its design at
each value (up to twelve) and says where a contrast's effect has the other sign than at the main value. Whether the agent uses these lines is measured in real
runs.

### 3.17 What each analysis type reads, and why

The rules above, applied to each kind of analysis, settled a few readings that are worth stating once. Each is in
the measure's own definition, with its source; this section says why the set reads it that way.

**Common to every type.**

- A fork whose branches are inputs (several site sets, several boundary sets, the loops of several classes) is read in
  one call with each branch named, and the Result asks the answer for every branch: the input-side form of an across
  reading. `site_pair_contacts` reads the sites every set holds by default (`site_sets_combine: shared`; `any` reads
  their union); with `each` it reads every site set on its own beside the shared one (`by_site_set` tables, the sets
  side by side in the first Result rows), and with `main_set=<set>` that set as the main reading and the shared sites
  beside it; `genes_near_boundaries` with `boundary_sets` reads several test
  sets with the same genes and seed. A measure that tests several sets in one call adjusts them together:
  `genes_near_boundaries` gives each p adjusted across the sets at each gene point and distance (Holm), so reading more sets does not
  buy a smaller p.
- A rule that tightens with the design answers another question at two samples than at fourteen: a class counted only
  where every sample agrees passes few bins with many samples, so a small share there is no absence of change. Such a
  reading is an `also` reading of its own question, and the main reading is one that does not shrink with the number
  of samples (the sign of each condition's mean), with a criterion beside it set against the samples' own variation.
- A value with a background of its own (the same reading among the maps of one condition, what two replicates miss
  of each other) declares it as the number the value is read against (`against`), and the page prints it in the
  value's sentence: agents left a background out of their answers when it stood at the end of the third column.
- An ordered series (stages, time points: the registry's `series: {time: <field>}`) is read by compare's `order`
  reading, the trend and the steps on one scale and by stratum, rather than by a query of its own; a query that
  compares the reference with the other conditions gets it for its main reading.
- A reference line built from what two maps of one condition differ by (a ruler) is taken on the same footing as the
  change it judges: one map against one map, over runs or windows of the same length, not the largest value one
  pass over the genome gives.
- Where the pixels a reading uses differ between the compared maps (bins one map masks and another reads), the
  reading is given under each map's own pixels and under the pixels every map has (`common_mask`, given as `mask=`),
  side by side: which set a change should be read on is not settled by the data. `common_mask` takes `weight=NONE`
  for maps stored already normalized, where a bin is masked where its row holds no contact.

**Contact decay and genome-wide ratios.**

- Three count spaces, each for its question. The curve and the slopes read balanced contacts per valid pixel. The
  curve's later maximum (a mitotic second diagonal) reads raw counts per possible pair, with its prominence over the
  local scatter; where that scatter is zero, the page says the ratio cannot be computed. Shares and quantiles read
  raw counts under the same weight mask. A balanced cis-to-trans ratio needs genome-wide weights: on cis-only weights
  it is left empty with the reason.
- The slope ranges are scales, not estimates of one slope (0.1-1 Mb within loops, 1-10 Mb between compartments,
  past 10 Mb); a change can flatten one and steepen another, so each scale a question reaches is read.
- DLR and ICF follow HOMER with fixed bins and coverage-normalized counts on the selected scope (`counting=raw` for
  HOMER `-raw`); both were matched to HOMER bin by bin. OCI counts both ends of each read pair, and its smoothing
  window extends to both ends inclusively, as SeqMonk's probe smoothing does.

**Boundaries and domains.**

- Insulation at fixed boundaries is read against the chromosome mean of the score (the main depth) and against the
  boundary's own flanks within one window (the local dip, as cooltools reads boundary strength); the depth is the local
  dip minus the flank level, and the flank level and the local dip at ordinary bins (its floor) are printed with them.
  The two part where the domains around the boundaries gain or lose contacts.
- Recovery is read per boundary at fixed positions, not from calls: the gain of each boundary's dip from a baseline
  condition as a share of the reference's gain (or, with no baseline, the end-point ratio), split at 1/3 and 2/3 with
  the 1/2 cut beside, each share with its chromosome-block interval and against what one reference map gives against
  its others. No published threshold settles the cut, so the split is the reading. The dip is read against both
  flanks (both rise above the boundary: does it again separate both domains) and, beside it, against one rising
  flank (the ΔIS form: does an insulation step come back there), each at the track window and at `window_beside`; the
  two can put a boundary in different tiers, and the Result says where they part. Whether a condition still calls a
  boundary is another question (`boundary_consensus_retention`), whose share of A's boundaries B lacks is given with
  its upper bound (no B consensus nearby), its lower bound (no B call at all) and the per-replicate share.
- Genome-wide balancing and per-chromosome balancing move cis values a little and decide trans readings, so the
  scope of `map_weights` is a decision: compared maps are read on one balancing, and a trans reading needs
  genome-wide weights. A measure that reads balanced trans contacts declares the calls that do (`balanced_trans`);
  only those get the balance gate where genome-wide ICE did not converge.
- The chromosomes read are the autosomes and X (`all_nuclear`, no Y, M or unplaced contigs), as the pipelines' insulation
  step and the loop measures read them. X's share of a map moves with sex, cell type and an inactive X, so a reading
  that sums several chromosomes into one number gives the autosomes and X a row each (`parts.tsv`,
  `chromosome_parts`) with each map's X dosage (X over autosome cis contacts) as a fact; no threshold on the dosage
  makes a verdict, and the autosome row is the reading without X. The form is the same in every measure that has
  it: one autosome reading beside the main one (`where: {part: autosomes}`), X (or Z) as a reading of its own, and
  the other parts only in `parts.tsv`. A part too short for a fitting range keeps its row with the cell empty and the
  reason beside it. A measure that joins objects of two calls reads the
  chromosomes both read (`joined_inputs`) and names those left out.

**Compartments.**

- Two questions, two thin queries: `compartment_switching` (which bins change sign) and `compartment_segregation`
  (how strongly A and B segregate); `compartment_comparison` runs both in one call. Each returns a decision page
  (gates, readings, forks; the core repository's `docs/interaction-design.md`) built in `queries/_compartments.py` on
  the gates and readings its measures already give, with no answer text of its own and no series of re-reads.
- Which vector is A/B is read against three anchors. GC and gene density (`genes=`) are the species priors; two need
  none: the genome-wide trans eigenvector (`trans_anchor`, `axis=trans`: A is the side that contacts A on other
  chromosomes) and a reference track (`reference_track=`, `axis=reference`: every compared map takes the vector most
  like one pooled baseline, so a switch compares one pattern). `axes.tsv` gives every region's vectors against each
  anchor. The queries read `compartment_eigenvector`'s axis and run no other: `e1_concordance` names the regions where
  a compared map's axis and a reference map's are different structures (an r^2 under 0.5 between them while one of
  them passes 0.5 with another leading vector of the other map) and leaves them out of every count, one line on the
  page.
- A region whose axis holds fewer than `one_sided_share` (a tenth) of its bins on one side is no checkerboard but an
  arm-wide trend, a copy-number block or a map with no pattern there: a validity problem (`regions_one_sided`), and
  the A/B readings there set one side against a handful of bins.
- A sample whose genome E1 shares under 16 % of its variance with the reference samples' (Pearson r at most 0.4, a
  provisional cut whose `when_source` says where it comes from) no longer follows their pattern: its sign changes are
  not read as switches, and Cohen's kappa of its labels is printed beside. Where every condition sample is such, or
  every one switches at chance on split halves, the query's gate says no switch is read for them and the strength on
  the reference's fixed classes is read instead.
- With one map a side, `halves=` (compartment_split_half results, `input_tables`) sets the bins that switch the same
  way on both halves against chance within the reference class (n·p1·p2 per direction); a count within the
  one-sided 5 % binomial spread of that is noise, and a sample switching at chance gives no direction on either axis.
- The ruler is the libraries of one unit within one condition (`same_unit` pairs): their r and switched share are
  what a pair of conditions is read against. A unit that spans conditions (a donor) is a paired design, not a ruler.
- Switching is read on the conditions' mean E1, every bin counted, by starting class: of the bins A (B) on the
  reference, the share kept and the share switched, the two classes apart since they differ in size. Under it, the
  criterion: each sample against the reference samples (itself and its unit left out), tested over the design. The
  switches every sample shows are the tightening rule above, an `also` reading. `regions=` and `min_delta=` read the
  condition-mean switching and its direction inside and outside given intervals and among the bins that moved by at
  least `min_delta` (`scoped_switching.tsv`): sign changes gather near E1 0, so the direction of every switch and that
  of the large moves can differ.
- Saddle strength is read on each map's own E1 and on the E1 of one map pooled over both conditions (classes no
  condition chose); the reference classes favour the reference. With `class_set=both` the page gives three strength
  rows (own classes, pooled, the reference's fixed classes), and a row whose direction is the other than the main
  reading's says so in its third column. Strength rises with depth: the queries do not draw by default, and the page
  says when the compared maps differ by 4x or more; `depth_draws=1` redoes the own-class strength on maps drawn to
  the lowest cis contacts, a row beside full depth (`differs by depth`). On a measure it is the depth-matched null: a
  track or class input given as a result object is computed again on the drawn maps, one given as a file stays the
  full-depth classes. Own-E1 corners against corners chosen on the other half of the reads is a settled fork where
  their signs differ: the held-out direction where its own evidence holds, else no difference.
- Where in a compartment a change sits is read on segments: runs of one class bounded by the other on both sides
  (`compartment_segments`), each cut into equal parts, the middle its centre and the outer ones its edges.
  `compartment_segment_change` draws them on one random half of every sample's reads, pooled, and reads each sample's
  other half over them (then the reverse), so no segment is chosen on the data it is read on; the other cuts and
  segment lengths are read across in the same call, and the change of the whole classes comes first.

**Loops and site pairs.**

- Loops are called by cooltools dots at 10 and 25 kb where available (otherwise the nearest shared layers
  within 4–28 kb), distinct layers united by the seed rule as HiCCUPS merges its
  layers (`loop_calls`); Juicer HiCCUPS, the lab pipeline's caller, is the alternative, with its cost (GPU, Juicer
  pre) on the page. A count of calls is compared within one caller and one set of layers only. The fixed set every
  sample is read on (`reference_loops`) is by default the union of every condition's calls on its replicates pooled
  into one map (one cached `loop_calls` job per condition and layer). All can contribute unequally. Even when
  every map helped choose the union, read each map's selection share and compare the same change on each
  caller's own set (`by_set.tsv`). Agreement or dependence on the set is a reading for that contrast.
  The reference condition's calls and the condition-specific calls are the other sets. A set made once is read as it
  is at equal depth (`equal_depth_branch: as_given`).
- Which loop window holds the change (the called pixel, or the window around it) is read beside the main reading:
  `center_window` pixels around the centre, the single centre pixel where a measure gives it, and the centre over its
  own donut (`center_over_donut`, the HiCCUPS kernel; in More for loops, beside the main reading for site pairs). Site
  pairs are read over shifted copies of themselves at the same separation (the main reading), beside the distance
  expected, in classes of separation equal on a log scale, nearest first, and inside one domain and across domains:
  near and far pairs can change differently. These are scales and subsets, not choices of one reading. Where the
  sites carry CTCF motif strands, the pairs read are the convergent ones (`motif_class: auto`); without strands,
  every pair.
- A stripe is read on two windows: how far it reaches on the long one (`flank`), how strong it is near the anchor on
  the short one (`near_flank`), since a stripe can grow near the anchor and shorten far from it.
- What counts as a weakened object has three definitions, and the data do not settle between them: any fall, a fall
  of at least `min_fold`, or a fall the count test calls at the FDR (`object_change`); the three are printed
  together. Recovery of single loops (`loop_recovery`) is likewise counted three ways (back at all, at least half
  way, all the way) over one denominator, every loop of the set with the three values, each with its
  chromosome-block interval: the loosest counts the noise of one loop's reading too. Where the loops were selected on
  the maps read, the recovered fraction moves beside the main reading, which stays empty and says why.
- cooltools 0.7.0 refuses divisive balancing weights (the KR, VC and VC_SQRT columns 4DN stores), so the measures
  built on its expected (pile-ups, observed/expected) read the stored ICE weight or none; a total of balanced
  contacts reads such a column by division, as cooler does.
- A site set made from tracks (`track_peaks`, MACS3) is read at every fold cutoff of a list beside the main one; a
  count read over the sites moves with the set, and each cutoff's set is a file another measure can read.

**Nuclear organization.**

- Quasi-independence sets the diagonal of the chromosome trans table to zero and fits the trans margins.
  If `N` is the trans total and `s_i = T_i/(2N)`, the unordered off-diagonal product expectations sum to
  `N × (1 − Σ s_i²)`. The reciprocal of the parenthesis converts the product total to `N`. Pairwise O/E
  differences depend on the fitted margins. The group comes before the individual pair intervals. The largest step
  marks a boundary when its interval stays above zero across half, main and double block lengths. When the
  support state differs by length, the page prints the three readings beside the ranking.
- Interval-class matching weights the class-internal and class-outside means by the same class-internal
  opportunity counts. A stratum with no class-outside support loses both sides, and the supported fraction
  describes what remains. Common masking changes pixels used by the readings while both pixel sets use the same map's
  own expectation. With `weight=NONE`, bins whose rows lack finite nonzero stored signal count as missing.
- A named-region endpoint count per Mb controls for the selected bin span. Dividing trans ends by all ends asks
  what share goes trans after accounting for local endpoint coverage. The same measure reports the region's coverage
  beside that of all bins in the map. The whole-map trans-over-long-cis and short-cis readings require bins of
  20 kb or finer. The regional endpoint readings report the realised bin-start cutoff.
- Region-pair readings share eligible pixels and a common mask when supplied. A sparse landmark class gets core and
  expanded trans rows on the page when at least a quarter of the core pixels are masked. The expanded rows are
  always available in the class table when generated. Automatic trans landmark pairing is per class, up to twice
  the number of chromosomes in scope in input intervals. Above that limit the class retains its cis boxes and
  specific trans pairs can be supplied as BEDPE.
- The region-pair share counts each unordered stored bin pair once per box and adds those totals by window pair.
  Its denominator applies the same scope, mask and diagonal cutoff. Both readable-share columns use the O/E-readable
  pairs. The O/E itself uses full rectangles, so these distinct-pixel shares and full-rectangle O/E can weight
  overlapping windows differently.
- For phased maps, compare a given registered copy across samples and read both copies at the same reference sites
  within each sample. Keep the contig identity visible alongside any activity label. Consult the map construction
  notes when it records zero stored contacts between registered copies.
- A scan for regions that join a set of anchors (`anchor_set_partners`) sets each run of gaining windows against two
  references: the best run that windows shuffled in blocks give (the block length the integrated correlation length
  of the gain along the chromosomes, the top runs left out), and the ruler of what two maps of one condition differ
  by over runs of the same length (the larger of that over the run itself and the 95th percentile over every
  placement of that length; the largest over those placements beside it as the strict line). Half and double the
  window width are read in the same call, under both pixel sets, with how many of them a run passes.

## 4. One measure, end to end: `expression_by_compartment`

This measure shows most of the rules in a small space. It asks whether genes in A compartments have higher
expression, or any per-gene value, than genes in B.

**Identity and placement.**

```yaml
name: expression_by_compartment
keywords: [object_association, compartments]
question: 'Whether genes in A bins have higher expression (or any per-gene value) than genes in B bins, per sample, with a position-preserving null beside the usual test.'
not_for: 'Expression change where bins switch: expression_change_by_compartment_switch; signals that are not per gene: signal_by_class.'
```

The `not_for` line routes the two most likely confusions to their measures. One name, one meaning: a
compartment-switch question is another measure, and so is a signal that is not per gene.

**What it computes.** The `says` paragraph defines the quantity, its unit and its direction. Genes are placed by the
bin of their TSS. The measure gives n, mean and median per class, the A − B differences, the two-sided Mann-Whitney U,
and auc = P(A > B) + P(tie)/2. Beside these come the permutation p and the block intervals.

**The read-first cautions.** `read_first` has two cautions. The first states the usual test and its one assumption, then
the position-preserving readings, then which to report when they disagree, and why. The second is a property of the
data: "Many zero values (ties) raise auc; read the medians with it." Then come the method-note line and the readings:

```yaml
readings:
  change: true
  main: {column: median_difference, answers: 'per gene: median value of the class''s genes minus the other class''s (auc beside it, with md_block_low/high and p beside p_perm)'}
  beside:
    - {column: bin_median_difference, answers: 'per bin: ...', differs_by: 'the unit: one gene, or one bin ...'}
methods: [genomic_objects_not_independent]
```

The main reading carries its block interval, which does not move with the dependence between neighbouring genes; a p
that assumes independence does, so it is printed beside the permutation p.

**Inputs and the image.** `track` is the sample's E1 table from `compartment_eigenvector`, or any class table. `genes`
is a GTF/GFF or gene table. `values` is optional. The recipe `gene_classes.py` runs in `custardpy-3.6.1`. The
measure reads the arms table (`references: [arms]`) because the blocks are chromosome arms.

**Outputs.** Every column is described where it is defined. Columns that help reading the numbers are part of the
output:

```yaml
perm_z_sd: 'sd of z over the shifts: above 1 = neighbour dependence widens the exchangeable null by that factor'
n_blocks: 'arms (or chromosomes) holding genes of the two classes'
```

`summary.columns` lists what goes into `values.tsv`, one row per sample, so `compare` can test across samples.

**Parameters.** Each has a level and a source. `mode` is locked, because another mode would be another measure.
`classes` is a convention (the sign of E1, Lieberman-Aiden et al. 2009), with `labels` for a partition such as
subcompartments. `value_column` is the question's choice. `permutation` and `bootstrap_blocks` are conventions with
their sources (regioneR, GSC), and `none` and `chrom` are alternatives, each with its sentence. `permutations` and
`seed` say "library:" and why.

**Limits, sources, history, reference.** `limits` says what the number does not measure: dependence that is not
spatial, such as gene families on several chromosomes, stays in p_perm; the interval is coarse with few blocks; a gene
is placed by its TSS alone. The permutation and block interval are there because in recorded analyses every run
built its own spatial test on this table, each a different one. `reference:` names the cooltools and regioneR runs it
was compared with.

**Cost.** `cost: {cores: 1, minutes_per_sample_100kb: 0.3}`. In practice a call takes 5–7 s with the 1,000 draws.

Read in this order (`question`, `says`, `read_first` and `readings`, parameters at the question level, outputs), the definition
tells an author what decisions were made, by whom and why. It tells the agent which reading to lead with.

## 5. What it has bought, and the limits of the evidence

All numbers below come from the development questions. Most are one run per question. The held-out questions have
not been run on these changes yet.

**Own statistics code.** When the method note and its three readings were added to the association measures, four
development questions were run once each. On three of them, the agent used the new readings, and its own statistics
code fell:

| question | own statistics code before | after |
|---|---|---|
| first | about 143 lines | about 40 |
| second | about 102 lines | about 5 |
| third | about 300 lines | about 0 |

On the fourth, the agent did not call the association measures at first and kept writing its own test, about 100
lines. After the families change listed `feature_association` for it, the agent used it and wrote about 80 lines.
Each figure is one run.

**Whether the readings change conclusions.** We replayed all 68 recorded calls to the five measures, with the
agents' own arguments:

- the usual p reproduced in all 761 rows;
- significance at 0.05 differs between the usual p and p_perm in 47 rows, about 6%;
- in all but one of those rows, the usual p is significant and p_perm is not, and they are weak associations of small
  classes in genome-wide tables;
- the one change in the other direction is the off-centre case that the card now flags;
- the large effects the agents built their answers on never changed;
- the permutation null is wider than the exchangeable one: by a median factor of 1.15 for switch tests, and 2.2–2.4
  for genome-wide compartment tables (up to 4.7).

So the readings rarely change a headline. They guard the weak rows, and they replace the hand-built tests. These are
replays, not new runs.

**Scores on the pilot questions.** The boundary question had scored 75.8–76.6 in six earlier runs, each capped because the
change-class tool was never run. The coding agent working alone scored 75.8 in three runs from an earlier batch;
those runs were not repeated for this change. In the first run with the boundary query, the agent dropped the
TADCompare branch because of the cost wording described in 3.12, and the score stayed at 76.6. After the
per-branch costs and the families change, the run used the full default and scored 97.5. The other pilot questions
moved by +0.3, −0.6, 0 and −0.9. These are single runs, and differences of that size are within judging noise. The
97.5 came from two changes landed together (the query fix and the families), so it cannot be split between them.

**Finding the needed asset.** We replayed the agents' own 77 `find` texts on four questions, against 79 cases of a
run needing an asset that a judge named or a sibling run used. The asset's distinguishing sentence reached the agent
in 37 of 79 cases before the families change, and in 77 of 79 after. This is a replay of recorded texts, not new
runs. In the runs that followed, on one question the agent used 87 commands against 136 in the previous run. That is
one run.

**Reproducibility where the library owns the reading.** Where the library owned the whole reading, including its
null, runs reproduced exactly: the same job hash in every run, or a judged reproducibility of 5 of 5 against 1 for
the coding agent. An earlier paired batch ran an earlier version of the runtime against the coding agent, on three questions with
three runs each. The engine was identical run to run and host to host. In 3 of the 9 coding runs, the coding agent
used a method a reviewer would reject, or made a claim beyond its evidence, and flagged none of them. Both arms got
every large effect right. There is no paired comparison yet for the set's newest changes.

## 6. Costs and open problems

**Runtime.** The permutation adds seconds to most calls. `signal_by_class` takes about 2 s more per test row (4 min
instead of 1 for an 18 × 5 table). `site_track_profile` takes about 2.7 min more at 90,000 sites. Both are stated in
their `cost`. The boundary query was measured at 36–49 minutes cold, depending on maps and host, mostly in TADCompare, DI-HMM
and the equal-depth draws. A warm rerun is fast, but the first call of an analysis pays the whole cost.

**Longer pages.** With family tables, find pages grew from a median of about 3,400 characters to about 8,400, with a
maximum of about 11,500, three times the reading; the three-step search (3.14) replaced them. First screens
grow every time a reading is promoted to them.

**Selection bias in what reaches the first screen.** Readings are promoted to first screens because development
questions needed them. That is a risk: the set could slowly fit its pages to its evaluation questions. The rule we
hold to is that a reading enters the first screen only if:

- it is a standard reading with a source;
- it is computed on every call, not only for some inputs;
- its wording is not shaped like an answer;
- it serves a request type, not one question.

This rule is applied in review. No check enforces it.

**The agent reports only part of the first screen.** The agent now finds and computes the right readings, but it
often reports a narrower set than the "report beside it" lines. On one question it left out a printed warning that
the ranking depends on the caller, and the held-out readings of one-type boundaries. On another, it reported its own
in-sample strength while the held-out column sat beside it. On a third, it still headlined a gene-level q as a
finding with one library per condition, although the scope line says not to. Better page text has not yet fixed this.
A general cue that brings "report beside it" lines into the answer is not designed yet.

**Slow verified steps push the agent off the verified path.** When a verified step is slow (in-memory balancing of
drawn or split maps on sparse data), the agent copies the recipe into its own script and speeds it up. Its numbers
then come from the copy. The science is unchanged, but the result is no longer the verified one. Speed is a
correctness issue in this narrow sense.

**Which reading does not move with what is a claim of uneven strength** (section 3.8). No audit says which claims carry a number.

**Reference runs are not rerun automatically.** They are rerun when a measure changes, by its author.

## 7. Adding a measure: a short checklist

Everything here is specified in [AUTHORING.md](AUTHORING.md). This list is the order to think in.

1. **Search first.** Use `hic list` and `hic describe`. Extending a measure that already performs the analysis is
   better than adding a neighbour.
2. **Is it one quantity?** Another algorithm or another depth rule is another measure. Another tool that agrees within
   tolerance is an option.
3. **Call the standard tool** in a registered image. Compute the reference directly with that tool, have the maintainers
   store it, and name the tool and version under `reference:`.
4. **Give every parameter a level, a source and a default**, and give every other value its sentence. Use
   `parameters.yaml` text where the meaning is shared. Say "library:" and why when there is no outside source.
5. **Own your input settings.** Use `resolution` defaults, `inputs_at`, and `depth_sensitive` with a source.
6. **Print the design facts.** Declare `p_counts` for any p not over units. Use no verdict words. Leave comparisons to
   `compare`.
7. **Write the first screen last**: `says`, at most two `read_first`, `readings:` you can defend (or the older
   `robust` line), `decision:` on the key parameters, and `methods:` if a note applies.
8. **Place it** with `keywords`, `question` and `not_for`.
9. **State `cost`**, and give the source of every default you change.
10. **Add its test row** to `tests/cases.yaml` with a small input, compared with the standard tool, and run the tests
    of what you touched (`scripts/test/integration.sh <images> <core> -k ...`). Keep dataset names, question ids, lab
    paths and published conclusions out of the set (applied in review; no check enforces it).
