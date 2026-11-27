"""Measure summary: a measure's numbers as two long tables, `levels` (a value per condition) and `contrasts` (an effect, a test
and its flags per comparison), read from the tables the measure delivers (stage 3, DESIGN-IMPL §2).

One step per measure. Its declaration is the measure's `summary:` (a list of row specs {table, where, value, by}, one shape
for every quantity); the step reads those rows, so a card never reads a delivered table. `summarize` is a pure function of
the tables, the declaration and the parameters (no workspace, no engine import); `run` reads the step's inputs and writes
`levels` and `contrasts` (parquet and tsv).

The test counts the design's independent units and follows the table (DESIGN-IMPL §3.1; science-defaults D151, R09-R12). The
order: the units (the design's `units`: a unit's samples averaged on the measure's scale, on log2 for a log2-ratio effect; a
pooled map beside its members left out) -> paired -> strata -> one value per unit -> a table of pairs -> positions:
- declared matches alongside unmatched units: a restricted permutation across all units, keeping patient blocks and
  cohort counts. The matched-only sign-flip is a companion. Fully paired designs use sign-flips on the pair differences.
- strata (the design's: a registry `cohort`, a batch that holds both conditions): one row per stratum and a combined
  `van_elteren` row.
- one value per unit: the exact rank-sum over units (`rank_sum_samples`), unit as the design names it (donors, samples).
- a table of sample pairs (`sample_a`, `sample_b`): `distance_permutation` over the units (two units' value is the mean of
  their samples' pairs; pairs inside one unit are left out, flag same_unit_pairs). A condition's level is the mean of the pairs
  inside it; when the table holds only cross-condition pairs (`where: {pair: across}`), the mean of the pairs that end in it
  (second end, `condition_b`), flagged `across_pairs`; a condition with no pair of either kind has a blank level flagged
  `no_pairs_of_this_condition`.
- `positions:` declared: the unit-level row above stays the primary; a rank-sum over the positions (`rank_sum_positions`, unit
  "positions (mean of the condition's samples)", flag `unit_positions_not_replicates`) is a reading beside it,
  `reading = test:rank_sum_positions`. A position's condition value is the mean over the condition's samples where the
  position is finite in all of them (library choice D1). A log2 ratio also requires a positive condition mean.
  Both kinds of exclusions are counted in `n_ref_positions_dropped` / `n_cond_positions_dropped`.
- n <= 2 units on a side (or <= 2 unit pairs): no p (the gate); the row gives each unit's effect (`unit_effects`), the
  direction count (`directions`) and the design's floor in `p_floor` (2 vs 2: 1/3; 2 pairs: 0.5). Every primary row carries
  `unit_effects` and `directions`.
`$comparison_test` / `summary.test.pin` names one test instead (`test_chosen_by` says who chose).

Readings: a row spec tagged `reading: <axis>:<option>` is a companion; its rows carry that tag, the untagged rows are
`primary`. On the primary row a companion whose effect has the opposite sign sets `reading_direction_differs:<tag>` (a fact
about the sign; no flag is read from the ruler's verdict, T8b R07). Quality: `requirements` (the consumer's) and
`quality` ({sample: {requirement id: [{unit, result, measured}]}}, what the executor judged) give `units_ok` / `units_total`,
`quality_unchecked:<fact>:<k>/<n>` and `evaluable_fraction` from a `finite_fraction` fact.
`quality_leave_out` requests one companion `leave_out:without_<sample>` per named sample: the summary recomputed without it.
Every row of a summary whose requirements include the orientation of E1 says `rests_on:orientation:<k>/<n>` (k of n oriented units
meet the minimum |rho|; `0/0` where no unit was judged), whether or not a unit failed: a number built on the sign of E1 never reads
as orientation-checked when it was not. The units judged on objects that belong to no sample of the tables (a pooled reference
track that every sample's groups come from) count for every row; a table of sample pairs counts the units of the samples of each
condition; a pooled table (no sample column) rests on every judged unit. The facts of both outputs carry `quality`: per
requirement {fact, units, criterion, n, k, not_established: [{unit, result, measured}]} over every judged unit, so the units that
failed are named (sample, region, rho).
Scopes (`scopes`: [{part, type, measure?, intervals | names}]): rows of a scoped target are exactly the delivered rows that
overlap it (`target`); a target no row overlaps is a `target_no_rows` row.

A row spec with `count: <column>` counts the rows of each value of that column (the category is one more region column) in place of
reading a `value`; with `beside: true` it is a number printed next to a quantity (a baseline, an interval end, a count): levels only,
no contrast; with `optional: true` a table that is not there writes nothing.

A table is read as it is, never forced into a shape it does not have (a spec whose `where` matches no row writes no row: a shared table holds other measures' rows too). One value per sample (a `sample` column) is the unit above. A
table with no `sample` column (a pooled set, one row per comparison) gives one level per condition and row group with no n and no
test, flagged `no_sample_column` (several rows in one group: their mean, `multiple_rows_per_group`). A column the spec names that the
table lacks, or a value that is not a number, is a flagged level (`value_column_missing:<col>`, `by_column_missing:<col>`,
`no_finite_values`, `table_not_found`), never a skipped row and never an error. `quantity` names the value column of every row, so
two quantities of one table (`only_A`, `only_B`) are two rows and never one.

`headline` describes the levels instead of testing them (no contrast rows; a `beside` row is neither ranked nor marked): `order: levels` ranks the quantities of one region
(`rank:k`), `extremes: [max, min]` marks the highest and lowest region of each quantity (`extreme:max`, `extreme:min`; of several
`by` region columns the last is compared and the earlier ones group).

`from: {table, columns: {p, q?, p_floor?, effect?, ci_low?, ci_high?, statistic?}, unit?, test?}` maps an operator's own test (the
step does not recompute it, and no default test is run beside it): one `association` contrast row per row of that table, `test:
source`, with the source's p, q (never adjusted again) and p_floor, and the declaration's words for what the test counts (`unit`)
and what it is (`test`, written to `test_source`).

Nulls (`nulls:`, S3-8): a spec {table, where, condition, reference, region, reading} names a table of the measure's `association_null`
step (the `nulls` input). Each of its rows is one contrast row of design `association`: `condition` and `reference` are the row's
columns the spec names (default sample and against), `region` the column that labels a class or a target (rows that differ only in
it share a BH family), the observed value is `statistic`, `effect` the fold (or, for a correlation, the difference) over the null
mean, `test` circular_shift or shuffle, `unit` random placements, p the one the table names with its floor 1 / (B + 1), B in
`n_draws`, and `p_floor_above_alpha` when B is too small to reach alpha. A null row adds no level row.

BH is over the units tested inside one comparison (the regions of one measure x reading x target x scope x reference x
condition): a genome-wide quantity has m = 1 and q = p. `today_*` columns copy the verdict `pair_contrast` writes now, matched on the
identity columns, until the verdict site moves; a verdict that rests on the split halves only (`beyond_split_half_noise`,
`within_split_half_noise`) also sets `split_half_only`. A row spec's `unpair` reads a table of sample pairs per sample.
"""
from __future__ import annotations

import math
import numbers
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import _stats as st
from ._common import outputs, read_table, write_table

SCOPE_COLUMNS = ('branch', 'analysis', 'window_bp', 'tolerance_bp', 'flank_bp', 'low_bp', 'high_bp', 'motif_class', 'chroms')
TODAY = {'today_verdict': 'verdict', 'today_margin': 'margin', 'today_noise': 'noise',
         # the described reading condition separation (pair_contrast; replicate_rule.yaml): printed after the primary row
         'today_cross_closest': 'cross_closest', 'today_within_farthest': 'within_farthest', 'today_n_across': 'n_across',
         'today_n_within': 'n_within'}
# the verdicts `pair_contrast` writes when the only ruler is the split halves of a single-sample side: what was exceeded (or not)
# is the counting noise at half depth, not the variation between replicates (L11)
SPLIT_HALF_VERDICTS = ('beyond_split_half_noise', 'within_split_half_noise')
TESTS = ('rank_sum_positions', 'rank_sum_samples', 'replicate_permutation', 'distance_permutation', 'sign_flip')
NAMES = {'rank_sum': 'rank_sum_positions', 'rank_sum_samples': 'rank_sum_samples', 'permutation': 'replicate_permutation',
         'distance_permutation': 'distance_permutation', 'sign_flip': 'sign_flip', 'van_elteren': 'van_elteren',
         'describe_small': 'none'}
IDENTITY = ['measure', 'reading', 'target', 'row_kind', 'quantity', 'region', *SCOPE_COLUMNS, 'depth_seed', 'stratum']
LEVEL_COLUMNS = [*IDENTITY, 'condition', 'n', 'samples', 'sample_values', 'value', 'statistic', 'value_low', 'value_high', 'unit',
                 'n_positions', 'units_ok', 'units_total', 'evaluable_fraction', 'left_out', 'reason', 'flags', 'inputs']
CONTRAST_COLUMNS = [*IDENTITY, 'reference', 'condition', 'design', 'effect', 'effect_kind', 'ci_low', 'ci_high', 'ci_level',
                    'ci_level_requested', 'test', 'unit', 'statistic', 'p', 'p_floor', 'n_ref', 'n_cond',
                    'n_matched_pairs', 'n_unmatched_samples', 'unit_effects',
                    'directions', 'n_ref_positions_dropped', 'n_cond_positions_dropped', 'n_assignments',
                    'n_draws', 'exact', 'seed', 'family', 'm', 'q', 'test_source', 'test_chosen_by',
                    *TODAY, 'units_ok', 'units_total', 'flags', 'inputs']
POSITIONS_UNIT = st.POSITIONS
PER_REPLICATE = 'per_replicate'   # the `test` of a row that reads one replicate of a condition against the reference's replicates


# ------------------------------------------------------------------------------------------------ row specs


def _one(x):
    """A cell or a wanted value as text: a missing one is '' and a whole float is its integer (a column with a gap reads 200000.0)."""
    if _missing(x):
        return ''
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x)


def _text(series):
    if pd.api.types.is_float_dtype(series):
        return series.map(_one)
    # object first: a nullable column (Int64, boolean, string) cannot hold '' in its own dtype
    return series.astype(object).where(series.notna(), '').astype(str)


def _missing(v):
    """A missing scalar: None, NaN or pandas' NA. Compare a cell with '' only after this: `pd.NA != ''` raises
    (TypeError: boolean value of NA is ambiguous), and a scope value read from a nullable column is pd.NA (a pilot lost
    its sample_grouping_summary to it)."""
    return v is None or v is pd.NA or v is pd.NaT or (isinstance(v, float) and v != v)


def _match(series, want):
    """Rows of `series` equal to `want` (a value, a list of values, or {not: either}); an empty cell, a missing one and None equal
    '', and a whole number equals its integer text whatever the column's type."""
    if isinstance(want, dict):
        return ~_match(series, want.get('not'))
    wants = want if isinstance(want, (list, tuple)) else [want]
    text = _text(series)
    return text.isin({_one(w) for w in wants})


def select(frame, where):
    """The rows of `frame` where every column of `where` matches. A column the table lacks reads as empty in every row (a table
    that has no `analysis` column holds no other analysis: `analysis: {not: registered_calls}` keeps all its rows, `sample:
    {not: ''}` none)."""
    keep = pd.Series(True, index=frame.index)
    for column, want in (where or {}).items():
        keep &= _match(frame[column] if column in frame else pd.Series('', index=frame.index), want)
    return frame.loc[keep]


def row_kind(spec):
    """The `where` of a row spec as text (`metric=compartment_strength,allele=mat`): the kind of row a quantity is read from. A spec
    with no `where` reads every row of its table, so its kind is the table (`table=chromosome_pairs/pairs.tsv`): never empty."""
    where = spec.get('where')
    if not where:
        return f"table={spec.get('table', '')}"
    parts = []
    for column, want in where.items():
        if isinstance(want, dict):
            want = want.get('not')
            parts.append(f"{column}!={'|'.join(map(str, want)) if isinstance(want, list) else want}")
        else:
            parts.append(f"{column}={'|'.join(map(str, want)) if isinstance(want, list) else want}")
    return ','.join(parts)


def overlaps(frame, scope):
    """The rows of `frame` that overlap a scoped target: its `intervals` ([chrom, start, end] against the table's chrom, start
    and end) or its `names` (against a name, region, gene or feature column). A table with neither has no overlapping row."""
    if scope.get('intervals') and {'chrom', 'start', 'end'} <= set(frame):
        keep = pd.Series(False, index=frame.index)
        chrom, start, end = _text(frame['chrom']), pd.to_numeric(frame['start']), pd.to_numeric(frame['end'])
        for c, s, e in scope['intervals']:
            keep |= (chrom == str(c)) & (start < e) & (end > s)
        return frame.loc[keep]
    names = {str(n) for n in scope.get('names') or []}
    column = next((c for c in ('name', 'region', 'gene', 'feature') if c in frame), None)
    if names and column:
        return frame.loc[_text(frame[column]).isin(names)]
    return frame.iloc[0:0]


def unpair(frame, how, by=()):
    """A table of sample pairs as one row per sample: `how` is a row spec's `unpair` {sample: [a, b], condition: [a, b], value: [a, b]}
    (the columns that hold the pair's two sides). Each pair row gives two rows (the named columns take the a side, then the b side)
    with every other column kept, and each sample stays once per scope, depth seed and grouping column of the row spec (a sample
    is in many pairs and states its own value in each)."""
    pair_columns = {c for cols in how.values() for c in cols}
    rest = frame.drop(columns=[c for c in pair_columns if c in frame])
    sides = []
    for i in (0, 1):
        side = rest.copy()
        for name, cols in how.items():
            side[name] = frame[cols[i]].to_numpy() if cols[i] in frame else np.nan
        sides.append(side)
    out = pd.concat(sides, ignore_index=True)
    keys = [c for c in ('sample', *SCOPE_COLUMNS, 'depth_seed', *(c for c in by if c not in ('condition', 'sample'))) if c in out]
    return out.drop_duplicates(subset=keys, keep='first').reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ tests


def _fmt(x):
    return '' if x is None or (isinstance(x, float) and not math.isfinite(x)) else x


def _blank(**fields):
    row = {c: '' for c in CONTRAST_COLUMNS}
    row.update(fields)
    return row


def _fill(res, effect_kind, **extra):
    """A contrast row's test columns from a `_stats` result (`extra` overrides)."""
    n = res.get('n') or {}
    name = NAMES.get(res['method'].split('_exact')[0].split('_mc')[0], res['method'])
    row = dict(effect=_fmt(res.get('effect')), effect_kind=effect_kind, ci_low=_fmt(res.get('ci_low')),
               ci_high=_fmt(res.get('ci_high')), ci_level=_fmt(res.get('ci_level')),
               ci_level_requested=_fmt(res.get('ci_level_requested')), test=name, unit=res.get('unit', ''),
               statistic=_fmt(res.get('statistic')), p=_fmt(res.get('p')), p_floor=_fmt(res.get('p_floor')),
               n_ref=n.get('reference', n.get('pairs', '')), n_cond=n.get('condition', n.get('pairs', '')),
               n_assignments=_fmt(res.get('n_assignments')), n_draws=_fmt(res.get('n_draws')),
               exact=res.get('exact', ''), seed=_fmt(res.get('seed')))
    row.update(extra)
    return row


def _small(ref, cond, effect_kind, extra_flags=()):
    res = st.describe_small(ref, cond, effect_kind=effect_kind)
    row = _fill(res, effect_kind, p='', p_floor='', ci_low='', ci_high='', ci_level='')
    row.update(test='none', unit='replicates', p_floor=res['floor'])
    return row, [*res['flags'], *extra_flags]


def _effect_values(ref, cond, effect_kind):
    return (np.log2(ref), np.log2(cond)) if effect_kind == 'log2_ratio' else (ref, cond)


def _position_means(frame, samples, key, value):
    """Per-position means, finite counts per sample, and number of observed positions dropped for one condition (D1)."""
    sub = frame.loc[frame['sample'].isin(samples)]
    if sub.empty:
        return np.array([]), {s: 0 for s in samples}, 0
    wide = sub.assign(**{value: _numbers(sub[value])}).pivot_table(
        index=key, columns='sample', values=value, aggfunc='mean').reindex(columns=list(samples))
    finite = wide.notna()
    means = wide.loc[finite.all(axis=1)].mean(axis=1).to_numpy()
    # Pivoting drops positions missing in every sample. They still belong to the observed set.
    n_observed = len(sub[key].dropna().drop_duplicates())
    return means, {s: int(finite[s].sum()) for s in samples}, n_observed - means.size


# ------------------------------------------------------------------------------------------------ the summary


class _Run:
    """The parameters of one summary, and what the readings' recursion changes (the excluded samples, the reading tag)."""

    def __init__(self, tables, summary, p):
        self.tables, self.summary, self.p = tables, summary, p
        self.alpha = float(p.get('alpha', 0.05))
        self.B, self.seed = int(p.get('B', st.MC_DRAWS)), int(p.get('seed', 0))
        self.measure = p.get('measure', '')
        self.design = p.get('design') or {}
        self.quality = p.get('quality') or {}
        self.requirements = list(p.get('requirements') or [])
        named = set()       # the samples the tables hold; a judged object of another name is shared by every row (a pooled reference)
        for frame in tables.values():
            for column in ('sample', 'sample_a', 'sample_b'):
                if frame is not None and column in frame:
                    named.update(map(str, frame[column].dropna().unique()))
        self.shared = [s for s in self.quality if s not in named]
        self.effect_kind = summary.get('effect') or p.get('effect') or 'difference'
        pin = (summary.get('test') or {}).get('pin')
        given = p.get('test') or 'default'
        self.test = given if given != 'default' else pin
        self.test_source = ';'.join(f'{k}:{v}' for k, v in ((summary.get('test') or {}).get('source') or {}).items()
                                    if k in ('paper', 'tool', 'library')) if pin else ''
        self.chosen_by = (p.get('test_chosen_by') or 'default') if given != 'default' else ('verify' if pin else 'default')
        if self.test and self.test not in TESTS:
            raise ValueError(f'measure_summary: test {self.test!r} is not one of {", ".join(TESTS)} (or default)')
        # a table of sample pairs: distance or similarity, and (directional tables: retention, a's features kept in b) which way the
        # across pairs are read; the measure states them in `summary:`, the verdict's own are the same (library check)
        self.direction = summary.get('direction') or p.get('direction') or 'distance'
        self.orientation = summary.get('orientation')
        self.inputs = p.get('inputs') or ''
        self.replicates = []       # the per-replicate rows (`per_replicate: true`), appended to the contrasts once all else is done


def _group_columns(frame, by):
    scope = [c for c in (*SCOPE_COLUMNS, 'depth_seed') if c in frame]
    regional = [c for c in by if c not in ('condition', 'sample') and c not in scope]
    return scope, regional


def _numbers(column):
    """A value column as floats with every non-finite cell missing: a value that is not a finite number (text, NaN, inf) is
    missing in its group, as a cell with no value is. In a pilot, one depth draw of one chromosome with strength = inf reached
    the test as a value and failed the whole compartment_strength summary ("condition: no finite values")."""
    v = pd.to_numeric(column, errors='coerce').astype(float)
    return v.where(np.isfinite(v))


def _per_sample(frame, value, exclude):
    f = frame.assign(_v=_numbers(frame[value])).dropna(subset=['_v'])
    if 'condition' not in f:
        f = f.assign(condition='')
    f = f.loc[~f['sample'].isin(exclude)]
    if f.empty:
        return {}, {}
    per = f.groupby('sample', sort=True).agg(v=('_v', 'mean'), n=('_v', 'size'), condition=('condition', 'first'))
    return per['v'].to_dict(), per['condition'].to_dict() | {'_rows': per['n'].to_dict()}


def _row_unit(run, spec, part=None):
    """Unit of a level row: the row spec's own `unit` first, else a `unit` column carried by the table, else the step's
    measure-level `unit` (so a companion reading with another unit never inherits the primary's)."""
    if spec.get('unit'):
        return str(spec['unit'])
    if part is not None and 'unit' in part:
        vals = [v for v in dict.fromkeys(_text(part['unit'])) if v]
        if vals:
            return '; '.join(vals)
    return run.p.get('unit', '')


def _row_reason(spec, part):
    """Non-empty reason text copied from the column named by the row spec's `reason:` (e.g. `evidence`, `reason`,
    `not_evaluable`), deduplicated in row order."""
    col = spec.get('reason')
    if not col or part is None or col not in part:
        return ''
    vals = [v for v in dict.fromkeys(_text(part[col])) if v]
    return '; '.join(vals)


def _row_left_out(run, spec, part, scope):
    """Non-empty left-out items (e.g. short chromosomes skipped by SCC) copied from the column named by the row spec's
    `left_out:` (a column of `part`, or `{table, where?, column}` reading a companion table matched on `scope`)."""
    lo = spec.get('left_out')
    if not lo:
        return ''
    if isinstance(lo, str):
        if part is None or lo not in part:
            return ''
        vals = [v for v in dict.fromkeys(_text(part[lo])) if v]
        return '; '.join(vals)
    if isinstance(lo, dict):
        src = run.tables.get(lo.get('table'))
        col = lo.get('column')
        if src is None or not col or col not in src:
            return ''
        sub = select(src, lo.get('where'))
        for c, v in (scope or {}).items():
            if c in sub and not _missing(v) and v != '':
                sub = sub.loc[_match(sub[c], v)]
        vals = [v for v in dict.fromkeys(_text(sub[col])) if v]
        return '; '.join(vals)
    return ''


def _quality_of(run, samples):
    """(units_ok, units_total, evaluable_fraction, [flags]) of the samples over the requirements. The units of the objects that
    belong to no sample of the tables (`run.shared`) count for every row."""
    ok = total = 0
    flags, finite = [], []
    for req in run.requirements:
        k = n = 0
        for s in [*samples, *(x for x in run.shared if x not in samples)]:
            for unit in (run.quality.get(s) or {}).get(req['id'], []):
                n += 1
                k += unit.get('result') == 'pass'
                if req.get('fact') == 'finite_fraction' and isinstance(unit.get('measured'), dict) \
                        and isinstance(unit['measured'].get('value'), (int, float)):
                    finite.append(float(unit['measured']['value']))
        ok, total = ok + k, total + n
        if n == 0 and req.get('consequence', 'unchecked') == 'unchecked':
            flags.append(f"quality_unchecked:{req['fact']}:no_units")
        elif n and k < n and req.get('consequence', 'unchecked') == 'unchecked':
            flags.append(f"quality_unchecked:{req['fact']}:{k}/{n}")
        if req.get('fact') == 'orientation':
            flags.append(f"rests_on:orientation:{k}/{n}")
    return (ok if total else ''), (total if total else ''), (float(np.mean(finite)) if finite else ''), flags


def _level(run, ident, values, cond_of, condition, stratum, positions, left_out='', unit='', reason=''):
    samples = [s for s in values if cond_of.get(s) == condition]
    vals = [values[s] for s in samples]
    ok, total, evaluable, flags = _quality_of(run, samples)
    if any(cond_of['_rows'].get(s, 1) > 1 for s in samples):
        flags.append('multiple_rows_per_sample')
    return {**{c: '' for c in LEVEL_COLUMNS}, **ident, 'stratum': stratum, 'condition': condition, 'n': len(samples),
            'samples': ';'.join(samples), 'sample_values': ';'.join(f'{s}={v:.10g}' for s, v in zip(samples, vals)),
            'value': float(np.mean(vals)) if vals else '', 'statistic': 'mean',
            'value_low': float(min(vals)) if vals else '', 'value_high': float(max(vals)) if vals else '',
            'unit': unit or run.p.get('unit', ''), 'n_positions': positions or '', 'units_ok': ok, 'units_total': total,
            'evaluable_fraction': evaluable, 'left_out': left_out, 'reason': reason, 'flags': ';'.join(flags), 'inputs': run.inputs}


def _replicate_rows(run, ident, comparison, values, cond_of):
    """`per_replicate: true` on a row spec: one contrast row for each replicate (sample) of the condition, giving the sign of its
    value against the reference condition's mean and whether it lies inside the range of the reference's replicates (the range
    flags of `_stats.describe_small`, the helper the n <= 2 rows use; no new statistic). The replicate is named in the flag
    `replicate:<sample>`, the reference range in `test_source`. A reference of one sample has no range: `no_reference_range`."""
    ref, cond = comparison['reference'], comparison['condition']
    rv = {s: v for s, v in values.items() if cond_of.get(s) == ref}
    cv = {s: v for s, v in values.items() if cond_of.get(s) == cond}
    if not rv or not cv:
        return []
    kind = run.effect_kind
    if kind == 'log2_ratio' and (min(rv.values()) <= 0 or min(cv.values()) <= 0):
        return []
    low, high = min(rv.values()), max(rv.values())
    rows = []
    for sample in sorted(cv):
        res = st.describe_small(list(rv.values()), [cv[sample]], effect_kind=kind)
        flags = [f for f in res['flags'] if f in ('outside_replicate_range', 'within_replicate_range')] or ['no_reference_range']
        rows.append(_blank(**{**ident, 'reference': ref, 'condition': cond, 'design': 'replicated', 'effect': _fmt(res['effect']),
                              'effect_kind': kind, 'test': PER_REPLICATE, 'unit': 'replicates', 'statistic': float(cv[sample]),
                              'n_ref': len(rv), 'n_cond': 1,
                              'test_source': f'range of the {ref} replicates {low:.4g} to {high:.4g}' if len(rv) > 1 else '',
                              'test_chosen_by': 'default', 'flags': ';'.join([*flags, f'replicate:{sample}']), 'inputs': run.inputs}))
    return rows


def _unit_values(values, units, kind):
    """{unit: value} of one side: the mean of the unit's samples on the measure's own scale (on log2 for a log2-ratio effect,
    so the unit's value is the geometric mean of its samples). A sample the design maps to no unit is its own."""
    grouped = {}
    for s, v in values.items():
        grouped.setdefault(units.get(s, s), []).append(v)
    if kind == 'log2_ratio' and all(v > 0 for vs in grouped.values() for v in vs):
        return {u: float(2 ** np.mean(np.log2(vs))) for u, vs in grouped.items()}
    return {u: float(np.mean(vs)) for u, vs in grouped.items()}


def _pair_differences(pairs, rv, cv, units, kind):
    """{unit: difference} of a paired design: each pair's difference (treated minus its control, or the log2 of their ratio),
    then the mean of the differences of the pairs of one unit (the treated sample's unit)."""
    grouped = {}
    for t, k in pairs:
        d = np.log2(cv[t]) - np.log2(rv[k]) if kind == 'log2_ratio' else cv[t] - rv[k]
        grouped.setdefault(units.get(t, t), []).append(float(d))
    return {u: float(np.mean(ds)) for u, ds in grouped.items()}


def _pair_transitions(pairs, units, strata, differences):
    """Changes to the treated stratum counts if each matched unit is flipped."""
    transitions = {unit: Counter() for unit in differences}
    for treated, control in pairs:
        change = transitions[units.get(treated, treated)]
        change[strata.get(control, '(none)')] += 1
        change[strata.get(treated, '(none)')] -= 1
    return [tuple(sorted((label, delta) for label, delta in change.items() if delta))
            for change in transitions.values()]


def _matched_pairs(declared, rv, cv, units):
    """Use one-to-one matches. Repeated pairs of the same biological unit can be averaged."""
    candidates = [(t, k) for t in sorted(cv) for k in declared.get(t, ()) if k in rv]
    treated = Counter(t for t, _ in candidates)
    controls = Counter(k for _, k in candidates)
    owners = {}
    for t, k in candidates:
        owners.setdefault(units.get(k, k), set()).add(units.get(t, t))
    return [(t, k) for t, k in candidates
            if treated[t] == controls[k] == len(owners[units.get(k, k)]) == 1]


def _pair_unit(unit):
    """The unit a paired test counts: 'donors' -> 'donor pairs', 'samples' -> 'sample pairs'."""
    return (unit[:-1] if unit.endswith('s') else unit) + ' pairs'


def _compare(run, ident, comparison, values, cond_of, positions_frame, pos_spec, pair_frame):
    """The contrast rows of one comparison in one group: [row] (one, or one per stratum plus the combined row, plus the
    position-level reading beside it when the summary declares positions). The test counts the design's independent units
    (`comparison.units`, `unit`): a unit's samples are averaged first, a paired unit's pair differences are averaged, and a
    pooled map compared beside its members (`comparison.pooled`) is left out (flag pooled_map_left_out:<map>)."""
    ref, cond = comparison['reference'], comparison['condition']
    pooled = set(comparison.get('pooled') or {})
    units = comparison.get('units') or {}
    unit_name = comparison.get('unit') or ''
    rv = {s: v for s, v in values.items() if cond_of.get(s) == ref and s not in pooled}
    cv = {s: v for s, v in values.items() if cond_of.get(s) == cond and s not in pooled}
    design = comparison.get('design') or 'replicated'
    strata = comparison.get('strata') or {}
    if design != 'paired' and not comparison.get('pairs') and pair_frame is None and run.test in (None, 'sign_flip'):
        pairs = _matched_pairs(run.p.get('declared_pairs', {}).get(ref, {}), rv, cv, units)
        if pairs:
            comparison = {**comparison, 'pairs': pairs}
            design = 'paired'
    paired = pair_frame is None and (design == 'paired' or run.test == 'sign_flip')
    pairs = [(t, k) for t, k in comparison.get('pairs') or [] if t in cv and k in rv] if paired else []
    unit_pairs = sorted({(units.get(t, t), units.get(k, k)) for t, k in pairs})
    unique_matches = len(unit_pairs) == len({t for t, _ in unit_pairs}) == len({k for _, k in unit_pairs})
    mixed = (run.test is None and unit_pairs and unique_matches and
             2 * len(unit_pairs) < len({units.get(s, s) for s in rv}) + len({units.get(s, s) for s in cv}))
    if mixed:
        design = 'partially_paired'
    base = dict(ident, reference=ref, condition=cond, design=design, test_source=run.test_source,
                test_chosen_by=run.chosen_by, inputs=run.inputs)
    tested = [s for pair in pairs for s in pair] if paired and not mixed else [*rv, *cv]
    ok, total, _, qflags = _quality_of(run, tested)
    base.update(units_ok=ok, units_total=total)
    qflags = [*(f'pooled_map_left_out:{s}' for s in sorted(pooled) if s in values), *qflags]
    kind = run.effect_kind

    def finish(row, flags, **extra):
        if unit_name:        # the design names what the test counts: replicates are its units, sample pairs its unit pairs
            named = {'replicates': unit_name, 'sample pairs': _pair_unit(unit_name),
                     'replicates (through a table of sample pairs)': f'{unit_name} (through a table of sample pairs)'}
            row = {**row, 'unit': named.get(row.get('unit'), row.get('unit'))}
        return _blank(**{**base, **row, **extra, 'flags': ';'.join(dict.fromkeys([*flags, *qflags]))})

    if len(rv) == 0 or len(cv) == 0:
        return [finish({'test': 'none'}, ['not_evaluable'])]
    if run.test == 'distance_permutation' or pair_frame is not None:
        return [_distance_row(run, base, rv, cv, pair_frame, finish, units)]
    if paired and not mixed:
        r, c = np.array([rv[k] for _, k in pairs]), np.array([cv[t] for t, _ in pairs])
    else:
        r, c = np.array(list(rv.values())), np.array(list(cv.values()))
    # the order (R11): the units (aggregated above) -> paired -> strata -> one value per unit -> (pair tables, above) ->
    # positions. The unit-level row is the primary; the position-level rank-sum is a reading beside it, named by its unit.
    positions = pos_spec is not None and positions_frame is not None and not positions_frame.empty and run.test in (None, 'rank_sum_positions')
    if run.test == 'rank_sum_positions' and not positions:
        raise ValueError('measure_summary: test rank_sum_positions needs the summary `positions:` table')
    if kind == 'log2_ratio' and ((r <= 0).any() or (c <= 0).any()):
        rows = [finish({'test': 'none', 'effect_kind': kind}, ['not_evaluable', 'log2_ratio_needs_positive_values'])]
    else:
        rows = _unit_rows(run, comparison, rv, cv, units, strata, paired, pairs, kind, finish)
        if mixed:
            reading = ident['reading']
            companion = 'test:matched_pairs' if reading == 'primary' else f'{reading}:matched_pairs'
            for row in rows:
                row.update(reading=companion, design='paired')
            rows.insert(0, _partially_paired_row(run, rv, cv, units, strata, unit_pairs, kind, finish))
    if positions:
        beside = _positions_rows(run, base, rv, cv, positions_frame, pos_spec, finish)
        if run.test == 'rank_sum_positions':     # the caller (or a verify query's pin) chose it: it is the row asked for
            for row in rows:
                row['reading'] = f"test:{row['test']}" if row['test'] not in ('', 'none') else 'test:unit_level'
            rows = [*beside, *rows]
        else:
            for row in beside:
                row['reading'] = 'test:rank_sum_positions'
            rows = [*rows, *beside]
    return rows


def _unit_effects(rv, cv, kind, strata=None, diffs=None):
    """(text, directions) of the units: each unit's effect against the reference ('unit=effect;...') and how many go up and
    down ('3 of 3 up', '2 up, 1 down'). Paired: each unit's mean pair difference. Unpaired: the unit's value against the mean
    of the reference units (of its own stratum when the design has strata and the stratum has reference units), on log2 for
    a log2-ratio effect (log2 unit value minus the mean of the log2 reference values). A description, never a verdict."""
    if diffs is None:
        logs = kind == 'log2_ratio'
        f = (lambda v: math.log2(v)) if logs else (lambda v: v)
        ref = [f(v) for v in rv.values()]
        by_stratum = {}
        for u, v in rv.items():
            by_stratum.setdefault((strata or {}).get(u, '(none)'), []).append(f(v))
        diffs = {}
        for u, v in cv.items():
            centre = by_stratum.get((strata or {}).get(u, '(none)')) if strata else None
            diffs[u] = f(v) - float(np.mean(centre or ref))
    up = sum(1 for d in diffs.values() if d > 0)
    down = sum(1 for d in diffs.values() if d < 0)
    n = len(diffs)
    flat = n - up - down
    if up == n or down == n:
        directions = f"{n} of {n} {'up' if up == n else 'down'}"
    else:
        directions = ', '.join(x for x in (f'{up} up' if up else '', f'{down} down' if down else '', f'{flat} unchanged' if flat else '') if x)
    return ';'.join(f'{u}={diffs[u]:.4g}' for u in sorted(diffs, key=str)), directions      # by name: row order changes nothing


def _unit_rows(run, comparison, rv, cv, units, strata, paired, pairs, kind, finish):
    """The primary rows of one comparison over its units: the paired sign-flip, the stratified rows, or the exact rank-sum
    over units; with n <= 2 units on a side (or <= 2 unit pairs) no p (the gate, R12) but each unit's effect, the direction
    count and the design's floor (2 / C(n_ref + n_cond, n_ref), or 2 / 2**pairs) in `p_floor`. Every primary row carries
    `unit_effects` and `directions` (the units' own effects, what a reviewer looks at first)."""
    if paired:
        partial = ['declared_pairs_partial'] if comparison.get('pairs') and len(pairs) < max(len(cv), len(rv)) else []
        diffs = _pair_differences(pairs, rv, cv, units, kind)
        each, directions = _unit_effects({}, {}, kind, diffs=diffs)
        transitions = _pair_transitions(pairs, units, strata, diffs) if strata else None
        if any(transitions or ()):
            partial.append('pair_flips_preserve_strata')
        if not diffs:
            return [finish({'test': 'none', 'unit': 'sample pairs', 'n_ref': 0, 'n_cond': 0}, [*partial, 'not_evaluable'])]
        if len(diffs) < 3:
            row, flags = _small([rv[k] for _, k in pairs], [cv[t] for t, _ in pairs], kind, partial)
            floor = st.sign_flip_floor_for_strata(transitions) if transitions else st.sign_flip_floor(len(diffs))
            row.update(effect=_fmt(float(np.mean(list(diffs.values())))), p_floor=floor, unit='sample pairs')
            return [finish(row, flags, n_ref=len(diffs), n_cond=len(diffs), unit_effects=each, directions=directions)]
        res = st.sign_flip(differences=list(diffs.values()), transitions=transitions, effect_kind=kind,
                           alpha=run.alpha, B=run.B, seed=run.seed)
        return [finish(_fill(res, kind), [*partial, *_floor_flags(res, run.alpha)], unit_effects=each, directions=directions)]
    rv, cv = _unit_values(rv, units, kind), _unit_values(cv, units, kind)
    strata = {units.get(s, s): k for s, k in strata.items()}
    r, c = np.array(list(rv.values())), np.array(list(cv.values()))
    each, directions = _unit_effects(rv, cv, kind, strata)
    if min(len(r), len(c)) < st.MIN_N_FOR_TEST:
        row, flags = _small(r, c, kind)
        return [finish(row, flags, unit_effects=each, directions=directions)]
    if strata and run.test in (None, 'rank_sum_samples', 'replicate_permutation', 'rank_sum_positions'):
        rows = _strata_rows(run, None, rv, cv, strata, finish)
        for row in rows:
            if row['stratum'] == '':
                row.update(unit_effects=each, directions=directions)
        return rows
    test = run.test if run.test not in (None, 'rank_sum_positions') else 'rank_sum_samples'
    if test == 'replicate_permutation':
        res = st.replicate_permutation(r, c, effect_kind=kind, alpha=run.alpha, seed=run.seed)
    elif test == 'rank_sum_samples':
        res = st.rank_sum_samples(r, c, effect_kind=kind, alpha=run.alpha, seed=run.seed)
    else:
        raise ValueError(f'measure_summary: test {test} does not apply to one value per sample')
    return [finish(_fill(res, kind), _floor_flags(res, run.alpha), unit_effects=each, directions=directions)]


def _partially_paired_row(run, rv, cv, units, strata, pairs, kind, finish):
    ref, cond = _unit_values(rv, units, kind), _unit_values(cv, units, kind)
    unit_strata = {units.get(s, s): label for s, label in strata.items()}
    labels = ([unit_strata.get(u, '(none)') for u in ref], [unit_strata.get(u, '(none)') for u in cond])
    ref_index = {u: i for i, u in enumerate(ref)}
    cond_index = {u: i for i, u in enumerate(cond)}
    indexed_pairs = [(ref_index[k], cond_index[t]) for t, k in pairs]
    result = st.partially_paired_permutation(list(ref.values()), list(cond.values()), indexed_pairs,
                                             strata=labels, effect_kind=kind, seed=run.seed)
    flags = _floor_flags(result, run.alpha)
    if result['effect'] is None:
        flags.append('not_evaluable')
    elif result['p'] is None:
        flags.append('n_too_small_for_test')
    matched_cond, matched_ref = map(set, zip(*pairs))
    unmatched = sum(units.get(s, s) not in matched_ref for s in rv) + sum(units.get(s, s) not in matched_cond for s in cv)
    return finish(_fill(result, kind), flags, n_matched_pairs=len(pairs), n_unmatched_samples=unmatched)


def _floor_flags(res, alpha=0.05):
    return ['p_floor_above_alpha'] if res.get('p_floor') is not None and res['p_floor'] > alpha else []


def _distance_row(run, base, rv, cv, pair_frame, finish, units=None):
    """A table that exists only for pairs of samples: the distance permutation (or flags, at n <= 2 on a side). With the
    design's units, the value of two units is the mean of their samples' pairs and the labels permuted are the units'; a
    pair of two samples of one unit measures technical or culture variation, not the condition's: it leaves the within
    set and is listed (flag same_unit_pairs:<a>|<b>,...)."""
    units = units or {}
    unit = lambda s: units.get(s, s)
    side = {**{unit(s): base['reference'] for s in rv}, **{unit(s): base['condition'] for s in cv}}
    names = list(side)
    index = {u: i for i, u in enumerate(names)}
    sums, counts = np.zeros((len(names), len(names))), np.zeros((len(names), len(names)))
    across = ((base['reference'], base['condition']) if run.orientation == 'reference_to_condition'
              else (base['condition'], base['reference']))
    same, samples, kept = [], {*rv, *cv}, {}
    for a, b, v in zip(pair_frame['sample_a'], pair_frame['sample_b'], pair_frame['_v']):
        if a in samples and b in samples:
            ua, ub = unit(a), unit(b)
            if ua == ub:
                same.append(f'{a}|{b}')
                continue
            # a directional table holds a pair in both directions (a's features kept in b, and b's in a): the across pairs are
            # read in the declared direction only, never the one written over the other
            if run.orientation and side[ua] != side[ub] and (side[ua], side[ub]) != across:
                continue
            kept[frozenset((a, b))] = (ua, ub, v)       # one value per pair of samples (a later row of the pair wins)
    for ua, ub, v in kept.values():
        if not _missing(v):
            for i, j in ((index[ua], index[ub]), (index[ub], index[ua])):
                sums[i, j] += v
                counts[i, j] += 1
    with np.errstate(invalid='ignore', divide='ignore'):
        mat = np.where(counts > 0, sums / np.where(counts > 0, counts, 1), np.nan)
    labels = [side[u] for u in names]
    n_ref, n_cond = labels.count(base['reference']), labels.count(base['condition'])
    extra = [f"same_unit_pairs:{','.join(sorted(dict.fromkeys(same)))}"] if same else []
    kind = run.direction
    if min(n_ref, n_cond) < st.MIN_N_FOR_TEST:
        return finish({'test': 'none', 'unit': 'replicates (through a table of sample pairs)', 'n_ref': n_ref, 'n_cond': n_cond},
                      ['n_too_small_for_test', *(['single_sample_side'] if min(n_ref, n_cond) == 1 else []), *extra])
    res = st.distance_permutation(mat, labels, reference=base['reference'], condition=base['condition'], kind=kind,
                                  B=run.B, seed=run.seed)
    return finish(_fill(res, 'difference'), [*_floor_flags(res, run.alpha), *extra])


def _positions_rows(run, base, rv, cv, pframe, pos_spec, finish):
    """The position-level rank-sum over the samples' positions (`rank_sum_positions`, flagged unit_positions_not_replicates):
    a reading beside the unit-level primary row, never replicate evidence. `rv`, `cv` are the samples of each side."""
    key = pos_spec.get('by') or [c for c in pframe if c not in ('sample', 'condition', pos_spec['value'], *SCOPE_COLUMNS, 'depth_seed')]
    pr, counts_r, dropped_r = _position_means(pframe, list(rv), key, pos_spec['value'])
    pc, counts_c, dropped_c = _position_means(pframe, list(cv), key, pos_spec['value'])
    flags = ['unit_positions_not_replicates']
    if dropped_r or dropped_c:
        flags.append(f'positions_dropped_nonfinite:{dropped_r}/{dropped_c}')
    kind = run.effect_kind
    if kind == 'log2_ratio':
        keep_r, keep_c = pr > 0, pc > 0
        nonpositive_r, nonpositive_c = int((~keep_r).sum()), int((~keep_c).sum())
        if nonpositive_r or nonpositive_c:
            flags.append(f'positions_dropped_nonpositive:{nonpositive_r}/{nonpositive_c}')
            dropped_r += nonpositive_r
            dropped_c += nonpositive_c
            pr, pc = pr[keep_r], pc[keep_c]
            if (not pr.size and nonpositive_r) or (not pc.size and nonpositive_c):
                flags.append('log2_ratio_needs_positive_values')
    positions = {'unit': POSITIONS_UNIT, 'n_ref_positions_dropped': dropped_r, 'n_cond_positions_dropped': dropped_c}
    if not pr.size or not pc.size:
        return [finish({'test': 'none', 'effect_kind': kind, 'n_ref': pr.size, 'n_cond': pc.size, **positions},
                       ['not_evaluable', *flags])]
    res = st.rank_sum_positions(pr, pc, effect_kind=kind)
    rows = [finish(_fill(res, kind, **positions), flags)]
    rows[0]['_positions'] = {**{s: n for s, n in counts_r.items()}, **{s: n for s, n in counts_c.items()}}
    return rows


def _strata_rows(run, base, rv, cv, strata, finish):
    """One row per stratum (the exact rank-sum or a permutation inside it) and the combined row (van Elteren, or the
    permutation within strata)."""
    kind = run.effect_kind
    label = lambda s: strata.get(s, '(none)')
    rows, groups = [], {}
    for s, v in rv.items():
        groups.setdefault(label(s), ([], []))[0].append(v)
    for s, v in cv.items():
        groups.setdefault(label(s), ([], []))[1].append(v)
    extra = ['unstratified_samples'] if any(s not in strata for s in (*rv, *cv)) else []
    for name, (r, c) in groups.items():
        if min(len(r), len(c)) < st.MIN_N_FOR_TEST:
            row, flags = _small(r, c, kind) if r and c else ({'test': 'none'}, ['not_evaluable'])
        else:
            res = st.rank_sum_samples(r, c, effect_kind=kind, alpha=run.alpha, seed=run.seed)
            row, flags = _fill(res, kind), _floor_flags(res, run.alpha)
        rows.append(finish(row, [*flags, *extra], stratum=name))
    if len(groups) > 1:
        if run.test == 'replicate_permutation':
            res = st.replicate_permutation(list(rv.values()), list(cv.values()), effect_kind='difference', alpha=run.alpha,
                                           seed=run.seed, strata=([label(s) for s in rv], [label(s) for s in cv]))
            res['method'] = 'stratified_permutation'
        else:
            res = st.van_elteren(groups, effect_kind=kind, alpha=run.alpha, seed=run.seed)
        row = _fill(res, kind)
        row['test'] = 'stratified_permutation' if run.test == 'replicate_permutation' else 'van_elteren'
        rows.append(finish(row, [*_floor_flags(res, run.alpha), *extra], stratum=''))
    return rows


def _today(contrast, row, scope):
    """The verdict `pair_contrast` writes now for this row, matched on the identity columns both tables have."""
    if contrast is None or contrast.empty:
        return {}
    keep = _match(contrast['reference_condition'], row['reference']) & _match(contrast['condition'], row['condition'])
    for column in (*SCOPE_COLUMNS, 'depth_seed'):
        if column in contrast and column in scope:
            keep &= _match(contrast[column], scope[column])
    hit = contrast.loc[keep]
    if hit.empty:
        return {}
    # library choice [A516]
    if len(hit) > 1 and 'depth_seed' in hit and 'depth_seed' not in scope:
        hit = hit.loc[_text(hit['depth_seed']) == ''] if (_text(hit['depth_seed']) == '').any() else hit
    first = hit.iloc[0]
    return {k: _fmt(first[v]) if v in first and pd.notna(first[v]) else '' for k, v in TODAY.items()}


def summarize(tables, summary, **params):
    """(levels, contrasts) DataFrames of one measure. tables: {table name: DataFrame} for the tables its row specs name.
    summary: the measure's `summary:` declaration. params: measure, reference_condition, design, test, test_chosen_by,
    requirements, quality, scopes, contrast (pair_contrast's table, for the `today_*` columns), declared_pairs (its pairs
    keyed by reference condition), unit, alpha, B, seed, direction,
    sample_conditions, exclude (samples left out), reading (the tag of every row: the leave-out recursion), inputs. A row spec's
    `contrast: <analysis>` is the analysis of the verdict its rows are graded by (`today_*`); without it the table's `analysis` column is."""
    run = _Run(tables, summary, params)
    exclude = set(params.get('exclude') or ())
    levels, contrasts = [], []
    for spec in summary.get('rows') or []:
        tag = params.get('reading') or spec.get('reading') or 'primary'
        frame = tables.get(spec['table'])
        if frame is None and spec.get('optional'):
            continue          # a table the declaration says may be absent (its step was not asked): nothing is written for it
        if frame is None:
            levels.append({**{c: '' for c in LEVEL_COLUMNS}, 'measure': run.measure, 'reading': tag, 'row_kind': row_kind(spec),
                           'quantity': spec.get('value') or spec.get('count'), 'n': 0, 'flags': 'table_not_found', 'inputs': run.inputs})
            continue
        frame = select(frame, spec.get('where'))
        if frame.empty:
            # a shared table (one `analysis` per measure) that holds none of this spec's rows: nothing to summarise, and its
            # grouping columns may not exist in the table at all
            continue
        if spec.get('verdict_of'):
            contrasts.extend(_stated_verdicts(run, spec, tag, frame))     # a verdict the table already states: one contrast row each
            continue
        if spec.get('unpair'):
            frame = unpair(frame, spec['unpair'], spec.get('by') or [])
        if spec.get('count'):
            frame, spec = _counted(frame, spec)
        if 'condition' not in frame and params.get('sample_conditions') and 'sample' in frame:
            frame = frame.assign(condition=frame['sample'].map(params['sample_conditions']))
        pair_only = 'sample' not in frame and {'sample_a', 'sample_b'} <= set(frame)
        targets = [('', frame)] + [(s['part'], overlaps(frame, s)) for s in params.get('scopes') or []
                                   if not s.get('measure') or s['measure'] == run.measure]
        for target, part in targets:
            if target and part.empty:
                levels.append({**{c: '' for c in LEVEL_COLUMNS}, 'measure': run.measure, 'reading': tag, 'target': target,
                               'row_kind': row_kind(spec), 'n': 0, 'flags': 'target_no_rows'})
                continue
            _spec_rows(run, spec, tag, target, part, pair_only, exclude, levels, contrasts)
    if summary.get('from') and not params.get('reading') and not exclude:
        mapped = summary['from']
        frame = tables.get(mapped['table'])
        if frame is None:
            contrasts.append(_blank(measure=run.measure, reading='primary', row_kind=f"from={mapped['table']}", test='source',
                                    design='association', flags='table_not_found', inputs=run.inputs))
        else:
            contrasts.extend(_from_rows(run, mapped, frame, (summary.get('rows') or [{}])[0].get('by') or []))
    if not params.get('reading') and not exclude:
        for spec in summary.get('nulls') or []:
            frame = tables.get(spec['table'])
            if frame is not None:
                contrasts.extend(_null_rows(run, spec, frame, spec.get('reading') or 'primary'))
    _today_and_families(run, contrasts, params.get('contrast'))
    _reading_flags(contrasts)
    _rank_flags(summary, levels)
    _reading_order_flags(summary, levels)
    if params.get('quality_leave_out') and not params.get('reading'):
        present = {sample for level in levels for sample in str(level['samples']).split(';')}
        for sample in dict.fromkeys(params['quality_leave_out']):
            if sample not in present:
                continue
            sub_l, sub_c = summarize(tables, summary, **{**params, 'exclude': [*exclude, sample],
                                                        'reading': f'leave_out:without_{sample}'})
            for row in sub_l.to_dict('records'):
                row['left_out'] = sample
                levels.append(row)
            for row in sub_c.to_dict('records'):
                row['flags'] = ';'.join(x for x in [row['flags'], f'left_out:{sample}'] if x)
                contrasts.append(row)
    _reading_flags(contrasts)
    contrasts.extend(run.replicates)
    return (pd.DataFrame(levels, columns=LEVEL_COLUMNS).reset_index(drop=True),
            pd.DataFrame(contrasts, columns=CONTRAST_COLUMNS).reset_index(drop=True))


def _counted(frame, spec):
    """A row spec with `count: <column>` counts rows instead of reading a value: the number of rows of each value of that column
    (per sample, condition, scope and `by` group), the value of the category being one more region column. The table is the
    declaration's, so a column it lacks stays a flagged `value_column_missing`."""
    column = spec['count']
    if column not in frame:
        return frame, {**{k: v for k, v in spec.items() if k != 'count'}, 'value': column}
    by = [c for c in (spec.get('by') or []) if c in frame]
    keys = list(dict.fromkeys(c for c in ('sample', 'condition', *SCOPE_COLUMNS, 'depth_seed', *by, column) if c in frame))
    counted = frame.groupby(keys, dropna=False, sort=True).size().rename('n_rows').reset_index()
    return counted, {**{k: v for k, v in spec.items() if k != 'count'}, 'value': 'n_rows',
                     'by': list(dict.fromkeys([*(spec.get('by') or []), column]))}


def _from_rows(run, mapped, frame, by):
    """The contrast rows of `summary.from` {table, columns: {p, q?, p_floor?, effect?, ci_low?, ci_high?, statistic?}, unit?, test?}:
    the operator's own test, mapped and not recomputed. One row per row of the table: `condition` is its sample (else its
    condition), `region` the row spec's `by` columns that are not scope columns, `p`, `q`, `p_floor` and the effect are the
    columns the declaration names, `test` is `source`, `unit` and `test_source` are what the declaration says the test counts
    and is. q stays the source's (its family is the source's); nothing here adjusts it again."""
    cols = mapped['columns']
    regional = [c for c in by if c not in ('condition', 'sample') and c not in (*SCOPE_COLUMNS, 'depth_seed')]
    rows = []
    for _, r in frame.iterrows():
        def cell(name):
            v = r.get(name) if name in r.index else None
            return '' if v is None or v is pd.NA or (isinstance(v, float) and not math.isfinite(v)) else v

        def number(key):
            v = cell(cols[key]) if key in cols else ''
            try:
                return float(v) if v != '' else ''
            except (TypeError, ValueError):
                return ''
        scope = {c: cell(c) for c in (*SCOPE_COLUMNS, 'depth_seed') if c in r.index}
        p, q, floor = number('p'), number('q'), number('p_floor')
        flags = ['no_p_in_source'] if p == '' else []
        if floor != '' and floor > run.alpha:
            flags.append('p_floor_above_alpha')
        who = cell('sample') or cell('condition')
        rows.append(_blank(**{**scope, 'measure': run.measure, 'reading': 'primary', 'row_kind': f"from={mapped['table']}",
                              'quantity': cols['p'], 'region': '|'.join(str(cell(c)) for c in regional if c in r.index),
                              'condition': str(who), 'design': 'association', 'effect': number('effect'),
                              'ci_low': number('ci_low'), 'ci_high': number('ci_high'), 'statistic': number('statistic'),
                              'test': 'source', 'unit': mapped.get('unit', ''), 'test_source': mapped.get('test', ''),
                              'test_chosen_by': 'declared', 'p': p, 'p_floor': floor, 'q': q, 'flags': ';'.join(flags),
                              'inputs': run.inputs}))
    return rows


def _positions_of(positions, spec):
    """The summary's `positions:` when this row spec is the quantity they are the positions of: a primary row (a companion reading is
    another quantity, with its own values) whose `where` names no other kind of row than the positions' `where` does (a table that holds
    several metrics ranks each one's own positions, never another's)."""
    if not positions or spec.get('reading'):
        return None
    mine, theirs = spec.get('where') or {}, positions.get('where') or {}
    return None if any(k in theirs and theirs[k] != v for k, v in mine.items()) else positions


def _spec_rows(run, spec, tag, target, frame, pair_only, exclude, levels, contrasts):
    """The level and contrast rows of one row spec over one (possibly scoped) frame. A table that does not hold what the spec names
    never stops the step: the column it lacks is a flag on the row, and nothing is read as a number that is not one."""
    by = spec.get('by') or []
    scope_cols, regional = _group_columns(frame, by)
    notes = [f'by_column_missing:{c}' for c in regional if c not in frame]
    regional = [c for c in regional if c in frame]
    first = len(levels)
    if spec['value'] not in frame:
        levels.append({**{c: '' for c in LEVEL_COLUMNS}, 'measure': run.measure, 'reading': tag, 'target': target,
                       'row_kind': row_kind(spec), 'quantity': spec['value'], 'n': 0, 'inputs': run.inputs,
                       'flags': ';'.join([f"value_column_missing:{spec['value']}", *notes])})
        return
    _spec_groups(run, spec, tag, target, frame, pair_only, exclude, levels, contrasts, scope_cols, regional)
    if not pair_only and 'condition' not in frame:
        notes.append('no_condition_column')
    for level in levels[first:]:
        level['flags'] = ';'.join(x for x in [level['flags'], *notes] if x)
        if spec.get('beside'):
            level['_beside'] = True       # private: a beside number is not ranked or marked by the headline


def _spec_groups(run, spec, tag, target, frame, pair_only, exclude, levels, contrasts, scope_cols, regional):
    by = spec.get('by') or []
    keys = [*scope_cols, *regional]
    pos_spec = _positions_of(run.summary.get('positions'), spec)
    pos_frame = run.tables.get(pos_spec['table']) if pos_spec else None
    if pos_frame is not None:
        pos_frame = select(pos_frame, pos_spec.get('where'))
        if target and run.p.get('scopes'):
            scope = next(s for s in run.p['scopes'] if s['part'] == target)
            pos_frame = overlaps(pos_frame, scope)
    if pair_only:
        frame = frame.assign(_v=_numbers(frame[spec['value']]))
    parts = frame.groupby(keys, sort=True, dropna=False) if keys else [((), frame)]
    for key, part in parts:
        key = key if isinstance(key, tuple) else (key,)
        named = dict(zip(keys, key))
        ident = {'measure': run.measure, 'reading': tag, 'target': target, 'row_kind': row_kind(spec),
                 'quantity': spec['value'], 'region': '|'.join(str(named[c]) for c in regional),
                 **{c: ('' if pd.isna(named[c]) else named[c]) for c in scope_cols},
                 # the analysis of the verdict this row is graded by, when the row spec names one (R-b `contrast:`); not a column
                 # `contrast: false`: no verdict is written for this quantity (a per-region value beside a genome-wide verdict)
                 **({'_contrast': spec['contrast']} if isinstance(spec.get('contrast'), str) or spec.get('contrast') is False else {})}
        scope = {c: named[c] for c in scope_cols}
        pf = pos_frame
        if pf is not None:
            for c, v in scope.items():
                if c in pf:
                    pf = pf.loc[_match(pf[c], v)]
            for c in regional:
                if c in pf:
                    pf = pf.loc[_match(pf[c], named[c])]
        if pair_only:
            _pair_group(run, ident, part, spec, scope, exclude, levels, contrasts)
            continue
        if 'sample' not in part:
            _pooled_group(run, ident, part, spec, scope, levels)
            continue
        unit = _row_unit(run, spec, part)
        left_out = _row_left_out(run, spec, part, scope)
        kept = part.loc[~part['sample'].isin(exclude)]
        values, cond_of = _per_sample(part, spec['value'], exclude)
        if not values:
            if spec.get('reason') and 'condition' in kept and not kept.empty:
                for cond in _ordered(run, {c for c in _text(kept['condition']) if c}):
                    cpart = kept.loc[_text(kept['condition']) == cond]
                    csamples = sorted(dict.fromkeys(map(str, cpart['sample'].dropna())))
                    ok, total, evaluable, qflags = _quality_of(run, csamples)
                    levels.append({**{c: '' for c in LEVEL_COLUMNS}, **ident, 'condition': cond, 'n': len(csamples),
                                   'samples': ';'.join(csamples), 'unit': _row_unit(run, spec, cpart),
                                   'units_ok': ok, 'units_total': total, 'evaluable_fraction': evaluable,
                                   'left_out': left_out, 'reason': _row_reason(spec, cpart),
                                   'flags': ';'.join(['no_finite_values', *qflags]), 'inputs': run.inputs})
                if any(_text(kept['condition']) == ''):
                    cpart = kept.loc[_text(kept['condition']) == '']
                    levels.append({**{c: '' for c in LEVEL_COLUMNS}, **ident, 'n': 0, 'unit': _row_unit(run, spec, cpart),
                                   'left_out': left_out, 'reason': _row_reason(spec, cpart),
                                   'flags': 'no_finite_values', 'inputs': run.inputs})
            else:
                levels.append({**{c: '' for c in LEVEL_COLUMNS}, **ident, 'n': 0, 'unit': unit, 'left_out': left_out,
                               'reason': _row_reason(spec, kept), 'flags': 'no_finite_values', 'inputs': run.inputs})
            continue
        conds = _ordered(run, {cond_of[s] for s in values})
        comparisons = _comparisons(run, conds)
        strata = {}
        for comparison in comparisons:
            strata.update(comparison.get('strata') or {})
        pos_counts = {}
        out = []
        for comparison in comparisons:
            if run.summary.get('headline') or run.summary.get('from') or spec.get('beside'):
                break      # a description ranks its levels; a mapped test is the source's own; a `beside` number (a baseline, an
                           # interval end, a count) is printed next to the quantity and is not itself compared
            for row in _compare(run, ident, comparison, values, cond_of, pf, pos_spec if pf is not None else None, None):
                pos_counts.update(row.pop('_positions', {}))
                out.append(row)
        contrasts.extend(out)
        if spec.get('per_replicate') and not spec.get('beside'):
            for comparison in comparisons:
                run.replicates.extend(_replicate_rows(run, ident, comparison, values, cond_of))
        for cond in conds:
            positions = ';'.join(f'{s}={pos_counts[s]}' for s in values if cond_of[s] == cond and s in pos_counts)
            cpart = kept.loc[_text(kept['condition']) == str(cond)] if 'condition' in kept else kept
            levels.append(_level(run, ident, values, cond_of, cond, '', positions, left_out=left_out,
                                 unit=_row_unit(run, spec, cpart), reason=_row_reason(spec, cpart)))
            if strata:
                for stratum in dict.fromkeys(strata.get(s, '(none)') for s in values if cond_of[s] == cond):
                    sub = {s: v for s, v in values.items() if strata.get(s, '(none)') == stratum}
                    spart = cpart.loc[cpart['sample'].isin(sub)]
                    levels.append(_level(run, ident, sub, cond_of, cond, stratum, '', left_out=left_out,
                                         unit=_row_unit(run, spec, spart), reason=_row_reason(spec, spart)))
        # conditions whose rows all had non-finite values beside conditions with finite values (e.g. single-sample conditions
        # in merge_check.tsv): keep a flagged row with the table's reason instead of silently dropping them
        if spec.get('reason') and 'condition' in kept:
            missing_conds = [c for c in _ordered(run, {c for c in _text(kept['condition']) if c}) if c not in conds]
            for cond in missing_conds:
                cpart = kept.loc[_text(kept['condition']) == cond]
                csamples = sorted(dict.fromkeys(map(str, cpart['sample'].dropna())))
                ok, total, evaluable, qflags = _quality_of(run, csamples)
                levels.append({**{c: '' for c in LEVEL_COLUMNS}, **ident, 'condition': cond, 'n': len(csamples),
                               'samples': ';'.join(csamples), 'unit': _row_unit(run, spec, cpart),
                               'units_ok': ok, 'units_total': total, 'evaluable_fraction': evaluable,
                               'left_out': left_out, 'reason': _row_reason(spec, cpart),
                               'flags': ';'.join(['no_finite_values', *qflags]), 'inputs': run.inputs})


def _ordered(run, conditions):
    """The conditions with the reference first, the others by name: the same tables in any row order give the same rows."""
    ref = run.p.get('reference_condition')
    return sorted(conditions, key=lambda c: (c != ref, str(c)))


def _comparisons(run, conditions):
    """The comparisons to make: the `design` rule's, or every other condition against `reference_condition`."""
    given = (run.design or {}).get('comparisons')
    if given:
        return [c for c in given if c['reference'] in conditions and c['condition'] in conditions]
    ref = run.p.get('reference_condition')
    return [{'reference': ref, 'condition': c, 'design': 'replicated'} for c in conditions if c != ref] if ref in conditions else []


def _pair_group(run, ident, part, spec, scope, exclude, levels, contrasts):
    """A table that exists only for pairs of samples: the within-condition pair mean per condition, and the distance
    permutation between the reference and each other condition."""
    cond_a = part['condition_a'] if 'condition_a' in part else part.get('condition')
    cond_b = part['condition_b'] if 'condition_b' in part else cond_a
    part = part.assign(_ca=cond_a, _cb=cond_b)
    part = part.loc[~(part['sample_a'].isin(exclude) | part['sample_b'].isin(exclude))]
    conds, cond_of = [], {}
    for a, b, ca, cb in zip(part['sample_a'], part['sample_b'], part['_ca'], part['_cb']):
        cond_of[a], cond_of[b] = ca, cb
    conds = _ordered(run, set(cond_of.values()))
    comparisons = _comparisons(run, conds)
    left_out = _row_left_out(run, spec, part, scope)
    for cond in conds:
        within = part.loc[(part['_ca'] == cond) & (part['_cb'] == cond)]
        note = ''
        if within.empty:
            # a table of cross-condition pairs only (`where: {pair: across}`): the pairs that end in this condition; the
            # condition that is never the second end has no pair at all, and its row says so rather than staying a bare blank
            within = part.loc[part['_cb'] == cond]
            note = 'across_pairs' if len(within) else 'no_pairs_of_this_condition'
        vals = within['_v'].dropna().tolist()
        samples = sorted(s for s in cond_of if cond_of[s] == cond)
        ok, total, evaluable, qflags = _quality_of(run, samples)
        levels.append({**{c: '' for c in LEVEL_COLUMNS}, **ident, 'condition': cond, 'n': len(samples),
                       'samples': ';'.join(samples), 'value': float(np.mean(vals)) if vals else '', 'statistic': 'mean',
                       'sample_values': ';'.join(f'{a}|{b}={v:.10g}' for a, b, v in zip(within['sample_a'], within['sample_b'], within['_v'])),
                       'value_low': min(vals) if vals else '', 'value_high': max(vals) if vals else '',
                       'unit': _row_unit(run, spec, within if len(within) else part),
                       'units_ok': ok, 'units_total': total, 'evaluable_fraction': evaluable,
                       'left_out': _row_left_out(run, spec, within, scope) or left_out,
                       'reason': _row_reason(spec, within if len(within) else part),
                       'flags': ';'.join(x for x in [note, *qflags] if x), 'inputs': run.inputs})
    for comparison in comparisons:
        rv = {s: 0.0 for s in cond_of if cond_of[s] == comparison['reference']}
        cv = {s: 0.0 for s in cond_of if cond_of[s] == comparison['condition']}
        both = {**rv, **cv}
        contrasts.extend(_compare(run, ident, comparison, both, cond_of, None, None, part.loc[:, ['sample_a', 'sample_b', '_v']]))


def _stated_verdicts(run, spec, tag, frame):
    """One contrast row per row of a table that states its own verdict (`verdict_of: {reference, condition, verdict, strength, margin,
    noise, source}`: the columns of the table, `source` the words saying what the verdict is). The row carries the `today_*` cells
    as the table has them, so a card prints it as it prints the primary's verdict (beyond / within replicate variation, margin, spread).
    No test is run and the verdict is not looked up again in the pair_contrast table: this verdict has its own reference."""
    v = spec['verdict_of']
    scope_cols = [c for c in (*SCOPE_COLUMNS, 'depth_seed') if c in frame]
    cell = lambda r, c: '' if not c or c not in r or pd.isna(r[c]) else r[c]
    rows = []
    for _, r in frame.iterrows():
        ident = {'measure': run.measure, 'reading': tag, 'target': '', 'row_kind': row_kind(spec), 'quantity': spec['value'],
                 '_contrast': False, **{c: cell(r, c) for c in scope_cols}}
        rows.append(_blank(**ident, reference=cell(r, v['reference']), condition=cell(r, v['condition']), design='stated',
                           test='source', test_source=v.get('source') or 'the verdict the table states', inputs=run.inputs,
                           today_verdict=cell(r, v['verdict']),
                           today_margin=_fmt(cell(r, v.get('margin'))), today_noise=_fmt(cell(r, v.get('noise')))))
    return rows


def _pooled_group(run, ident, part, spec, scope, levels):
    """A table with no `sample` column (a pooled set, or one row per comparison): its rows are not samples, so the level has no n
    and no test; the value is the row's own (the mean when several rows share the identity), flagged `no_sample_column`."""
    part = part.assign(_v=_numbers(part[spec['value']]),
                       _c=_text(part['condition']) if 'condition' in part else '')
    ok, total, evaluable, qflags = _quality_of(run, list(run.quality))     # a pooled row rests on every sample's judged units
    for condition, sub in part.groupby('_c', sort=True):
        vals = sub['_v'].dropna()
        flags = ['no_sample_column', *(['multiple_rows_per_group'] if len(sub) > 1 else []), *([] if len(vals) else ['no_finite_values'])]
        levels.append({**{c: '' for c in LEVEL_COLUMNS}, **ident, 'condition': condition,
                       'value': float(vals.mean()) if len(vals) else '', 'statistic': 'mean' if len(vals) > 1 else 'value',
                       'value_low': float(vals.min()) if len(vals) else '', 'value_high': float(vals.max()) if len(vals) else '',
                       'unit': _row_unit(run, spec, sub), 'units_ok': ok, 'units_total': total, 'evaluable_fraction': evaluable,
                       'left_out': _row_left_out(run, spec, sub, scope), 'reason': _row_reason(spec, sub),
                       'flags': ';'.join([*flags, *qflags]), 'inputs': run.inputs})


def _today_and_families(run, contrasts, contrast):
    """The `today_*` columns, then BH inside each family (the units tested inside one comparison) with the floors."""
    for row in contrasts:
        scope = {c: row[c] for c in (*SCOPE_COLUMNS, 'depth_seed') if row[c] != ''}
        # the row spec's own `contrast:` is the analysis of its verdict; the summary table's `analysis` column says it only when the
        # table labels the reading apart (loop_pileup labels the pooled and the equal-weight metric alike, the verdicts differ)
        if row.get('_contrast'):
            scope['analysis'] = row['_contrast']
        if row.get('_contrast') is not False:
            row.update(_today(contrast, row, scope))
        if row.get('today_verdict') in SPLIT_HALF_VERDICTS:
            row['flags'] = ';'.join(dict.fromkeys([x for x in [*row['flags'].split(';'), 'split_half_only'] if x]))
    families = {}
    for i, row in enumerate(contrasts):
        key = tuple(str(row[c]) for c in ('reading', 'target', *SCOPE_COLUMNS, 'depth_seed', 'reference', 'condition', 'stratum'))
        row['family'] = '|'.join(key)
        row['_k'] = key
        if row['p'] != '' and row['p'] is not None and row['test'] != 'source':
            families.setdefault((row['measure'], row['row_kind'], row['quantity'], *key), []).append(i)
    for members in families.values():
        res = st.bh([contrasts[i]['p'] for i in members], alpha=run.alpha,
                    floors=[contrasts[i]['p_floor'] if contrasts[i]['p_floor'] != '' else None for i in members])
        for i, q, above in zip(members, res['q'], res['p_floor_above_alpha']):
            row = contrasts[i]
            row['m'], row['q'] = res['m'], _fmt(q)
            extra = (['family_cannot_pass'] if res['family_cannot_pass'] and res['m'] > 1 else [])
            row['flags'] = ';'.join(dict.fromkeys([x for x in [*row['flags'].split(';'), *extra] if x]))
    for row in contrasts:
        row.pop('_k', None)
        row.pop('_contrast', None)
        if row['p'] == '' and row['test'] != 'source':
            row['m'], row['q'] = '', ''


def _reading_flags(contrasts):
    """On every primary row: the companion readings whose effect has the opposite sign (reading_direction_differs)."""
    def key(r):     # a reading's own analysis label is not part of what pairs it with the primary
        return tuple(str(r[c]) for c in ('target', 'row_kind', 'quantity', 'region', *(c for c in SCOPE_COLUMNS if c != 'analysis'),
                                         'depth_seed', 'reference', 'condition', 'stratum'))
    primary = {key(r): r for r in contrasts if r['reading'] == 'primary' and r['test'] != PER_REPLICATE}
    for row in contrasts:
        tag = row['reading']
        if tag == 'primary' or tag.startswith('test:') or row['test'] == PER_REPLICATE:
            continue
        # a companion reading has its own row_kind; match its primary on the rest of the identity
        main = primary.get(key(row)) or next((r for k, r in primary.items() if k[:1] == key(row)[:1] and k[2:] == key(row)[2:]), None)
        if main is None:
            # a companion that reads another column of another table (the second strength formula, AA x BB / AB^2, from the
            # classes table) has its own quantity: it pairs with the primary of the same target, region, scope and
            # condition when there is exactly one
            # (a companion band of the whole distance range, low 0 and high -1, is the primary's no-band scope)
            def whole(r):
                k = list(key(r)[3:])
                names = [c for c in SCOPE_COLUMNS if c != 'analysis']
                for i, c in enumerate(names):
                    if (c, k[1 + i]) in (('low_bp', '0'), ('high_bp', '-1')):
                        k[1 + i] = ''
                return k
            same = [r for k, r in primary.items() if k[:1] == key(row)[:1] and whole(r) == whole(row)]
            main = same[0] if len(same) == 1 else None
        if main is None:
            continue
        a, b = _num(main['effect']), _num(row['effect'])
        found = [f'reading_direction_differs:{tag}'] if a and b and (a > 0) != (b > 0) else []
        flags = [x for x in main['flags'].split(';') if x]
        main['flags'] = ';'.join(dict.fromkeys([*flags, *found]))


def _num(x):
    return float(x) if x not in ('', None) and isinstance(x, (int, float)) and math.isfinite(x) else 0.0


def _rank_flags(summary, levels):
    """`headline`: a description of the levels instead of a test. `order: levels` ranks the quantities of one region (the value
    columns the measure's row specs name, inside one reading, target, scope, region and condition): `rank:k`. `extremes: [max, min]`
    marks the highest and the lowest region of each quantity: `extreme:max`, `extreme:min`; with several region columns the last
    one is compared and the earlier ones group (`by: [chrom1, chrom2]` gives the partners of each chrom1)."""
    head = summary.get('headline')
    if not head:
        return
    scope = (*SCOPE_COLUMNS, 'depth_seed')
    live = [i for i, lv in enumerate(levels) if lv['value'] != '' and lv['stratum'] == '' and not lv.get('_beside')]

    def mark(i, flag):
        levels[i]['flags'] = ';'.join(x for x in [levels[i]['flags'], flag] if x)

    if head.get('order') == 'levels':
        groups = {}
        for i in live:
            lv = levels[i]
            groups.setdefault((lv['reading'], lv['target'], lv['region'], lv['condition'], *(lv[c] for c in scope)), []).append(i)
        for members in groups.values():
            if len(members) > 1:
                for rank, i in enumerate(sorted(members, key=lambda i: (-levels[i]['value'], levels[i]['row_kind'], levels[i]['quantity'])), 1):
                    mark(i, f'rank:{rank}')
    if head.get('extremes'):
        groups = {}
        for i in live:
            lv = levels[i]
            outer = lv['region'].rsplit('|', 1)[0] if '|' in str(lv['region']) else ''
            groups.setdefault((lv['reading'], lv['target'], lv['row_kind'], lv['quantity'], lv['condition'], outer,
                               *(lv[c] for c in scope)), []).append(i)
        for members in groups.values():
            if len(members) > 1:
                order = sorted(members, key=lambda i: (-levels[i]['value'], str(levels[i]['region'])))
                if 'max' in head['extremes']:
                    mark(order[0], 'extreme:max')
                if 'min' in head['extremes']:
                    mark(order[-1], 'extreme:min')


def _reading_order_flags(summary, levels):
    """A `headline: order` measure with a companion reading (a second caller, another window): where the companion ranks the
    quantities both have in another order than the primary does, every primary row of that group says
    `reading_order_differs:<tag>`, as `reading_direction_differs` does for a contrast. A group is one scope, target, region and
    condition; a quantity the other side lacks is not compared."""
    head = summary.get('headline')
    if not head or head.get('order') != 'levels':
        return
    scope = (*SCOPE_COLUMNS, 'depth_seed')
    groups = {}
    for i, lv in enumerate(levels):
        rank = next((int(f[5:]) for f in str(lv['flags']).split(';') if f.startswith('rank:')), None)
        if rank is not None:
            groups.setdefault((lv['reading'], lv['target'], lv['region'], lv['condition'], *(lv[c] for c in scope)), []).append((rank, lv['quantity'], i))
    for key, items in groups.items():
        tag = key[0]
        main = groups.get(('primary', *key[1:]))
        if tag == 'primary' or tag.startswith(('test:', 'leave_out:')) or not main:
            continue
        common = {q for _, q, _ in items} & {q for _, q, _ in main}
        mine = [q for _, q, _ in sorted(main) if q in common]
        theirs = [q for _, q, _ in sorted(items) if q in common]
        if len(common) > 1 and mine != theirs:
            for _, _, i in main:
                levels[i]['flags'] = ';'.join(x for x in [levels[i]['flags'], f'reading_order_differs:{tag}'] if x)


# ------------------------------------------------------------------------------------------------ nulls


NULL_TESTS = {'circular_shift': 'circular_shift', 'shuffle_in_universe': 'shuffle'}


def _null_rows(run, spec, frame, tag):
    """The contrast rows of one `nulls:` spec: one per row of the spatial-null table `frame` that `where` selects."""
    rows = []
    for _, r in select(frame, spec.get('where')).iterrows():
        def cell(name):
            v = r.get(name)
            return '' if v is None or (isinstance(v, float) and not math.isfinite(v)) or v != v else v
        scope = {c: cell(c) for c in (*SCOPE_COLUMNS, 'depth_seed') if c in r.index}
        p, floor = cell('p'), cell('p_floor')
        flags = []
        if floor != '' and floor > run.alpha:
            flags.append('p_floor_above_alpha')
        if cell('not_evaluable') != '':
            flags.append('not_evaluable')
        method = str(cell('method'))
        rows.append(_blank(**{**scope, 'measure': run.measure, 'reading': tag, 'target': '', 'row_kind': row_kind(spec),
                              'region': str(cell(spec['region'])) if spec.get('region') else '',
                              'reference': str(cell(spec.get('reference', 'against'))),
                              'condition': str(cell(spec.get('condition', 'sample'))), 'design': 'association',
                              'effect': cell('effect'), 'effect_kind': cell('effect_kind'), 'test': NULL_TESTS.get(method, method),
                              'unit': 'random placements',
                              'statistic': cell('observed'), 'p': p, 'p_floor': floor, 'n_ref': cell('n_against'),
                              'n_cond': cell('n_observed'), 'n_draws': cell('B'), 'exact': False, 'seed': cell('seed'),
                              'test_source': str(cell('source')), 'test_chosen_by': 'default', 'flags': ';'.join(flags),
                              'inputs': run.inputs}))
    return rows


# ------------------------------------------------------------------------------------------------ the step


def _typed(frame):
    """The frame with one type a column: a column that holds numbers and '' (a blank for "not applicable") becomes numeric with a
    missing value for each blank; any other mixed column becomes text, so the table can be stored."""
    out = frame.copy()
    for column in out.columns:
        series = out[column]
        if series.dtype != object:
            continue
        filled = series.map(lambda x: x if not (isinstance(x, str) and x == '') else None)
        if filled.map(lambda x: x is None or (isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool))).all():
            out[column] = pd.to_numeric(filled, errors='coerce')
        elif not series.map(lambda x: isinstance(x, str)).all():
            out[column] = series.map(lambda x: x if isinstance(x, str) else ('' if x is None else str(x)))
    return out


def _data_parts(path):
    """(the folders above a file, its stem, whether it lies in an object's `data/` folder). Inside one, only the folders below
    `data/` count: `.../data/result/saddle/S1/strength.parquet` gives (['result', 'saddle', 'S1'], 'strength', True). A file
    outside the store keeps every folder above it."""
    parts = path.with_suffix('').parts
    below = [i for i, p in enumerate(parts[:-1]) if p == 'data']
    return (list(parts[below[-1] + 1:-1]) if below else list(parts[:-1])), parts[-1], bool(below)


def _named(path, stem):
    """Whether a file is the declared table `stem` (`saddle/strength`, a delivered path without its extension): its own name is
    the stem's last part and the stem's folders come in order among the folders above it. The delivered path is the operator's
    delivery folder and file name; an object keeps its files as the operator wrote them (`data/result/saddle/S1/strength.parquet`,
    with a sample folder between, or flat as `data/samples.parquet`), so a folder the stem names must be among those above the
    file, in order, unless the object has none (a flat layout, which no folder can say). Only a .parquet or .tsv is a table (the
    main file of a set is a .bed beside its parquet)."""
    *folders, name = stem.split('/')
    above, own, stored = _data_parts(path)
    if own != name or path.suffix not in ('.parquet', '.tsv'):
        return False
    if stored and not above:
        return True
    it = iter(above)
    return all(any(f == part for part in it) for f in folders)


def _file_of(obj, stem):
    """The file of one input object that holds the declared table, when the object's own file does; else None."""
    path = Path(obj.path)
    return path if _named(path, stem) else None


def _sibling(obj, stem):
    """A file of the same object that holds the declared table (an output keeps the whole bundle its step wrote, so the tables of
    its sibling outputs lie beside its own file under `data/`), .parquet before .tsv."""
    root = next((p for p in Path(obj.path).parents if p.name == 'data'), None)
    found = sorted((p for p in root.rglob('*') if p.is_file() and p.suffix in ('.parquet', '.tsv') and _named(p, stem)),
                   key=lambda p: (p.suffix != '.parquet', p.as_posix())) if root else []
    return found[0] if found else None


def _table_of(objects, name):
    """The step's input tables that hold the declared table `name` (`saddle/strength.tsv`), concatenated. An object holds it in its
    own file (`_named`); when no object does, in a file beside the own file of one (the bundle of a step with several tables as
    outputs). A file is read once: the objects of one step share their bundle's files as hard links."""
    stem = name.rsplit('.', 1)[0]
    found = [path for path in (_file_of(obj, stem) for obj in objects) if path is not None] or \
            [path for path in (_sibling(obj, stem) for obj in objects) if path is not None]
    once = {(path.stat().st_dev, path.stat().st_ino): path for path in reversed(found)}      # the first of each physical file
    frames = [read_table(path)[0] for path in (p for p in found if once[(p.stat().st_dev, p.stat().st_ino)] is p)]
    return pd.concat(frames, ignore_index=True) if frames else None


def _judged(objects):
    """{sample: {requirement id: [{unit, result, measured}]}} from the judged inputs' `quality` fact (the executor's). An object that
    the step reads through two slots counts once."""
    out, seen = {}, set()
    for obj in objects or []:
        key = getattr(obj, 'object_id', None)
        if key is not None and key in seen:
            continue
        seen.add(key)
        record = (obj.facts or {}).get('quality') or {}
        sample = (obj.facts or {}).get('sample') or getattr(obj, 'name', '')
        for req, units in record.items():
            out.setdefault(sample, {}).setdefault(req, []).extend(
                u if isinstance(u, dict) else {'unit': u[0], 'result': u[1], 'measured': u[2]} for u in units)
    return out


def _quality_facts(requirements, quality):
    """{requirement id: {fact, units, criterion, n, k, not_established}} over every judged unit: how many meet the requirement and
    which do not (unit, result, what was measured: for orientation the region, the sample, the basis and rho), the record the card
    reads to name each unit that a row's `rests_on` count leaves out."""
    out = {}
    for req in requirements:
        units = [u for s in sorted(quality) for u in (quality[s] or {}).get(req['id'], [])]
        failing = sorted((u for u in units if u.get('result') != 'pass'), key=lambda u: str(u.get('unit')))
        out[req['id']] = {'fact': req['fact'], 'units': req.get('units', ''), 'criterion': req.get('criterion'), 'n': len(units),
                          'k': len(units) - len(failing),
                          'not_established': [{'unit': u.get('unit'), 'result': u.get('result'), 'measured': u.get('measured')}
                                              for u in failing]}
    return out


def _typed(frame):
    """One type per column, whatever mix of '' and numbers the rows carry: a column whose filled cells are all numbers is
    numeric (blank cells become NaN); any other column is text (blank cells stay '')."""
    out = frame.copy()
    for c in out.columns:
        col = out[c]
        filled = [v for v in col if not (v is None or (isinstance(v, str) and v == '') or (isinstance(v, float) and v != v))]
        if filled and all(isinstance(v, numbers.Number) and not isinstance(v, bool) for v in filled):
            out[c] = pd.to_numeric(col.map(lambda v: float('nan') if isinstance(v, str) else v), errors='coerce')
        elif filled:
            out[c] = col.map(lambda v: '' if v is None or (isinstance(v, float) and v != v) else str(v))
    return out


def _nothing_delivered(summary):
    """The facts of a summary none of whose declared tables was delivered (a measure the plan computed without them): both tables
    are written with no data rows, and the facts say so, naming the tables looked for, so that an empty summary is not read as
    "nothing to say". `summary_line` is the sentence the delivery records for the tables and a card says."""
    looked = sorted({spec['table'] for spec in summary.get('rows') or []} | {t for t in [(summary.get('positions') or {}).get('table')] if t}
                    | {spec['table'] for spec in summary.get('nulls') or []})
    if not looked:
        return {}
    return {'summary_flags': ['no_declared_table_delivered'], 'tables_looked_for': looked,
            'summary_line': f"no summary: none of {', '.join(looked)} was delivered"}


def run(ctx, inputs, params):
    summary = dict(params['summary'])
    objects = inputs['tables']
    names = {spec['table'] for spec in summary.get('rows') or []}
    for spec in summary.get('rows') or []:
        if isinstance(spec.get('left_out'), dict) and spec['left_out'].get('table'):
            names.add(spec['left_out']['table'])
    if summary.get('positions'):
        names.add(summary['positions']['table'])
    if summary.get('from'):
        names.add(summary['from']['table'])
    tables = {name: _table_of(objects, name) for name in names}
    tables = {k: v for k, v in tables.items() if v is not None}
    for spec in summary.get('nulls') or []:        # the null tables come in through their own slot
        found = _table_of(inputs.get('nulls') or [], spec['table'])
        if found is not None:
            tables[spec['table']] = found
    contrast_tables = [read_table(o.path) for o in inputs.get('contrast') or []]
    contrast = pd.concat([frame for frame, _ in contrast_tables], ignore_index=True) if contrast_tables else None
    declared_pairs = {}
    for _, facts in contrast_tables:
        if facts.get('reference_condition') and facts.get('pairs'):
            pairs = declared_pairs.setdefault(facts['reference_condition'], {})
            for sample, mates in facts['pairs'].items():
                pairs.setdefault(sample, set()).update(np.atleast_1d(mates))
    judged = _judged(inputs.get('judged'))
    hashes = ';'.join(str(o.object_id) for o in [*objects, *(inputs.get('contrast') or []), *(inputs.get('nulls') or [])])
    levels, contrasts = summarize(
        tables, summary, measure=params['measure'], reference_condition=params.get('reference_condition'),
        design=params.get('design') or {}, test=params.get('test') or 'default', test_chosen_by=params.get('test_chosen_by'),
        requirements=params.get('requirements') or [], quality=judged, quality_leave_out=params.get('quality_leave_out'),
        scopes=params.get('scopes') or [], contrast=contrast, declared_pairs=declared_pairs,
        unit=params.get('unit') or '', alpha=params['alpha'],
        B=params['B'], seed=params['seed'], direction=params.get('direction'), inputs=hashes)
    facts = {'measure': params['measure'], 'alpha': params['alpha'], 'B': params['B'], 'seed': params['seed']}
    if params.get('requirements') and judged:
        facts['quality'] = _quality_facts(params['requirements'], judged)
    if not tables:
        facts.update(_nothing_delivered(summary))
        if facts.get('summary_flags'):      # none of the declared tables came: no data row (the `table_not_found` rows are for a table missing beside others)
            levels, contrasts = levels.iloc[0:0], contrasts.iloc[0:0]
    # A plan with no second condition (planner: `without_control`) asks for the levels only: the contrasts are written with no row, and
    # the table says why (`no_second_condition`), so that the missing contrasts are not read as "nothing differs".
    contrast_facts = dict(facts)
    if params.get('no_contrast'):
        contrasts = contrasts.iloc[0:0]
        if 'summary_flags' not in facts:
            contrast_facts.update(summary_flags=['no_second_condition'], summary_line=f"no contrasts: {params['no_contrast']}")
    # each table in its own folder: an output object keeps the folder of its file, so the levels output delivers levels.tsv only
    # and the contrasts output contrasts.tsv only (one folder for both delivered each table twice)
    paths = {'levels': write_table(ctx, 'levels/levels.parquet', _typed(levels), facts, tsv=True),
             'contrasts': write_table(ctx, 'contrasts/contrasts.parquet', _typed(contrasts), contrast_facts, tsv=True)}
    return outputs(paths, facts={'levels': facts, 'contrasts': contrast_facts},
                   stats={'n_levels': int(len(levels)), 'n_contrasts': int(len(contrasts))})
