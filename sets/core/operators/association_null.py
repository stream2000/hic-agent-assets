"""Association with a spatial null (stage 3, S3-8; DESIGN §2.2d): an observed statistic of one set (or track) against another,
and the same statistic when the observed set is placed at random along the genome (`_spatial_null.py`).

Three statistics, one null machinery:
  match_fraction   the share of the observed intervals that have a match in the other set. `match: overlap` (default): the
                   interval, widened by `tolerance_bp` on each side, overlaps an interval of the other set (a boundary and a
                   peak; the rule of overlap_intervals); `match: start_within`: the start lies within `tolerance_bp` of a start
                   of the other set (boundary retention, the rule of replicate_retention / set_retention).
  overlap_bases    the bases of the observed intervals that lie in the other set (a labelled class and an annotation).
  track_spearman   Spearman's rho of two per-bin tables joined on `keys` (the observed one is x, the other is y); the null
                   rotates y along each chromosome.
The observed value and the null come from the same function. Every observed set is compared with every other set (never with
itself), and with `class_column` each class of the observed set is its own row.

The null is a circular shift (regioneR circularRandomizeRegions) or, with the `universe` input, the length-matched shuffle inside
the evaluable bins (bedtools shuffle -chrom -incl, GAT). Both draw B placements from a fixed seed; the seed is the same for every
row, so a row's p does not depend on which other rows are computed. The p is one-sided on each side, (1 + b) / (1 + B), never
below 1 / (B + 1); `p` is the side `alternative` names (two-sided by default: twice the smaller, capped at 1).

Plain numpy on top of `_spatial_null`; knows nothing of what the sets are."""
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import _spatial_null as sn
from ._common import chromsizes, coordinates, identity, match_chromosomes, outputs, read_table, require_bin_matches, with_identity, write_table
from ._columns import column_of
from .feature_association import joined
from .interval_relations import features

COLUMNS = ['statistic', 'method', 'alternative', 'sample', 'condition', 'against_sample', 'against_condition', 'against',
           'class', 'partition', 'tolerance_bins', 'tolerance_bp', 'observed', 'null_mean', 'null_low', 'null_high', 'fold', 'difference', 'effect',
           'effect_kind', 'p', 'p_above', 'p_below', 'p_floor', 'B', 'seed', 'n_observed', 'n_against',
           'n_dropped_outside_universe', 'unit', 'source', 'not_evaluable']
SOURCES = {'circular_shift': 'regioneR circularRandomizeRegions (Gel et al. 2016)',
           'shuffle_in_universe': 'bedtools shuffle -chrom -incl (Quinlan and Hall 2010), GAT (Heger et al. 2013)'}


def _name(obj):
    """A set's name in the rows: its sample, else its condition, else the first 12 hex digits of its file's sha256 (the same
    content gets the same name in any run, and no object id is written)."""
    facts = obj.facts or {}
    return str(facts.get('sample') or facts.get('condition') or hashlib.sha256(Path(obj.path).read_bytes()).hexdigest()[:12])


def _by_chrom(frame):
    return {str(c): g[['start', 'end']].to_numpy(dtype=np.int64) for c, g in frame.groupby(frame.chrom.astype(str), sort=True)}


def _fixed(frame):
    """The other set as the null reads it: per chromosome, sorted starts (for start_within) and merged intervals (overlap)."""
    out = {}
    for chrom, a in _by_chrom(frame).items():
        out[chrom] = (np.sort(a[:, 0]), sn._merge(a))
    return out


def _cover(merged, x):
    """Bases of the merged intervals below position x (array): the cumulative length that makes overlap counts vectorised."""
    if not len(merged):
        return np.zeros(len(x))
    length = merged[:, 1] - merged[:, 0]
    before = np.concatenate([[0], np.cumsum(length)[:-1]])
    i = np.searchsorted(merged[:, 0], x, side='right') - 1
    j = np.maximum(i, 0)
    inside = np.clip(x - merged[j, 0], 0, length[j])
    return np.where(i >= 0, before[j] + inside, 0).astype(float)


def interval_statistic(kind, match, bins, bp, fixed, bin_size=None):
    """A function of {chromosome: (n, 2) array} that returns the share of intervals with a match, or the bases in `fixed`.
    `start_within` widens by `bins` x `bin_size` (+ `bp`) when the bin size is given, the tolerance the pair tables of the
    retention operators use (boundary_consensus, interval_relations); a point-like call (a DI-HMM boundary of 1 bp) then
    gets the same tolerance as a bin-wide one. Without it, and for `overlap`, each interval is widened by `bins` times its own
    width (overlap_intervals' flank_bins, replicate_retention's width of a call)."""
    def statistic(regions):
        hits, total, bases = 0, 0, 0.0
        for chrom, a in regions.items():
            total += a.shape[0]
            if not a.shape[0] or chrom not in fixed:
                continue
            starts, merged = fixed[chrom]
            if kind == 'overlap_bases':
                bases += float((_cover(merged, a[:, 1]) - _cover(merged, a[:, 0])).sum())
                continue
            width = bin_size if (match == 'start_within' and bin_size) else a[:, 1] - a[:, 0]
            pad = bins * width + bp       # widened by `bins` bins (the bin size when it is given, else the interval's own width), plus `bp`
            if match == 'start_within':
                x = a[:, 0]
                near = np.searchsorted(starts, x + pad, side='right') - np.searchsorted(starts, x - pad, side='left')
                # library choice [A554]
                hits += int((near > 0).sum())
            else:
                lo, hi = a[:, 0] - pad, a[:, 1] + pad
                i = np.searchsorted(merged[:, 0], hi, side='left') - 1
                hits += int(((i >= 0) & (merged[np.maximum(i, 0), 1] > lo)).sum()) if len(merged) else 0
        if kind == 'overlap_bases':
            return bases
        return hits / total if total else np.nan
    return statistic


def _rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    ra, rb = stats.rankdata(a[ok]), stats.rankdata(b[ok])
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def track_statistic(frame):
    """Spearman's rho of x and y over the bins, as a function of the y bins' shifted positions: each x bin reads the value of
    the shifted y bin that covers its start (a rotation of y along the chromosome; the wrap-around is the circular part)."""
    x = {c: g for c, g in frame.groupby(frame.chrom.astype(str), sort=True)}
    xs = {c: g.start.to_numpy(np.int64) for c, g in x.items()}
    xv = {c: g._x.to_numpy(float) for c, g in x.items()}
    yv = {c: g._y.to_numpy(float) for c, g in x.items()}
    ys = {c: g.start.to_numpy(np.int64) for c, g in x.items()}
    width = {c: g.end.to_numpy(np.int64) - g.start.to_numpy(np.int64) for c, g in x.items()}
    regions = {c: np.stack([ys[c], ys[c] + width[c]], axis=1) for c in x}

    def statistic(shifted):
        a, b = [], []
        for chrom, moved in shifted.items():
            order = np.argsort(moved[:, 0], kind='stable')
            at = moved[order, 0]
            i = np.searchsorted(at, xs[chrom], side='right') - 1
            i[i < 0] = len(at) - 1
            a.append(xv[chrom])
            b.append(yv[chrom][order[i]])
        return _rho(np.concatenate(a), np.concatenate(b))
    return regions, statistic


def _draw(method, regions, sizes, universe, statistic, p):
    if method == 'circular_shift':
        return sn.circular_shift(regions, sizes, statistic, B=p['B'], seed=p['seed'], alternative=p['alternative'])
    return sn.shuffle_in_universe(regions, universe, statistic, B=p['B'], seed=p['seed'], alternative=p['alternative'])


def _row(res, labels, p, kind, n_against, unit):
    """One output row from a `_spatial_null` result: the observed value, the null, the effect against it and the p."""
    observed, mean = res['statistic'], res['null_mean']
    ok = bool(np.isfinite(observed) and np.isfinite(mean))
    difference = observed - mean if ok else np.nan
    fold = res['fold'] if ok and kind != 'track_spearman' else None
    effect, effect_kind = (fold, 'fold') if fold is not None else (difference, 'difference')
    return dict(labels, statistic=kind, method=res['method'], alternative=p['alternative'],
                observed=observed, null_mean=mean, null_low=res['null_low'], null_high=res['null_high'], fold=fold,
                difference=difference, effect=effect, effect_kind=effect_kind if ok else '',
                p=res['p'] if ok else np.nan, p_above=res['p_greater'] if ok else np.nan,
                p_below=res['p_less'] if ok else np.nan, p_floor=res['p_floor'], B=res['B'], seed=res['seed'],
                n_observed=res['n']['regions'], n_against=n_against,
                n_dropped_outside_universe=res['n_dropped_outside_universe'], unit=unit, source=SOURCES[res['method']],
                not_evaluable='' if ok else 'observed_or_null_not_finite')


def _empty_row(labels, p, kind, n_observed, n_against, why):
    return dict(labels, statistic=kind, method=p['method'], alternative=p['alternative'], p_floor=1.0 / (1 + p['B']),
                B=p['B'], seed=p['seed'], n_observed=n_observed, n_against=n_against, n_dropped_outside_universe=0,
                unit='random placements', source=SOURCES[p['method']], not_evaluable=why)


def _observed(obj, p):
    """[(extra labels, frame)] the observed set is read as: one table, or, with class_column name, the labelled partitions of a
    domain set (one per sample and fit, as chromhmm_overlap_enrichment reads them)."""
    if p['class_column'] == 'name':
        from .chromhmm_overlap_enrichment import labelled_partitions
        return [({'sample': str(sample or obj.facts.get('sample') or ''), 'partition': str(fit or '')}, frame.reset_index(drop=True))
                for (sample, fit), frame in labelled_partitions(obj)]
    if obj.type == 'loop_set':        # each loop's two anchors, as overlap_intervals reads them
        return [({}, features(obj)[0].reset_index(drop=True))]
    table = coordinates(read_table(obj.path)[0]).reset_index(drop=True)
    if _by_condition(table):
        return [({'condition': str(c), 'sample': str(c)}, part.reset_index(drop=True)) for c, part in table.groupby('condition', sort=False)]
    return [({}, table)]


def _by_condition(table):
    """True for one table that holds the sets of several conditions (a condition column, no definition column: the consensus
    boundaries of boundary_consensus): each condition is then one set, named by it, as a sample's set is named by its sample."""
    return 'condition' in table and 'definition' not in table and table['condition'].nunique() > 1


def _against(obj):
    """[(labels, frame)] the other set is read as: one table, or, for a combine_peaks table (condition and definition columns),
    one set per condition and definition (named condition:definition, as peak_overlap's against column)."""
    if obj.type == 'loop_set':
        return [({'against': _name(obj)}, features(obj)[0].reset_index(drop=True))]
    table = coordinates(read_table(obj.path)[0]).reset_index(drop=True)
    if {'condition', 'definition'} <= set(table.columns):
        return [({'against_condition': str(c), 'against': f'{c}:{d}'}, part.reset_index(drop=True))
                for (c, d), part in table.groupby(['condition', 'definition'], sort=False)]
    if _by_condition(table):
        return [({'against_condition': str(c), 'against': str(c)}, part.reset_index(drop=True)) for c, part in table.groupby('condition', sort=False)]
    return [({'against_sample': obj.facts.get('sample') or '', 'against_condition': obj.facts.get('condition') or '',
              'against': _name(obj)}, table)]


def _evaluable(frame, p):
    return frame.loc[frame['evaluable'].astype(bool)] if p['evaluable_only'] and 'evaluable' in frame else frame


def interval_rows(ctx, inputs, p):
    kind, rows = p['statistic'], []
    universe = None
    if p['method'] == 'shuffle_in_universe':
        if not inputs.get('universe'):
            raise ValueError('association_null: method shuffle_in_universe needs the universe input (the bins that can be measured)')
        first = inputs['universe'][0]
        uni = read_table(first.path)[0]
        universe = _by_chrom(uni)
    elif inputs.get('universe'):
        raise ValueError('association_null: a universe is given, but the circular shift does not read it; '
                         'give method shuffle_in_universe or leave the universe out')
    unit = 'bases' if kind == 'overlap_bases' else 'fraction of intervals'
    for obj, other in product(inputs['observed'], inputs['against']):
        same = obj.object_id == other.object_id
        for extra_against, theirs_all in _against(other):
            for extra, own in _observed(obj, p):
                # one object is never compared with itself; a table of several conditions' sets is compared condition against condition
                if same and (extra.get('condition') is None or extra['condition'] == extra_against.get('against_condition')):
                    continue
                theirs = match_chromosomes(own, theirs_all, obj, other)
                own, theirs = _evaluable(own, p), _evaluable(theirs, p)
                sizes = chromsizes(ctx, obj, frame=own).to_dict() if len(own) else {}
                fixed = _fixed(theirs)
                classes = [(None, own)]
                if p['class_column']:
                    column = own[column_of(own.columns, p['class_column'])]
                    names = p['classes'] or sorted(column.dropna().astype(str).unique())
                    classes = [(c, own.loc[column.astype(str).eq(c) & column.notna()]) for c in names]
                for label, part in classes:
                    labels = dict(sample=obj.facts.get('sample') or '', condition=obj.facts.get('condition') or '',
                                  against_sample='', against_condition='', against='', **{'class': label or ''}, partition='',
                                  tolerance_bins=p['tolerance_bins'], tolerance_bp=p['tolerance_bp'])
                    labels.update(extra_against)
                    labels.update(extra)
                    labels['sample'] = labels['sample'] or _name(obj)
                    if not len(part) or not len(theirs):
                        rows.append(_empty_row(labels, p, kind, len(part), len(theirs),
                                               'no_observed_intervals' if not len(part) else 'no_intervals_in_the_other_set'))
                        continue
                    regions = _by_chrom(part)
                    statistic = interval_statistic(kind, p['match'], p['tolerance_bins'], p['tolerance_bp'], fixed, p['bin_size'])
                    missing = [c for c in regions if c not in sizes]
                    if missing and p['method'] == 'circular_shift':
                        raise ValueError(f"association_null: no chromosome length for {', '.join(missing[:5])} in the assembly of "
                                         f"{_name(obj)}; the circular shift needs the length of every chromosome the set lies on")
                    res = _draw(p['method'], regions, sizes, universe, statistic, p)
                    rows.append(_row(res, labels, p, kind, len(theirs), unit))
    return rows


def track_rows(ctx, inputs, p):
    rows = []
    for obj, other in product(inputs['observed'], inputs['against']):
        x = read_table(obj.path)[0].reset_index(drop=True)
        y = read_table(other.path)[0].reset_index(drop=True)
        y = match_chromosomes(x, y, obj, other)
        by = [c for c in p['by'] if c in x and c in y]
        x_column, y_column = column_of(x.columns, p['x_column']), column_of(y.columns, p['y_column'])
        merged = joined(x, y, list(p['keys']), by, x_column, y_column, [], False)
        require_bin_matches(x, y, merged['_merge'].eq('both').any() if '_merge' in merged else True, 'the second track')
        merged = merged.loc[merged['_merge'].eq('both')] if '_merge' in merged else merged
        groups = merged.groupby(by, sort=False, dropna=False) if by else [((), merged)]
        for key, part in groups:
            key = key if isinstance(key, tuple) else (key,)
            labels = dict(zip(by, key))
            labels.update(sample=str(labels.get('sample') or obj.facts.get('sample') or ''), condition=str(labels.get('condition') or obj.facts.get('condition') or ''),
                          against=p['y_name'] or p['y_column'], **{'class': p['x_name'] or p['x_column']})
            part = part.sort_values(['chrom', 'start'], kind='stable')
            ok = np.isfinite(part._x.to_numpy(float)) & np.isfinite(part._y.to_numpy(float))
            if ok.sum() < 3:
                rows.append(_empty_row(labels, p, 'track_spearman', int(ok.sum()), int(ok.sum()), 'fewer_than_three_finite_bins'))
                continue
            if 'end' not in part:
                part = part.assign(end=part.start + 1)
            regions, statistic = track_statistic(part)
            sizes = {c: int(a[:, 1].max()) for c, a in regions.items()}
            res = sn.circular_shift(regions, sizes, statistic, B=p['B'], seed=p['seed'], alternative=p['alternative'])
            rows.append(_row(res, labels, p, 'track_spearman', int(ok.sum()), 'Spearman rho'))
    return rows


def run(ctx, inputs, params):
    p = dict(params)
    if p['statistic'] == 'track_spearman':
        if not p['x_column'] or not p['y_column']:
            raise ValueError('association_null: track_spearman needs x_column and y_column')
        rows = track_rows(ctx, inputs, p)
    else:
        rows = interval_rows(ctx, inputs, p)
    extra = [c for r in rows for c in r if c not in COLUMNS]
    table = pd.DataFrame(rows, columns=list(dict.fromkeys([*extra, *COLUMNS])))
    meta = dict(parameters=params, statistic=p['statistic'], method=p['method'], B=p['B'], seed=p['seed'],
                note='p is (1 + b) / (1 + B) over B placements, one-sided on each side; p follows `alternative`')
    table = with_identity(table, identity(p, window_bp=p['window']))
    # one file per use (result_key); a window and a depth branch are directories, which the delivery merges into one long table
    # by the identity columns (branch, depth_seed, window_bp), as it does the replicate_retention tables
    branch = (f"w{p['window']}/" if p['window'] is not None else '') + (f"depth_seed{p['depth_seed']}/" if p['depth_seed'] is not None else '')
    where = 'result/association_null/' + branch + (params['result_key'] or 'null') + '.parquet'
    (ctx.staging / where).parent.mkdir(parents=True, exist_ok=True)
    return outputs({'association': write_table(ctx, where, table, meta, tsv=True)}, {'association': meta},
                   stats={'n_rows': int(len(table)), 'B': p['B']})
