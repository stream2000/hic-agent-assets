"""object_change: the change of one per-object quantity (a domain, a loop, a region pair, a bin, a gene) between
conditions, object by object, with the share of objects that fall or rise, their ranks, the change within each
registry stratum (batch, cohort) and, from raw-count maps with replicates, an edgeR quasi-likelihood test per object.

Two ways in:
- tables (a per-sample result, [{label, path, group, unit, pair_with, stratum}]): one value per object and sample from
  each sample's table (the result's first table, or the table named `table` beside it). Per object, the samples of
  one biological unit are averaged first (one value per unit, as compare does), then the units of each condition;
  change = condition mean minus reference mean (or log2 of their ratio, positive means only). With registered pairs
  (pair_with), paired_change is the mean over pairs of the sample minus its control. No per-object test.
- objects + maps (a BEDPE of loops or region pairs, or a BED of intervals such as domains; the samples' maps at one
  resolution): each object's raw contacts are counted per library, as diffHic's connectCounts counts read pairs
  between given regions (User's Guide 3.3.1): the pixels (i, j), i <= j, with bin i on the anchor that starts first
  and bin j on the other (a BED interval is the box of the interval with itself; the diagonal pixel is left out with
  drop_diagonal). Libraries of one unit, condition and stratum are summed (technical replicates, guide 2.5). With at
  least two units in every compared condition, edgeR's QL test runs on the counts (object_change_edger.R): library
  sizes = summed counts over the chosen chromosomes, normalization library (norm factors 1) or tmm, the aveLogCPM
  filter, design ~ [pairing] + [stratum] + condition, robust QL fit, BH over the tested objects of a contrast. With
  fewer units the change is the log2 ratio of the conditions' summed counts per library size (0.5 added to each sum)
  and there is no test.

Both ways: objects.tsv (per object and condition: the change, its signed and absolute ranks, the per-stratum agreement
and, with the test, logFC, logCPM, F, PValue, FDR, direction; and the change on both scales every time, whatever
`change` picks: change_difference (tables: condition mean minus reference mean; objects: counts per million library
contacts, condition minus reference) and change_log2_ratio (tables: log2 of the means' ratio, positive means only;
objects: the change itself), with change_scale naming the one `change` holds, for feature_association to read the
association on the other), strata.tsv (the change within each stratum),
summary.tsv (per condition, all and per stratum: objects, mean / median change, how many and what share fell or rose,
the signed-rank test across objects, labelled as objects within the same maps); with objects, decreased.tsv and
increased.tsv (the objects called at the FDR, BEDPE first: loops={'weakened': ..., 'strengthened': ...} of
anchor_overlap) and counts.tsv. Their selected_on column (_selection: the maps an object was selected on) holds the
objects' own (a selected_on column of objects=, as reference_loops writes; unknown without one) and this call's choice: an increased object
was chosen high on the condition's libraries and low on the reference's, a decreased one the other way; a reading of
these objects on the same maps (loop_strength) sets it against the maps it reads."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from _hic import Timer, read_job, select_chroms, write_result
from _selection import UNKNOWN, describe, join, parse, same_map, selection_read
from _stats import block_interval

BEDPE = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']
BED = ['chrom', 'start', 'end']
CARRY = ('feature_id', 'name', 'length_bp', 'selected_on')
HERE = Path(__file__).resolve().parent


def read_table(item, table):
    path = item['path']
    if table:
        path = Path(path).parent / f'{table}.tsv'
        if not path.is_file():
            have = sorted(p.stem for p in Path(item['path']).parent.glob('*.tsv'))
            raise ValueError(f"sample {item['label']}: no table {table!r} in its result (tables: {have})")
    return pd.read_csv(path, sep='\t')


def change_of(a, b, kind):
    """a relative to b: a - b, or log2(a / b) where both are positive."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if kind == 'difference':
        return a - b
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where((a > 0) & (b > 0), np.log2(a / b), np.nan)


def signed_rank(values):
    """Wilcoxon signed-rank test of the changes against 0 (scipy, two-sided); objects taken as independent."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v) & (v != 0)]
    if len(v) < 6:
        return np.nan
    return float(stats.wilcoxon(v).pvalue)


def shares(c):
    c = np.asarray(c, float)
    c = c[np.isfinite(c)]
    n = len(c)
    return dict(n_with_change=n, mean_change=float(c.mean()) if n else np.nan,
                median_change=float(np.median(c)) if n else np.nan,
                n_increased=int((c > 0).sum()), n_decreased=int((c < 0).sum()),
                fraction_increased=float((c > 0).mean()) if n else np.nan,
                fraction_decreased=float((c < 0).mean()) if n else np.nan,
                objects_signed_rank_p=signed_rank(c))


def add_ranks(frame, column='change'):
    """rank_change: 1 = the most negative change; rank_abs_change: 1 = the largest |change| (per condition)."""
    g = frame.groupby('condition', sort=False)[column]
    frame['rank_change'] = g.rank(method='min', ascending=True, na_option='keep')
    frame['rank_abs_change'] = frame[column].abs().groupby(frame['condition'], sort=False).rank(
        method='min', ascending=False, na_option='keep')
    return frame


def agreement(frame, strata, key):
    """n_strata (strata with a change) and n_strata_same_sign (strata whose change has the overall change's sign)."""
    if strata is None or not len(strata):
        return frame
    m = strata.merge(frame[key + ['condition', 'change']].rename(columns={'change': 'overall'}),
                     on=key + ['condition'], how='left')
    m = m[np.isfinite(m.change) & np.isfinite(m.overall)]
    m['same'] = np.sign(m.change) == np.sign(m.overall)
    agg = m.groupby(key + ['condition'], sort=False).agg(n_strata=('change', 'size'), n_strata_same_sign=('same', 'sum'))
    frame = frame.merge(agg.reset_index(), on=key + ['condition'], how='left')
    frame[['n_strata', 'n_strata_same_sign']] = frame[['n_strata', 'n_strata_same_sign']].fillna(0).astype(int)
    return frame


def summary_rows(table, strata, ref, kind, extra):
    rows = []
    for cond in table.condition.unique():
        part = table[table.condition.eq(cond)]
        row = dict(condition=cond, reference_condition=ref, stratum='all', change=kind, n_objects=len(part),
                   **shares(part.change))
        for k, f in extra.items():
            row[k] = f(part)
        rows.append(row)
        if strata is not None and len(strata):
            for st, sp in strata[strata.condition.eq(cond)].groupby('stratum', sort=False):
                rows.append(dict(condition=cond, reference_condition=ref, stratum=st, within_stratum=1, change=kind,
                                 n_objects=len(sp), **shares(sp.change)))
    return pd.DataFrame(rows)


def strata_agreement(table, strata, summary, key):
    """Per condition, on its stratum=all row of summary.tsv: n_strata_objects (objects with a change in two or more
    strata), n_same_sign_all_strata (those whose change has the overall change's sign in every stratum), same_sign_share
    (the second over the first) and same_sign_expected: the share were the strata's signs unrelated, each object's
    chance that all its strata fall plus that all rise, from each stratum's fraction_decreased and fraction_increased
    (two strata: p1 p2 + q1 q2), averaged over the objects. Every column is empty without strata."""
    cols = ['n_strata_objects', 'n_same_sign_all_strata', 'same_sign_share', 'same_sign_expected']
    for c in cols:
        summary[c] = np.nan
    if strata is None or not len(strata):
        return summary
    for cond in table.condition.unique():
        part = table[table.condition.eq(cond)]
        many = part[part.n_strata >= 2]
        n, agree = len(many), int((many.n_strata_same_sign == many.n_strata).sum())
        per = summary[(summary.condition == cond) & summary.stratum.ne('all')].set_index('stratum')
        st = strata[strata.condition.eq(cond) & np.isfinite(strata.change)]
        st = st.merge(many[key], on=key)
        st = st.assign(p_dec=st.stratum.map(per.fraction_decreased), p_inc=st.stratum.map(per.fraction_increased))
        g = st.groupby(key, sort=False)
        expected = (g.p_dec.prod() + g.p_inc.prod()).mean() if n else np.nan
        at = summary.index[(summary.condition == cond) & summary.stratum.eq('all')]
        summary.loc[at, cols] = [n, agree, agree / n if n else np.nan, expected]
    return summary


# ---- tables: one value per object and sample ----------------------------------------------------------------------

def from_tables(job, p, notes):
    items = job['inputs']['tables']
    if isinstance(items, dict):     # a dict {name: path} reaches the job with no condition per table
        raise ValueError('tables takes the result of the per-sample measure that made the tables (tables=<that result>: '
                         'it carries each sample\'s condition and unit), or a list of {label, path, group, unit} with '
                         'group the condition; a dict {name: path} carries no condition (got a dict of '
                         f'{len(items)} entries)')
    if not isinstance(items, list) or not items:
        raise ValueError('tables takes a per-sample measure result (one table per sample)')
    value, kind = p['value'], p['change']
    if not value:
        raise ValueError('value names the per-object column to compare (for instance domain_score)')
    if kind not in ('difference', 'log2_ratio'):
        raise ValueError(f"change is 'difference' or 'log2_ratio', got {kind!r}")
    frames = []
    for item in items:
        t = read_table(item, p['table'])
        key = list(p['key']) if p['key'] else [c for c in ('chrom', 'start', 'end') if c in t.columns]
        if not key:
            raise ValueError(f"key: name the columns that identify an object (the table has {list(t.columns)})")
        missing = [c for c in key + [value] if c not in t.columns]
        if missing:
            raise ValueError(f"sample {item['label']}: columns {missing} are not in its table ({list(t.columns)})")
        if t.duplicated(key).any():
            raise ValueError(f"sample {item['label']}: the key {key} names {int(t.duplicated(key).sum())} objects twice; "
                             'add a column to key')
        part = t[key].copy()
        for c in key:
            part[c] = part[c].astype(str)
        part['value'] = pd.to_numeric(t[value], errors='coerce')
        frames.append(part.assign(sample=item['label'], condition=item.get('group', ''),
                                  unit=item.get('unit') or item['label'], pair_with=item.get('pair_with') or '',
                                  stratum=item.get('stratum') or ''))
    data = pd.concat(frames, ignore_index=True)
    ref, others = conditions_of(p, list(dict.fromkeys(data.condition)))
    finite = data[np.isfinite(data.value)]
    units = finite.groupby(key + ['condition', 'unit'], sort=False).value.agg(['mean', 'size']).reset_index()
    units = units.rename(columns={'mean': 'unit_mean', 'size': 'n_libraries'})
    by_cond = units.groupby(key + ['condition'], sort=False).unit_mean.agg(['mean', 'size']).reset_index()
    objects = data[key].drop_duplicates().reset_index(drop=True)
    rows = []
    ref_part = by_cond[by_cond.condition.eq(ref)].drop(columns='condition').rename(
        columns={'mean': 'reference_mean', 'size': 'n_reference_units'})
    pairs = data[data.pair_with.ne('') & data.condition.isin(others)]
    values = data.set_index(key + ['sample']).value
    for cond in others:
        part = by_cond[by_cond.condition.eq(cond)].drop(columns='condition').rename(
            columns={'mean': 'condition_mean', 'size': 'n_condition_units'})
        frame = objects.merge(ref_part, on=key, how='left').merge(part, on=key, how='left')
        frame.insert(len(key), 'condition', cond)
        frame[['n_reference_units', 'n_condition_units']] = frame[['n_reference_units', 'n_condition_units']].fillna(0).astype(int)
        frame['change'] = change_of(frame.condition_mean, frame.reference_mean, kind)
        frame['change_difference'] = change_of(frame.condition_mean, frame.reference_mean, 'difference')
        frame['change_log2_ratio'] = change_of(frame.condition_mean, frame.reference_mean, 'log2_ratio')
        frame['change_scale'] = kind
        mine = pairs[pairs.condition.eq(cond)]
        mine = mine[mine.pair_with.isin(set(data.loc[data.condition.eq(ref), 'sample']))]
        if len(mine):
            ctl = values.reindex(pd.MultiIndex.from_frame(mine[key].assign(sample=mine.pair_with))).to_numpy(float)
            diffs = mine[key].assign(d=change_of(mine.value.to_numpy(float), ctl, kind))
            diffs = diffs[np.isfinite(diffs.d)]
            paired = diffs.groupby(key, sort=False).d.agg(['mean', 'size']).reset_index().rename(
                columns={'mean': 'paired_change', 'size': 'n_pairs'})
            frame = frame.merge(paired, on=key, how='left')
            frame['n_pairs'] = frame.n_pairs.fillna(0).astype(int)
        rows.append(frame)
    table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    # the change within each stratum: the libraries of a unit in that stratum averaged, then the units
    strata = None
    if data.stratum.ne('').any() and data.stratum.nunique() > 1:
        su = finite.groupby(key + ['condition', 'stratum', 'unit'], sort=False).value.mean().reset_index()
        sc = su.groupby(key + ['condition', 'stratum'], sort=False).value.mean().reset_index()
        parts = []
        for cond in others:
            a = sc[sc.condition.eq(cond)].drop(columns='condition')
            b = sc[sc.condition.eq(ref)].drop(columns='condition').rename(columns={'value': 'ref'})
            m = a.merge(b, on=key + ['stratum'])
            parts.append(m[key + ['stratum']].assign(condition=cond, reference_mean=m.ref, condition_mean=m.value,
                                                     change=change_of(m.value, m.ref, kind)))
        strata = pd.concat(parts, ignore_index=True) if parts else None
    table = agreement(add_ranks(table), strata, key)
    n_units = {c: int(units.loc[units.condition.eq(c), 'unit'].nunique()) for c in [ref] + others}
    summary = summary_rows(table, strata, ref, kind, {
        'n_reference_units': lambda part: n_units[ref], 'n_condition_units': lambda part: n_units[part.condition.iloc[0]]})
    for cond in others:
        if n_units[ref] < 2 or n_units[cond] < 2:
            notes.append(f'{cond} vs {ref}: {n_units[cond]} unit(s) against {n_units[ref]}; each per-object change is a '
                         'difference of single units, with no replicate spread')
    if kind == 'log2_ratio':
        notes.append('log2_ratio: objects with a mean of 0 or below on either side have no change')
    facts = dict(value=value, key=key, table=p['table'] or "the result's first table", units=
                 {c: sorted(units.loc[units.condition.eq(c), 'unit'].unique().tolist()) for c in [ref] + others},
                 samples=list(dict.fromkeys(data['sample'])))
    return table, strata, summary, {'units': units}, facts, ref, others, key


def conditions_of(p, conds):
    ref = p['reference_condition']
    if not ref:
        raise ValueError(f'reference_condition: name the condition the others are compared with (conditions: {conds})')
    if ref not in conds:
        raise ValueError(f'reference_condition {ref!r} has no sample (conditions: {conds})')
    others = [c for c in (p['conditions'] or conds) if c != ref]
    unknown = [c for c in others if c not in conds]
    if unknown:
        raise ValueError(f'conditions {unknown} have no sample (conditions: {conds})')
    if not others:
        raise ValueError(f'no condition to compare with {ref!r} (conditions: {conds})')
    return ref, others


# ---- objects + maps: raw contact counts per object -------------------------------------------------------------

def read_objects(path):
    """A BEDPE (chrom1 start1 end1 chrom2 start2 end2, by header or by position) or a BED (chrom start end); a header
    line and # lines are skipped. Extra columns feature_id, name, length_bp and selected_on are carried."""
    raw = pd.read_csv(path, sep='\t', header=None, comment='#', dtype=str)
    if raw.empty:
        raise ValueError(f'objects {path}: no rows')
    first = raw.iloc[0].tolist()
    header = not str(first[1]).strip().lstrip('-').isdigit()
    t = raw.iloc[1:].reset_index(drop=True) if header else raw
    t.columns = [str(c) for c in first] if header else [f'c{i}' for i in range(t.shape[1])]
    cols = list(t.columns)
    digit = lambda j: str(t.iloc[0, j]).strip().lstrip('-').isdigit()
    if header and set(BEDPE) <= set(cols):
        key = BEDPE
    elif header and set(BED) <= set(cols):
        key = BED
    elif t.shape[1] >= 6 and digit(1) and digit(2) and digit(4) and digit(5):
        t = t.rename(columns=dict(zip(cols[:6], BEDPE)))
        key = BEDPE
    elif t.shape[1] >= 3 and digit(1) and digit(2):
        t = t.rename(columns=dict(zip(cols[:3], BED)))
        key = BED
    else:
        raise ValueError(f'objects {path}: give a BEDPE (six columns) or a BED (three columns); columns {cols}')
    out = t[key + [c for c in CARRY if c in t.columns]].copy()
    for c in key:
        if c.startswith('start') or c.startswith('end'):
            out[c] = pd.to_numeric(out[c]).astype(np.int64)
    if out.duplicated(key).any():
        out = out.drop_duplicates(key).reset_index(drop=True)
    return out, key


def boxes_of(objects, key, clr):
    """Bin ranges per object on the map's grid: (i0, i1, j0, j1), inclusive, i the anchor that starts first."""
    res = clr.binsize
    if not res:
        raise ValueError('objects need a map with fixed-width bins')
    chroms = set(clr.chromnames)
    if key == BED:
        c1, s1, e1 = objects.chrom.astype(str), objects.start.to_numpy(), objects.end.to_numpy()
        c2, s2, e2 = c1, s1, e1
    else:
        c1, s1, e1 = objects.chrom1.astype(str), objects.start1.to_numpy(), objects.end1.to_numpy()
        c2, s2, e2 = objects.chrom2.astype(str), objects.start2.to_numpy(), objects.end2.to_numpy()
    prefix = lambda c: c if c in chroms else (c[3:] if c.startswith('chr') and c[3:] in chroms else
                                               ('chr' + c if 'chr' + c in chroms else None))
    n1, n2 = [prefix(c) for c in c1], [prefix(c) for c in c2]
    off = {c: clr.offset(c) for c in clr.chromnames}
    rows = []
    for k in range(len(objects)):
        if n1[k] is None or n2[k] is None or e1[k] <= s1[k] or e2[k] <= s2[k]:
            rows.append((n1[k], n2[k], -1, -1, -1, -1))
            continue
        a = (off[n1[k]] + s1[k] // res, off[n1[k]] + (e1[k] - 1) // res)
        b = (off[n2[k]] + s2[k] // res, off[n2[k]] + (e2[k] - 1) // res)
        if b[0] < a[0]:
            a, b = b, a
            n1[k], n2[k] = n2[k], n1[k]
        rows.append((n1[k], n2[k], a[0], a[1], b[0], b[1]))
    return pd.DataFrame(rows, columns=['bchrom1', 'bchrom2', 'i0', 'i1', 'j0', 'j1'])


def count_map(uri, objects, key, chosen, drop_diagonal, label):
    """Raw counts per object and the library size (summed counts over the chosen chromosomes), reading the pixel table
    once, chromosome by chromosome of bin1. The boxes are found on this map's own bins (boxes_of on its coordinates):
    two maps that list the chromosomes in another order give one region other global bin ids."""
    import cooler
    clr = cooler.Cooler(uri)
    boxes = boxes_of(objects, key, clr)
    lost = boxes.i0.lt(0).to_numpy()
    if lost.any():
        k = int(np.flatnonzero(lost)[0])
        raise ValueError(f'map {label}: {int(lost.sum())} of {len(objects)} objects lie on no chromosome of it (the first: '
                         f'{" ".join(str(x) for x in objects.iloc[k][key])}); the maps of one call need the same '
                         'chromosomes')
    counts = np.zeros(len(boxes), dtype=np.float64)
    in_scope = np.zeros(clr.info['nbins'], dtype=bool)
    for c in chosen:
        lo, hi = clr.extent(c)
        in_scope[lo:hi] = True
    with clr.open('r') as h5:
        offsets = h5['indexes/bin1_offset']
        dtype = h5['pixels/count'].dtype
        if not np.issubdtype(dtype, np.integer):
            values = h5['pixels/count'][:min(100000, h5['pixels/count'].shape[0])]
            if np.any(values != np.round(values)):
                raise ValueError(f'{uri}: the count column holds non-integer values; the test models raw read-pair counts')
        lib = 0.0
        by_chrom = boxes[boxes.i0 >= 0].groupby('bchrom1').groups
        grid = boxes[['i0', 'i1', 'j0', 'j1']].to_numpy(np.int64)
        for c in clr.chromnames:
            lo, hi = clr.extent(c)
            r0, r1 = int(offsets[lo]), int(offsets[hi])
            if r1 <= r0:
                continue
            b1 = h5['pixels/bin1_id'][r0:r1]
            b2 = h5['pixels/bin2_id'][r0:r1]
            v = h5['pixels/count'][r0:r1].astype(np.float64)
            if in_scope[lo]:
                lib += float(v[in_scope[b2]].sum())
            if c not in by_chrom:
                continue
            row_off = np.asarray(offsets[lo:hi + 1], dtype=np.int64) - r0
            for k in by_chrom[c]:
                i0, i1, j0, j1 = grid[k]
                s, e = row_off[i0 - lo], row_off[i1 - lo + 1]
                bb, aa = b2[s:e], b1[s:e]
                m = (bb >= j0) & (bb <= j1)
                if drop_diagonal:
                    m &= bb != aa
                counts[k] = v[s:e][m].sum()
    return counts, lib


def chosen_on(tested, lib_info, ref):
    """Per called object, the maps it was selected on (_selection): its own (the objects' selected_on, as the call
    read it) and this call's choice: increased chosen high on the condition's libraries and low on the reference's,
    decreased the other way. The call is the test's direction, else the fold call (no test)."""
    libs = {c: list(lib_info.loc[lib_info.condition.eq(c), 'library']) for c in lib_info.condition.unique()}
    own = tested['selected_on'] if 'selected_on' in tested else pd.Series(UNKNOWN, index=tested.index)
    ways = tested['direction'] if 'direction' in tested else tested['fold_call']
    out = []
    for prior, cond, way in zip(own, tested.condition, ways):
        high, low = (libs[cond], libs[ref]) if way == 'increased' else (libs[ref], libs[cond])
        out.append(join(prior, *high, *[f'{x}:low' for x in low]))
    return out


def from_maps(job, p, notes, out):
    maps = job['inputs'].get('maps') or []
    if not maps:
        raise ValueError('objects are counted on the samples\' maps: give samples= (and resolution=)')
    objects, key = read_objects(job['inputs']['objects'])
    import cooler
    clr = cooler.Cooler(maps[0]['path'])
    chosen = select_chroms(clr, p['chroms'])
    boxes = boxes_of(objects, key, clr)
    ok = (boxes.i0 >= 0) & boxes.bchrom1.isin(chosen) & boxes.bchrom2.isin(chosen)
    if not ok.any():
        raise ValueError(f'no object lies on the chosen chromosomes of the maps ({chosen[:8]}...); check the names')
    if (~ok).any():
        notes.append(f'{int((~ok).sum())} of {len(objects)} objects are off the chosen chromosomes ({p["chroms"]}) or '
                     'empty and are left out')
    objects = objects[ok.to_numpy()].reset_index(drop=True)
    labels = [m['label'] for m in maps]
    mat, libs = np.zeros((len(objects), len(maps))), []
    for k, m in enumerate(maps):
        mat[:, k], lib = count_map(m['path'], objects, key, chosen, bool(p['drop_diagonal']), m['label'])
        libs.append(lib)
    lib_info = pd.DataFrame({'library': labels, 'condition': [m.get('group', '') for m in maps],
                             'unit': [m.get('unit') or m['label'] for m in maps],
                             'pair_with': [m.get('pair_with') or '' for m in maps],
                             'stratum': [m.get('stratum') or '' for m in maps], 'lib_size': libs})
    ref, others = conditions_of(p, list(dict.fromkeys(lib_info.condition)))
    lib_info = lib_info[lib_info.condition.isin([ref] + others)].reset_index(drop=True)
    mat = mat[:, [labels.index(x) for x in lib_info.library]]
    # technical replicates: libraries of one unit, condition and stratum summed (diffHic guide 2.5)
    lib_info['column'] = lib_info.unit + '|' + lib_info.condition + '|' + lib_info.stratum
    cols = list(dict.fromkeys(lib_info.column))
    summed = np.column_stack([mat[:, lib_info.column.eq(c).to_numpy()].sum(1) for c in cols])
    grouped = lib_info.groupby('column', sort=False).agg(condition=('condition', 'first'), unit=('unit', 'first'),
                                                        stratum=('stratum', 'first'), lib_size=('lib_size', 'sum'),
                                                        libraries=('library', ','.join)).loc[cols].reset_index()
    # the pairing level: the unit, or the unit of the registered control a library is paired with
    unit_of = dict(zip(lib_info.library, lib_info.unit))
    pair_of = {r.library: unit_of.get(r.pair_with, r.pair_with) if r.pair_with else r.unit for r in lib_info.itertuples()}
    grouped['block'] = [pair_of[x.split(',')[0]] for x in grouped.libraries]
    key_frame = objects[key].copy()
    count_table = pd.concat([key_frame, pd.DataFrame(mat, columns=list(lib_info.library))], axis=1)
    n_units = {c: int(grouped.loc[grouped.condition.eq(c), 'unit'].nunique()) for c in [ref] + others}
    testable = all(n_units[c] >= 2 for c in [ref] + others)
    tests, fit = None, {}
    if testable:
        work = out / 'edger'
        work.mkdir(exist_ok=True)
        # conditions, pairing levels and strata go to R as codes (names may hold any characters)
        code = {c: f'c{k}' for k, c in enumerate([ref] + others)}
        coded = pd.DataFrame({'library': [f'lib{k}' for k in range(len(grouped))],
                              'condition': grouped.condition.map(code),
                              'block': pd.factorize(grouped.block)[0].astype(str),
                              'stratum': pd.factorize(grouped.stratum)[0].astype(str),
                              'lib_size': grouped.lib_size})
        coded.to_csv(work / 'libraries.tsv', sep='\t', index=False, float_format='%.0f')
        pd.DataFrame(summed, columns=list(coded.library)).to_csv(work / 'counts.tsv', sep='\t', index=False,
                                                                 float_format='%.0f')
        (work / 'settings.json').write_text(json.dumps(dict(reference=code[ref], conditions=[code[c] for c in others],
                                                            normalization=p['normalization'],
                                                            min_mean_count=p['min_mean_count'])))
        r = subprocess.run([os.environ.get('RSCRIPT', 'Rscript'), str(HERE / 'object_change_edger.R'), str(work)],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f'edgeR failed: {r.stderr[-1500:]}')
        tests = pd.read_csv(work / 'tests.tsv', sep='\t')
        tests['object'] -= 1
        tests['condition'] = tests.condition.map({v: k for k, v in code.items()})
        fit = json.loads((work / 'fit.json').read_text())
    frames, strata_parts = [], []
    fdr = float(p['fdr'])
    lib_r = grouped.condition.eq(ref).to_numpy()
    for cond in others:
        lib_c = grouped.condition.eq(cond).to_numpy()
        rc, cc = summed[:, lib_r].sum(1), summed[:, lib_c].sum(1)
        Lr, Lc = grouped.lib_size[lib_r].sum(), grouped.lib_size[lib_c].sum()
        frame = key_frame.assign(**{c: objects[c] for c in CARRY if c in objects.columns})
        frame.insert(len(key), 'condition', cond)
        frame['reference_count'] = rc
        frame['condition_count'] = cc
        frame['n_reference_units'] = n_units[ref]
        frame['n_condition_units'] = n_units[cond]
        frame['ratio_log2'] = np.log2(((cc + 0.5) / Lc) / ((rc + 0.5) / Lr))
        if tests is not None:
            t = tests[tests.condition.eq(cond)].set_index('object')
            for c in ('logFC', 'logCPM', 'F', 'PValue', 'FDR'):
                frame[c] = t[c].reindex(range(len(frame))).to_numpy()
            frame['change'] = frame['logFC']
            frame['direction'] = np.where(frame.FDR.le(fdr) & frame.logFC.gt(0), 'increased',
                                          np.where(frame.FDR.le(fdr) & frame.logFC.lt(0), 'decreased',
                                                   np.where(frame.FDR.notna(), 'not_at_fdr', 'below_filter')))
        else:
            frame['change'] = frame['ratio_log2']
        # both scales every time: the log2 change above, and the change of counts per million library contacts
        frame['change_difference'] = (cc / Lc - rc / Lr) * 1e6
        frame['change_log2_ratio'] = frame['change']
        frame['change_scale'] = 'log2_ratio'
        frames.append(frame)
        if grouped.stratum.ne('').any() and grouped.stratum.nunique() > 1:
            for st in grouped.stratum.unique():
                sr, sc = lib_r & grouped.stratum.eq(st).to_numpy(), lib_c & grouped.stratum.eq(st).to_numpy()
                if not sr.any() or not sc.any():
                    continue
                a, b = summed[:, sc].sum(1), summed[:, sr].sum(1)
                strata_parts.append(key_frame.assign(stratum=st, condition=cond, reference_count=b, condition_count=a,
                                                     change=np.log2(((a + 0.5) / grouped.lib_size[sc].sum())
                                                                    / ((b + 0.5) / grouped.lib_size[sr].sum()))))
    table = pd.concat(frames, ignore_index=True)
    strata = pd.concat(strata_parts, ignore_index=True) if strata_parts else None
    table = agreement(add_ranks(table), strata, key)
    extra = {'n_reference_units': lambda part: n_units[ref], 'n_condition_units': lambda part: n_units[part.condition.iloc[0]],
             'aggregate_log2_ratio': lambda part: float(np.log2(
                 (part.condition_count.sum() / grouped.lib_size[grouped.condition.eq(part.condition.iloc[0])].sum())
                 / (part.reference_count.sum() / grouped.lib_size[lib_r].sum())))}
    if tests is not None:
        extra.update({'n_tested': lambda part: int(part.FDR.notna().sum()),
                      'n_increased_fdr': lambda part: int((part.direction == 'increased').sum()),
                      'n_decreased_fdr': lambda part: int((part.direction == 'decreased').sum()),
                      'fdr': lambda part: fdr, 'common_bcv': lambda part: fit.get('common_bcv'),
                      'design': lambda part: fit.get('design')})
    summary = summary_rows(table, strata, ref, 'logFC' if tests is not None else 'log2_ratio', extra)
    extra_tables = {'counts': count_table, 'libraries': grouped.drop(columns='column')}
    if tests is not None:
        notes.append(f"edgeR QL per object: design {fit['design']} (residual df {fit['residual_df']}), normalization "
                     f"{p['normalization']}, common BCV {fit['common_bcv']:.4f}; {fit['n_filtered']} objects below a mean "
                     f"count of {p['min_mean_count']} not tested; BH over the tested objects of each contrast.")
        for cond in others:
            part = table[table.condition.eq(cond)]
            n_t = int(part.FDR.notna().sum())
            notes.append(f'{cond} vs {ref}: {int((part.direction == "decreased").sum())} decreased and '
                         f'{int((part.direction == "increased").sum())} increased at FDR <= {fdr} of {n_t} tested; '
                         f'{(part.logFC < 0).sum()} of {n_t} have logFC < 0.')
    else:
        for cond in others:
            notes.append(f'{cond} vs {ref}: {n_units[cond]} unit(s) against {n_units[ref]}: no test (edgeR needs two units '
                         'in every condition; the libraries of one unit are technical, not replicates). change = log2 '
                         'of the summed counts per library size (0.5 added).')
    facts = dict(key=key, objects=str(job['inputs']['objects']), n_objects=len(objects), chromosomes=chosen,
                 resolution=p.get('resolution'), libraries=lib_info[['library', 'condition', 'unit', 'stratum', 'lib_size']].to_dict('records'),
                 test='edgeR QL' if tests is not None else 'none', **({'fit': fit} if fit else {}))
    return table, strata, summary, extra_tables, facts, ref, others, key


def counting_noise(c, r, Lc, Lr, cut):
    """The shares counting alone gives at these depths: per object its total n = c + r split binomially between the
    sides in proportion to the library sizes (Lc, Lr), the log2 ratio taken as the reading takes it (0.5 added to each
    side), averaged over the objects: (any fall: ratio < 0, a fall of at least the fold: <= -cut, a rise of at least
    the fold: >= cut). Exact; objects of one total share their sum. Unequal libraries put the objects of equal counts
    on one side, so the share of any fall is not 1/2. Each share is one binomial CDF per distinct total."""
    n = np.asarray(c, float) + np.asarray(r, float)
    n = n[np.isfinite(n)].astype(np.int64)
    if not len(n):
        return np.nan, np.nan, np.nan
    q = Lc / (Lc + Lr)
    totals, times = np.unique(n, return_counts=True)
    l2 = lambda k: np.log2(((k + 0.5) / Lc) / ((totals - k + 0.5) / Lr))

    def last(t, strict):
        """Per total m, the largest k in -1..m whose ratio is below t (strict) or at most t: the ratio rises with k, so
        each share is one binomial CDF at that k. The k from the closed form, then set right on the ratio itself."""
        below = (lambda x: x < t) if strict else (lambda x: x <= t)
        a = 2.0 ** t * Lc
        k = np.clip(np.floor((a * (totals + 0.5) - 0.5 * Lr) / (Lr + a)), -1, totals).astype(np.int64)
        for _ in range(4):
            nxt = np.minimum(k + 1, totals)
            k = np.where((k < totals) & below(l2(nxt)), k + 1, k)
            k = np.where((k >= 0) & ~below(l2(np.maximum(k, 0))), k - 1, k)
        return k
    cdf = lambda k: np.where(k < 0, 0.0, stats.binom.cdf(k, totals, q))
    shares = np.array([cdf(last(0.0, True)), cdf(last(-cut, False)), 1.0 - cdf(last(cut, True))])
    got = (shares * times).sum(axis=1)
    return tuple(float(x) for x in got / len(n))


def selection_gate(table, lib_info, ref, others, p, facts, notes):
    """The objects' selection against the maps this call reads (_selection): their marks (selected_on=, else the
    objects' selected_on column, else unknown) on objects.tsv, the facts and notes of the libraries read, and per
    condition {n_selected_on_read, selected_on_read_mixed} over that contrast's libraries (reference and condition).
    Mixed: the libraries of the contrast were not selected alike, so the shares mix the selection with the change."""
    given = p.get('selected_on')
    if given not in (None, 'auto'):
        table['selected_on'], how = join(given), 'given'
    elif 'selected_on' in table:
        table['selected_on'], how = [join(v) for v in table.selected_on], 'table'
    else:
        table['selected_on'], how = UNKNOWN, 'unknown'
    first = table[table.condition.eq(others[0])]
    marks = dict(enumerate(first.selected_on))
    labels = list(lib_info.library)
    read = selection_read(marks, labels)
    seen = {label for v in marks.values() for label, _ in parse(v)[0]}
    describe(read, len(marks), facts, notes, 'objects', sorted(t for t in seen if not any(same_map(t, m) for m in labels)))
    facts['selected_on_from'] = how
    out = {}
    for cond in others:
        maps = list(lib_info.library[lib_info.condition.isin([ref, cond])])
        here = selection_read(marks, maps)
        on = sum(any(same_map(t, m) for t, _ in parse(v)[0] for m in maps) for v in marks.values())
        out[cond] = {'n_selected_on_read': int(on),
                     'selected_on_read_mixed': int(any(r['selected_on_read_mixed'] for r in here.values())),
                     'maps': [m for m, r in here.items() if r['n_selected_on_read']]}
    return out


DEFINITIONS = ('fraction_decreased', 'fraction_decreased_fold', 'fraction_increased_fold')


def fell_by_definition(table, summary, ref, p, mode, counts, gate):
    """What counts as an object that fell (or rose), three ways side by side, each with the reference it is read
    against: any fall (fraction_decreased), a fall or a rise of at least min_fold (fraction_decreased_fold,
    fraction_increased_fold, on the log2 ratio) and a fall the count test calls at the FDR (n_decreased_fdr: the test's
    design and the objects it tested). On each stratum=all row: the shares with their interval over chromosome draws
    (_stats.block_interval: objects of one chromosome are not independent) and, where the change is the raw count
    ratio (objects=, no test) and the objects were not selected on the maps read (gate), the share counting alone
    gives at these depths (counting_noise) and the share minus it with the share's interval moved by it (numbers
    only: whether 0 lies in that interval is the reader's). objects.tsv gets fold_call. One fact line per condition
    (on_these_data): the count test, what the counting value leaves out, and the objects' summed change.
    counts: {condition: (library size of the condition, of the reference)} on the raw count ratio, else None."""
    fold = p.get('min_fold')
    fold = float(fold) if fold else None
    if fold is not None and fold <= 1:
        raise ValueError(f'min_fold is a fold change above 1 (2 = halved or doubled), got {fold}')
    cut = np.log2(fold) if fold else np.inf
    l2 = pd.to_numeric(table['change_log2_ratio'], errors='coerce')
    if fold:
        table['fold_call'] = np.select([l2 <= -cut, l2 >= cut, np.isfinite(l2)], ['decreased', 'increased', 'within'], '')
    change = pd.to_numeric(table['change'], errors='coerce')
    block = next((c for c in ('chrom', 'chrom1') if c in table.columns), None)
    tested = 'n_tested' in summary.columns
    said = []
    for cond in summary.loc[summary.stratum.eq('all'), 'condition']:
        at = summary.index[summary.condition.eq(cond) & summary.stratum.eq('all')]
        on = table.condition.eq(cond).to_numpy()
        part = table[on]
        hits = {'fraction_decreased': ((change[on] < 0).to_numpy(), np.isfinite(change[on]).to_numpy())}
        if fold:
            n = int((part.fold_call != '').sum())
            dec, inc = int((part.fold_call == 'decreased').sum()), int((part.fold_call == 'increased').sum())
            summary.loc[at, ['min_fold', 'n_with_log2_ratio', 'n_decreased_fold', 'n_increased_fold']] = [fold, n, dec, inc]
            summary.loc[at, 'fraction_decreased_fold'] = dec / n if n else np.nan
            summary.loc[at, 'fraction_increased_fold'] = inc / n if n else np.nan
            valid = (part.fold_call != '').to_numpy()
            hits['fraction_decreased_fold'] = ((part.fold_call == 'decreased').to_numpy(), valid)
            hits['fraction_increased_fold'] = ((part.fold_call == 'increased').to_numpy(), valid)
        mixed = gate.get(cond, {}).get('selected_on_read_mixed', 0)
        noise = counting_noise(part.condition_count, part.reference_count, *counts[cond], cut) \
            if counts and not mixed else (np.nan,) * 3
        if cond in gate:
            summary.loc[at, ['n_selected_on_read', 'selected_on_read_mixed']] = [gate[cond]['n_selected_on_read'], mixed]
        for column, value in zip(DEFINITIONS, noise):
            if column not in hits:
                continue
            hit, valid = hits[column]
            iv = {'low': None, 'high': None}
            if block is not None:
                chrom = part[block].astype(str).to_numpy()
                names = list(dict.fromkeys(chrom))
                sums = np.array([[hit[chrom == b].sum(), valid[chrom == b].sum()] for b in names], float)
                iv = block_interval(sums, lambda T: T[:, 0] / T[:, 1], blocks=names)
            # the counting value and the share minus it, with the share's interval moved by it: whether 0 lies in it
            minus = [x - value if x is not None and np.isfinite(value) else None for x in (iv['low'], iv['high'])]
            share = summary.loc[at[0], column]
            summary.loc[at, [f'{column}_block_low', f'{column}_block_high', f'{column}_counting',
                             f'{column}_minus_counting', f'{column}_minus_counting_block_low',
                             f'{column}_minus_counting_block_high']] = \
                [iv['low'], iv['high'], value, share - value, *minus]
        row = summary.loc[at[0]]
        if tested:
            nt = int(row.n_tested)
            test = (f'the count test at FDR {float(row.fdr):g} ({row.design}): {int(row.n_decreased_fdr)} fell and '
                    f'{int(row.n_increased_fdr)} rose of {nt} tested, {int(row.n_objects)} objects' if nt else
                    'no object passed the count filter for the test')
            summary.loc[at, 'n_decreased_fdr_why_empty'] = '' if nt else 'no object passed the count filter'
            ref_text = ('counting noise not given: the change is edgeR\'s fitted logFC over units, and the FDR row is '
                        'the replicate-calibrated reading')
        else:
            why = ('no count test (it needs two units in each condition)' if mode == 'objects' else
                   'no count test from tables= (objects= on raw-count maps with two units a side tests each object)')
            summary.loc[at, 'n_decreased_fdr'] = np.nan
            summary.loc[at, 'n_decreased_fdr_why_empty'] = why
            test = why
            ref_text = ('counting noise not given: tables= holds no counts' if mode == 'tables' else
                        'counting noise not given: the objects were selected on ' + ', '.join(gate[cond]['maps'])
                        + ', maps read' if mixed else
                        f'counting noise only, {int(row.n_condition_units)} unit(s) against '
                        f'{int(row.n_reference_units)}: variation between units is not measured')
        agg = row.get('aggregate_log2_ratio')
        whole = (f"; the objects' summed counts, condition over reference, against the libraries: "
                 f"{2 ** float(agg) - 1:+.1%}" if agg is not None and np.isfinite(agg) else '')
        said.append(f'{cond} against {ref}: {test}; {ref_text}{whole}.')
    return summary, said


def called_objects(table):
    """(the objects the call calls decreased or increased, the column of the call, fdr | fold): the test's calls at the
    FDR, else with no test a fall or rise of at least min_fold; (None, None, None) when neither is made."""
    if 'direction' in table:
        called, way, by = table[table.FDR.notna()].copy(), 'direction', 'fdr'
    elif 'fold_call' in table:
        called, way, by = table[table.fold_call.isin(['decreased', 'increased'])].copy(), 'fold_call', 'fold'
    else:
        return None, None, None
    return called[called[way].isin(['decreased', 'increased'])], way, by


SPLIT = ['n_called', 'n_called_selected_both', 'n_called_selected_one', 'n_called_toward_selection',
         'n_called_selected_unknown']


def called_split(table, lib_info, ref, others, summary):
    """On each contrast's stratum=all row, the called objects split by where they were selected (their own
    selected_on, before this call's choice): on maps of both conditions of the contrast, of one alone, or neither
    known; of the one-sided ones, those whose call points to the side they were selected on (increased and selected
    on the condition's maps, decreased and on the reference's), the direction selection alone gives (an object chosen
    high on some maps reads higher there, Kriegeskorte et al. 2009)."""
    called, way, _ = called_objects(table)
    if called is None:
        return summary
    for c in SPLIT:
        if c not in summary:
            summary[c] = np.nan
    for cond in others:
        side = {lib: ('reference' if c == ref else 'condition')
                for lib, c in zip(lib_info.library, lib_info.condition) if c in (ref, cond)}
        counts = dict.fromkeys(SPLIT, 0)
        for value, call in zip(called.loc[called.condition.eq(cond), 'selected_on'],
                               called.loc[called.condition.eq(cond), way]):
            sides = {s for t, how in parse(value)[0] if how == 'high' for m, s in side.items() if same_map(t, m)}
            counts['n_called'] += 1
            if len(sides) == 2:
                counts['n_called_selected_both'] += 1
            elif len(sides) == 1:
                counts['n_called_selected_one'] += 1
                toward = 'condition' if call == 'increased' else 'reference'
                counts['n_called_toward_selection'] += int(sides == {toward})
            else:
                counts['n_called_selected_unknown'] += 1
        at = summary.index[summary.condition.eq(cond) & summary.stratum.eq('all')]
        summary.loc[at, SPLIT] = [counts[c] for c in SPLIT]
    return summary


def class_files(table, lib_info, ref, others, notes):
    """decreased.tsv and increased.tsv: the objects the test calls at the FDR (called_by fdr), or with no test those
    of a fall or rise of at least min_fold (called_by fold), with the maps each was selected on (chosen_on)."""
    called, way, by = called_objects(table)
    if called is None:
        return {}
    called['called_by'] = by
    called['selected_on'] = chosen_on(called, lib_info, ref)
    notes.append("Share of called objects with an anchor in a region set: anchor_overlap(loops={'decreased': "
                 "<this>.table('decreased'), 'increased': <this>.table('increased')}, sites={name: BED}, "
                 "direction='loops_at_sites')"
                 + (f"; decreased.tsv and increased.tsv hold all {len(others)} contrasts (condition column): call "
                    "with conditions=[one] for one contrast's sets." if len(others) > 1 else '.')
                 + ' A per-object feature: feature_association(x=<this>.table(), x_column=\'logFC\', y=<table>, '
                   'keys=[chrom1, start1, end1, chrom2, start2, end2]).')
    return {'decreased': called[called[way].eq('decreased')], 'increased': called[called[way].eq('increased')]}


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    notes = []
    mode = 'objects' if job['inputs'].get('objects') else 'tables'
    if mode == 'tables' and not job['inputs'].get('tables'):
        raise ValueError('give tables= (a per-sample result with one value per object) or objects= (a BEDPE or BED, '
                         'counted on the samples\' maps)')
    if mode == 'objects':
        table, strata, summary, extra, facts, ref, others, key = from_maps(job, p, notes, out)
    else:
        table, strata, summary, extra, facts, ref, others, key = from_tables(job, p, notes)
    summary = strata_agreement(table, strata, summary, key)
    if strata is not None:
        for cond in others:
            part = table[table.condition.eq(cond)]
            n = int((part.n_strata >= 2).sum())
            agree = int(((part.n_strata >= 2) & (part.n_strata_same_sign == part.n_strata)).sum())
            per = summary[(summary.condition == cond) & (summary.stratum != 'all')]
            notes.append(f'{cond} vs {ref} by {p.get("stratum_field")}: '
                         + '; '.join(f'{r.stratum} median change {r.median_change:.4g}, {r.fraction_decreased:.1%} fell'
                                     for r in per.itertuples())
                         + f'; {agree} of {n} objects change in the same direction in every stratum.')
    # the sign of each object's change
    change = pd.to_numeric(table['change'], errors='coerce')
    table['change_sign'] = np.select([change < 0, change > 0, change == 0], ['decreased', 'increased', 'none'], '')
    gate, counts = {}, None
    if mode == 'objects':
        lib_info = pd.DataFrame(facts['libraries'])
        gate = selection_gate(table, lib_info, ref, others, p, facts, notes)
        if facts['test'] == 'none':
            size = lib_info.groupby('condition').lib_size.sum()
            counts = {c: (float(size[c]), float(size[ref])) for c in others}
    summary, said = fell_by_definition(table, summary, ref, p, mode, counts, gate)
    if said:
        facts['on_these_data'] = said
    if mode == 'objects':
        summary = called_split(table, lib_info, ref, others, summary)
        extra.update(class_files(table, lib_info, ref, others, notes))
    tables = {}
    for name, frame in [('objects', table), ('summary', summary)] + ([('strata', strata)] if strata is not None else []) \
            + list(extra.items()):
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.10g')
        tables[name] = path
    facts.update(mode=mode, reference_condition=ref, conditions=others, stratum_field=p.get('stratum_field'),
                 seconds=timer.seconds())
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
