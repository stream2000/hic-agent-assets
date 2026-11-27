"""compare: the comparison of one value between conditions, with the design taken from the registry facts.

Input rows (one per sample): sample, value, condition, unit, unit_basis (what the unit is: a registered field, a
registered pair, or the library when no unit is registered), stratum, pair_with (the sample's own control, or '').
Params: reference (condition), conditions (the conditions compared with it), effect_kind (difference|log2_ratio),
value_name, alpha, seed.

What is tested, per contrast (condition vs reference), and why (STATS-DESIGN, science-defaults line, 11-26):
- the unit is the independent biological unit (one value per unit: samples of one unit are averaged first);
- strata (a registry cohort or batch) with both sides present: van Elteren's stratified rank-sum across strata, and an
  exact rank-sum inside each stratum; without strata: the exact rank-sum (Mann-Whitney) over units;
- registered pairs (a sample and its own control): the exact sign-flip test on the pair differences; an unpaired row
  that counts both members of a pair says so in `paired_in_unpaired` and `note` (the unpaired p is then conservative
  when paired samples are positively correlated, see shared_pairs);
- the primary row (the one BH counts): registered pairs covering every unit of both sides -> the sign-flip row;
  pairs plus unmatched units -> a restricted permutation with each pair as a block and the unmatched units permuted
  within their stratum (Ernst 2004; mainline T28), the unpaired rows and the pairs-only row named beside it;
  no pairs -> van Elteren across strata, or the rank-sum over units;
- n <= 2 units on a side (or <= 2 pairs): no p-value; each value, each side's range and the design floor instead;
- the p of every test is listed with its floor (the smallest p the design allows); Benjamini-Hochberg over the
  contrasts' primary tests of this call (one family per call).
- every row's p_counts names what its n and permutations count (units and their basis, or registered pairs), so a p
  over libraries (no unit registered) is not read as a p over biological units.
- within strata (param within: a batch or series field the caller chose, or automatically when the rows above give no
  test): each stratum with both sides gives one effect (condition minus reference over that stratum's units), shown per
  stratum (design stratum_effect) and combined (design within_stratum: their mean, range and how many share its
  sign). The combined row has the exact sign-flip over strata (floor 2 / 2**k) when k >= 3 strata hold distinct
  units; a unit present in several strata (one cell line read with two enzymes) makes the strata technical, and k <= 2
  gives no p. With `within` the combined row is the primary row.
- factors (two factors, each the set of conditions in which it is altered): the 2 x 2 cells reference, A, B, AB; the
  simple effects of each factor in the other's altered background (AB vs B, AB vs A; design simple_effect) and the
  interaction (AB - B) - (A - reference) of the unit means (design interaction), tested by exact permutation of units
  within each background (A vs reference, AB vs B): exact when a factor has no effect, conservative when it has the
  same effect in both backgrounds; its floor is 2 / (number of assignments). No parametric p.
- `design` names each row's kind: unpaired, strata, stratum, pairs, pairs_blocks, within_stratum, stratum_effect,
  simple_effect, interaction.
No verdict words: the table gives the numbers, the reader judges."""
import json
from collections import defaultdict

import numpy as np
import pandas as pd

import _stats as st
from _hic import Timer, read_job, write_result


def _row(contrast, scope, test, result=None, error=None, **extra):
    row = {'contrast': contrast, 'scope': scope, 'test': test}
    if result:
        n = result.get('n', {})
        row.update(unit=result.get('unit'), n_reference=n.get('reference', n.get('pairs')),
                   n_condition=n.get('condition', n.get('pairs')), statistic=result.get('statistic'),
                   p=result.get('p'), p_floor=result.get('p_floor', result.get('floor')),
                   effect=result.get('effect'), effect_kind=result.get('effect_kind'),
                   ci_low=result.get('ci_low'), ci_high=result.get('ci_high'), ci_level=result.get('ci_level'),
                   method=result.get('method'), flags=','.join(result.get('flags', [])))
        if 'reference_values' in result:
            row['values'] = json.dumps({'reference': result['reference_values'], 'condition': result['condition_values']})
    if error:
        row['note'] = error
    row.update(extra)
    return row


def shared_pairs(pairs, unit_of, ref_units, cond_units):
    """Registered pairs whose two members both enter an unpaired test (the sample on the condition side, its control on
    the reference side). The rank-sum treats them as independent. A pair is registered because its members share a
    patient or a source, so they are positively correlated; that lowers the variance of the difference between the
    sides, and the unpaired p is then conservative rather than too small (Zimmerman 1997, J Educ Behav Stat 22:349).
    The sign-flip row uses the pairs directly."""
    hit = [f'{s}/{ctl}' for s, ctl in pairs if unit_of.get(s) in cond_units and unit_of.get(ctl) in ref_units]
    if not hit:
        return {}
    return {'paired_in_unpaired': len(hit),
            'note': f'{len(hit)} registered pair(s) counted on both sides as independent ({", ".join(hit)}); if paired '
                    'samples are positively correlated this unpaired p is conservative; the sign-flip row uses the pairs'}


def pair_design(pairs, unit_of, ref_u, cond_u):
    """The registered pairs at the level of units: 'paired' when every unit of both sides is in exactly one pair,
    'mixed' when some are and the rest are unmatched (pairs as blocks, unmatched units as free units), 'none' otherwise
    (no pairs, or a unit in more than one pair, where only the pairs-only sign-flip row is given)."""
    ref_units, cond_units = list(map(str, ref_u.unit)), list(map(str, cond_u.unit))
    upairs = sorted({(unit_of.get(ctl, ctl), unit_of.get(s, s)) for s, ctl in pairs
                     if unit_of.get(ctl, ctl) in ref_units and unit_of.get(s, s) in cond_units})
    matched_ref, matched_cond = {a for a, _ in upairs}, {b for _, b in upairs}
    if not upairs or len(matched_ref) != len(upairs) or len(matched_cond) != len(upairs):
        return {'kind': 'none', 'pairs': upairs}
    full = len(matched_ref) == len(ref_units) and len(matched_cond) == len(cond_units)
    return {'kind': 'paired' if full else 'mixed', 'pairs': upairs, 'ref_units': ref_units, 'cond_units': cond_units,
            'unmatched': (len(ref_units) - len(matched_ref)) + (len(cond_units) - len(matched_cond))}


def partial_row(contrast, design, ref_u, cond_u, kind, p, strata):
    """Primary row of a design with registered pairs and unmatched units (mainline T28): restricted randomization
    with each pair as a block and the unmatched units permuted within their stratum (Ernst 2004; Good 2005)."""
    ref_index = {u: i for i, u in enumerate(design['ref_units'])}
    cond_index = {u: i for i, u in enumerate(design['cond_units'])}
    pairs = [(ref_index[a], cond_index[b]) for a, b in design['pairs']]
    # the same stratification rule as the rest of compare: strata only when at least two strata have both sides;
    # otherwise one stratum (a batch that coincides with the condition would leave nothing to permute)
    if len(strata) >= 2:
        labels = (list(ref_u.stratum.astype(str)), list(cond_u.stratum.astype(str)))
        one_sided = int((~ref_u.stratum.isin(strata)).sum() + (~cond_u.stratum.isin(strata)).sum())
    else:
        labels, one_sided = ([''] * len(ref_u), [''] * len(cond_u)), 0
    scope = (f"{len(pairs)} registered pairs + {design['unmatched']} unmatched units"
             + (f" within strata ({', '.join(strata)})" if len(strata) >= 2 else ''))
    extra = ({'note': f'{one_sided} units sit in a stratum present on one side only; within it they cannot be exchanged, '
                      'so they do not move the permutation distribution'} if one_sided else {})
    try:
        res = st.partially_paired_permutation(ref_u.value.to_numpy(float), cond_u.value.to_numpy(float), pairs,
                                              strata=labels, unit='units', effect_kind=kind,
                                              seed=int(p.get('seed', 0)))
    except ValueError as exc:
        return _row(contrast, scope, 'restricted permutation (pairs as blocks)', error=str(exc), **extra)
    res = {**res, 'effect_kind': kind}
    if res.get('p') is None:
        return _row(contrast, scope, 'no test (n <= 2 on a side)', res, **extra)
    return _row(contrast, scope, 'restricted permutation: pairs as blocks, unmatched units within stratum', res,
                n_matched_pairs=len(pairs), n_unmatched_units=design['unmatched'], **extra)


def per_unit(frame, kind='difference'):
    """One value per (condition, unit): the mean of the unit's samples (technical repeats are not independent); the
    geometric mean for a log2 ratio, so the unit's log value is the mean of its samples' log values (as the pairs)."""
    mean = (lambda v: float(2 ** np.mean(np.log2(v.astype(float))))) if kind == 'log2_ratio' else 'mean'
    grouped = frame.groupby(['condition', 'unit'], as_index=False).agg(
        value=('value', mean), stratum=('stratum', 'first'), samples=('sample', lambda s: '+'.join(s)),
        unit_basis=('unit_basis', 'first'))
    return grouped


def design_of(test, scope):
    if 'sign-flip on pair' in test or 'with pairs' in test or 'units with pairs' in test:
        return 'pairs'
    if 'pairs as blocks' in test:
        return 'pairs_blocks'
    if 'van Elteren' in test:
        return 'strata'
    if scope.startswith('stratum '):
        return 'stratum'
    return 'unpaired'


def p_counts(test, ref_u, cond_u):
    """What n and the permutations of a row count: units (registered or, when none is registered, libraries), or
    registered pairs of units. Named per row so a p over libraries is not read as a p over biological units."""
    basis = '; '.join(sorted(set(map(str, ref_u.unit_basis)) | set(map(str, cond_u.unit_basis))))
    if 'sign-flip' in test or 'with pairs' in test:
        return f'registered pairs, one difference per unit ({basis})'
    if 'pairs as blocks' in test:
        return f'registered pairs as blocks and unmatched units ({basis})'
    return f'units: {basis}'


def within_strata(contrast, data, ref_name, cond, kind, field, explicit):
    """Per-stratum effects (condition minus reference over the units of that stratum) and their combination."""
    rows = []
    part = data[data.condition.isin([ref_name, cond]) & data.stratum.ne('')]
    effects, spans = {}, False
    for s, g in part.groupby('stratum', sort=True):
        u = per_unit(g, kind)
        r, c = u.loc[u.condition == ref_name, 'value'].to_numpy(float), u.loc[u.condition == cond, 'value'].to_numpy(float)
        if not (r.size and c.size):
            continue
        res = st.describe_small(r, c, effect_kind=kind)
        effects[s] = res['effect']
        rows.append(_row(contrast, f'stratum {s}', f'effect within {field} {s} (no test)', res, design='stratum_effect',
                         samples_reference='+'.join(g.loc[g.condition == ref_name, 'sample']),
                         samples_condition='+'.join(g.loc[g.condition == cond, 'sample'])))
    if not effects:
        return []
    basis = '; '.join(sorted(set(part.unit_basis)))
    for r in rows:
        r['p_counts'] = f'units within {field} {r["scope"][len("stratum "):]} ({basis})'
    units_in = part.groupby('unit')['stratum'].nunique()
    spans = bool((units_in > 1).any())
    d = np.array(list(effects.values()), float)
    k = d.size
    mean = float(d.mean())
    extra = dict(design='within_stratum', stratum_effects=json.dumps({s: round(float(v), 6) for s, v in effects.items()}),
                 n_strata=k, n_same_sign=int(np.sum(np.sign(d) == np.sign(mean))) if mean else 0,
                 effect_min=float(d.min()), effect_max=float(d.max()))
    scope = f'within {field} ({k} strata: {", ".join(effects)})'
    extra['p_counts'] = f'{field} strata, one effect per stratum ({basis})'
    if spans:
        shared_units = ', '.join(sorted(units_in.index[units_in > 1]))
        rows.append(_row(contrast, scope, 'no test (one unit in several strata: technical strata)',
                         {'effect': mean, 'effect_kind': kind, 'n': {'reference': k, 'condition': k}},
                         note=f'the unit(s) {shared_units} appear in several {field} strata, so the {k} per-stratum effects '
                              'are repeated readings of the same units (their agreement shows robustness to the '
                              f'{field}, not biological replication)', **extra))
        return rows
    try:
        res = st.sign_flip(differences=d, effect_kind=kind)
        res['unit'] = f'{field} strata'
        rows.append(_row(contrast, scope, f'exact sign-flip over {field} strata (one effect per stratum)', res, **extra))
    except st.TooSmallForTest:
        rows.append(_row(contrast, scope, f'no test ({k} {field} strata; n <= 2)',
                         {'effect': mean, 'effect_kind': kind, 'p_floor': st.sign_flip_floor(max(k, 1)),
                          'n': {'reference': k, 'condition': k}}, **extra))
    return rows


def interaction_rows(units, ref_name, factors, kind):
    """Two factors {name: [conditions where it is altered]}: simple effects in the altered background and the 2 x 2
    interaction (AB - B) - (A - ref) of unit means, by exact permutation of units within each background."""
    (fa, ca), (fb, cb) = list(factors.items())[:2]
    ca, cb = set(ca), set(cb)
    cell_of = {}
    for c in units.condition.unique():
        cell_of[c] = (c in ca, c in cb)
    cells = {key: [c for c, v in cell_of.items() if v == key] for key in [(False, False), (True, False), (False, True), (True, True)]}
    cells[(False, False)] = [ref_name] if ref_name in units.condition.values else []
    if any(len(v) != 1 for v in cells.values()):
        return [_row(f'{fa} x {fb}', 'factorial', 'none', design='interaction',
                     error='two factors need one condition per cell (reference, ' + f'{fa} only, {fb} only, both): '
                           + '; '.join(f'{k}: {v}' for k, v in cells.items()))]
    name = {k: v[0] for k, v in cells.items()}
    val = {k: units.loc[units.condition == name[k], 'value'].to_numpy(float) for k in name}
    if kind == 'log2_ratio':
        val = {k: np.log2(v) for k, v in val.items()}
    rows = []
    for (bg, alt, label) in (((False, True), (True, True), f'{fa} in the {fb} background'),
                             ((True, False), (True, True), f'{fb} in the {fa} background')):
        r, c = units.loc[units.condition == name[bg], 'value'].to_numpy(float), units.loc[units.condition == name[alt], 'value'].to_numpy(float)
        contrast = f'{name[alt]} vs {name[bg]}'
        try:
            res = st.rank_sum_samples(r, c, effect_kind=kind)
            rows.append(_row(contrast, label, 'exact rank-sum (Mann-Whitney) over units', res, design='simple_effect'))
        except st.TooSmallForTest:
            rows.append(_row(contrast, label, 'no test (n <= 2 on a side)', st.describe_small(r, c, effect_kind=kind),
                             design='simple_effect'))
    def stat(v):
        return (v[(True, True)].mean() - v[(False, True)].mean()) - (v[(True, False)].mean() - v[(False, False)].mean())
    observed = float(stat(val))
    n = {k: v.size for k, v in val.items()}
    contrast = f'({name[(True, True)]} - {name[(False, True)]}) - ({name[(True, False)]} - {name[(False, False)]})'
    extra = dict(design='interaction', cell_means=json.dumps({name[k]: float(np.mean(v)) for k, v in val.items()}),
                 cell_n=json.dumps({name[k]: int(v.size) for k, v in val.items()}))
    if min(n.values()) < 1 or n[(True, False)] + n[(False, False)] < 3 or n[(True, True)] + n[(False, True)] < 3:
        rows.append(_row(contrast, f'{fa} x {fb} interaction', 'no test (too few units)',
                         {'effect': observed, 'effect_kind': kind}, **extra))
        return rows
    from itertools import combinations
    import math
    def splits(a, b):
        pool = np.concatenate([a, b])
        for idx in combinations(range(pool.size), b.size):
            mask = np.zeros(pool.size, bool)
            mask[list(idx)] = True
            yield pool[~mask].mean(), pool[mask].mean()
    total = math.comb(n[(True, False)] + n[(False, False)], n[(True, False)]) * \
        math.comb(n[(True, True)] + n[(False, True)], n[(True, True)])
    if total > 200000:
        rows.append(_row(contrast, f'{fa} x {fb} interaction', 'no test (too many assignments for the exact test)',
                         {'effect': observed, 'effect_kind': kind}, **extra))
        return rows
    d0 = np.array([alt - base for base, alt in splits(val[(False, False)], val[(True, False)])])
    d1 = np.array([alt - base for base, alt in splits(val[(False, True)], val[(True, True)])])
    T = (d1[:, None] - d0[None, :]).ravel()
    tol = 1e-9 * max(abs(observed), 1e-300)
    p = min(1.0, 2 * min(np.mean(T >= observed - tol), np.mean(T <= observed + tol)))
    res = {'effect': observed, 'effect_kind': kind, 'p': float(p), 'p_floor': min(1.0, 2.0 / T.size),
           'method': 'permutation within background (exact)', 'unit': 'units',
           'n': {'reference': n[(False, False)] + n[(False, True)], 'condition': n[(True, False)] + n[(True, True)]}}
    rows.append(_row(contrast, f'{fa} x {fb} interaction',
                     'exact permutation of units within each background (conservative when the factor acts in both)',
                     res, n_assignments=int(T.size), **extra))
    return rows


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    data = pd.DataFrame(job['inputs']['rows'])
    data['stratum'] = data['stratum'].fillna('').astype(str)
    data['pair_with'] = data['pair_with'].fillna('').astype(str)
    if 'unit_basis' not in data:
        data['unit_basis'] = 'unit as given'
    data['unit_basis'] = data['unit_basis'].fillna('unit as given').astype(str)
    data = data[np.isfinite(data.value.astype(float))]
    kind = p.get('effect_kind', 'difference')
    ref_name = p['reference']
    units = per_unit(data, kind)
    rows, primary = [], []
    unit_of = dict(zip(data['sample'], data['unit'].astype(str)))
    by_sample = data.set_index('sample')
    for cond in p['conditions']:
        contrast = f'{cond} vs {ref_name}'
        ref_u = units[units.condition == ref_name]
        cond_u = units[units.condition == cond]
        first_row = len(rows)
        # registered pairs: each condition sample with its own control in the reference condition
        pairs = [(s, ctl) for s, ctl, cnd in zip(data['sample'], data.pair_with, data.condition)
                 if cnd == cond and ctl and ctl in by_sample.index and by_sample.loc[ctl, 'condition'] == ref_name]

        def shared(r_units, c_units):
            return shared_pairs(pairs, unit_of, set(map(str, r_units)), set(map(str, c_units)))
        strata = sorted(set(ref_u.stratum) & set(cond_u.stratum) - {''})
        unpaired_primary = paired_primary = None
        design = pair_design(pairs, unit_of, ref_u, cond_u)
        if design['kind'] == 'mixed':
            rows.append(partial_row(contrast, design, ref_u, cond_u, kind, p, strata))
            paired_primary = len(rows) - 1
        if len(strata) >= 2:
            groups = {s: (ref_u.loc[ref_u.stratum == s, 'value'].to_numpy(float),
                          cond_u.loc[cond_u.stratum == s, 'value'].to_numpy(float)) for s in strata}
            try:
                res = st.van_elteren(groups, effect_kind=kind, seed=int(p.get('seed', 0)))
                rows.append(_row(contrast, 'all strata (' + ', '.join(strata) + ')', 'van Elteren stratified rank-sum', res,
                                 **shared(ref_u.loc[ref_u.stratum.isin(strata), 'unit'],
                                          cond_u.loc[cond_u.stratum.isin(strata), 'unit'])))
                unpaired_primary = len(rows) - 1
            except st.TooSmallForTest as exc:
                rows.append(_row(contrast, 'all strata', 'van Elteren stratified rank-sum', error=str(exc)))
            for s in strata:
                r, c = groups[s]
                try:
                    res = st.rank_sum_samples(r, c, effect_kind=kind)
                    rows.append(_row(contrast, f'stratum {s}', 'exact rank-sum (Mann-Whitney) over units', res,
                                     **shared(ref_u.loc[ref_u.stratum == s, 'unit'], cond_u.loc[cond_u.stratum == s, 'unit'])))
                except st.TooSmallForTest:
                    rows.append(_row(contrast, f'stratum {s}', 'no test (n <= 2 on a side)', st.describe_small(r, c, effect_kind=kind)))
        else:
            r, c = ref_u.value.to_numpy(float), cond_u.value.to_numpy(float)
            if r.size == 0 or c.size == 0:
                rows.append(_row(contrast, 'all', 'none', error='a side has no value'))
                continue
            try:
                res = st.rank_sum_samples(r, c, effect_kind=kind)
                rows.append(_row(contrast, 'all units', 'exact rank-sum (Mann-Whitney) over units', res,
                                 **shared(ref_u.unit, cond_u.unit)))
                unpaired_primary = len(rows) - 1
            except st.TooSmallForTest:
                rows.append(_row(contrast, 'all units', 'no test (n <= 2 on a side)', st.describe_small(r, c, effect_kind=kind)))
        if pairs:
            t = np.array([float(by_sample.loc[s, 'value']) for s, _ in pairs])
            c0 = np.array([float(by_sample.loc[ctl, 'value']) for _, ctl in pairs])
            d = (np.log2(t) - np.log2(c0)) if kind == 'log2_ratio' else (t - c0)
            detail = json.dumps({f'{s}-{ctl}': round(float(x), 6) for (s, ctl), x in zip(pairs, d)})
            # pairs of one unit (two cultures of one donor) are one observation: their sides are averaged first
            # (geometric mean for log2_ratio, so the unit's log ratio is the mean of its pairs' log ratios)
            groups = defaultdict(list)
            for i, (s, _) in enumerate(pairs):
                groups[unit_of.get(s, s)].append(i)
            agg = (lambda x: float(2 ** np.mean(np.log2(x)))) if kind == 'log2_ratio' else (lambda x: float(np.mean(x)))
            tu = np.array([agg(t[idx]) for idx in groups.values()])
            cu = np.array([agg(c0[idx]) for idx in groups.values()])
            merged = {u: [f'{pairs[i][0]}-{pairs[i][1]}' for i in idx] for u, idx in groups.items() if len(idx) > 1}
            scope = f'{len(pairs)} registered pairs' + (f' in {len(groups)} units' if merged else '')
            extra = {'pair_differences': detail}
            notes_ = []
            if merged:
                notes_.append('pairs of one unit averaged before the test: '
                              + '; '.join(f'{u}: {", ".join(v)}' for u, v in merged.items()))
            if design['kind'] == 'none':
                notes_.append('pairs are not one-to-one between units (a shared control, or a unit in more than one '
                              'pair): this row is not primary; the unpaired row is')
            if notes_:
                extra['note'] = '; '.join(notes_)
            try:
                res = st.sign_flip(tu, cu, effect_kind=kind)
                rows.append(_row(contrast, scope, 'exact sign-flip on pair differences (one per unit)', res, **extra))
                if design['kind'] == 'paired':
                    paired_primary = len(rows) - 1   # every unit on both sides is in a registered pair
            except st.TooSmallForTest as exc:
                du = (np.log2(tu) - np.log2(cu)) if kind == 'log2_ratio' else (tu - cu)
                rows.append(_row(contrast, scope, 'no test (n <= 2 units with pairs)', error=str(exc), **extra,
                                 n_condition=len(groups), effect=float(np.mean(du)),
                                 same_direction=int(np.sum(np.sign(du) == np.sign(np.mean(du))))))
        within = p.get('within')
        field = p.get('strata_field') or 'stratum'
        chosen = paired_primary if paired_primary is not None else unpaired_primary
        if data.stratum.ne('').any() and (within or chosen is None):
            have = {str(r.get('scope', '')) for r in rows[first_row:] if str(r.get('scope', '')).startswith('stratum ')}
            extra_rows = [r for r in within_strata(contrast, data, ref_name, cond, kind, field, bool(within))
                          if not (r.get('design') == 'stratum_effect' and r['scope'] in have)]
            start = len(rows)
            rows += extra_rows
            combined = [i for i in range(start, len(rows)) if rows[i].get('design') == 'within_stratum']
            if within and combined and rows[combined[0]].get('p') is not None:
                chosen = combined[0]
        for row in rows[first_row:]:
            row.setdefault('design', design_of(str(row.get('test', '')), str(row.get('scope', ''))))
            scope = str(row.get('scope', ''))
            r_part = ref_u[ref_u.stratum == scope[len('stratum '):]] if scope.startswith('stratum ') else ref_u
            c_part = cond_u[cond_u.stratum == scope[len('stratum '):]] if scope.startswith('stratum ') else cond_u
            if 'p_counts' not in row:
                row['p_counts'] = p_counts(str(row.get('test', '')), r_part, c_part)
        if chosen is not None:
            primary.append(chosen)
    if p.get('factors'):
        rows += interaction_rows(units, ref_name, p['factors'], kind)
        for row in rows:
            row.setdefault('p_counts', 'units: ' + '; '.join(sorted(set(map(str, units.unit_basis)))))
    table = pd.DataFrame(rows)
    if primary:
        ps = [table.loc[i, 'p'] for i in primary]
        floors = [table.loc[i, 'p_floor'] for i in primary]
        q = st.bh(ps, floors=floors)
        qs = q.get('q') if isinstance(q, dict) else q
        table['q_bh'] = np.nan
        for i, value in zip(primary, qs):
            table.loc[i, 'q_bh'] = value
        table['primary'] = False
        table.loc[primary, 'primary'] = True
    table.insert(0, 'value', p.get('value_name', 'value'))
    table.to_csv(out / 'comparison.tsv', sep='\t', index=False, float_format='%.6g')
    units.to_csv(out / 'units.tsv', sep='\t', index=False, float_format='%.6g')
    facts = {'reference': ref_name, 'conditions': p['conditions'], 'effect_kind': kind,
             'within': p.get('strata_field') if p.get('within') else None, 'factors': p.get('factors'),
             'units': {c: int((units.condition == c).sum()) for c in units.condition.unique()},
             'family': 'the primary tests of this call (BH)', 'seconds': timer.seconds()}
    write_result(job, tables={'comparison': out / 'comparison.tsv', 'units': out / 'units.tsv'}, facts=facts)


if __name__ == '__main__':
    main()
