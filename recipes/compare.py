"""compare: the comparison of one value between conditions, with the design taken from the registry facts.

Input rows (one per sample): sample, value, condition, unit, unit_basis (what the unit is: a registered field, a
registered pair, or the library when no unit is registered), stratum, pair_with (the sample's own control, or '').
Params: reference (condition), conditions (the conditions compared with it), effect_kind (difference|log2_ratio),
value_name, alpha, seed.

What is tested, per contrast (condition vs reference), and why:
- the unit is the independent biological unit (one value per unit: samples of one unit are averaged first);
- the strata (a registry cohort or batch) each side lies in are read on the rows (unit x stratum) before repeats are
  merged; a unit is then read from its samples in the strata both sides hold (contrast_units), so the order of the
  rows never moves a unit and a stratum the other side lacks never enters its value. A unit whose samples lie in
  several strata is one unit (its stratum the strata joined by '+'), never two;
- two or more shared strata: van Elteren's stratified rank-sum across strata, and an exact rank-sum inside each
  stratum; none: the exact rank-sum (Mann-Whitney) over units;
- one shared stratum, with units outside it: the rank-sum inside that stratum is the primary row (scope `stratum S`),
  and the rank-sum over all units of both sides beside it (design all_units, `<field> not controlled`, differs_by
  naming the units it adds); each with its own p and the smallest p it allows. Comparing inside the stratum drops
  units and raises that floor; the merged row keeps them and leaves the stratum in the effect. The data cannot say
  which matters more, so both are given; only the primary row enters BH (facts batches: rule 'one shared');
- no shared stratum while every row of both sides has one (the strata separate the conditions): no test estimates the
  condition apart from the stratum, so the rows are kept as descriptive (test named so), none is primary and none
  enters BH (facts batches: rule 'separated'; the runtime shows it as a design problem). Rows without a stratum make
  no such case: nothing says the strata separate the conditions;
- registered pairs (a sample and its own control): the exact sign-flip test on the pair differences; an unpaired row
  that counts both members of a pair says so in `paired_in_unpaired` and `note` (the unpaired p is then conservative
  when paired samples are positively correlated, see shared_pairs);
- the primary row (the one BH counts): registered pairs covering every unit of both sides -> the sign-flip row;
  pairs plus unmatched units -> a restricted permutation with each pair as a block and the unmatched units permuted
  within their stratum (Ernst 2004; mainline T28), the unpaired rows and the pairs-only row named beside it;
  no pairs -> van Elteren across strata, or the rank-sum over units;
- paired primary rows carry the stratum means they combine, on log2 values for a log2 ratio. The weights
  r*c/(r+c) are those of the condition coefficient with a separate intercept per stratum, proportional to
  pair counts for complete pairs. The separate rank rows keep their Hodges-Lehmann shifts and intervals.
- every test gives both one-sided p-values (p_greater: the condition above the reference; p_less: below) with their
  floor p_floor_one_sided, and the two-sided p (twice the smaller, capped at 1) with its floor p_floor (the smallest p
  the design allows); exact = whether every assignment was enumerated (else Monte Carlo, the floors those of the
  draws). Two units a side is a test (2 vs 2: 1/6 one-sided, 1/3 two-sided), each value given beside it (values); one
  unit a side (or one pair) has a two-sided p of 1 whatever the values, so no test: the values and the floor instead;
- the usual parametric p (Welch t, or the paired t on the differences) is given beside the permutation p as an aside,
  named in parametric_test (it assumes normal unit values); it is never the test;
- Benjamini-Hochberg over the contrasts' primary two-sided tests of this call (one family per call).
- every row's p_counts names what its n and permutations count (units and their basis, or registered pairs), so a p
  over libraries (no unit registered) is not read as a p over biological units.
- within strata (param within: a batch or series field the caller chose, or automatically when the rows above give no
  test): each stratum with both sides gives one effect (condition minus reference over that stratum's units), shown per
  stratum (design stratum_effect) and combined (design within_stratum: their mean, range and how many share its
  sign). The combined row has the exact sign-flip over strata (floor 2 / 2**k) when k >= 2 strata hold distinct
  units; a unit present in several strata (one cell line read with two enzymes) makes the strata technical, and one
  stratum gives no p. With `within` the combined row is the primary row.
- `design` names each row's kind: unpaired, strata, stratum, pairs, pairs_blocks, within_stratum, stratum_effect,
  all_units.
- ordered conditions (param order: the registry's series time and the compared conditions in its order, three or more):
  the Jonckheere-Terpstra trend over units along the order (inside the strata when every unit lies in one), each step
  between neighbouring levels as an effect over all units and inside each stratum, and which step is the largest in how
  many strata (order.tsv; facts order). The trend is no contrast and enters no BH family.
No verdict words: the table gives the numbers, the reader judges."""
import csv
import io
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

import _stats as st
from _hic import Timer, read_job, write_result


def _row(contrast, scope, test, result=None, error=None, **extra):
    row = {'contrast': contrast, 'scope': scope, 'test': test}
    if result:
        n = result.get('n', {})
        row.update(unit=result.get('unit'), n_reference=n.get('reference', n.get('pairs')),
                   n_condition=n.get('condition', n.get('pairs')), statistic=result.get('statistic'),
                   p=result.get('p'), p_floor=result.get('p_floor', result.get('floor')),
                   p_less=result.get('p_less'), p_greater=result.get('p_greater'),
                   p_floor_one_sided=result.get('p_floor_one_sided'), exact=result.get('exact'),
                   p_parametric=result.get('p_parametric'), parametric_test=result.get('parametric_test'),
                   effect=result.get('effect'), effect_kind=result.get('effect_kind'),
                   ci_low=result.get('ci_low'), ci_high=result.get('ci_high'), ci_level=result.get('ci_level'),
                   method=result.get('method'), flags=','.join(result.get('flags', [])))
        if 'reference_values' in result:
            row['values'] = json.dumps({'reference': result['reference_values'], 'condition': result['condition_values']})
    if error:
        row['note'] = error
    row.update(extra)
    return row


def with_parametric(res, reference=None, condition=None, differences=None, kind='difference'):
    """The permutation result with the parametric p beside it (_stats.parametric_p), as a named aside."""
    p, name = st.parametric_p(reference, condition, differences=differences, effect_kind=kind)
    return {**res, 'p_parametric': p, 'parametric_test': name} if p is not None else res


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
    # the strata compare tests in: a unit in a stratum present on one side only cannot be exchanged (with one shared
    # stratum the units outside it stay where they are); with none, one stratum
    if strata:
        labels = (list(ref_u.stratum.astype(str)), list(cond_u.stratum.astype(str)))
        one_sided = int((~ref_u.stratum.isin(strata)).sum() + (~cond_u.stratum.isin(strata)).sum())
    else:
        labels, one_sided = ([''] * len(ref_u), [''] * len(cond_u)), 0
    scope = (f"{len(pairs)} registered pairs" + (f" + {design['unmatched']} unmatched units" if design['unmatched'] else
                                                 ' as blocks')
             + (f" within strata ({', '.join(strata)})" if strata else ''))
    notes_ = []
    if one_sided:
        notes_.append(f'{one_sided} units sit in a stratum present on one side only; within it they cannot be exchanged, '
                      'so they do not move the permutation distribution')
    # a pair across strata swaps only with an opposite pair across the same strata: a group all one way stays fixed
    across = [(labels[0][i], labels[1][j]) for i, j in pairs if labels[0][i] != labels[1][j]]
    if across:
        ways = defaultdict(lambda: [0, 0])
        for a, b in across:
            ways[tuple(sorted((a, b)))][a < b] += 1
        fixed = sum(n for k in ways.values() for n in k if not min(k))
        notes_.append(f'{len(across)} registered pair(s) across strata swap only with an opposite pair across the same '
                      f'strata (the stratum counts of each side kept); {fixed} of them cannot swap and stay fixed')
    extra = {'note': '; '.join(notes_)} if notes_ else {}
    try:
        res = st.partially_paired_permutation(ref_u.value.to_numpy(float), cond_u.value.to_numpy(float), pairs,
                                              strata=labels, unit='units', effect_kind=kind,
                                              seed=int(p.get('seed', 0)))
    except ValueError as exc:
        return _row(contrast, scope, 'restricted permutation (pairs as blocks)', error=str(exc), **extra)
    # n as the effect reads it: the units in the strata both sides hold
    read = (int(ref_u.stratum.isin(strata).sum()), int(cond_u.stratum.isin(strata).sum())) if strata else \
        (len(ref_u), len(cond_u))
    res = {**res, 'effect_kind': kind, 'n': {'reference': read[0], 'condition': read[1]}}
    if strata and res['stratum_effects']:
        extra.update(stratum_effects=json.dumps(res['stratum_effects']), stratum_weights=json.dumps(res['stratum_weights']))
    if res.get('p') is None:
        return _row(contrast, scope, 'no test (one unit a side)', res, design='pairs_blocks', **extra)
    return _row(contrast, scope, 'restricted permutation: pairs as blocks, unmatched units within stratum', res,
                n_matched_pairs=len(pairs), n_unmatched_units=design['unmatched'],
                n_assignments=res.get('n_assignments'), **extra)


def pair_row(contrast, pairs, by_sample, unit_of, kind, units_design, scope_tail='', **extra):
    """The exact sign-flip on registered pair differences, one per unit: pairs of one unit (two cultures of one donor)
    are one observation, their sides averaged first (geometric mean for log2_ratio, so the unit's log ratio is the
    mean of its pairs' log ratios)."""
    t = np.array([float(by_sample.loc[s, 'value']) for s, _ in pairs])
    c0 = np.array([float(by_sample.loc[ctl, 'value']) for _, ctl in pairs])
    d = (np.log2(t) - np.log2(c0)) if kind == 'log2_ratio' else (t - c0)
    extra = {**extra, 'pair_differences': json.dumps({f'{s}-{ctl}': round(float(x), 6) for (s, ctl), x in zip(pairs, d)})}
    groups = defaultdict(list)
    for i, (s, _) in enumerate(pairs):
        groups[unit_of.get(s, s)].append(i)
    agg = (lambda x: float(2 ** np.mean(np.log2(x)))) if kind == 'log2_ratio' else (lambda x: float(np.mean(x)))
    tu = np.array([agg(t[idx]) for idx in groups.values()])
    cu = np.array([agg(c0[idx]) for idx in groups.values()])
    merged = {u: [f'{pairs[i][0]}-{pairs[i][1]}' for i in idx] for u, idx in groups.items() if len(idx) > 1}
    scope = f'{len(pairs)} registered pairs' + (f' in {len(groups)} units' if merged else '') + scope_tail
    notes_ = []
    if merged:
        notes_.append('pairs of one unit averaged before the test: '
                      + '; '.join(f'{u}: {", ".join(v)}' for u, v in merged.items()))
    if units_design['kind'] == 'none':
        notes_.append('pairs are not one-to-one between units (a shared control, or a unit in more than one '
                      'pair): this row is not primary; the unpaired row is')
    if notes_:
        extra['note'] = '; '.join(notes_)
    du = (np.log2(tu) - np.log2(cu)) if kind == 'log2_ratio' else (tu - cu)
    if units_design['kind'] == 'paired':
        # Decompose exactly the differences entering the sign flip, one per paired unit.
        per_stratum = defaultdict(list)
        for indices, delta in zip(groups.values(), du):
            labels = {by_sample.loc[pairs[i][0], 'stratum'] for i in indices}
            if len(labels) == 1 and '' not in labels:
                per_stratum[labels.pop()].append(delta)
        if per_stratum and sum(map(len, per_stratum.values())) == len(du):
            extra.update(stratum_effects=json.dumps({s: float(np.mean(v)) for s, v in sorted(per_stratum.items())}),
                         stratum_weights=json.dumps({s: len(v) for s, v in sorted(per_stratum.items())}))
    try:
        res = with_parametric(st.sign_flip(tu, cu, effect_kind=kind), differences=du)
        return _row(contrast, scope, 'exact sign-flip on pair differences (one per unit)', res, **extra)
    except st.TooSmallForTest as exc:
        return _row(contrast, scope, 'no test (one unit with a pair)', error=str(exc), **extra,
                    n_condition=len(groups), effect=float(np.mean(du)),
                    same_direction=int(np.sum(np.sign(du) == np.sign(np.mean(du)))))


def per_unit(frame, kind='difference'):
    """One value per (condition, unit): the mean of the unit's samples (technical repeats are not independent); the
    geometric mean for a log2 ratio, so the unit's log value is the mean of its samples' log values (as the pairs).
    Its stratum is every stratum its samples lie in, joined by '+' when they lie in several, so the order of the rows
    never places a unit."""
    mean = (lambda v: float(2 ** np.mean(np.log2(v.astype(float))))) if kind == 'log2_ratio' else 'mean'
    grouped = frame.groupby(['condition', 'unit'], as_index=False).agg(
        value=('value', mean), stratum=('stratum', lambda s: '+'.join(sorted(set(s) - {''}))),
        samples=('sample', lambda s: '+'.join(s)), unit_basis=('unit_basis', 'first'))
    return grouped


def side_strata(part, ref_name, cond):
    """The strata each side's rows lie in, read on the rows themselves (unit x stratum cells, before any repeats are
    merged), the strata both sides hold, and whether every row has a stratum."""
    ref = sorted(set(part.loc[part.condition == ref_name, 'stratum']) - {''})
    con = sorted(set(part.loc[part.condition == cond, 'stratum']) - {''})
    return ref, con, sorted(set(ref) & set(con)), bool(len(part)) and bool(part.stratum.ne('').all())


def contrast_units(part, shared, kind):
    """One value per unit of a contrast, its technical repeats merged inside the shared strata (the strata both sides
    hold): a unit with samples in a shared stratum is read from those samples only, so a stratum the other side lacks
    does not enter its value; a unit with none is read from all its samples. Within a stratum first, as within_strata."""
    inside = part.stratum.isin(shared)
    has = inside.groupby([part.condition.astype(str), part.unit.astype(str)]).transform('any')
    return per_unit(part[inside | ~has], kind)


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
        res = with_parametric(st.sign_flip(differences=d, effect_kind=kind), differences=d)
        res['unit'] = f'{field} strata'
        rows.append(_row(contrast, scope, f'exact sign-flip over {field} strata (one effect per stratum)', res, **extra))
    except st.TooSmallForTest:
        rows.append(_row(contrast, scope, f'no test (one {field} stratum)',
                         {'effect': mean, 'effect_kind': kind, 'p_floor': st.sign_flip_floor(max(k, 1)),
                          'n': {'reference': k, 'condition': k}}, **extra))
    return rows


# ------------------------------------------------------------------------------------------------------ order
# Conditions the registry orders (its series time: stages of a differentiation, a progression, time points): with three
# levels or more compared, one trend over the order and the steps between neighbouring levels on one scale, inside each
# stratum too, and which step is the largest in how many strata. The trend counts units (inside strata where every unit
# lies in one); the steps are effects, no test (each step's test is the contrast with its earlier level as reference).


def ordered(data, order, kind, field, paired_steps):
    """{field, levels, strata_field, trend, steps, largest} of the conditions in `order` ({field, levels}) that hold
    values, or None with fewer than three. The trend is the Jonckheere-Terpstra test over units, its labels permuted as
    the registered design allows: inside each unit where every unit (or registered pair: a sample's block is its
    control's unit) is read at two levels or more; inside each stratum where every unit lies in one stratum and a
    stratum holds two levels or more; else over all units. A design where some units are read at several levels and
    some at one gets no test. Each step (later level minus earlier, the effect_kind of the call) is given inside each
    stratum and overall. For a paired contrast use the primary estimate and its own stratum components, including
    its weights. Otherwise average the strata holding both levels, or use all units when unstratified. Per stratum the
    step with the largest absolute effect; equal ones are tied, not ordered by name."""
    levels = [c for c in order['levels'] if (data.condition == c).any()]
    if len(levels) < 3:
        return None
    part = data[data.condition.isin(levels)]
    u = per_unit(part, kind)
    unit_of = dict(zip(part['sample'], part['unit'].astype(str)))
    block = {}
    for smp, unit, cond, ctl in zip(part['sample'], part['unit'].astype(str), part.condition, part.pair_with):
        block[(cond, unit)] = unit_of.get(ctl, unit) if ctl else block.get((cond, unit), unit)
    u['block'] = [block[(c, str(x))] for c, x in zip(u.condition, u.unit)]
    spans = u.groupby('block')['condition'].nunique()
    strata = sorted(set(u.stratum) - {''})
    stratified = len(strata) >= 2 and u.stratum.ne('').all() and not u.stratum.str.contains('+', regex=False).any()
    vals = lambda frame, c: frame.loc[frame.condition == c, 'value'].to_numpy(float)
    out = {'field': order['field'], 'levels': levels, 'strata_field': field if stratified else None}
    try:
        if (spans >= 2).any() and not (spans >= 2).all():
            raise st.TooSmallForTest('some units are read at several levels and some at one: no permutation of this '
                                     'design is supported, the steps are descriptive')
        if (spans >= 2).all():
            groups, how = {b: [vals(u[u.block == b], c) for c in levels] for b in spans.index}, ' within each unit'
        elif stratified:
            groups, how = {s: [vals(u[u.stratum == s], c) for c in levels] for s in strata}, f' within {field}'
        else:
            groups, how = [vals(u, c) for c in levels], ''
        res = st.jonckheere_terpstra(groups)
        out['trend'] = {k: res[k] for k in ('p', 'p_less', 'p_greater', 'p_floor', 'p_floor_one_sided', 'exact',
                                            'effect', 'statistic', 'n_assignments')}
        out['trend']['test'] = 'Jonckheere-Terpstra over units' + (f'{how} (labels permuted inside each)' if how else '')
    except st.TooSmallForTest as exc:
        out['trend'] = {'test': 'no test', 'note': str(exc)}

    def step(frame, a, b):
        x, y = vals(frame, a), vals(frame, b)
        return st.describe_small(x, y, effect_kind=kind)['effect'] if x.size and y.size else None
    steps = []
    for a, b in zip(levels, levels[1:]):
        if (a, b) in paired_steps:
            effect, by = paired_steps[a, b]
            steps.append({'step': f'{a} to {b}', 'effect': effect, 'by_stratum': by if stratified else {},
                          'strata_missing': [s for s in strata if s not in by] if stratified else []})
            continue
        by = {s: step(u[u.stratum == s], a, b) for s in strata} if stratified else {}
        by = {s: e for s, e in by.items() if e is not None}
        x = {'step': f'{a} to {b}', 'by_stratum': by}
        if stratified:
            # inside strata the step is the mean of its stratum effects over the strata holding both levels
            x['effect'] = float(np.mean(list(by.values()))) if by else None
            x['strata_missing'] = [s for s in strata if s not in by]
        else:
            x['effect'] = step(u, a, b)
        steps.append(x)
    out['steps'] = steps

    def tops(effects):
        known = {k: abs(v) for k, v in effects.items() if v is not None}
        if not known:
            return []
        m = max(known.values())
        return [k for k, v in known.items() if math.isclose(v, m, rel_tol=1e-9, abs_tol=1e-12)]
    if stratified:
        top = {}
        for s in strata:
            each = {x['step']: x['by_stratum'].get(s) for x in steps}
            if None not in each.values():
                top[s] = tops(each)
        if top:
            counts = {x['step']: sum(1 for v in top.values() if v == [x['step']]) for x in steps}
            best = max(counts.values())
            lead = [x['step'] for x in steps if counts[x['step']] == best]
            keep = tops({x['step']: x['effect'] for x in steps if x['step'] in lead})
            lead = [x for x in lead if x in keep] or lead
            out['largest'] = {'step': ' and '.join(lead), 'steps': lead, 'tied': len(lead) > 1, 'strata': best,
                              'of': len(top), 'by_stratum': {s: ' and '.join(v) for s, v in top.items()}}
    else:
        lead = tops({x['step']: x['effect'] for x in steps})
        if lead:
            out['largest'] = {'step': ' and '.join(lead), 'steps': lead, 'tied': len(lead) > 1}
    return out


def write_order(path, o):
    """order.tsv: the trend row, then one row per step (its effect over all units and in each stratum)."""
    t = o['trend']
    rows = [{'reading': 'trend', 'levels': ' < '.join(o['levels']), 'test': t.get('test'), 'effect': t.get('effect'),
             'effect_kind': 'tau', 'p': t.get('p'), 'p_less': t.get('p_less'), 'p_greater': t.get('p_greater'),
             'p_floor': t.get('p_floor'), 'p_floor_one_sided': t.get('p_floor_one_sided'), 'note': t.get('note', '')}]
    for x in o['steps']:
        rows.append({'reading': 'step', 'levels': x['step'], 'test': 'no test (effect)', 'effect': x['effect'],
                     'stratum_effects': json.dumps({s: round(float(v), 6) for s, v in x['by_stratum'].items()})
                     if x['by_stratum'] else '',
                     'largest_in': (f'{o["largest"]["strata"]} of {o["largest"]["of"]}' if o.get('largest', {}).get('of')
                                    and x['step'] in o['largest'].get('steps', ()) else ''),
                     'note': (f'no {o["strata_field"]} {", ".join(x["strata_missing"])} with both levels'
                              if x.get('strata_missing') else '')})
    pd.DataFrame(rows).to_csv(path, sep='\t', index=False, float_format='%.6g')


# ------------------------------------------------------------------------------------------------- yardstick, pair_by
# The difference between strata at the reference as the yardstick of the change, and a table read with pair_by=
# (one row per sample and chromosome, or chromosome pair): each sample's value is the (weighted) mean of its rows, and
# the change is paired by key, with an interval over the keys. Their summaries reach the comparison.tsv columns
# strata_* and paired_*, the table paired_<pair_by>.tsv and the facts (yardstick, paired) the runtime prints.

def _g(x, digits=3):
    """x with three significant digits (as the runtime prints numbers), or as it is when it is not a number."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return str(x) if v != v else f'{v:.{digits}g}'


def _write_rows(path, rows):
    """rows as one TSV: the columns in the order they first appear, a value a row lacks empty."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), delimiter='\t',
                            lineterminator='\n', restval='')
    writer.writeheader()
    writer.writerows(rows)
    Path(path).write_text(buf.getvalue())


def change_of(c, r, kind):
    """condition minus reference, or log2(condition / reference) for a log2 ratio; None where it is not defined."""
    if c is None or r is None or c != c or r != r:
        return None
    if kind == 'log2_ratio':
        return math.log2(c / r) if c > 0 and r > 0 else None
    return c - r


def mean_of(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else None


def weighted_mean(values, weights, leave=None):
    """The mean of {key: value} weighted by {key: weight} over the keys with a value and a positive weight; with
    `leave` (a chromosome), over the keys that do not hold it. nan when none."""
    num = den = 0.0
    for k, v in values.items():
        w = weights.get(k, 1.0)
        if v != v or w != w or w <= 0 or (leave is not None and leave in (k if isinstance(k, tuple) else (k,))):
            continue
        num += w * v
        den += w
    return num / den if den else float('nan')


def key_order(k):
    """chr2 before chr10: the number in a key, then the key."""
    m = re.search(r'(\d+)', str(k))
    return (int(m.group(1)) if m else float('inf'), str(k))


def yardsticks(rows, reference, conditions, kind, field_name):
    """{contrast: the reference value in each stratum, the difference between strata there, the change in each
    stratum, and in how many the change is larger than that difference} where every stratum holds one unit a side
    (one map a condition in each batch): the batch difference as the yardstick of the change. {} otherwise."""
    if not field_name:
        return {}
    out = {}
    for cond in conditions:
        cells = {}
        for r in rows:
            if r['condition'] in (reference, cond) and r['stratum']:
                cell = cells.setdefault(r['stratum'], {reference: {}, cond: {}})
                cell[r['condition']].setdefault(r['unit'], []).append(r['value'])
        both = {s: c for s, c in cells.items() if c[reference] and c[cond]}
        if len(both) < 2 or any(len(c[reference]) != 1 or len(c[cond]) != 1 for c in both.values()):
            continue
        ref = {s: mean_of(next(iter(c[reference].values()))) for s, c in sorted(both.items())}
        eff = {s: change_of(mean_of(next(iter(c[cond].values()))), ref[s], kind) for s, c in sorted(both.items())}
        vals = [v for v in ref.values() if v is not None]
        if len(vals) < 2 or None in eff.values():
            continue
        spread = change_of(max(vals), min(vals), kind)
        if spread is None:
            continue
        out[f'{cond} vs {reference}'] = {'field': field_name, 'reference': ref, 'effects': eff, 'spread': spread,
                                         'larger': sum(abs(e) > spread for e in eff.values()), 'of': len(eff)}
    return out


def paired_keys(rows, keyed, reference, conditions, kind, field_name, pair_by):
    """{contrast: the change at each key of pair_by (chrom) between the condition and the reference: inside each
    stratum first (the samples of a side averaged), then averaged over the strata; its median, mean, signs and the
    interval of the mean over key draws (mean_interval); and per stratum}. Keys held by every compared sample."""
    out = {}
    for cond in conditions:
        part = [r for r in rows if r['condition'] in (reference, cond)]
        strata = sorted({r['stratum'] for r in part})
        per_stratum = {}
        for s in strata:
            ref_s = [r['sample'] for r in part if r['stratum'] == s and r['condition'] == reference]
            cond_s = [r['sample'] for r in part if r['stratum'] == s and r['condition'] == cond]
            if not ref_s or not cond_s:
                continue
            keys = set.intersection(*[set(keyed.get(x, {})) for x in ref_s + cond_s])
            per_stratum[s] = {k: change_of(mean_of([keyed[x][k] for x in cond_s]), mean_of([keyed[x][k] for x in ref_s]), kind)
                              for k in keys}
        if not per_stratum:
            continue
        keys = sorted(set.intersection(*[set(k for k, v in d.items() if v is not None) for d in per_stratum.values()]),
                      key=key_order)
        change = {k: mean_of([d[k] for d in per_stratum.values()]) for k in keys}

        def summary(d):
            v = sorted(x for x in d.values() if x is not None)
            med = (v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2) if v else None
            return {'n': len(v), 'median': med, 'mean': mean_of(v), 'higher': sum(x > 0 for x in v),
                    'lower': sum(x < 0 for x in v)}
        out[f'{cond} vs {reference}'] = {
            **summary(change), 'change': mean_of(list(change.values())), 'interval': mean_interval(change),
            'interval_kind': f'{pair_by} draws', 'pair_by': pair_by, 'field': field_name,
            'keys': change, 'strata': {s: {**summary({k: d.get(k) for k in keys}), 'keys': d}
                                       for s, d in per_stratum.items()} if len(per_stratum) > 1 else {}}
    return out


def paired_pairs(rows, keyed, weighed, reference, conditions, kind, field_name, cols):
    """{contrast: for a table with one row per chromosome pair (cols = chrom1, chrom2): the change of the sample values
    (the weighted mean over the pairs both sides hold; inside each stratum first, then averaged over the strata), the
    change at each pair, and the delete-one-chromosome jackknife of the change: each chromosome and every pair it is in
    left out of both maps in turn (a chromosome's pairs share it, so the pairs are not drawn one by one); its 95 %
    interval (jackknife_interval) and the range of the change with one chromosome left out}."""
    out = {}
    for cond in conditions:
        part = [r for r in rows if r['condition'] in (reference, cond)]
        sides = {}
        for s in sorted({r['stratum'] for r in part}):
            ref_s = [r['sample'] for r in part if r['stratum'] == s and r['condition'] == reference]
            cond_s = [r['sample'] for r in part if r['stratum'] == s and r['condition'] == cond]
            if ref_s and cond_s:
                sides[s] = (ref_s, cond_s)
        if not sides:
            continue
        samples = [x for a, b in sides.values() for x in a + b]
        pairs = sorted(set.intersection(*[{k for k, v in keyed.get(x, {}).items() if v == v} for x in samples]),
                       key=lambda k: (key_order(k[0]), key_order(k[1])))
        if not pairs:
            continue
        chroms = sorted({c for k in pairs for c in k}, key=key_order)

        def effect(leave=None):
            per = []
            for ref_s, cond_s in sides.values():
                m = lambda xs: mean_of([weighted_mean({k: keyed[x][k] for k in pairs}, weighed[x], leave) for x in xs])
                per.append(change_of(m(cond_s), m(ref_s), kind))
            return None if None in per else mean_of(per)

        full = effect()
        left = {c: effect(c) for c in chroms}
        change = {k: mean_of([change_of(mean_of([keyed[x][k] for x in b]), mean_of([keyed[x][k] for x in a]), kind)
                            for a, b in sides.values()]) for k in pairs}
        v = sorted(x for x in change.values() if x is not None)
        med = (v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2) if v else None
        kept = [x for x in left.values() if x is not None]
        out[f'{cond} vs {reference}'] = {
            'n': len(pairs), 'chromosomes': len(chroms), 'change': full, 'median': med, 'mean': mean_of(v),
            'higher': sum(x > 0 for x in v), 'lower': sum(x < 0 for x in v),
            'interval': jackknife_interval(full, left), 'interval_kind': 'delete-one-chromosome jackknife',
            'left_out': (min(kept), max(kept)) if kept else None, 'left': left,
            'pair_by': ', '.join(cols), 'field': field_name, 'keys': change,
            'strata': {} if len(sides) == 1 else {s: {} for s in sides}}
    return out


def with_columns(table, yardstick, paired):
    """The rows of comparison.tsv with the yardstick and the paired summary of their contrast as columns (the same on
    every row of a contrast; empty on a contrast without them), so a script that reads the table has them."""
    out = []
    for r in table:
        r = dict(r)
        y, x = yardstick.get(r.get('contrast')), paired.get(r.get('contrast'))
        if yardstick:
            r['strata_difference_at_reference'] = _g(y['spread']) if y else ''
            r['strata_larger'] = f'{y["larger"]} of {y["of"]}' if y else ''
        if paired:
            iv = (x or {}).get('interval')
            r.update({'paired_by': x['pair_by'] if x else '', 'paired_n': x['n'] if x else '',
                      'paired_change': _g(x['change']) if x else '',
                      'paired_median': _g(x['median']) if x else '',
                      'paired_low': _g(iv[0]) if iv else '', 'paired_high': _g(iv[1]) if iv else '',
                      'paired_interval': x['interval_kind'] if x else '',
                      'paired_higher': x['higher'] if x else '', 'paired_lower': x['lower'] if x else ''})
        out.append(r)
    return out


def write_paired(path, paired, cols):
    lines = ['\t'.join(['contrast', *cols, 'change', 'stratum_changes'])]
    for contrast, x in paired.items():
        for k, v in x['keys'].items():
            per = {s: d['keys'].get(k) for s, d in x['strata'].items() if 'keys' in d}
            lines.append('\t'.join([contrast, *(k if isinstance(k, tuple) else (str(k),)), _g(v),
                                    json.dumps(per) if per else '']))
    Path(path).write_text('\n'.join(lines) + '\n')


# Intervals of the paired change. Values of one chromosome are not independent units: the interval of the mean change
# over the keys comes from the chromosome blocks drawn with replacement (_stats.block_interval, the one block sampler of
# the set), and for chromosome pairs, where every pair holds two chromosomes, from the delete-one-chromosome jackknife.

def mean_interval(values):
    """(low, high, n blocks) of the mean of one value per block ({block: value}) over the block draws
    (_stats.block_interval: 1000 draws, seed 0, percentile 95 %); None with fewer than three blocks. For values paired
    within one map (a chromosome's change between two maps), the interval is how the change varies along the genome,
    not between samples."""
    keys = [b for b, v in values.items() if v is not None]
    _, sums = st.block_sums(keys, [values[b] for b in keys], np.ones(len(keys)))
    iv = st.block_interval(sums, lambda t: t[:, 0] / t[:, 1])
    return None if iv['low'] is None else (iv['low'], iv['high'], iv['n_blocks'])


def jackknife_interval(full, left):
    """(low, high, n blocks) of a statistic by the delete-one-block jackknife (Efron & Tibshirani 1993 §11): `full` is
    the statistic on every block, `left` = {block: the statistic with that block left out}; the standard error is
    sqrt((n - 1) / n * sum((left_i - mean)^2)) and the interval full +- t(0.975, n - 1) * se. For items that share
    blocks two at a time (a chromosome pair holds two chromosomes), leaving a block out drops every item it is in.
    None with fewer than three blocks or no full statistic."""
    vals = [v for v in left.values() if v is not None]
    if full is None or len(vals) < st.BLOCK_FEWEST:
        return None
    n = len(vals)
    m = sum(vals) / n
    se = ((n - 1) / n * sum((v - m) ** 2 for v in vals)) ** 0.5
    half = float(sp_stats.t.ppf(0.975, n - 1)) * se
    return full - half, full + half, n


def calculate(given, p, pairs_input=()):
    """Run the existing contrast design for one reading at one row key."""
    cols = p.get('pair_by') or []
    keyed = weighed = None
    if cols:
        # a table read with pair_by: each sample's value is the mean of its rows, weighted by the weight column
        keyed, weighed = {}, {}
        for r in pairs_input:
            key = r['key'][0] if len(cols) == 1 else tuple(r['key'])
            keyed.setdefault(r['sample'], {})[key] = r['value']
            weighed.setdefault(r['sample'], {})[key] = r['weight']
        given = [{**r, 'value': weighted_mean(keyed[r['sample']], weighed[r['sample']])} for r in given]
    data = pd.DataFrame(given)
    data['stratum'] = data['stratum'].fillna('').astype(str)
    data['pair_with'] = data['pair_with'].fillna('').astype(str)
    if 'unit_basis' not in data:
        data['unit_basis'] = 'unit as given'
    data['unit_basis'] = data['unit_basis'].fillna('unit as given').astype(str)
    data = data[np.isfinite(data.value.astype(float))]
    kind = p.get('effect_kind', 'difference')
    ref_name = p['reference']
    units = per_unit(data, kind)
    rows, primary, batches, paired_steps = [], [], {}, {}
    unit_of = dict(zip(data['sample'], data['unit'].astype(str)))
    by_sample = data.set_index('sample')
    field = p.get('strata_field') or 'stratum'
    for cond in p['conditions']:
        contrast = f'{cond} vs {ref_name}'
        part = data[data.condition.isin([ref_name, cond])]
        ref_s, cond_s, shared_s, registered = side_strata(part, ref_name, cond)
        cu = contrast_units(part, shared_s, kind)
        ref_u, cond_u = cu[cu.condition == ref_name], cu[cu.condition == cond]
        # a unit with libraries in two shared strata is one unit and enters no stratified test: placed in one stratum it
        # would be placed by the order of the rows, in both it would count a technical repeat as a unit. When every
        # unit is such a unit the strata are technical (one cell line read with two enzymes): the merged test.
        inside = cu.stratum.apply(lambda x: bool(x) and set(x.split('+')) <= set(shared_s))
        spans = inside & cu.stratum.str.contains('+', regex=False)
        technical = bool(spans.any()) and not (inside & ~spans).any()
        across = [] if technical else sorted(set(cu.loc[spans, 'unit'].astype(str)))
        ref_t, cond_t = (ref_u, cond_u) if technical else (x[~spans.loc[x.index]] for x in (ref_u, cond_u))
        strata = sorted(set(ref_t.stratum) & set(cond_t.stratum) & set(shared_s))
        # one stratum to test in, with units outside it: the comparison inside it is the primary row and the comparison
        # of all units beside it; no shared stratum while every row has one: the strata separate the conditions
        one = strata[0] if len(strata) == 1 and part.stratum.ne(strata[0]).any() else None
        separated = registered and bool(ref_s) and bool(cond_s) and not shared_s
        any_registered = bool(part.stratum.ne('').any())
        unregistered = {side: sorted(set(part.loc[part.condition == x].groupby('unit')['stratum']
                                         .agg(lambda v: v.ne('').any()).pipe(lambda h: h.index[~h]).astype(str)))
                        for side, x in (('reference', ref_name), ('condition', cond))} if any_registered else {}
        unregistered = {k: v for k, v in unregistered.items() if v}
        first_row = len(rows)
        # registered pairs: each condition sample with its own control in the reference condition; a pair controls the
        # stratum only when both its libraries lie in one (or when no stratum is registered)
        pairs = [(s, ctl) for s, ctl, cnd in zip(data['sample'], data.pair_with, data.condition)
                 if cnd == cond and ctl and ctl in by_sample.index and by_sample.loc[ctl, 'condition'] == ref_name]
        within_one = [(s, ctl) for s, ctl in pairs if not any_registered
                      or by_sample.loc[s, 'stratum'] == by_sample.loc[ctl, 'stratum'] != '']
        crossing = len(within_one) < len(pairs)

        def shared(r_units, c_units):
            return shared_pairs(pairs, unit_of, set(map(str, r_units)), set(map(str, c_units)))
        left_out = ({'note': f'{len(across)} unit(s) with libraries in more than one {field} left out of this test: '
                             f'{", ".join(across)} (one unit each; placed in one {field} it would follow the order of '
                             f'the rows, in both it would count a technical repeat as a unit)'} if across else {})
        unpaired_primary = paired_primary = None
        # every registered pair a block (the units across strata stay out, as in every stratified test). No pair
        # across strata: pairs and unmatched units by restricted permutation, every unit paired by the sign-flip below.
        # A pair across strata: the restricted permutation for both, its statistic the within-stratum difference and
        # the pairs across only swapped as the stratum counts of each side allow (_stats._cross_stratum_swaps)
        design = pair_design(pairs, unit_of, ref_t, cond_t)
        if design['kind'] == 'mixed' or (crossing and design['kind'] == 'paired'):
            rows.append(partial_row(contrast, design, ref_t, cond_t, kind, p, strata))
            paired_primary = len(rows) - 1
        if len(strata) >= 2:
            groups = {s: (ref_t.loc[ref_t.stratum == s, 'value'].to_numpy(float),
                          cond_t.loc[cond_t.stratum == s, 'value'].to_numpy(float)) for s in strata}
            try:
                res = st.van_elteren(groups, effect_kind=kind, seed=int(p.get('seed', 0)))
                rows.append(_row(contrast, 'all strata (' + ', '.join(strata) + ')', 'van Elteren stratified rank-sum', res,
                                 **{**shared(ref_t.loc[ref_t.stratum.isin(strata), 'unit'],
                                             cond_t.loc[cond_t.stratum.isin(strata), 'unit']), **left_out}))
                unpaired_primary = len(rows) - 1
            except st.TooSmallForTest as exc:
                rows.append(_row(contrast, 'all strata', 'van Elteren stratified rank-sum', error=str(exc)))
            for s in strata:
                r, c = groups[s]
                try:
                    res = with_parametric(st.rank_sum_samples(r, c, effect_kind=kind), r, c, kind=kind)
                    rows.append(_row(contrast, f'stratum {s}', 'exact rank-sum (Mann-Whitney) over units', res,
                                     **shared(ref_t.loc[ref_t.stratum == s, 'unit'], cond_t.loc[cond_t.stratum == s, 'unit'])))
                except st.TooSmallForTest:
                    rows.append(_row(contrast, f'stratum {s}', 'no test (one unit a side)', st.describe_small(r, c, effect_kind=kind)))
        elif one or (shared_s and not technical):
            if one:
                r = ref_t.loc[ref_t.stratum == one, 'value'].to_numpy(float)
                c = cond_t.loc[cond_t.stratum == one, 'value'].to_numpy(float)
                try:
                    res = with_parametric(st.rank_sum_samples(r, c, effect_kind=kind), r, c, kind=kind)
                    rows.append(_row(contrast, f'stratum {one}', f'exact rank-sum (Mann-Whitney) over units within '
                                     f'{field} {one}', res, design='unpaired',
                                     **{**shared(ref_t.loc[ref_t.stratum == one, 'unit'],
                                                 cond_t.loc[cond_t.stratum == one, 'unit']), **left_out}))
                    unpaired_primary = len(rows) - 1
                except st.TooSmallForTest:
                    rows.append(_row(contrast, f'stratum {one}', f'no test within {field} {one} (one unit a side)',
                                     st.describe_small(r, c, effect_kind=kind), design='unpaired', **left_out))
            else:
                # the units across strata left out, no shared stratum holds units of both sides: nothing to test
                rows.append(_row(contrast, f'{field} {", ".join(shared_s)}', f'no test: no {field} holds units of '
                                 f'both sides once the units in more than one {field} are left out', design='unpaired',
                                 **left_out))
            # beside it, every unit of both sides (merged over all their samples): the strata not controlled
            au = per_unit(part, kind)
            ra, ca = au[au.condition == ref_name], au[au.condition == cond]
            r, c = ra.value.to_numpy(float), ca.value.to_numpy(float)
            out_side = [n for n, x in (('reference', ref_name), ('condition', cond))
                        if part.loc[part.condition == x, 'stratum'].ne(one).any()]
            extra = {'design': 'all_units',
                     'differs_by': (f'{" and ".join(out_side)} units ({field} {one} only, or every {field})' if one else
                                    f'units in more than one {field} (left out, or each merged over its libraries)')}
            scope = f'all units ({r.size} vs {c.size}), {field} not controlled'
            try:
                res = with_parametric(st.rank_sum_samples(r, c, effect_kind=kind), r, c, kind=kind)
                rows.append(_row(contrast, scope, f'exact rank-sum (Mann-Whitney) over all units, {field} not '
                                 'controlled', res, **extra, **shared(ra.unit, ca.unit)))
            except st.TooSmallForTest:
                rows.append(_row(contrast, scope, 'no test (one unit a side)', st.describe_small(r, c, effect_kind=kind),
                                 **extra))
        else:
            r, c = ref_u.value.to_numpy(float), cond_u.value.to_numpy(float)
            if r.size == 0 or c.size == 0:
                rows.append(_row(contrast, 'all', 'none', error='a side has no value'))
                continue
            try:
                res = with_parametric(st.rank_sum_samples(r, c, effect_kind=kind), r, c, kind=kind)
                rows.append(_row(contrast, 'all units', 'exact rank-sum (Mann-Whitney) over units', res,
                                 **shared(ref_u.unit, cond_u.unit)))
                unpaired_primary = len(rows) - 1
            except st.TooSmallForTest:
                rows.append(_row(contrast, 'all units', 'no test (one unit a side)', st.describe_small(r, c, effect_kind=kind)))
        if crossing and within_one:
            # the pairs within one stratum: the paired test that controls it (primary when it is a test)
            rows.append(pair_row(contrast, within_one, by_sample, unit_of, kind, design,
                                 scope_tail=f' within one {field}'))
        if pairs:
            extra = ({'design': 'all_pairs',
                      'differs_by': f'pairs with their two libraries in different {field} values (the pairs within one {field} only, or every pair)'}
                     if crossing else {})
            row = pair_row(contrast, pairs, by_sample, unit_of, kind, design if not crossing else {'kind': 'all'},
                           **extra)
            rows.append(row)
            if not crossing and design['kind'] == 'paired' and row.get('p') is not None:
                paired_primary = len(rows) - 1   # every unit on both sides is in a registered pair
        within = p.get('within')
        chosen = paired_primary if paired_primary is not None else unpaired_primary
        if separated:
            # no test here estimates the condition apart from the stratum: the rows describe, none is primary
            for row in rows[first_row:]:
                row['test'] = f'{row["test"]} (descriptive: {field} separates the conditions)'
            chosen = None
        elif any_registered and (within or (chosen is None and not one)):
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
            if chosen == paired_primary and rows[chosen].get('effect') is not None:
                row = rows[chosen]
                by = json.loads(row.get('stratum_effects', '{}'))
                paired_steps[ref_name, cond] = row['effect'], by
                paired_steps[cond, ref_name] = -row['effect'], {s: -v for s, v in by.items()}
        info = {'rule': 'separated' if separated else 'one shared' if one else
                'units across' if shared_s and not strata and not technical else None,
                'across': across, 'unregistered': unregistered, 'pairs_across': len(pairs) - len(within_one)}
        if any(info.values()):
            mates = sorted(x for x in data.condition.unique() if x not in (cond, ref_name)
                           and set(data.loc[data.condition == x, 'stratum']) & set(cond_s)) if separated else []
            tested = rows[chosen] if chosen is not None else None
            batches[contrast] = {'field': field, 'compared': cond, 'reference': ref_s, 'condition': cond_s,
                                 'shared': shared_s, **{k: v for k, v in info.items() if v},
                                 **({'same_batch': mates} if mates else {}),
                                 'tested': (f'{tested.get("n_reference")} vs {tested.get("n_condition")} '
                                            f'({tested["scope"]})' if tested else 'no primary test')}
    table = pd.DataFrame(rows)
    field_name = p.get('strata_field')
    yardstick = yardsticks(given, ref_name, p['conditions'], kind, field_name)
    paired = {}
    if cols:
        paired = (paired_keys(given, keyed, ref_name, p['conditions'], kind, field_name, cols[0]) if len(cols) == 1 else
                  paired_pairs(given, keyed, weighed, ref_name, p['conditions'], kind, field_name, cols))
    order = ordered(data, p['order'], kind, field, paired_steps) if p.get('order') else None
    facts = {'reference': ref_name, 'conditions': p['conditions'], 'effect_kind': kind,
             'within': p.get('strata_field') if p.get('within') else None,
             **({'batches': batches} if batches else {}),
             'units': {c: int((units.condition == c).sum()) for c in units.condition.unique()},
             **({'units_across': sorted(set(units.loc[units.stratum.str.contains('+', regex=False), 'unit'].astype(str)))}
                if units.stratum.str.contains('+', regex=False).any() else {}),
             'family': 'the primary tests of this call (BH)',
             # the summaries the runtime prints (the per-key changes are in the paired table)
             **({'yardstick': yardstick} if yardstick else {}),
             **({'order': order} if order else {}),
             **({'paired': {c: {**{k: v for k, v in x.items() if k not in ('keys', 'left')},
                                'strata': {s: {k: v for k, v in d.items() if k != 'keys'} for s, d in x['strata'].items()}}
                            for c, x in paired.items()}} if paired else {})}
    return table, primary, units, facts, yardstick, paired, order


def adjust(table, primary):
    """Mark the primary tests and apply BH with the attainable floors across the supplied family."""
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


def chromosome_readings(blocks, declaration, leave=None):
    """Recalculate every sample reading from additive totals after removing blocks touching leave."""
    def reading(group):
        def total(columns):
            sums = [math.fsum(b['totals'][c] for b in group) for c in columns]
            if len(sums) == 1:
                return sums[0]
            return sums[0] / sums[1] if sums[1] > 0 else math.nan

        numerator = total(declaration['numerator'])
        denominator = total(declaration['denominator'])
        return numerator / denominator if denominator > 0 else math.nan

    groups = defaultdict(list)
    for block in blocks:
        if leave is None or leave not in block['chromosomes']:
            groups[block['sample']].append(block)
    return {sample: reading(group) for sample, group in groups.items()}


def displayed_effects(table, primary):
    """The effects of the main rows the runtime displays."""
    by_contrast = {}
    for i, row in enumerate(table.to_dict('records')):
        contrast = row['contrast']
        previous = by_contrast.setdefault(contrast, row)
        effect = previous.get('effect', math.nan)
        if i in primary or (not math.isfinite(effect) and row.get('design') == 'within_stratum'):
            by_contrast[contrast] = row
    return {contrast: row.get('effect', math.nan) for contrast, row in by_contrast.items()}


def chromosome_ranges(table, primary, blocks, declaration, params, given):
    """Give the delete-one range when the declared blocks reproduce the main effect on the same design."""
    if not blocks:
        return {}
    original = displayed_effects(table, primary)
    ref = params['reference']
    out = {}
    for cond in params['conditions']:
        contrast = f'{cond} vs {ref}'
        valid = [r for r in given if r['condition'] in (cond, ref) and math.isfinite(r['value'])]
        if any(len({r['unit'] for r in valid if r['condition'] == c}) != 1 for c in (cond, ref)):
            continue
        samples = {r['sample'] for r in valid}
        selected = [b for b in blocks if b['sample'] in samples]
        settings = {**params, 'conditions': [cond], 'order': None}

        def effect(leave=None):
            values = chromosome_readings(selected, declaration, leave)
            if any(not math.isfinite(values.get(r['sample'], math.nan)) for r in valid):
                return math.nan
            reread = [{**r, 'value': values[r['sample']]} for r in valid]
            rows, tests, *_ = calculate(reread, settings)
            return displayed_effects(rows, tests).get(contrast, math.nan)

        reconstructed = chromosome_readings(selected, declaration)
        if any(not math.isclose(reconstructed.get(r['sample'], math.nan), r['value'],
                                rel_tol=1e-9, abs_tol=1e-12) for r in valid):
            continue
        full = effect()
        # The difference of two serialized sample readings can be small relative to either reading.
        magnitudes = (abs(math.log2(r['value'])) for r in valid if r['value'] > 0) if params['effect_kind'] == 'log2_ratio' \
            else (abs(r['value']) for r in valid)
        scale = max(1.0, *magnitudes)
        if not math.isclose(full, original.get(contrast, math.nan), rel_tol=1e-9, abs_tol=2e-9 * scale):
            continue
        chromosomes = sorted({c for b in selected for c in b['chromosomes']})
        effects = [effect(c) for c in chromosomes]
        if effects and all(map(math.isfinite, effects)):
            out[contrast] = {'full': full, 'low': min(effects), 'high': max(effects), 'n': len(chromosomes)}
    return out


def keyed(job, out, timer):
    """Apply BH once to the main reading's primary tests across all row keys."""
    comparisons, unit_tables, sections, family = [], [], {}, []
    offset = 0
    for part in job['inputs']['comparisons']:
        group, p, given = part['group'], part['params'], part['rows']
        table, primary, units, facts, yardstick, _, _ = calculate(given, p)
        facts.pop('family')
        if part['main']:
            family.extend(offset + i for i in primary if np.isfinite(table.loc[i, 'p']))
            ranges = chromosome_ranges(table, primary, part.get('chromosomes'), part.get('by_chromosome'), p, given)
            if ranges:
                facts['chromosome_ranges'] = ranges
        table['primary'] = table.index.isin(primary)
        table = pd.DataFrame(with_columns(table.to_dict('records'), yardstick, {}))
        for frame in (table, units):
            frame.insert(0, 'group', group)
            frame.insert(1, 'row_key', part['key'])
            frame.insert(2, 'reading', part['reading'])
        comparisons.append(table)
        unit_tables.append(units)
        sections[group] = facts
        offset += len(table)
    table = pd.concat(comparisons, ignore_index=True)
    # Beside rows keep the primary designation for their own design, and supply raw p-values.
    primary = table['primary'].copy()
    adjust(table, family)
    table['primary'] = primary
    table.to_csv(out / 'comparison.tsv', sep='\t', index=False, float_format='%.6g')
    pd.concat(unit_tables, ignore_index=True).to_csv(out / 'units.tsv', sep='\t', index=False, float_format='%.6g')
    write_result(job, tables={'comparison': out / 'comparison.tsv', 'units': out / 'units.tsv'},
                 facts={'sections': sections, 'family_size': len(family), 'seconds': timer.seconds()})


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    if 'comparisons' in job['inputs']:
        keyed(job, out, timer)
        return
    given = job['inputs']['rows']
    table, primary, units, facts, yardstick, paired, order = calculate(given, p, job['inputs'].get('pairs', ()))
    adjust(table, primary)
    table.insert(0, 'value', p.get('value_name', 'value'))
    table.to_csv(out / 'comparison.tsv', sep='\t', index=False, float_format='%.6g')
    units.to_csv(out / 'units.tsv', sep='\t', index=False, float_format='%.6g')
    tables = {'comparison': out / 'comparison.tsv', 'units': out / 'units.tsv'}
    if p.get('pair_by'):
        cols = p['pair_by']
        tables['paired'] = out / f'paired_{"_".join(cols)}.tsv'
        write_paired(tables['paired'], paired, cols)
    if order:
        tables['order'] = out / 'order.tsv'
        write_order(tables['order'], order)
    if yardstick or paired:
        with open(out / 'comparison.tsv') as handle:
            _write_rows(out / 'comparison.tsv', with_columns(list(csv.DictReader(handle, delimiter='\t')), yardstick, paired))
    blocks = job['inputs'].get('chromosomes')
    if blocks:
        ranges = chromosome_ranges(table, primary, blocks, p['by_chromosome'], p, given)
        if ranges:
            facts['chromosome_ranges'] = ranges
    facts['seconds'] = timer.seconds()
    write_result(job, tables=tables, facts=facts)


if __name__ == '__main__':
    main()
