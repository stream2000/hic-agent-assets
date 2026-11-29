"""boundary_comparison: the verified composition (see boundary_comparison.yaml). Host-side Python only: every number
comes from a measure's recipe in its image or from hicrun.compare; this file binds them, picks the reading to report
for each sub-question and writes REPORT.md: the result answer block first (also the query's run log entry), then the
tables."""
import csv
import json
import math
import sys
import time
from pathlib import Path

EQUAL = '_equal_depth'
TARGET_BP = 40000          # resolution auto: the shared layer nearest 40 kb (Dixon et al. 2012), finer on a tie
CLASSES = ['Non-Differential', 'Shifted', 'Merge', 'Split', 'Strength Change', 'Complex']
# measured cost per branch (cold, every step run for the first time): 14 maps at 50 kb, 2 conditions, 32 cores
# (boundary_comparison cost run, pilot 11-28); a second call reuses every finished step (0.5 min on the same maps)
COST = {'insulation': 'insulation tracks 3 min, readings at the fixed set and genome-wide 8 min',
        'draws': 'the equal-depth map draws are made once, by the first step that needs them, and reused',
        'tadcompare': 'TADCompare 12 min per compared condition, full and equal depth',
        'dihmm': 'DI-HMM 11 min (3 min on 4 maps at 40 kb)',
        'consensus': 'consensus counts with the equal-depth map draws 14 min'}
COST_BASIS = '14 maps at 50 kb, 32 cores, cold; a second call reuses every finished step'


def _read(path):
    with open(path) as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _fmt(x, digits=3):
    v = _f(x)
    if v is None:
        return '' if x in (None, '') else str(x)
    if float(v).is_integer() and abs(v) >= 1:
        return f'{int(v):,}'
    return f'{v:.{digits}g}'


def _pct(x):
    v = _f(x)
    return '' if v is None else f'{100 * v:.1f}%'


def _md_table(rows, cols, names=None):
    if not rows:
        return ['(none)']
    names = names or cols
    out = ['| ' + ' | '.join(names) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        out.append('| ' + ' | '.join(_fmt(r.get(c, '')) for c in cols) + ' |')
    return out


def _check(hic, step, result):
    """Stop at a failed step: a sample left out of the tracks or a pair left out of the classes changes every reading
    after it."""
    if getattr(result, 'errors', None):
        raise hic.MeasureError(f'boundary_comparison: step {step} failed ({len(result.errors)} job(s)): '
                               + '; '.join(e.splitlines()[0] for e in result.errors[:3]))
    for branch in getattr(result, 'equal_depth', []) or []:
        if branch.errors:
            raise hic.MeasureError(f'boundary_comparison: step {step} (equal depth) failed ({len(branch.errors)} '
                                   'job(s)): ' + '; '.join(e.splitlines()[0] for e in branch.errors[:3]))
    return result


def _on_grid(value, size):
    """value as the nearest whole multiple of size, half a step rounded up (as the boundary measures' inputs_at)."""
    return max(1, (2 * int(value) + int(size)) // (2 * int(size))) * int(size)


def _layer(hic, value, samples):
    shared = sorted(set.intersection(*[set(s.resolutions()) for s in samples]))
    if not shared:
        raise hic.MeasureError('boundary_comparison: the compared samples share no stored layer')
    if value in (None, 'auto'):
        return min(shared, key=lambda r: (abs(r - TARGET_BP), r)), shared
    value = int(value)
    if value not in shared:
        raise hic.MeasureError(f'boundary_comparison: resolution={value} is not stored by every compared sample; '
                               f'shared layers: {shared}')
    return value, shared


def run(hic, ds, params, folder):
    t0 = time.time()
    ref, cond = params['reference'], params['condition']
    for name, value in (('reference', ref), ('condition', cond)):
        if value not in ds.conditions:
            raise hic.MeasureError(f'boundary_comparison: {name}={value!r} is not a condition of {ds.name}; '
                                   f'conditions: {ds.conditions}')
    if ref == cond:
        raise hic.MeasureError('boundary_comparison: reference and condition are the same condition')
    for key, allowed in (('callers', ('insulation+dihmm', 'insulation')), ('tadcompare', ('pooled', 'pooled+units', 'none')),
                         ('equal_depth', ('auto', 'none'))):
        if params[key] not in allowed:
            raise hic.MeasureError(f'boundary_comparison: {key}={params[key]!r} is not one of {list(allowed)}')
    others = params['others']
    if others in ('all', None):
        others = [c for c in ds.conditions if c not in (ref, cond)]
    elif isinstance(others, str):
        others = [others]
    bad = [o for o in others if o not in ds.conditions]
    if bad:
        raise hic.MeasureError(f'boundary_comparison: others {bad} are not conditions of {ds.name}')
    candidates = [s for s in ds.samples(condition=[ref, cond] + list(others)) if s.resolutions()]
    if params.get('samples') not in (None, 'all'):
        keep = set(params['samples'])
        candidates = [s for s in candidates if s.name in keep]
    if not candidates:
        raise hic.MeasureError('boundary_comparison: no sample of the compared conditions has a map')
    res, shared = _layer(hic, params['resolution'], [s for s in candidates if s.condition in (ref, cond)])
    samples = [s for s in candidates if s.has_layer(res)]
    dropped = sorted({s.condition for s in candidates if not s.has_layer(res)} - {ref, cond})
    others = [o for o in others if any(s.condition == o for s in samples)]
    order = {c: i for i, c in enumerate([ref, cond] + list(others))}
    samples.sort(key=lambda s: (order[s.condition], s.name))
    for c in (ref, cond):
        if not any(s.condition == c for s in samples):
            raise hic.MeasureError(f'boundary_comparison: no {c} sample has a map at {res} bp')
    window = _on_grid(params['window'], res)
    draws = 1 if params['equal_depth'] == 'auto' else 0
    common = {'window': int(params['window'])}
    seconds = {}
    results = {}

    def timed(key, fn):
        t = time.time()
        out = fn()
        seconds[key] = time.time() - t
        return out

    say = lambda text: print(f'boundary_comparison: {text}', file=sys.stderr, flush=True)
    say(_plan(params, samples, res, others))
    tracks = _check(hic, 'insulation_track', timed('insulation_track', lambda: hic.measure(
        'insulation_track', ds, samples=samples, resolution=res, window=window, chroms=params['chroms'])))
    results['tracks'] = tracks
    missing = [s.name for s in samples if s.name not in tracks.tables()]
    if missing:
        raise hic.MeasureError(f'boundary_comparison: no insulation track for {", ".join(missing)}')
    chroms = []
    for r in _read(next(iter(tracks.tables().values()))):
        if r['chrom'] not in chroms:
            chroms.append(r['chrom'])
    ref_s = [s for s in samples if s.condition == ref]
    # TADCompare first, then the insulation readings, then DI-HMM and the consensus: a long call has the change
    # classes and the fixed-position and genome-wide readings on a partial query report before the slowest part runs
    tad = {}
    if params['tadcompare'] != 'none':
        for c in [cond] + list(others):
            side = ref_s + [s for s in samples if s.condition == c]
            say(f'TADCompare {c} vs {ref} ({len(side)} maps pooled by side)...')
            tad[('pooled', c)] = _check(hic, f'tadcompare_boundary_classes ({c})', timed(f'tadcompare {c}', lambda: hic.measure(
                'tadcompare_boundary_classes', ds, samples=side, resolution=res, reference_condition=ref,
                chroms=chroms, depth_draws=draws, label=_safe(f'{c}-vs-{ref}'))))
            full_t, eq_t = _tad_counts(tad[('pooled', c)])
            say(f'TADCompare {c} vs {ref} done ({seconds[f"tadcompare {c}"] / 60:.1f} min): '
                + _tad_text(eq_t if eq_t is not None else full_t) + (' (equal depth)' if eq_t is not None else ''))
    results.update({f'tadcompare {k[1]}': v for k, v in tad.items()})
    say('insulation readings at the reference set and genome-wide...')
    results['reference_set'] = _check(hic, 'reference_boundaries', timed('reference_boundaries', lambda: hic.measure(
        'reference_boundaries', ds, samples=ref_s, resolution=res, window=window, chroms=params['chroms'],
        label='reference')))
    results['depth'] = _check(hic, 'boundary_insulation_change', timed('boundary_insulation_change', lambda: hic.measure(
        'boundary_insulation_change', ds, samples=samples, tracks=tracks, boundaries=results['reference_set'],
        reference_condition=ref, depth_draws=draws, **common)))
    results['per_boundary'] = _check(hic, 'boundary_per_boundary_change', timed('boundary_per_boundary_change', lambda: hic.measure(
        'boundary_per_boundary_change', ds, samples=samples, tracks=tracks, boundaries=results['reference_set'],
        reference_condition=ref, depth_draws=draws, **common)))
    results['variance'] = _check(hic, 'insulation_variance', timed('insulation_variance', lambda: hic.measure(
        'insulation_variance', ds, samples=samples, track=tracks, depth_draws=draws)))
    results['count'] = _check(hic, 'boundary_count_change', timed('boundary_count_change', lambda: hic.measure(
        'boundary_count_change', ds, samples=samples, track=tracks, depth_draws=draws, **common)))
    rows, metrics, comparisons = _values(hic, ds, params, folder, results, samples, ref, cond, others, None)
    results['comparisons'] = comparisons
    left = (['DI-HMM calls'] if params['callers'] == 'insulation+dihmm' else []) + ['consensus counts (sharing)'] + (
        ['TADCompare per unit pair'] if params['tadcompare'] == 'pooled+units' else [])
    _write_cost(folder, seconds)
    _report(ds, params, folder, results, rows, metrics, comparisons, ref, cond, others, samples, res, shared, window,
            chroms, tad, seconds, dropped, partial=left)
    say(f'partial query report (every part but sharing) written: {folder}/REPORT.md; still to run: {", ".join(left)}')

    calls = None
    if params['callers'] == 'insulation+dihmm':
        say(f'DI-HMM on {len(samples)} maps' + (' and their equal-depth draws' if draws else '') + '...')
        calls = _check(hic, 'dihmm_domains', timed('dihmm_domains', lambda: hic.measure(
            'dihmm_domains', ds, samples=samples, resolution=res, chroms=chroms)))
        results['dihmm'] = calls
    cons_given = {'calls': calls} if calls is not None else {}
    say('consensus of shared and specific boundaries...')
    results['consensus'] = _check(hic, 'boundary_consensus_retention', timed('boundary_consensus_retention', lambda: hic.measure(
        'boundary_consensus_retention', ds, tracks=tracks, reference_condition=ref, depth_draws=draws, **common,
        **cons_given)))
    if params['tadcompare'] == 'pooled+units':
        for kind, a, b in _unit_pairs(samples, ref, [cond] + list(others)):
            tad[(kind, f'{b.name} vs {a.name}')] = _check(hic, f'tadcompare_boundary_classes ({b.name})', timed(
                f'tadcompare {b.name} vs {a.name}', lambda: hic.measure(
                    'tadcompare_boundary_classes', ds, samples=[a, b], resolution=res, chroms=chroms,
                    depth_draws=draws, label=_safe(f'{b.name}-vs-{a.name}'))))
        results.update({f'tadcompare {k[1]}': v for k, v in tad.items()})
    rows, metrics, comparisons = _values(hic, ds, params, folder, results, samples, ref, cond, others, calls,
                                         comparisons)
    seconds['total'] = time.time() - t0
    _write_cost(folder, seconds)
    answer = _report(ds, params, folder, results, rows, metrics, comparisons, ref, cond, others, samples, res, shared,
                     window, chroms, tad, seconds, dropped)
    say(f'done ({seconds["total"] / 60:.1f} min); the run log entry follows')
    return hic.QueryResult('boundary_comparison', folder, results, answer='\n'.join(answer))


def _plan(params, samples, res, others):
    """The first stderr line: what this call runs, in order, and the measured cost of each branch."""
    parts = [COST['insulation']]
    if params['tadcompare'] != 'none':
        parts.append(COST['tadcompare'] + (f', {1 + len(others)} here' if others else '')
                     + (' (plus one call per unit pair with pooled+units)' if params['tadcompare'] == 'pooled+units' else ''))
    if params['callers'] == 'insulation+dihmm':
        parts.append(COST['dihmm'])
    parts.append(COST['consensus'])
    if params['equal_depth'] == 'auto':
        parts.append(COST['draws'])
    return (f'{len(samples)} maps at {res} bp. Order: insulation tracks, TADCompare change classes, insulation readings '
            '(a partial query report with every part but sharing is written here), then DI-HMM and the consensus counts. Measured cost per '
            f'branch ({COST_BASIS}): ' + '; '.join(parts) + '. Not run in this call: ' + (_skipped(params) or 'nothing') + '.')


def _skipped(params):
    """One clause per branch this call does not compute, with how to add it ('' when every branch runs)."""
    out = []
    if params['tadcompare'] == 'none':
        out.append('TADCompare change classes, the standard reading of how boundaries change (tadcompare=none; add '
                   f'them with tadcompare=pooled: {COST["tadcompare"]})')
    if params['callers'] == 'insulation':
        out.append(f'DI-HMM, the second caller of the shared and specific counts (callers=insulation; add it with '
                   f'callers=insulation+dihmm: {COST["dihmm"]})')
    if params['equal_depth'] == 'none':
        out.append('equal-depth readings (equal_depth=none; add them with equal_depth=auto)')
    return '; '.join(out)


def _values(hic, ds, params, folder, results, samples, ref, cond, others, calls, comparisons=None):
    """values.tsv (one row per sample) and the comparisons over units. The comparisons read only the depth, variance
    and count steps, so a second pass (after DI-HMM, which adds a column) reuses them."""
    table = {s.name: {'sample': s.name, 'condition': s.condition, 'unit': s.unit, 'pair_with': s.pair_with or ''}
             for s in samples}
    for key, cols in (('depth', ('median_depth', 'held_out_median_depth', 'n_positions')),
                      ('variance', ('variance',)), ('count', ('n_boundaries', 'boundaries_per_mb'))):
        for row in results[key].values():
            if row.get('sample') in table:
                for c in cols:
                    table[row['sample']][c] = row.get(c, '')
                    if c + EQUAL in row:
                        table[row['sample']][c + EQUAL] = row[c + EQUAL]
    if calls is not None:
        for row in calls.values():
            if row.get('sample') in table:
                table[row['sample']]['dihmm_gap_boundaries'] = row.get('n_gap_boundaries', '')
    rows = list(table.values())
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with (folder / 'values.tsv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=keys, delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    metrics = [m for m in METRICS if any(_f(r.get(m[0])) is not None for r in rows)]
    if comparisons is not None:
        return rows, metrics, comparisons
    strata = None if params['strata'] in (None, 'none') else params['strata']
    comparisons = {}
    for metric, _ in metrics:
        vals = {r['sample']: _f(r.get(metric)) for r in rows if _f(r.get(metric)) is not None}
        conds = [c for c in [cond] + list(others) if any(s.condition == c and s.name in vals for s in samples)]
        try:
            comparisons[metric] = hic.compare(vals, ds, value=metric, reference=ref, conditions=conds, strata=strata,
                                              label=metric)
        except hic.MeasureError as exc:
            comparisons[metric] = str(exc).splitlines()[0]
    return rows, metrics, comparisons


def _safe(text):
    return ''.join(ch if ch.isalnum() or ch in '-_.' else '_' for ch in text)[:80]


def _unit_pairs(samples, ref, conds):
    """TADCompare map pairs for pooled+units: each registered pair (control, treated), else the maps of each compared
    condition and the reference matched by name order; and one pair of reference maps of two different units (the
    first two by name), the same-condition reading."""
    out = []
    refs = [s for s in samples if s.condition == ref]
    by_name = {s.name: s for s in samples}
    for c in conds:
        mine = [s for s in samples if s.condition == c]
        paired = [(by_name[s.pair_with], s) for s in mine if s.pair_with and s.pair_with in by_name
                  and by_name[s.pair_with].condition == ref]
        if paired:
            out += [('pair', a, b) for a, b in paired]
        else:
            out += [('unit', a, b) for a, b in zip(refs, mine)]
    within = []
    for s in refs:
        if all(s.unit != x.unit for x in within):
            within.append(s)
    if len(within) >= 2:
        out.append(('within_reference', within[0], within[1]))
    return out


METRICS = [
    ('held_out_median_depth', 'insulation depth (-log2 score, higher = stronger boundary) at the boundaries each '
                              'reference map called, read on every other map; the mean over callers [selection-free]'),
    ('held_out_median_depth' + EQUAL, 'the same on maps drawn to equal depth'),
    ('median_depth', 'insulation depth at the reference condition\'s pooled boundary set [favours the reference: its '
                     'maps made the set]'),
    ('median_depth' + EQUAL, 'the same on maps drawn to equal depth (the set called again on the drawn pooled map)'),
    ('variance', 'variance of the insulation track, all chosen chromosomes (domain-scale contrast)'),
    ('variance' + EQUAL, 'the same on maps drawn to equal depth (noise adds variance, so this is the reading to report)'),
    ('n_boundaries', 'insulation boundaries each map calls on its own track'),
    ('n_boundaries' + EQUAL, 'the same on maps drawn to equal depth (counts rise with depth)'),
]


def _prim(c, cond):
    """The primary row of a comparison for one condition (or its within-stratum row), or {}."""
    if c is None or isinstance(c, str):
        return {}
    rows = [r for r in c.rows if r.get('contrast', '').startswith(cond + ' vs')]
    prim = [r for r in rows if str(r.get('primary', '')).lower() == 'true']
    return (prim or rows or [{}])[0]


def _effect_text(c, cond):
    r = _prim(c, cond)
    if not r:
        return 'not compared' + (f' ({c})' if isinstance(c, str) else '')
    e = _fmt(r.get('effect'))
    p = r.get('p', '')
    if p in ('', None) or _f(p) is None:
        vals = _short_values(r.get('values', '') or r.get('pair_differences', ''))
        return f'effect {e} ({r.get("test", "no test")}; no p: {r.get("note", "") or "too few units"})' + (
            f'; values {vals}' if vals else '')
    return (f'effect {e} ({r.get("test")}, n {r.get("n_reference")}/{r.get("n_condition")}, p {_fmt(p)}, floor '
            f'{_fmt(r.get("p_floor"))})')


def _short_values(vals):
    """The per-unit values compare gives when it cannot test (a JSON object of lists, or a list), at 3 digits."""
    if vals in ('', None):
        return ''
    try:
        v = json.loads(vals) if isinstance(vals, str) else vals
    except ValueError:
        return str(vals)[:120]
    if isinstance(v, dict):
        return '; '.join(f'{k} ' + ', '.join(_fmt(x) for x in (xs if isinstance(xs, list) else [xs])) for k, xs in v.items())
    if isinstance(v, list):
        return ', '.join(_fmt(x) for x in v)
    return _fmt(v)


def _sign(x):
    v = _f(x)
    return None if v is None or v == 0 else (1 if v > 0 else -1)


def _cons_rows(results):
    return results['consensus'].values() if 'consensus' in results else []


def _cons_pick(rows, caller, a, b):
    for r in rows:
        if r.get('caller') == caller and r.get('condition_a') == a and r.get('condition_b') == b:
            return r, False
        if r.get('caller') == caller and r.get('condition_a') == b and r.get('condition_b') == a:
            return r, True
    return None, False


def _cons_line(r, flip, ref, cond, suffix=''):
    """(n_ref, n_cond, shared(ref matched), only_ref, only_cond) of one consensus row, oriented ref -> cond."""
    if r is None:
        return None
    g = lambda k: _f(r.get(k + suffix))
    if not flip:
        return {'n_ref': g('n_A'), 'n_cond': g('n_B'), 'shared': g('matched_A_in_B'), 'only_ref': g('only_A'),
                'only_cond': g('only_B'), 'share_ref': g('share_A_in_B'), 'share_cond': g('share_B_in_A'),
                'heldout_ref': g('only_A_heldout_minus_B_vs_matched'), 'heldout_cond': g('only_B_heldout_minus_A_vs_matched')}
    return {'n_ref': g('n_B'), 'n_cond': g('n_A'), 'shared': g('matched_A_in_B'), 'only_ref': g('only_B'),
            'only_cond': g('only_A'), 'share_ref': g('share_B_in_A'), 'share_cond': g('share_A_in_B'),
            'heldout_ref': g('only_B_heldout_minus_A_vs_matched'), 'heldout_cond': g('only_A_heldout_minus_B_vs_matched')}


# Specific counts of two conditions (ref-only against cond-only) have an order only where a two-sided exact binomial
# test of one against the other (equal odds) gives p < ORDER_ALPHA, as compartment_comparison sets switch counts
# against each other; the conventional 5 % level, as no parameter of this query sets one.
ORDER_ALPHA = 0.05


def _binom_p(a, b):
    """Two-sided exact binomial p of a against b under equal odds (1.0 for 0/0)."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def _specific_order(x):
    """('only_ref' | 'only_cond' | None, p) of one consensus line: which condition has more specific boundaries, None
    where the binomial test does not set the two counts apart."""
    if not x or x.get('only_ref') is None or x.get('only_cond') is None:
        return None, None
    a, b = int(round(x['only_ref'])), int(round(x['only_cond']))
    p = _binom_p(a, b)
    return (None if p >= ORDER_ALPHA else 'only_ref' if a > b else 'only_cond'), p


def _order_flip(x, y, name, label_x, label_y):
    """The sentence when the order of the specific counts differs between two readings of one caller, or None."""
    (sx, px), (sy, py) = _specific_order(x), _specific_order(y)
    if px is None or py is None or sx == sy:
        return None
    say = lambda s, v, p: (f'{name[s]} more ({_fmt(v["only_ref"])} / {_fmt(v["only_cond"])}, binomial p={p:.2g})' if s
                           else f'no order ({_fmt(v["only_ref"])} / {_fmt(v["only_cond"])}, binomial p={p:.2g})')
    if sx and sy:
        return (f'which condition has more specific boundaries depends on {label_x} or {label_y}: '
                f'{say(sx, x, px)} under {label_x}, {say(sy, y, py)} under {label_y}')
    return (f'the specific counts have an order under one reading and none under the other: {say(sx, x, px)} under '
            f'{label_x}, {say(sy, y, py)} under {label_y}')


def _largest(x):
    if not x or any(x[k] is None for k in ('shared', 'only_ref', 'only_cond')):
        return None
    return max(('shared', 'only_ref', 'only_cond'), key=lambda k: x[k])


def _tad_counts(result):
    """{class: (count, share)}, n_boundaries of a tadcompare result (and the same of its equal-depth branch)."""
    def read(res):
        job = next(iter(res.jobs.values()))
        path = job.tables.get('counts')
        if not path:
            return None
        out = {}
        n = None
        for r in _read(path):
            name = r.get('Type') or 'unclassified'
            out[name] = (_f(r.get('Count')), _f(r.get('share')))
            n = _f(r.get('n_boundaries'))
        return {'classes': out, 'n': n, 'notes': job.notes}
    full = read(result)
    eq = read(result.equal_depth[0]) if getattr(result, 'equal_depth', None) else None
    return full, eq


def _tad_text(t):
    if t is None:
        return 'not read'
    cl = t['classes']
    parts = [f'{k} {_pct(cl[k][1])}' for k in CLASSES if k in cl]
    parts += [f'{k} {_pct(v[1])}' for k, v in cl.items() if k not in CLASSES]
    return f'{_fmt(t["n"])} boundaries: ' + ', '.join(parts)


def _nondiff(t):
    if t is None:
        return None
    return (t['classes'].get('Non-Differential') or (None, None))[1]


def _signed(x):
    v = _f(x)
    if v is None:
        return _fmt(x)
    return ('+' if v > 0 else '') + _fmt(v)


def _reading_flip(a, b):
    """The sentence when the depth at fixed boundaries (a) and the insulation variance (b) of one contrast point
    different ways, or None. A direction is a primary row's effect with p < 0.05; with no test (too few units) the sign
    cannot be told from noise."""
    sa, sb = _sign(a.get('effect')), _sign(b.get('effect'))
    if sa is None or sb is None or sa == sb:
        return None
    pa, pb = _f(a.get('p')), _f(b.get('p'))
    da, db = pa is not None and pa < 0.05, pb is not None and pb < 0.05
    pair = f'(depth at fixed boundaries {_signed(a.get("effect"))}, variance {_signed(b.get("effect"))})'
    if da and db:
        return f'Depends on the reading: the two change in opposite directions, each apart from no change {pair}.'
    if da or db:
        return (f'A change under one reading and none under the other {pair}: only the '
                + ('depth at fixed boundaries' if da else 'variance') + ' is apart from no change (p < 0.05).')
    if pa is None and pb is None:
        return (f'Opposite signs with no test in this design {pair}: the sign of either cannot be told from noise.')
    return None


def _reading(c, cond):
    """One comparison as the part of a sentence: the effect, then its p (the design line says the test once) or the
    values when the design gives no test."""
    r = _prim(c, cond)
    if not r:
        return 'not compared' + (f' ({c})' if isinstance(c, str) else '')
    e = _signed(r.get('effect'))
    p = _f(r.get('p'))
    if p is None:
        vals = _short_values(r.get('values', '') or r.get('pair_differences', ''))
        return f'{e}, no test' + (f' ({vals})' if vals else '')
    return f'{e}, p {_fmt(p)}'


def _effect(c, cond):
    """The effect alone, for a clause that lists readings beside the main one."""
    return _signed(_prim(c, cond).get('effect')) if _prim(c, cond) else 'not compared'


def _order(x, name):
    """The consensus classes of one caller, largest first, as 'shared 1,062, mESC-only 707, cortex-only 412'."""
    keys = sorted(('shared', 'only_ref', 'only_cond'), key=lambda k: -(x.get(k) or 0))
    return ', '.join(f'{name[k]} {_fmt(x[k])}' for k in keys)


def _design_line(comparisons, rows, ref, cond):
    """Units per condition, the test the design allows and its smallest p, from the primary row of the main strength
    comparison (every comparison of this call has the same design)."""
    units = {c: len({r['unit'] for r in rows if r['condition'] == c}) for c in (ref, cond)}
    r = {}
    for key in ('held_out_median_depth', 'variance', 'n_boundaries'):
        r = _prim(comparisons.get(key), cond)
        if r:
            break
    text = f'Design: {ref} {units[ref]} and {cond} {units[cond]} units'
    if r.get('p_counts'):
        text += f' (n counts {r["p_counts"]})'
    if _f(r.get('p')) is None:
        return text + '; n <= 2 units on a side, so the comparisons give values and no test.'
    return text + f'; {r.get("test")}, smallest p {_fmt(r.get("p_floor"))}. Each p below is that test over the units.'


def _answer(results, comparisons, rows, ref, cond, tad, params, partial=False):
    """The result answer block: one part per sub-question of the domains_and_boundaries family this query answers,
    each with its main reading and numbers, the qualifiers that change what may be said (the readings disagree by sign
    or order; no cutoffs) as the sentence to carry, and the robust readings that agree in one clause; then one design
    line and one "Not run" line."""
    L = ['## For your answer', '', _design_line(comparisons, rows, ref, cond), '']
    cons = _cons_rows(results)
    # equal depth is on when the consensus has its columns (or, before the consensus has run, the comparisons do)
    eq_on = any(EQUAL in k for r in cons for k in r) if cons else any(k.endswith(EQUAL) for k in comparisons)
    tag = ' at equal depth' if eq_on else ''
    suffix = EQUAL if eq_on else ''
    name = {'shared': 'shared', 'only_ref': f'{ref}-only', 'only_cond': f'{cond}-only'}
    caller_name = {'dihmm_domains': 'DI-HMM (Dixon et al. 2012)'}
    shared_share = None

    # sharing
    L.append(f'**sharing**: shared and condition-specific boundaries (replicate consensus, insulation caller{tag})')
    ins, flip = _cons_pick(cons, 'insulation', ref, cond)
    main = _cons_line(ins, flip, ref, cond, suffix)
    full = _cons_line(ins, flip, ref, cond)
    if 'consensus' not in results:
        L.append('- Still running: the consensus counts come after '
                 + ('DI-HMM.' if params['callers'] == 'insulation+dihmm' else 'the readings below.'))
    elif not main:
        L.append('- Not read (see the consensus card).')
    else:
        shared_share = main.get('share_ref')
        L.append(f'- {ref} {_fmt(main["n_ref"])}, {cond} {_fmt(main["n_cond"])}; shared {_fmt(main["shared"])} '
                 f'({_pct(main["share_ref"])} of {ref}, {_pct(main["share_cond"])} of {cond}); {ref}-only '
                 f'{_fmt(main["only_ref"])}, {cond}-only {_fmt(main["only_cond"])}.')
        agree, depth_flip = [], set()
        if eq_on:
            for caller in sorted({r.get('caller') for r in cons}):
                rc, fc = _cons_pick(cons, caller, ref, cond)
                text = _order_flip(_cons_line(rc, fc, ref, cond, suffix), _cons_line(rc, fc, ref, cond), name,
                                   'equal depth', 'full depth')
                if text:
                    depth_flip.add(caller)
                    L.append(f'- {caller_name.get(caller, caller)}: {text}. Calls grow with depth: give both and say '
                             'that the equal-depth counts are the ones free of depth.')
        for caller in sorted({r.get('caller') for r in cons} - {'insulation'}):
            r2, f2 = _cons_pick(cons, caller, ref, cond)
            x = _cons_line(r2, f2, ref, cond, suffix)
            if not x or not _largest(x) or not _largest(main):
                continue
            who = caller_name.get(caller, caller)
            if _largest(x) != _largest(main):
                L.append(f'- The order of the classes depends on the caller: under {who}{tag} it is {_order(x, name)}; '
                         f'under insulation {_order(main, name)}. Give both callers and say that the ranking depends '
                         'on the caller.')
            else:
                agree.append(f'{who} gives the same largest class ({_order(x, name)})')
        if eq_on and full and _largest(full) and _largest(main):
            if _largest(full) != _largest(main):
                L.append(f'- Depth changes the order of the classes: at full depth {_order(full, name)}. Give the '
                         'equal-depth counts.')
            elif 'insulation' not in depth_flip:
                agree.append(f'full depth gives the same order (shared {_fmt(full["shared"])}, only '
                             f'{_fmt(full["only_ref"])} / {_fmt(full["only_cond"])})')
        held = [(ref, main.get('heldout_ref'), main.get('only_ref'), cond),
                (cond, main.get('heldout_cond'), main.get('only_cond'), ref)]
        kept = []
        for side, v, n, other in held:
            if v is None:
                continue
            if v <= 0:
                L.append(f'- {side}-only calls keep no deeper insulation dip on the replicates that did not call them '
                         f'than matched calls do ({_signed(v)}): read the {_fmt(n)} {side}-only boundaries as calls '
                         f'below {other}\'s cutoff, not as {side}-specific boundaries.')
            else:
                kept.append(f'{side}-only {_signed(v)}')
        if kept:
            agree.append('the one-type calls keep a deeper dip on the replicates that did not call them ('
                         + ', '.join(kept) + ')')
        if params['callers'] == 'insulation':
            L.append('- These are the counts of the insulation caller only (callers=insulation): a second caller can '
                     'order the classes differently.')
        if agree:
            L.append('- Agrees: ' + '; '.join(agree) + '.')
    L.append('')

    # change_type
    if params['tadcompare'] != 'none':
        main_tad = tad.get(('pooled', cond))
        full_t, eq_t = _tad_counts(main_tad) if main_tad is not None else (None, None)
        head_t = eq_t if eq_t is not None else full_t
        L.append(f'**change_type**: how each boundary changes (TADCompare classes, pooled {cond} vs pooled {ref}'
                 + (', equal depth' if eq_t is not None else '') + ')')
        L.append(f'- {_tad_text(head_t)}.')
        agree = []
        if eq_t is not None and full_t is not None:
            agree.append(f'full depth {_pct(_nondiff(full_t))} non-differential')
        unit_rows = [(k, v) for k, v in tad.items() if k[0] in ('pair', 'unit')]
        nd = [x for x in (_nondiff((lambda f, e: e if e is not None else f)(*_tad_counts(v))) for _, v in unit_rows)
              if x is not None]
        if nd:
            agree.append(f'non-differential over {len(nd)} {unit_rows[0][0]} pairs {_pct(min(nd))} to {_pct(max(nd))}')
        for k, v in [(k, v) for k, v in tad.items() if k[0] == 'within_reference']:
            f_w, e_w = _tad_counts(v)
            w = e_w if e_w is not None else f_w
            a, b = _nondiff(w), _nondiff(head_t)
            if a is not None and b is not None and a <= b:
                L.append(f'- Two {ref} maps ({k[1]}) share no more non-differential boundaries ({_pct(a)}) than {cond} '
                         f'and {ref} do ({_pct(b)}): the change classes are not distinguishable from the classing two '
                         'maps of one condition give.')
            else:
                agree.append(f'two {ref} maps {_pct(a)} non-differential')
        L.append('- A boundary kept in place can still change strength: do not compare the non-differential share'
                 + (f' ({_pct(_nondiff(head_t))})' if head_t else '') + ' with the shared share'
                 + (f' ({_pct(shared_share)})' if shared_share is not None else '') + '.')
        if agree:
            L.append('- Beside it: ' + '; '.join(agree) + '.')
        L.append('')

    # insulation_strength
    one_ref = [r for r in rows if r['condition'] == ref]
    L.append(f'**insulation_strength**: insulation at boundaries and the domain contrast genome-wide ({cond} minus {ref})')
    c_h = comparisons.get('held_out_median_depth')
    L.append(f'- At fixed boundaries (held-out insulation depth, at boundaries another {ref} map called): '
             f'{_reading(c_h, cond)}.')
    keys = ('held_out_median_depth', 'held_out_median_depth' + EQUAL, 'median_depth', 'median_depth' + EQUAL)
    signs = {k: _sign(_prim(comparisons.get(k), cond).get('effect')) for k in keys}
    others = [(k, _effect(comparisons.get(k), cond)) for k in keys[1:] if comparisons.get(k) is not None]
    label = {keys[1]: 'equal depth', keys[2]: f'the {ref} pooled set', keys[3]: f'the {ref} pooled set at equal depth'}
    if len({v for v in signs.values() if v is not None}) > 1:
        L.append('- The sign differs between readings (' + '; '.join(f'{label.get(k, "held-out")} {r}' for k, r in
                 [(keys[0], _effect(c_h, cond))] + others) + '): report the change at fixed boundaries as not robust.')
    elif others:
        L.append('- Agrees: ' + '; '.join(f'{label[k]} {r}' for k, r in others) + '.')
    if len({r['unit'] for r in one_ref}) < 2:
        L.append(f'- {ref} has one unit, so its held-out depth is read at its own calls: the change at fixed '
                 'boundaries is not selection-free here.')
    c_v = comparisons.get('variance' + EQUAL) if eq_on else comparisons.get('variance')
    L.append(f'- Genome-wide (insulation variance{tag}): {_reading(c_v, cond)}.')
    a = _sign(_prim(comparisons.get('variance'), cond).get('effect'))
    b = _sign(_prim(comparisons.get('variance' + EQUAL), cond).get('effect'))
    if eq_on and a is not None and b is not None:
        if a != b:
            L.append('- The variance changes sign between full and equal depth: the full-depth reading follows depth; '
                     'give the equal-depth one.')
        else:
            L.append(f'- Agrees: full depth {_effect(comparisons.get("variance"), cond)}.')
    flip = _reading_flip(_prim(comparisons.get('held_out_median_depth' + EQUAL) if eq_on
                               else comparisons.get('held_out_median_depth'), cond), _prim(c_v, cond))
    if flip:
        L.append(f'- {flip} The variance reads the whole track, the depth the dips at boundaries: give both and say '
                 'which one a claim about boundary strength uses.')
    L.append('')

    # per_boundary_change
    pb = results['per_boundary'].values()
    row = next((r for r in pb if r.get('condition') == cond), None)
    if row:
        q_full, q_eq = _f(row.get('n_q_at_or_below_alpha')), _f(row.get('n_q_at_or_below_alpha' + EQUAL))
        L.append(f'**per_boundary_change**: which boundaries change ({row.get("design", "")} test per boundary, BH)')
        m_eq = _f(row.get('median_effect' + EQUAL))
        L.append(f'- Median effect over the {_fmt(row.get("n_boundaries"))} fixed boundaries ({cond} minus {ref}): '
                 + (f'{_signed(m_eq)} at equal depth, ' if m_eq is not None else '')
                 + f'{_signed(row.get("median_effect"))} at full depth; up {_fmt(row.get("n_effect_positive"))}, down '
                 f'{_fmt(row.get("n_effect_negative"))}.')
        L.append(f'- Beside it, single boundaries: {_fmt(q_full)} at q <= 0.05 at full depth'
                 + (f', {_fmt(q_eq)} at equal depth' if q_eq is not None else '')
                 + '.' + (f' p counts {row["p_counts"]}.' if row.get('p_counts') else ''))
        floor = _f(row.get('p_floor'))
        needs = _f(row.get('bh_needs_at_floor'))
        if floor is not None and floor > 0.05:
            # a BH q is never below its p, so no boundary can reach q <= 0.05 when the design's floor is above it
            L.append(f'- No single boundary can reach q <= 0.05 with this design (smallest p {_fmt(floor)}): give the '
                     'counts of effects up and down, not a list.')
        elif needs is not None and needs > 1:
            # BH step-up: nothing passes unless at least ceil(floor * m / alpha) boundaries all reach the floor
            L.append(f'- 0 here is the floor of the design, not "no change": with smallest p {_fmt(floor)} over '
                     f'{_fmt(row.get("n_with_p"))} boundaries, BH passes one only where at least {_fmt(needs)} reach '
                     f'that p ({_fmt(row.get("n_at_floor"))} did). Give the effects up and down and the median effect '
                     f'({_fmt(row.get("median_effect"))}), not a list.')
        if q_eq is not None and q_full is not None and q_eq < q_full:
            L.append(f'- The list shrinks at equal depth ({_fmt(q_full)} -> {_fmt(q_eq)}): give the equal-depth list.')
        L.append('')

    # count
    c_n = comparisons.get('n_boundaries' + EQUAL) if eq_on else comparisons.get('n_boundaries')
    L.append(f'**count**: boundaries each map calls (insulation caller{tag}, {cond} minus {ref})')
    L.append(f'- {_reading(c_n, cond)}.')
    a = _sign(_prim(comparisons.get('n_boundaries'), cond).get('effect'))
    b = _sign(_prim(comparisons.get('n_boundaries' + EQUAL), cond).get('effect'))
    if eq_on and a is not None and b is not None and a != b:
        L.append('- The count changes sign between full and equal depth: counts rise with depth; give the equal-depth '
                 'one.')
    L.append('')

    skipped = _skipped(params)
    if params['tadcompare'] == 'pooled':
        skipped = '; '.join(x for x in (skipped, 'TADCompare per unit pair and for two maps of one condition '
                                        '(tadcompare=pooled+units)') if x)
    L.append(f'Not run: {skipped}. Steps already run are reused when you add one.' if skipped else 'Not run: nothing.')
    L.append('')
    return L


def _write_cost(folder, seconds):
    rows = [{'step': k, 'seconds': round(v, 1)} for k, v in seconds.items()]
    with (folder / 'cost.tsv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=['step', 'seconds'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)



def _report(ds, params, folder, results, rows, metrics, comparisons, ref, cond, others, samples, res, shared, window,
            chroms, tad, seconds, dropped, partial=None):
    """REPORT.md: the result answer block, then the tables, the run and the files; returns the block's lines. With
    `partial` (the steps still to run) it is the interim report written before DI-HMM and the consensus: every part but
    sharing is final, sharing and its tables come with the full report."""
    units = {c: sorted({s.unit for s in samples if s.condition == c}) for c in [ref, cond] + list(others)}
    L = [f'# TAD boundaries: {cond} vs {ref} ({ds.name})', '']
    if partial:
        L += [f'**Partial query report, written {time.strftime("%H:%M")} while the call ran.** Still to run: '
              f'{", ".join(partial)}; the parts below that need them say so. The full query report replaces this one when '
              'the call ends; if the call was stopped, run it again (finished steps are reused).', '']
    answer = _answer(results, comparisons, rows, ref, cond, tad, params, partial=bool(partial))
    L += answer
    run = ['## Run', '',
           f'Samples: {len(samples)}. Independent units per condition: '
           + '; '.join(f'{c} {len(u)}' for c, u in units.items() if u) + '. Registered pairs: '
           + (', '.join(f'{s.name}/{s.pair_with}' for s in samples if s.pair_with) or 'none') + '.',
           f'Layer: {res} bp (resolution={params["resolution"]!r}; shared layers {shared}). Insulation square: {window} bp '
           f'on that grid; every step reads these tracks. Chromosomes: {params["chroms"]} ({len(chroms)}). Callers: '
           f'{params["callers"]}. TADCompare: {params["tadcompare"]}. Equal depth: {params["equal_depth"]}.',
           *([results['tracks'].params['_depth_line']] if results['tracks'].params.get('_depth_line') else []),
           *([_equal_summary(results)] if _equal_summary(results) else []),
           *([f'Other conditions without a map at {res} bp are left out: {", ".join(dropped)}.'] if dropped else []),
           'Time this call took (wall, this machine; steps already run are reused): '
           + ', '.join(f'{k} {v / 60:.1f} min' for k, v in seconds.items()) + f'. Table: {folder}/cost.tsv', '']
    if partial:
        (folder / 'REPORT.md').write_text('\n'.join(L + run) + '\n')
        return answer
    L += ['## Shared and specific consensus boundaries (all callers, all condition pairs)', '',
          'Consensus = called by every replicate of a condition within the tolerance. Columns with _equal_depth are the '
          'same on maps drawn to the lowest cis contacts. Card: ' + str(results['consensus'].folder / 'CARD.md'), '']
    cols = ['caller', 'condition_a', 'condition_b', 'n_A', 'n_B', 'matched_A_in_B', 'share_A_in_B', 'share_B_in_A',
            'only_A', 'only_B', 'only_A_heldout_minus_B_vs_matched', 'only_B_heldout_minus_A_vs_matched']
    cons = _cons_rows(results)
    have = [c for c in cols if c in (cons[0] if cons else {})]
    eqc = [c + EQUAL for c in ('n_A', 'n_B', 'matched_A_in_B', 'only_A', 'only_B') if cons and c + EQUAL in cons[0]]
    L += _md_table(cons, have + eqc)
    job = next(iter(results['consensus'].jobs.values()))
    if job.tables.get('null'):
        L += ['', 'Matched share against a circular shift of the calls (null.tsv; p counts shifts, not units):', '']
        L += _md_table(_read(job.tables['null']), ['caller', 'condition', 'against', 'observed', 'null_mean', 'fold', 'p'])
    L += ['']

    if tad:
        L += ['## TADCompare classes', '',
              'Share of the returned boundary rows in each package class (a shifted boundary can give two rows).', '']
        trow = []
        for (kind, name), v in tad.items():
            f_t, e_t = _tad_counts(v)
            for depth_name, t in (('full', f_t), ('equal', e_t)):
                if t is None:
                    continue
                r = {'pair': f'{name} vs {ref}' if kind == 'pooled' else name, 'kind': kind, 'depth': depth_name,
                     'n': t['n']}
                for k in CLASSES:
                    r[k] = _pct((t['classes'].get(k) or (None, None))[1])
                trow.append(r)
            L.append(f'- {name}: card {v.folder / "CARD.md"}')
        L += [''] + _md_table(trow, ['pair', 'kind', 'depth', 'n'] + CLASSES) + ['']

    L += ['## Comparisons over independent units (condition vs reference)', '',
          'effect = condition minus reference (Hodges-Lehmann shift for rank-sum rows, mean pair difference for pairs); '
          'p_floor is the smallest p the design allows.', '']
    crow = []
    for metric, _ in metrics:
        c = comparisons.get(metric)
        if isinstance(c, str) or c is None:
            crow.append({'value': metric, 'test': c or 'not compared'})
            continue
        for r in c.rows:
            crow.append({'value': metric, 'contrast': r.get('contrast', ''), 'scope': r.get('scope', ''),
                         'test': r.get('test', ''), 'primary': 'yes' if str(r.get('primary', '')).lower() == 'true' else '',
                         'n_ref': r.get('n_reference', ''), 'n_cond': r.get('n_condition', ''),
                         'effect': r.get('effect', ''), 'p': r.get('p', ''), 'p_floor': r.get('p_floor', ''),
                         'pairs': str(r.get('pair_differences', ''))[:160]})
    L += _md_table(crow, ['value', 'contrast', 'scope', 'test', 'primary', 'n_ref', 'n_cond', 'effect', 'p', 'p_floor', 'pairs'])
    L += ['', 'What the values are:', *[f'- {m}: {s}' for m, s in metrics], '']

    L += ['## Per-boundary change at the fixed set', '']
    pb = results['per_boundary'].values()
    pcols = ['condition', 'reference', 'design', 'p_counts', 'n_boundaries', 'n_with_p', 'n_q_at_or_below_alpha',
             'p_floor', 'median_effect', 'n_effect_positive', 'n_effect_negative']
    pcols += [c + EQUAL for c in ('n_q_at_or_below_alpha', 'median_effect') if pb and c + EQUAL in pb[0]]
    L += _md_table(pb, [c for c in pcols if pb and c in pb[0]])
    pjob = next(iter(results['per_boundary'].jobs.values()))
    L += ['', f'Per boundary: {pjob.tables.get("boundaries")}', '']

    L += ['## Per sample', '', f'Per-sample values table: {folder}/values.tsv', '']
    vcols = [c for c in ['sample', 'condition', 'unit', 'held_out_median_depth', 'held_out_median_depth' + EQUAL,
                         'median_depth', 'median_depth' + EQUAL, 'variance', 'variance' + EQUAL, 'n_boundaries',
                         'n_boundaries' + EQUAL, 'dihmm_gap_boundaries'] if any(c in r for r in rows)]
    L += _md_table(rows, vcols) + ['']

    L += run
    L += ['## Facts of the steps', '']
    facts = []
    for key, res_ in results.items():
        if hasattr(res_, 'errors'):
            facts += [f'{key}: {x}' for x in res_.notes]
            for line in ('_weights_line',):
                if res_.params.get(line):
                    facts.append(f'{key}: {res_.params[line]}')
            for line in res_.params.get('_resolved', []) or []:
                facts.append(f'{key}: {line}')
    seen = []
    for x in facts:
        if x not in seen:
            seen.append(x)
    L += [f'- {x}' for x in seen[:60]] or ['- none']
    L += ['', '## Files', '']
    for key, res_ in results.items():
        if hasattr(res_, 'folder') and hasattr(res_, 'record'):
            L.append(f'- {key}: {res_.record.get("title")}: measure card {res_.folder}/CARD.md')
    for metric, c in comparisons.items():
        if not isinstance(c, str):
            L.append(f'- compare {metric}: comparison card {c.folder}/CARD.md')
    L += ['', 'Limits: the fixed set is the reference\'s pooled map (its members read high there; the held-out depth '
              'avoids that); TADCompare classes are of one pair of pooled maps; one equal-depth draw; copy-number '
              'changes are not corrected.']
    (folder / 'REPORT.md').write_text('\n'.join(L) + '\n')
    return answer


def _equal_summary(results):
    """One line for the equal-depth draw of every step, in place of one paragraph per step."""
    redone = [k for k, r in results.items() if getattr(r, 'equal_depth', None)]
    if not redone:
        return ''
    return ('Equal depth: every map drawn per chromosome (cis) to the lowest cis contacts among the compared maps (one '
            'draw, seed 0), rebalanced, and these steps redone on the drawn maps: ' + ', '.join(redone) + '; their '
            'equal-depth columns are <name>_equal_depth.')
