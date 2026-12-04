"""boundary_comparison: the verified composition (see boundary_comparison.yaml). Host-side Python only: every number
comes from a measure's recipe in its image or from hicrun.compare; this file binds them and gives the page as records
(hicrun.page): one section per part (readings_by_section), the readings of one thing declared as forks; the tables are
the report's detail."""
import csv
import json
import math
import sys
import time
from hicrun import page as hicpage

EQUAL = '_equal_depth'
TARGET_BP = 40000          # resolution auto: the shared layer nearest 40 kb (Dixon et al. 2012), finer on a tie
CLASSES = ['Non-Differential', 'Shifted', 'Merge', 'Split', 'Strength Change', 'Complex']
# measured cost per branch (cold, every step run for the first time): 14 maps at 50 kb, 2 conditions, 32 cores
# (a measured cost run); a second call reuses every finished step (0.5 min on the same maps)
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
        reference_condition=ref, depth_draws=draws, split_at=params['split_at'], **common)))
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
            'dihmm_domains', ds, samples=samples, resolution=res, chroms=chroms, depth_draws=draws)))
        results['dihmm'] = calls
    cons_given = {'calls': calls} if calls is not None else {}
    say('consensus of shared and specific boundaries...')
    results['consensus'] = _check(hic, 'boundary_consensus_retention', timed('boundary_consensus_retention', lambda: hic.measure(
        'boundary_consensus_retention', ds, tracks=tracks, reference_condition=ref, depth_draws=draws,
        split_at=params['split_at'], **common, **cons_given)))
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
    detail = _report(ds, params, folder, results, rows, metrics, comparisons, ref, cond, others, samples, res, shared,
                     window, chroms, tad, seconds, dropped)
    say(f'done ({seconds["total"] / 60:.1f} min); the run log entry follows')
    readings, forks, gates = _records(results, comparisons, rows, ref, cond, tad, params)
    return hic.QueryResult('boundary_comparison', folder, results, gates=gates, readings=readings, forks=forks,
                           design=_design_line(comparisons, rows, ref, cond),
                           subject=f'{cond} vs {ref} ({ds.name}), {res // 1000 if res % 1000 == 0 else res}'
                                   + (' kb' if res % 1000 == 0 else ' bp') + f', window {window}',
                           detail=detail)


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


def _domains(count, cond, ref, eq_on):
    """'; median domain size ...' from the count step's per-sample values (spans between consecutive calls)."""
    col = 'median_domain_kb' + (EQUAL if eq_on else '')
    try:
        rows = count.values()
    except Exception:
        return ''
    by = {}
    for r in rows:
        v = _f(r.get(col)) if col in r else _f(r.get('median_domain_kb'))
        if v is not None and r.get('condition') in (cond, ref):
            by.setdefault(r['condition'], []).append(v)
    if len(by) < 2:
        return ''
    return (f'; median domain (span between consecutive calls) {ref} {sum(by[ref]) / len(by[ref]):.0f} kb, '
            f'{cond} {sum(by[cond]) / len(by[cond]):.0f} kb')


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
    ('variance' + EQUAL, 'the same on maps drawn to equal depth (noise adds variance, so the full-depth variance moves with depth)'),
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


def _split_text(params):
    """The split_at cuts as written ('1/3', '2/3')."""
    low, _, high = str(params.get('split_at') or '1/3,2/3').partition(',')
    return low.strip(), high.strip()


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
    """One consensus row oriented ref -> cond (the recipe's A and B are its condition_a and condition_b; flip when
    condition_a is cond): the counts, shared (the reference's boundaries matched in the condition), the not-evaluable
    counts, the split of each side's specific boundaries by the other side's dip (lost, weakened, kept, not readable)
    and its replicate floors."""
    if r is None:
        return None
    g = lambda k: _f(r.get(k + suffix))
    x, y = ('B', 'A') if flip else ('A', 'B')
    out = {'n_ref': g(f'n_{x}'), 'n_cond': g(f'n_{y}'), 'shared': g(f'matched_{x}_in_{y}'), 'only_ref': g(f'only_{x}'),
           'only_cond': g(f'only_{y}'), 'share_ref': g(f'share_{x}_in_{y}'), 'share_cond': g(f'share_{y}_in_{x}'),
           'ne_ref': g(f'not_evaluable_{x}_in_{y}'), 'ne_cond': g(f'not_evaluable_{y}_in_{x}')}
    for side, s, t in (('ref', x, y), ('cond', y, x)):
        for k in ('lost', 'weakened', 'kept', 'unreadable'):
            out[f'{k}_{side}'] = g(f'only_{s}_{k}_in_{t}')
        out[f'floor_matched_{side}'] = g(f'matched_{s}_lost_in_{t}_share')
        out[f'floor_held_{side}'] = g(f'only_{s}_lost_in_{t}_held_out')
    return out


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


# A20: the depth at fixed boundaries and the insulation variance are two ways to read insulation strength: the page
# declares them as a fork, which opens where their test's directions differ.
FLIP_CHOICE = 'where the track is read (the dips at fixed boundaries or the whole track)'


def _effect(c, cond):
    """The effect alone, for a clause that lists readings beside the main one."""
    return _signed(_prim(c, cond).get('effect')) if _prim(c, cond) else 'not compared'


def _design_line(comparisons, rows, ref, cond):
    """Units per condition, the test the design allows and its smallest p, from the primary row of the main strength
    comparison (every comparison of this call has the same design)."""
    units = {c: len({r['unit'] for r in rows if r['condition'] == c}) for c in (ref, cond)}
    r = {}
    for key in ('held_out_median_depth', 'variance', 'n_boundaries'):
        r = _prim(comparisons.get(key), cond)
        if r:
            break
    text = f'{ref} {units[ref]} and {cond} {units[cond]} units'
    if r.get('p_counts'):
        text += f' (n counts {r["p_counts"]})'
    if _f(r.get('p')) is None:
        return text + '; one unit a side (two label assignments or fewer), so the comparisons give values and no test over units'
    return text + f'; {r.get("test")}, smallest p {_fmt(r.get("p_floor"))}; each p is that test over the units'


def _share_basis(r, flip, ref, cond, suffix='', name='only_A_share', what='specific'):
    """(basis text, conclusion) of the specific counts of one consensus row: the share of the specific boundaries that
    are the reference's, with its chromosome-block interval (the recipe's only_A_share columns; name: only_A_lost_share
    for those lost in the other condition), and which condition has more where that interval leaves out one half ('' where
    it holds it, or without one)."""
    if r is None:
        return '', ''
    g = lambda k: _f(r.get(f'{name}{k}{suffix}'))
    share, lo, hi, n = g(''), g('_block_low'), g('_block_high'), g('_blocks')
    if share is None:
        return '', ''
    if flip:      # only_A is the condition's: the reference's share is one minus it
        share, lo, hi = 1 - share, (1 - hi if hi is not None else None), (1 - lo if lo is not None else None)
    if lo is None or hi is None:
        return f'{ref}-only share of the {what} {_pct(share)} (no block interval: fewer than 3 chromosomes)', ''
    said = f'{ref}-only more' if lo > 0.5 else f'{cond}-only more' if hi < 0.5 else ''
    return (f'{ref}-only share of the {what} {_pct(share)} (chromosome blocks {_pct(lo)} to {_pct(hi)}, '
            f'{_fmt(n)} chromosomes, within one call of each condition)'), said


def _lost_value(x, ref, cond, cuts):
    """The specific counts split by the other condition's dip, in the specific count's unit: three counts that add up
    to it (with the not readable apart)."""
    low, high = cuts
    def side(own, other, k):
        return (f'of {_fmt(x["only_" + k])} {own}-only, {other}\'s dip there under {low} of {own}\'s at '
                f'{_fmt(x["lost_" + k])}, {low} to {high} at {_fmt(x["weakened_" + k])}, at least {high} at '
                f'{_fmt(x["kept_" + k])}' + (f' ({_fmt(x["unreadable_" + k])} not readable)'
                                              if x['unreadable_' + k] else ''))
    return f'{side(ref, cond, "ref")}; {side(cond, ref, "cond")}'


def _lost_floor(x, ref, cond):
    """The replicate floor of the lost counts: the matched boundaries' share under the low cut and one replicate's
    one-type calls read on the same condition's other replicates."""
    parts = []
    for side, own in (('ref', ref), ('cond', cond)):
        m, h = x.get('floor_matched_' + side), x.get('floor_held_' + side)
        if m is not None or h is not None:
            parts.append(f'{own}: matched {_pct(m)}' + (f', one replicate\'s one-type calls on its other replicates '
                                                        f'{_pct(h)}' if h is not None else ''))
    return ('floor under the low cut where nothing was lost (' + '; '.join(parts) + '); the one-type positions were '
            'selected by both conditions\' calls') if parts else ''


def _counts_value(x, ref, cond):
    return (f'{ref} {_fmt(x["n_ref"])}, {cond} {_fmt(x["n_cond"])}; shared {_fmt(x["shared"])} '
            f'({_pct(x["share_ref"])} of {ref}, {_pct(x["share_cond"])} of {cond}); {ref}-only {_fmt(x["only_ref"])}, '
            f'{cond}-only {_fmt(x["only_cond"])}')


def _p_text(c, cond):
    """The basis of one comparison: its test's p, or 'no test' with the per-unit values."""
    r = _prim(c, cond)
    if not r:
        return ''
    p = _f(r.get('p'))
    if p is None:
        vals = _short_values(r.get('values', '') or r.get('pair_differences', ''))
        return 'no test' + (f' ({vals})' if vals else '')
    return f'p {_fmt(p)}'


def _direction(c, cond):
    """'up' / 'down' where the comparison's test sets the effect apart from 0 (p < 0.05), else ''."""
    r = _prim(c, cond)
    e, p = _f(r.get('effect')), _f(r.get('p'))
    if e is None or p is None or p >= 0.05 or e == 0:
        return ''
    return 'up' if e > 0 else 'down'


def _records(results, comparisons, rows, ref, cond, tad, params):
    """(readings, forks, gates, design): one section per part of the comparison (the keys of readings_by_section in
    the definition), each reading with its numbers and what it rests on; where two readings of one thing are declared
    (two callers, two depths, the dips at fixed boundaries or the whole track) a fork, which the page opens when their
    conclusions differ. A reading whose sign differs from the main one says so in its third column."""
    R, F, G = [], [], []
    cons = _cons_rows(results)
    # equal depth is on when the consensus has its columns (or, before the consensus has run, the comparisons do)
    eq_on = any(EQUAL in k for r in cons for k in r) if cons else any(k.endswith(EQUAL) for k in comparisons)
    tag = ', equal depth' if eq_on else ''
    suffix = EQUAL if eq_on else ''
    caller_name = {'dihmm_domains': 'DI-HMM (Dixon et al. 2012)'}

    def add(sec, label, value, basis='', key=None, conclusion='', note='', table=''):
        R.append(hicpage.reading(label, value, basis, section=sec, key=key, conclusion=conclusion, note=note,
                                 table=table))
        return R[-1]['key']

    # sharing
    sec = 'sharing (replicate consensus: boundaries every replicate of a condition calls)'
    ins, flip = _cons_pick(cons, 'insulation', ref, cond)
    main = _cons_line(ins, flip, ref, cond, suffix)
    shared_share = None
    if main:
        shared_share = main.get('share_ref')
        basis, said = _share_basis(ins, flip, ref, cond, suffix)
        k_main = add(sec, f'shared and specific, insulation{tag}', _counts_value(main, ref, cond), basis,
                     key='sharing:insulation', conclusion=said, table='pairs.tsv of boundary_consensus_retention')
        if eq_on:
            full = _cons_line(ins, flip, ref, cond)
            basis, said = _share_basis(ins, flip, ref, cond)
            k_full = add(sec, 'shared and specific, insulation, full depth', _counts_value(full, ref, cond), basis,
                         key='sharing:insulation full', conclusion=said)
            F.append(hicpage.fork('which condition has more specific boundaries, by depth', [k_main, k_full],
                                  choose_by='calls grow with depth: the equal-depth counts are the ones free of it'))
        by_caller = [k_main]
        for caller in sorted({r.get('caller') for r in cons} - {'insulation'}):
            r2, f2 = _cons_pick(cons, caller, ref, cond)
            x = _cons_line(r2, f2, ref, cond, suffix)
            if not x:
                continue
            basis, said = _share_basis(r2, f2, ref, cond, suffix)
            k2 = add(sec, f'shared and specific, {caller_name.get(caller, caller)}{tag}', _counts_value(x, ref, cond),
                     basis, key=f'sharing:{caller}', conclusion=said)
            by_caller.append(k2)
        if len(by_caller) > 1:
            F.append(hicpage.fork('which condition has more specific boundaries, by caller', by_caller,
                                  choose_by='callers read boundaries differently (insulation minima, or DI-HMM '
                                            'domain starts): give the counts with the caller'))
        if main.get('lost_ref') is not None:
            basis, said = _share_basis(ins, flip, ref, cond, suffix, 'only_A_lost_share', 'lost')
            k_lost = add(sec, f'specific and lost in the other, insulation{tag}',
                         _lost_value(main, ref, cond, _split_text(params)),
                         '; '.join(t for t in (basis, _lost_floor(main, ref, cond)) if t), key='sharing:insulation lost',
                         conclusion=said)
            F.append(hicpage.fork('which condition has more specific boundaries, by what counts as specific',
                                  [k_main, k_lost],
                                  choose_by='a boundary the other condition does not call can still dip there: '
                                            'specific by calls, or lost where the other\'s dip is under the low cut'))

    # change_type
    if params['tadcompare'] != 'none':
        main_tad = tad.get(('pooled', cond))
        full_t, eq_t = _tad_counts(main_tad) if main_tad is not None else (None, None)
        head_t = eq_t if eq_t is not None else full_t
        sec = f'change_type (TADCompare classes, pooled {cond} vs pooled {ref})'
        add(sec, 'change classes' + (', equal depth' if eq_t is not None else ''), _tad_text(head_t),
            note='A boundary kept in place can still change strength: the non-differential share is not the shared '
                 'share' + (f' ({_pct(shared_share)})' if shared_share is not None else '') + '.')
        if eq_t is not None and full_t is not None:
            add(sec, 'non-differential, full depth', _pct(_nondiff(full_t)))
        unit_rows = [(k, v) for k, v in tad.items() if k[0] in ('pair', 'unit')]
        nd = [x for x in (_nondiff((lambda f, e: e if e is not None else f)(*_tad_counts(v))) for _, v in unit_rows)
              if x is not None]
        if nd:
            add(sec, f'non-differential over {len(nd)} {unit_rows[0][0]} pairs', f'{_pct(min(nd))} to {_pct(max(nd))}')
        for k, v in [(k, v) for k, v in tad.items() if k[0] == 'within_reference']:
            f_w, e_w = _tad_counts(v)
            w = e_w if e_w is not None else f_w
            a, b = _nondiff(w), _nondiff(head_t)
            add(sec, f'two {ref} maps ({k[1]}), non-differential', _pct(a), f'{cond} vs {ref} {_pct(b)}')
            if a is not None and b is not None and a <= b:
                G.append(hicpage.gate(
                    'validity', 'change classes', f'two {ref} maps ({k[1]}) share no more non-differential boundaries '
                    f'({_pct(a)}) than {cond} and {ref} do ({_pct(b)})',
                    'the change classes are not distinguishable from the classing two maps of one condition give',
                    'say the change classes do not exceed what two maps of one condition give; read sharing and '
                    'insulation_strength for the change', measure='tadcompare_boundary_classes'))

    # insulation_strength
    sec = f'insulation_strength ({cond} minus {ref})'
    one_ref = len({r['unit'] for r in rows if r['condition'] == ref}) < 2
    keys = ('held_out_median_depth' + suffix, 'held_out_median_depth' if eq_on else None,
            'median_depth' + suffix, 'median_depth' if eq_on else None)
    labels = {keys[0]: f'depth at fixed boundaries (held out{tag})', keys[1]: 'depth at fixed boundaries (held out, '
              'full depth)', keys[2]: f'depth at the {ref} pooled set{tag}', keys[3]: f'depth at the {ref} pooled set, '
              'full depth'}
    base = _sign(_prim(comparisons.get(keys[0]), cond).get('effect'))
    depth_keys = []
    for k in [x for x in keys if x]:
        c = comparisons.get(k)
        if c is None:
            continue
        s = _sign(_prim(c, cond).get('effect'))
        fact = (f'opposite sign to {labels[keys[0]]}' if k != keys[0] and s is not None and base is not None
                and s != base else '')
        extra = (f'not selection-free: {ref} has one unit, read at its own calls'
                 if k == keys[0] and one_ref else '')
        depth_keys.append(add(sec, labels[k], _effect(c, cond), '; '.join(x for x in (_p_text(c, cond), fact, extra) if x),
                              key=f'strength:{k}', conclusion=_direction(c, cond)))
    if len(depth_keys) > 1:
        F.append(hicpage.fork('depth at fixed boundaries, by boundary set and depth', depth_keys,
                              choose_by=f'the held-out set is selection-free, the {ref} pooled set was selected on the '
                                        f'{ref} maps; calls and dips grow with depth'))
    for label, value in _recovery_rows(results['depth'], cond, ref):
        add(sec, label, value, 'the threshold and the flank rule are not set by the data: give the split with both')
    c_v = comparisons.get('variance' + suffix)
    var_keys = []
    if c_v is not None:
        var_keys.append(add(sec, f'insulation variance{tag}', _effect(c_v, cond), _p_text(c_v, cond),
                            key='strength:variance', conclusion=_direction(c_v, cond)))
        if eq_on and comparisons.get('variance') is not None:
            c_f = comparisons['variance']
            a, b = _sign(_prim(c_v, cond).get('effect')), _sign(_prim(c_f, cond).get('effect'))
            var_keys.append(add(sec, 'insulation variance, full depth', _effect(c_f, cond),
                                '; '.join(x for x in (_p_text(c_f, cond), 'opposite sign to the equal-depth variance'
                                                      if a is not None and b is not None and a != b else '') if x),
                                key='strength:variance full', conclusion=_direction(c_f, cond)))
            F.append(hicpage.fork('insulation variance, by depth', var_keys,
                                  choose_by='the full-depth variance follows depth'))
    if depth_keys and var_keys:
        F.append(hicpage.fork(f'insulation strength, by {FLIP_CHOICE}', [depth_keys[0], var_keys[0]],
                              choose_by='the variance reads the whole track, the depth the dips at boundaries: give '
                                        'the one the question asks for and say why, or both where it does not settle '
                                        'it'))

    # per_boundary_change (the design's floor is the step's own gate: boundary_per_boundary_change)
    row = next((r for r in results['per_boundary'].values() if r.get('condition') == cond), None)
    if row:
        sec = f'per_boundary_change ({row.get("design", "")} test per boundary, BH)'
        m_eq = _f(row.get('median_effect' + EQUAL))
        add(sec, f'median effect over the {_fmt(row.get("n_boundaries"))} fixed boundaries',
            (f'{_signed(m_eq)} at equal depth, ' if m_eq is not None else '') + f'{_signed(row.get("median_effect"))} '
            f'at full depth', f'up {_fmt(row.get("n_effect_positive"))}, down {_fmt(row.get("n_effect_negative"))}')
        q_full, q_eq = _f(row.get('n_q_at_or_below_alpha')), _f(row.get('n_q_at_or_below_alpha' + EQUAL))
        add(sec, 'single boundaries at q <= 0.05',
            f'none tested ({_fmt(row.get("n_with_p")) or "0"} with a p)' if q_full is None and q_eq is None else
            f'{_fmt(q_full) or "none tested"} at full depth' + (f', {_fmt(q_eq)} at equal depth' if q_eq is not None
                                                                else ''))

    # count
    sec = f'count (insulation caller, {cond} minus {ref})'
    c_n = comparisons.get('n_boundaries' + suffix)
    if c_n is not None:
        k_n = add(sec, f'boundaries called{tag}', _effect(c_n, cond), _p_text(c_n, cond),
                  key='count:main', conclusion=_direction(c_n, cond),
                  note=_domains(results['count'], cond, ref, eq_on).removeprefix('; '))
        if eq_on and comparisons.get('n_boundaries') is not None:
            c_f = comparisons['n_boundaries']
            a, b = _sign(_prim(c_n, cond).get('effect')), _sign(_prim(c_f, cond).get('effect'))
            k_f = add(sec, 'boundaries called, full depth', _effect(c_f, cond),
                      '; '.join(x for x in (_p_text(c_f, cond), 'opposite sign to the equal-depth count'
                                            if a is not None and b is not None and a != b else '') if x),
                      key='count:full', conclusion=_direction(c_f, cond))
            F.append(hicpage.fork('boundary count, by depth', [k_n, k_f],
                                  choose_by='counts rise with depth: the equal-depth count is the one free of it'))
    return R, F, G


def _recovery_rows(depth, cond, ref):
    """[(label, value)] of the per-boundary split of the depth step (recovery.tsv, main rule): how many of the
    reference's held-out boundaries the condition keeps under 1/3, 1/3 to 2/3 and at least 2/3 of the reference's dip,
    the first with its chromosome-block interval, and the first read with one rising flank."""
    try:
        paths = depth.tables('recovery')
    except Exception:
        return []
    out = []
    for label, path in paths.items():
        with open(path) as handle:
            rows = [x for x in csv.DictReader(handle, delimiter='\t') if x.get('condition') == cond]
        r = next((x for x in rows if x.get('role') == 'main'), None)
        if not r:
            continue
        f = lambda k: _f(r.get(k))
        lo, hi = f('share_not_recovered_block_low'), f('share_not_recovered_block_high')
        high = next((x for x in rows if x.get('flank_rule') == 'higher' and x.get('rule') == r.get('rule')
                     and x.get('window_bp') == r.get('window_bp')), None)
        out.append((f'{cond}\'s dip as a share of {ref}\'s, per held-out boundary' + (f' ({label})' if len(paths) > 1
                                                                                         else ''),
                    f'under 1/3 {_pct(f("share_not_recovered"))}'
                    + (f' [{_pct(lo)}-{_pct(hi)}]' if lo is not None and hi is not None else '')
                    + f', 1/3 to 2/3 {_pct(f("share_partly_recovered"))}, at least 2/3 {_pct(f("share_recovered"))}'
                    + (f'; with one rising flank under 1/3 {_pct(_f(high.get("share_not_recovered")))}' if high else '')))
    return out


def _write_cost(folder, seconds):
    rows = [{'step': k, 'seconds': round(v, 1)} for k, v in seconds.items()]
    with (folder / 'cost.tsv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=['step', 'seconds'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)



def _report(ds, params, folder, results, rows, metrics, comparisons, ref, cond, others, samples, res, shared, window,
            chroms, tad, seconds, dropped, partial=None):
    """The report's detail: the tables, the run and the files (Markdown). With `partial` (the steps still to run) it
    writes the interim REPORT.md itself, before DI-HMM and the consensus: the readings so far, then the run."""
    units = {c: sorted({s.unit for s in samples if s.condition == c}) for c in [ref, cond] + list(others)}
    L = []
    if partial:
        R, _, _ = _records(results, comparisons, rows, ref, cond, tad, params)
        L += [f'# TAD boundaries: {cond} vs {ref} ({ds.name})', '',
              f'**Partial query report, written {time.strftime("%H:%M")} while the call ran.** Still to run: '
              f'{", ".join(partial)}; sharing comes with them. The full query report replaces this one when the call '
              'ends; if the call was stopped, run it again (finished steps are reused).', '',
              _design_line(comparisons, rows, ref, cond) + '.', '']
        for sec in dict.fromkeys(r['section'] for r in R):
            L += [f'### {sec}'] + [f'- {r["label"]}: {r["value"]}' + (f' ({r["basis"]})' if r['basis'] else '')
                                   for r in R if r['section'] == sec] + ['']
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
        return ''
    L += ['## Shared and specific consensus boundaries (all callers, all condition pairs)', '',
          'Consensus = called by every replicate of a condition within the tolerance. Columns with _equal_depth are the '
          'same on maps drawn to the lowest cis contacts. Card: ' + str(results['consensus'].folder / 'CARD.md'), '']
    cols = ['caller', 'condition_a', 'condition_b', 'n_A', 'n_B', 'matched_A_in_B', 'share_A_in_B', 'share_B_in_A',
            'only_A', 'only_B', 'only_A_none', 'only_B_none', 'share_A_lacking_consensus_in_B',
            'share_A_lacking_any_call_in_B', 'share_A_lacking_in_B_per_replicate', 'share_B_lacking_consensus_in_A',
            'share_B_lacking_any_call_in_A', 'share_B_lacking_in_A_per_replicate', 'only_A_lost_in_B',
            'only_A_weakened_in_B', 'only_A_kept_in_B', 'only_B_lost_in_A', 'only_B_weakened_in_A', 'only_B_kept_in_A']
    cons = _cons_rows(results)
    have = [c for c in cols if c in (cons[0] if cons else {})]
    eqc = [c + EQUAL for c in ('n_A', 'n_B', 'matched_A_in_B', 'only_A', 'only_B') if cons and c + EQUAL in cons[0]]
    L += _md_table(cons, have + eqc)
    job = next(iter(results['consensus'].jobs.values()))
    settings = [dict(r, varied=k) for k in ('by_replicates', 'by_radius') if job.tables.get(k) for r in _read(job.tables[k])]
    if settings:
        L += ['', 'The same counts under the other replicate rules and radii (by_replicates.tsv, by_radius.tsv; one choice '
              'changed at a time, the other at this call\'s value; full depth; only_*_none: no call of the other '
              'condition in any replicate nearby):', '']
        L += _md_table(settings, ['caller', 'condition_a', 'condition_b', 'varied', 'min_replicates', 'tolerance_bins',
                                  'n_A', 'n_B', 'only_A', 'only_B', 'only_A_minus_only_B', 'only_A_none', 'only_B_none',
                                  'share_A_in_B', 'share_A_lacking_consensus_in_B'])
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
    skipped = _skipped(params)
    if params['tadcompare'] == 'pooled':
        skipped = '; '.join(x for x in (skipped, 'TADCompare per unit pair and for two maps of one condition '
                                        '(tadcompare=pooled+units)') if x)
    L += ['', f'Not run: {skipped}. Steps already run are reused when you add one.' if skipped else 'Not run: nothing.']
    return '\n'.join(L)


def _equal_summary(results):
    """One line for the equal-depth draw of every step, in place of one paragraph per step."""
    redone = [k for k, r in results.items() if getattr(r, 'equal_depth', None)]
    if not redone:
        return ''
    return ('Equal depth: every map drawn per chromosome (cis) to the lowest cis contacts among the compared maps (one '
            'draw, seed 0), rebalanced, and these steps redone on the drawn maps: ' + ', '.join(redone) + '; their '
            'equal-depth columns are <name>_equal_depth.')
