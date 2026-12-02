"""boundary_comparison: the verified composition (see boundary_comparison.yaml). Host-side Python only: every number
comes from a measure's recipe in its image or from hicrun.compare; this file binds them, picks the reading to report
for each section of the result answer block and writes REPORT.md: the result answer block first (also the query's run log entry), then the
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
            'dihmm_domains', ds, samples=samples, resolution=res, chroms=chroms, depth_draws=draws)))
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
    cons = _cons_rows(results)
    eq_on = any(EQUAL in k for r in cons for k in r) if cons else any(k.endswith(EQUAL) for k in comparisons)
    return hic.QueryResult('boundary_comparison', folder, results, answer='\n'.join(answer),
                           problems=flip_problems(hic.problem, comparisons, [cond] + list(others), eq_on))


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


def _recovery_lines(depth, cond, ref):
    """The per-boundary split of the depth step (recovery.tsv, main rule): how many of the reference's held-out
    boundaries the condition keeps under 1/3, 1/3 to 2/3 and at least 2/3 of the reference's dip, the first with its
    chromosome-block interval, and the first read with one rising flank (the other flank rule, same window)."""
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
        out.append(f'- Per boundary ({cond}\'s local dip as a share of {ref}\'s at the held-out boundaries'
                   + (f', {label}' if len(paths) > 1 else '') + f'): under 1/3 {_pct(f("share_not_recovered"))}'
                   + (f' [{_pct(lo)}-{_pct(hi)}]' if lo is not None and hi is not None else '')
                   + f', 1/3 to 2/3 {_pct(f("share_partly_recovered"))}, at least 2/3 {_pct(f("share_recovered"))}'
                   + (f'; with one rising flank under 1/3 {_pct(_f(high.get("share_not_recovered")))}' if high else '')
                   + '. Neither the threshold nor the flank rule is set by the data: give the split with both; whether '
                   'the condition still calls the boundaries is the sharing part.')
    return out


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


def _specific_lines(main, ref, cond):
    """The readings of what counts as a condition-specific boundary beside the counts (no consensus call of the other
    condition nearby), one line each with this call's numbers: the held-out check (one-type calls read on the
    replicates that did not select them, against matched calls) and the share of one-type calls where the other
    condition's insulation still dips at least to the lower quartile of its matched boundaries (q25)."""
    out = []
    held = [(ref, main.get('heldout_ref'), main.get('only_ref'), cond),
            (cond, main.get('heldout_cond'), main.get('only_cond'), ref)]
    if any(v is not None for _, v, _, _ in held):
        parts = [f'{side}-only {_signed(v)}' for side, v, _, _ in held if v is not None]
        out.append('- Held-out check of "specific" (one-type calls read on the replicates that did not call them, '
                   'insulation depth against matched calls; above 0 is a deeper dip there): ' + ', '.join(parts) + '.')
        for side, v, n, other in held:
            if v is not None and v <= 0:
                out.append(f'- {side}-only calls keep no deeper insulation dip on the replicates that did not call them '
                           f'than matched calls do ({_signed(v)}): read the {_fmt(n)} {side}-only boundaries as calls '
                           f'below {other}\'s cutoff, not as {side}-specific boundaries.')
    dips = [(side, other, v) for side, other, v in ((ref, cond, main.get('dip_ref')), (cond, ref, main.get('dip_cond')))
            if v is not None]
    if dips:
        out.append('- Dip in the other type ("specific" read on the other condition\'s insulation, not its calls): '
                   + '; '.join(f'{_pct(v)} of {side}-only boundaries have {other}\'s insulation depth at least the '
                               f'lower quartile of matched boundaries' for side, other, v in dips)
                   + '. A one-type call with that dip reads as a boundary the other condition did not call, not one '
                   'it lacks.')
    return out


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
    """(n_ref, n_cond, shared(ref matched), only_ref, only_cond, the shares, the held-out checks and the dip shares) of
    one consensus row, oriented ref -> cond."""
    if r is None:
        return None
    g = lambda k: _f(r.get(k + suffix))
    if not flip:
        return {'n_ref': g('n_A'), 'n_cond': g('n_B'), 'shared': g('matched_A_in_B'), 'only_ref': g('only_A'),
                'only_cond': g('only_B'), 'share_ref': g('share_A_in_B'), 'share_cond': g('share_B_in_A'),
                'heldout_ref': g('only_A_heldout_minus_B_vs_matched'), 'heldout_cond': g('only_B_heldout_minus_A_vs_matched'),
                'dip_ref': g('only_A_above_matched_q25_in_B'), 'dip_cond': g('only_B_above_matched_q25_in_A')}
    return {'n_ref': g('n_B'), 'n_cond': g('n_A'), 'shared': g('matched_A_in_B'), 'only_ref': g('only_B'),
            'only_cond': g('only_A'), 'share_ref': g('share_B_in_A'), 'share_cond': g('share_A_in_B'),
            'heldout_ref': g('only_B_heldout_minus_A_vs_matched'), 'heldout_cond': g('only_A_heldout_minus_B_vs_matched'),
            'dip_ref': g('only_B_above_matched_q25_in_A'), 'dip_cond': g('only_A_above_matched_q25_in_B')}


# Specific counts of two conditions (ref-only against cond-only) have an order only where the consensus step's own
# evidence sets them apart: chromosome draws of its classes table (MeasureResult.evidence, the same evidence its result
# file reads); the exact binomial of the two counts is a description, as boundaries of one chromosome are not
# independent units (e.g. DI-HMM 594 / 518, binomial p=0.024, chromosome share 0.479 to 0.586, no order).


def _cons_evidence(results, r, suffix=''):
    """(apart, text) of one consensus row: on the equal-depth branch's own row for the equal-depth counts."""
    res = results.get('consensus')
    if res is None or r is None:
        return None, ''
    if suffix:
        branch = (getattr(res, 'equal_depth', None) or [None])[0]
        if branch is None:
            return None, ''
        key = ('caller', 'condition_a', 'condition_b')
        r = next((x for x in branch.values() if all(x.get(k) == r.get(k) for k in key)), None)
        if r is None:
            return None, ''
        res = branch
    return res.evidence(r)


def _specific_order(x):
    """('only_ref' | 'only_cond' | None, evidence text) of one consensus line: which condition has more specific
    boundaries, None where the step's evidence does not set the two counts apart."""
    if not x or x.get('only_ref') is None or x.get('only_cond') is None:
        return None, None
    apart, text = x.get('evidence') or (None, '')
    a, b = x['only_ref'], x['only_cond']
    return (('only_ref' if a > b else 'only_cond') if apart is True and a != b else None), text


def _order_flip(x, y, name, label_x, label_y):
    """The sentence when the order of the specific counts differs between two readings of one caller, or None."""
    (sx, px), (sy, py) = _specific_order(x), _specific_order(y)
    if px is None or py is None or sx == sy:
        return None
    say = lambda s, v, t: (f'{name[s]} more ({_fmt(v["only_ref"])} / {_fmt(v["only_cond"])}; {t})' if s
                           else f'no order ({_fmt(v["only_ref"])} / {_fmt(v["only_cond"])}; {t})')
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


# A20: the depth at fixed boundaries and the insulation variance are two ways to read insulation strength. Where they
# point different ways the Result says so and the query returns it as a problem (Problems and the run log).
FLIP_READINGS = (
    ('held_out_median_depth', 'the insulation depth at the boundaries each reference map called, read on every other '
                              'map: how deep the dips at boundaries are'),
    ('variance', 'the variance of the insulation track over the chosen chromosomes: how much the whole track varies'))
FLIP_CHOICE = 'where the track is read (the dips at fixed boundaries or the whole track)'


def _flip_kind(a, b):
    """How the depth at fixed boundaries (a) and the insulation variance (b) of one contrast point different ways:
    'opposite signs' (both apart from no change, p < 0.05), 'apart under one only', 'signs differ, no spread' (no test
    for either, too few units), or None (same sign, a zero, no test on one side only, or neither apart)."""
    sa, sb = _sign(a.get('effect')), _sign(b.get('effect'))
    if sa is None or sb is None or sa == sb:
        return None
    pa, pb = _f(a.get('p')), _f(b.get('p'))
    da, db = pa is not None and pa < 0.05, pb is not None and pb < 0.05
    if da and db:
        return 'opposite signs'
    if da or db:
        return 'apart under one only'
    if pa is None and pb is None:
        return 'signs differ, no spread'
    return None


def _flip_pair(a, b):
    p = lambda r: f'p {_fmt(r.get("p"))}' if _f(r.get('p')) is not None else 'no test'
    return (f'depth at fixed boundaries {_signed(a.get("effect"))} ({p(a)}) against variance '
            f'{_signed(b.get("effect"))} ({p(b)})')


def _reading_flip(a, b):
    """The Result sentence when the depth at fixed boundaries (a) and the insulation variance (b) of one contrast point
    different ways, or None. A direction is a primary row's effect with p < 0.05; with no test (too few units) the sign
    cannot be told from noise."""
    kind = _flip_kind(a, b)
    pair = f'(depth at fixed boundaries {_signed(a.get("effect"))}, variance {_signed(b.get("effect"))})'
    if kind == 'opposite signs':
        return f'Depends on the reading: the two change in opposite directions, each apart from no change {pair}.'
    if kind == 'apart under one only':
        da = _f(a.get('p')) is not None and _f(a.get('p')) < 0.05
        return (f'A change apart from no change under one reading only {pair}: the '
                + ('depth at fixed boundaries' if da else 'variance') + ' (p < 0.05); the other is not apart, which is '
                'not evidence of no change.')
    if kind == 'signs differ, no spread':
        return (f'Opposite signs with no test in this design {pair}: the sign of either cannot be told from noise.')
    return None


def flip_problems(problem, comparisons, conds, eq_on):
    """A20: the contrasts where the depth at fixed boundaries and the insulation variance point different ways, as one
    'depends on choice' problem (the same three cases as a fork of two readings in the core: both apart and opposite,
    apart under one only, signs with no test), or []. `comparisons` as _values gives them; `conds` the compared
    conditions; `eq_on` whether the equal-depth columns are read (the readings the Result reads)."""
    tag = EQUAL if eq_on else ''
    depth, var = comparisons.get('held_out_median_depth' + tag), comparisons.get('variance' + tag)
    found, n = {}, 0
    for c in conds:
        a, b = _prim(depth, c), _prim(var, c)
        if not a or not b:
            continue
        n += 1
        kind = _flip_kind(a, b)
        if kind:
            found.setdefault(kind, []).append((a.get('contrast') or f'{c} vs ?', a, b))
    if not found:
        return []
    (d_col, d_ans), (v_col, v_ans) = FLIP_READINGS
    head = (f'{d_col}{tag} ({d_ans}) and {v_col}{tag} ({v_ans}) are two ways to read insulation strength, differing by '
            f'{FLIP_CHOICE}')
    said = {'opposite signs': 'opposite signs, both apart from no change (p < 0.05),',
            'apart under one only': 'a change apart from no change (p < 0.05) under one of them only',
            'signs differ, no spread': 'opposite signs where this design gives no test for either (too few units), '
                                       'so it cannot tell whether either sign is beyond noise,'}
    means = {'opposite signs': f'the direction of the change in insulation strength depends on {FLIP_CHOICE}',
             'apart under one only': f'a claim of a change in insulation strength holds under one of the two readings '
                                     f'only ({FLIP_CHOICE}); not apart is not evidence of no change',
             'signs differ, no spread': f'whether the direction depends on {FLIP_CHOICE} is not known from this call'}
    kinds = [k for k in ('opposite signs', 'apart under one only', 'signs differ, no spread') if k in found]
    texts = [f'{said[k]} in {len(found[k])} of {n} contrasts ('
             + '; '.join(f'{lab}: {_flip_pair(a, b)}' for lab, a, b in found[k][:3]) + ')' for k in kinds]
    evidence = 'opposite signs' in found or 'apart under one only' in found
    where = 'every contrast: values.tsv and the compare tables of REPORT.md'
    action = ('give the reading the question asks for and say why, or both where the question does not settle it; '
              f'say which reading each claim uses ({where})' if evidence else
              'a call with units per condition (a test of each reading) settles it; until then a sign here is no '
              f'direction under either reading ({where})')
    hit = [lab for k in kinds for lab, _, _ in found[k]]
    return [problem(
        'depends on choice', 'insulation strength by reading', f'{head}: ' + '. '.join(texts) + '.',
        '; '.join(means[k] for k in kinds), action, n=len(hit), of=n, unit='contrasts', items=hit,
        measure='boundary_comparison',
        fork={'base': d_col + tag, 'reading': v_col + tag,
              'kinds': [(k, len(found[k]), n, 'contrasts') for k in kinds]})]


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


WITHIN_MAP_READINGS = (('variance', 'insulation variance'), ('depth', 'held-out boundary depth'))


def _within_map(results, ref, cond):
    """[text] of the orders of ref against cond that the measures give from the chromosomes of one map a condition
    (their main reading's order line, within-map: hicrun pairs each map's per-chromosome values; a block interval, not
    a test over biological units)."""
    out = []
    for key, what in WITHIN_MAP_READINGS:
        for item in getattr(results.get(key), 'readings', None) or []:
            if item.get('role') != 'main' or not item.get('within_map'):
                continue
            for _, x, y, o, apart, text in item.get('order') or []:
                if {x, y} != {ref, cond}:
                    continue
                if apart is True and o:
                    out.append(f'{what} {cond} {"above" if (x == cond) == (o > 0) else "below"} {ref} ({text})')
                else:
                    out.append(f'{what} {cond} against {ref}: no direction over chromosomes ({text})')
    return out


def _design_line(comparisons, rows, ref, cond, results=None):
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
        text += '; n <= 2 units on a side, so the comparisons give values and no test over units.'
        within = _within_map(results or {}, ref, cond) if max(units.values()) == 1 else []
        if within:
            text += (' One map a condition, so the chromosomes of each map are paired (within-map: chromosomes of one '
                     'map paired, not biological replicates): ' + '; '.join(within) + '. This shows whether the '
                     'difference between these two maps runs through the genome, not whether another sample of the '
                     'condition would show it.')
        return text
    return text + f'; {r.get("test")}, smallest p {_fmt(r.get("p_floor"))}. Each p below is that test over the units.'


def _answer(results, comparisons, rows, ref, cond, tad, params, partial=False):
    """The result answer block: one part per section (the keys of readings_by_section in the definition),
    each with its main reading and numbers, the qualifiers that change what may be said (the readings disagree by sign
    or order; no cutoffs) as the sentence to carry, and the robust readings that agree in one clause; then one design
    line and one "Not run" line."""
    L = ['## For your answer', '', _design_line(comparisons, rows, ref, cond, results), '']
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
        # what counts as specific is a decision point read side by side (no matching call, the held-out dip, the dip
        # in the other type): each reading on its own line with this call's numbers, right after the counts it reads
        L += _specific_lines(main, ref, cond)
        agree, depth_flip = [], set()
        if eq_on:
            for caller in sorted({r.get('caller') for r in cons}):
                rc, fc = _cons_pick(cons, caller, ref, cond)
                text = _order_flip({**(_cons_line(rc, fc, ref, cond, suffix) or {}),
                                    'evidence': _cons_evidence(results, rc, suffix)},
                                   {**(_cons_line(rc, fc, ref, cond) or {}), 'evidence': _cons_evidence(results, rc)},
                                   name, 'equal depth', 'full depth')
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
    L += _recovery_lines(results['depth'], cond, ref)
    keys = ('held_out_median_depth', 'held_out_median_depth' + EQUAL, 'median_depth', 'median_depth' + EQUAL)
    signs = {k: _sign(_prim(comparisons.get(k), cond).get('effect')) for k in keys}
    others = [(k, _effect(comparisons.get(k), cond)) for k in keys[1:] if comparisons.get(k) is not None]
    label = {keys[1]: 'equal depth', keys[2]: f'the {ref} pooled set', keys[3]: f'the {ref} pooled set at equal depth'}
    if len({v for v in signs.values() if v is not None}) > 1:
        L.append('- The sign differs between readings (' + '; '.join(f'{label.get(k, "held-out")} {r}' for k, r in
                 [(keys[0], _effect(c_h, cond))] + others) + f'): the sign of the change at fixed boundaries moves with the boundary set and the depth it is read '
                 f'at (the held-out set is selection-free, the {ref} pooled set was selected on the {ref} maps); say '
                 'which reading each claim uses.')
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
        L.append(f'- {flip} The variance reads the whole track, the depth the dips at boundaries: give the one the '
                 'question asks for and say why, or both where it does not settle it; say which one a claim about '
                 'boundary strength uses (Problems: insulation strength by reading).')
    L.append('')

    # per_boundary_change
    pb = results['per_boundary'].values()
    row = next((r for r in pb if r.get('condition') == cond), None)
    if row:
        q_full, q_eq = _f(row.get('n_q_at_or_below_alpha')), _f(row.get('n_q_at_or_below_alpha' + EQUAL))
        m_eq = _f(row.get('median_effect' + EQUAL))
        L.append(f'**per_boundary_change** ({row.get("design", "")} test per boundary, BH)')
        L.append(f'- Median effect over the {_fmt(row.get("n_boundaries"))} fixed boundaries ({cond} minus {ref}): '
                 + (f'{_signed(m_eq)} at equal depth, ' if m_eq is not None else '')
                 + f'{_signed(row.get("median_effect"))} at full depth; up {_fmt(row.get("n_effect_positive"))}, down '
                 f'{_fmt(row.get("n_effect_negative"))}; single boundaries at q <= 0.05: '
                 + (f'none tested ({_fmt(row.get("n_with_p")) or "0"} with a p)' if q_full is None and q_eq is None else
                    f'{_fmt(q_full) or "none tested"} at full depth' + (f', {_fmt(q_eq)} at equal depth' if q_eq is not None else ''))
                 + '.')
        floor, needs = _f(row.get('p_floor')), _f(row.get('bh_needs_at_floor'))
        if floor is not None and floor > 0.05:
            # a BH q is never below its p, so no boundary can reach q <= 0.05 when the design's floor is above it
            L.append(f'- No single boundary can reach q <= 0.05 with this design (smallest p {_fmt(floor)}): give the '
                     'effects up and down, not a list.')
        elif needs is not None and needs > 1:
            # BH step-up: nothing passes unless at least ceil(floor * m / alpha) boundaries all reach the floor
            L.append(f'- 0 is the design\'s floor, not "no change": BH passes one only where at least {_fmt(needs)} of '
                     f'{_fmt(row.get("n_with_p"))} boundaries reach the smallest p {_fmt(floor)} ({_fmt(row.get("n_at_floor"))} '
                     'did): give the effects up and down, not a list.')
        L.append('')

    # count
    c_n = comparisons.get('n_boundaries' + EQUAL) if eq_on else comparisons.get('n_boundaries')
    a = _sign(_prim(comparisons.get('n_boundaries'), cond).get('effect'))
    b = _sign(_prim(comparisons.get('n_boundaries' + EQUAL), cond).get('effect'))
    turns = eq_on and a is not None and b is not None and a != b
    L.append(f'**count** (insulation caller{tag}, {cond} minus {ref})')
    L.append(f'- {_reading(c_n, cond)}' + ('; the sign turns between full and equal depth (counts rise with depth): '
                                            'give the equal-depth one' if turns else '') + _domains(results['count'], cond, ref, eq_on) + '.')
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
            'only_A', 'only_B', 'only_A_none', 'only_B_none', 'share_A_lacking_consensus_in_B',
            'share_A_lacking_any_call_in_B', 'share_A_lacking_in_B_per_replicate', 'share_B_lacking_consensus_in_A',
            'share_B_lacking_any_call_in_A', 'share_B_lacking_in_A_per_replicate', 'only_A_heldout_minus_B_vs_matched',
            'only_B_heldout_minus_A_vs_matched']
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
