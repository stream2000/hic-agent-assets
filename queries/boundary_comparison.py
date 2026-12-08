"""boundary_comparison: the verified composition (see boundary_comparison.yaml). Host-side Python only: every number
comes from a measure's recipe in its image or from hicrun.compare; this file binds them and gives the page as records
(hicrun.page): one section per part (readings_by_section), the readings of one thing declared as forks; the tables are
the report's detail."""
import csv
import importlib.util
import json
import math
import re
import sys
import time
from pathlib import Path
from hicrun import page as hicpage
from hicrun import MeasureError
from hicrun.result import compared_row as _prim      # p, a test and a direction only from a primary row

# the asset set's chromosome rule (recipes/_chroms.py, plain Python): parts and names as the recipes take them
_spec = importlib.util.spec_from_file_location('hicrun_asset_chroms', Path(__file__).resolve().parents[1] / 'recipes' / '_chroms.py')
_chroms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_chroms)

EQUAL = '_equal_depth'
TARGET_BP = 40000          # resolution auto: the shared layer nearest 40 kb (Dixon et al. 2012), finer on a tie
CLASSES = ['Non-Differential', 'Shifted', 'Merge', 'Split', 'Strength Change', 'Complex']
# measured cost per branch (cold, every step run for the first time): 14 maps at 50 kb, 2 conditions, 32 cores
# (a measured cost run); a second call reuses every finished step (0.5 min on the same maps)
COST = {'insulation': 'insulation tracks 3 min, readings at the fixed set and genome-wide 8 min',
        'draws': 'the equal-depth map draws are made once, by the first step that needs them, and reused',
        'tadcompare': 'TADCompare 12 min per compared condition, full and equal depth',
        'units': ('TADCompare per map pair (pooled+units): every registered pair across the conditions (else up to three '
                  'unregistered pairs) and up to three pairs within each of the two, 3-5 min a pair at full and equal '
                  'depth on 40-50 kb maps (about 6 times that at 10 kb)'),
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
    ref, cond, base = params['reference'], params['condition'], params.get('baseline')
    ds.check_conditions('boundary_comparison', reference=ref, condition=cond, baseline=base)
    if ref == cond:
        raise hic.MeasureError('boundary_comparison: reference and condition are the same condition')
    if base in (ref, cond):
        raise hic.MeasureError(f'boundary_comparison: baseline={base!r} is the {"reference" if base == ref else "condition"}; '
                               'the baseline is a third condition the recovery is counted from (an earlier time point, a '
                               'depleted state): leave it out to read the end point as a share of the reference')
    for key, allowed in (('callers', ('insulation+dihmm', 'insulation')), ('tadcompare', ('pooled', 'pooled+units', 'none')),
                         ('equal_depth', ('auto', 'none'))):
        if params[key] not in allowed:
            raise hic.MeasureError(f'boundary_comparison: {key}={params[key]!r} is not one of {list(allowed)}')
    others = params.get('others')
    if others == 'all':
        others = [c for c in ds.conditions if c not in (ref, cond)]
    elif others in (None, '', 'none'):
        others = []
    elif isinstance(others, str):
        others = [others]
    ds.check_conditions('boundary_comparison', others=list(others))
    others = [o for o in others if o != base]          # the baseline's maps are read by the recovery split only
    keep = None if params.get('samples') in (None, 'all') else set(params['samples'])
    candidates = [s for s in ds.samples(condition=[ref, cond] + list(others)) if s.resolutions()]
    if keep is not None:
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
    base_s = []
    if base:
        base_s = [s for s in ds.samples(condition=base) if s.has_layer(res) and (keep is None or s.name in keep)]
        if not base_s:
            raise hic.MeasureError(f'boundary_comparison: baseline={base!r} has no map at {res} bp'
                                   + (' among the samples given' if keep is not None else '')
                                   + '; give one of its samples in samples=, or leave baseline out to read the end point')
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
    say(_plan(params, samples, res, others, ref, cond))
    tracks = _check(hic, 'insulation_track', timed('insulation_track', lambda: hic.measure(
        'insulation_track', ds, samples=samples + base_s, resolution=res, window=int(params['window']),
        chroms=params['chroms'])))
    results['tracks'] = tracks
    window = _track_window(tracks, params['window'])      # the square the tracks were made at, on their bin grid
    missing = [s.name for s in samples + base_s if s.name not in tracks.tables()]
    if missing:
        raise hic.MeasureError(f'boundary_comparison: no insulation track for {", ".join(missing)}')
    # the chromosomes every track covers, in one fixed order: swapping the reference leaves the steps' keys unchanged
    chroms = sorted(set.intersection(*[{r['chrom'] for r in _read(path)} for path in tracks.tables().values()]),
                    key=_chrom_key)
    ref_s = [s for s in samples if s.condition == ref]
    # TADCompare first, then the insulation readings, then DI-HMM and the consensus: a long call has the change
    # classes and the fixed-position and genome-wide readings on a partial query report before the slowest part runs
    tad = {}
    if params['tadcompare'] != 'none':
        for c in [cond] + list(others):
            side = ref_s + [s for s in samples if s.condition == c]
            say(f'TADCompare {c} vs {ref} ({len(side)} maps pooled by side)...')
            tad[('pooled', c, c, '')] = _check(hic, f'tadcompare_boundary_classes ({c})', timed(f'tadcompare {c}', lambda: hic.measure(
                'tadcompare_boundary_classes', ds, samples=side, resolution=res, reference_condition=ref,
                chroms=chroms, depth_draws=draws, label=_safe(f'{c}-vs-{ref}'))))
            full_t, eq_t = _tad_counts(tad[('pooled', c, c, '')])
            say(f'TADCompare {c} vs {ref} done ({seconds[f"tadcompare {c}"] / 60:.1f} min): '
                + _tad_text(eq_t if eq_t is not None else full_t) + (' (equal depth)' if eq_t is not None else ''))
    results.update({f'tadcompare {k[1]}': v for k, v in tad.items()})
    say('insulation readings at the reference set and genome-wide...')
    results['reference_set'] = _check(hic, 'reference_boundaries', timed('reference_boundaries', lambda: hic.measure(
        'reference_boundaries', ds, samples=ref_s, resolution=res, window=window, chroms=params['chroms'],
        label='reference')))
    # the readings at fixed positions are read at full depth (no depth_draws): the positions are fixed, so the calls'
    # growth with depth does not enter them; the count, consensus, callers and the whole-track spread are drawn
    results['depth'] = _check(hic, 'boundary_insulation_change', timed('boundary_insulation_change', lambda: hic.measure(
        'boundary_insulation_change', ds, samples=samples + base_s, tracks=tracks, boundaries=results['reference_set'],
        reference_condition=ref, split_at=params['split_at'], **({'baseline_condition': base} if base else {}),
        **common)))
    results['per_boundary'] = _check(hic, 'boundary_per_boundary_change', timed('boundary_per_boundary_change', lambda: hic.measure(
        'boundary_per_boundary_change', ds, samples=samples, tracks=tracks, boundaries=results['reference_set'],
        reference_condition=ref, **common)))
    results['variance'] = _check(hic, 'insulation_variance', timed('insulation_variance', lambda: hic.measure(
        'insulation_variance', ds, samples=samples, track=tracks, depth_draws=draws)))
    cutoff = _shared_cutoff(tracks, ref_s)
    results['count'] = _check(hic, 'boundary_count_change', timed('boundary_count_change', lambda: hic.measure(
        'boundary_count_change', ds, samples=samples, track=tracks, depth_draws=draws, shared_cutoff=cutoff,
        **common)))
    rows, metrics, comparisons = _values(hic, ds, params, folder, results, samples, ref, cond, others, None)
    results['comparisons'] = comparisons
    left = (['DI-HMM calls'] if params['callers'] == 'insulation+dihmm' else []) + ['consensus counts (sharing)'] + (
        ['TADCompare per map pair'] if params['tadcompare'] == 'pooled+units' else [])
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
        'boundary_consensus_retention', ds, samples=samples, tracks=tracks, reference_condition=ref,
        depth_draws=draws, split_at=params['split_at'], **common, **cons_given)))
    if params['tadcompare'] == 'pooled+units':
        for kind, a, b in _unit_pairs(samples, ref, cond):
            tad[(kind, f'{b.name} vs {a.name}', a.condition, b.unit)] = _check(hic, f'tadcompare_boundary_classes ({b.name})', timed(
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
                           design=_design_line(comparisons, rows, ref, cond), replaces=_replaces(rows, ref, cond),
                           subject=f'{cond} vs {ref} ({ds.name}), {res // 1000 if res % 1000 == 0 else res}'
                                   + (' kb' if res % 1000 == 0 else ' bp') + f', window {window}',
                           detail=detail)


def _chrom_key(name):
    """Numbered chromosomes in number order, then the others by name ('chr' prefix ignored)."""
    core = name[3:] if name.lower().startswith('chr') else name
    return (0, int(core), name) if core.isdigit() else (1, 0, core)


def _track_window(tracks, asked):
    """The square the insulation tracks were made at (their summary's window_bp: the asked window on the bin grid)."""
    got = {int(v) for v in (_f(r.get('window_bp')) for r in tracks.values()) if v}
    return got.pop() if len(got) == 1 else int(asked)


def _shared_cutoff(tracks, ref_s):
    """One boundary-strength cutoff for every map's count: the mean of the reference maps' own Li cutoffs (the tracks'
    summary cutoff), or None."""
    names = {s.name for s in ref_s}
    vals = [v for v in (_f(r.get('cutoff')) for r in tracks.values() if r.get('sample') in names) if v is not None]
    return sum(vals) / len(vals) if vals else None


def _plan(params, samples, res, others, ref, cond):
    """The first stderr line: what this call runs, in order, and the measured cost of each branch."""
    parts = [COST['insulation']]
    if params['tadcompare'] != 'none':
        parts.append(COST['tadcompare'] + (f', {1 + len(others)} here' if others else ''))
    if params['tadcompare'] == 'pooled+units':
        pairs = _unit_pairs(samples, ref, cond)
        n = len(pairs)
        k = sum(kind == 'pair' for kind, _, _ in pairs)
        parts.append(COST['units'] + f'; {n} pairs here ({k} registered across, '
                     f'{sum(kind in ("unit", "order") for kind, _, _ in pairs)} unregistered across, '
                     f'{sum(kind == "within" for kind, _, _ in pairs)} within), about {3 * n}-{5 * n} min')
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
    if params['tadcompare'] == 'pooled':
        out.append('TADCompare per map pair, which says how much classing two maps of one condition give, so whether '
                   f'the classes exceed it (tadcompare=pooled; add it with tadcompare=pooled+units: {COST["units"]})')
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
    for key, cols in (('depth', ('median_depth', 'held_out_median_depth', 'n_positions', 'held_out_n_selected_on_read')),
                      ('variance', ('residual_iqr', 'iqr', 'variance')),
                      ('count', ('n_boundaries_shared_cutoff', 'n_boundaries', 'evaluable_mb', 'n_minima_evaluable'))):
        for row in results[key].values():
            if row.get('sample') in table:
                for c in cols:
                    table[row['sample']][c] = row.get(c, '')
                    if c + EQUAL in row:
                        table[row['sample']][c + EQUAL] = row[c + EQUAL]
    # the count at half and double the shared cutoff (by_cutoff.tsv), at each depth: each depth checks its own three
    for suffix, by in _by_cutoff(results['count']).items():
        for sample, cuts in by.items():
            if sample in table and len(cuts) == 3:
                lo, _, hi = sorted(cuts)
                table[sample]['n_boundaries_half_cutoff' + suffix] = cuts[lo]
                table[sample]['n_boundaries_double_cutoff' + suffix] = cuts[hi]
    if calls is not None:
        for row in calls.values():
            if row.get('sample') in table:
                table[row['sample']]['dihmm_gap_boundaries'] = row.get('n_gap_boundaries', '')
    for sample, d in _dosage(results['tracks']).items():       # each map's X (Z, phased copy) dosage, a fact
        if sample in table:
            for part, (v, why) in d.items():
                table[sample][f'dosage_{part}'] = '' if v is None else v
                if v is None:
                    table[sample][f'dosage_{part}_why'] = why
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


def _by_cutoff(count):
    """{'' or EQUAL: {sample: {cutoff: count}}} of the count step's by_cutoff tables, at full depth and on the
    equal-depth branch when drawn."""
    out = {}
    branches = [('', count)] + ([(EQUAL, count.equal_depth[0])] if getattr(count, 'equal_depth', None) else [])
    for suffix, res in branches:
        for label, job in res.jobs.items():
            path = job.tables.get('by_cutoff')
            if not path:
                continue
            for r in _read(path):
                k, v = _f(r.get('shared_cutoff')), _f(r.get('n_boundaries_shared_cutoff'))
                if k is not None and v is not None:
                    out.setdefault(suffix, {}).setdefault(label, {})[k] = v
    return out


def _safe(text):
    return ''.join(ch if ch.isalnum() or ch in '-_.' else '_' for ch in text)[:80]


PAIRS = 3       # unregistered map pairs across the conditions, and pairs within each condition, with pooled+units


def _spread(pairs, n):
    """Up to n pairs, those whose maps and units are not yet used first, then the rest in order."""
    out, maps, units = [], set(), set()
    for a, b in pairs:
        if len(out) < n and not ({a.name, b.name} & maps) and not ({a.unit, b.unit} & units):
            out.append((a, b))
            maps |= {a.name, b.name}
            units |= {a.unit, b.unit}
    out += [p for p in pairs if p not in out][:n - len(out)]
    return out


def _unit_pairs(samples, ref, cond):
    """TADCompare map pairs for pooled+units, (kind, matrix 1, matrix 2), the reference map as matrix 1: every
    registered pair across the conditions (pair_with named on either side; 'pair'), the design's units, each kept;
    without one, up to PAIRS unregistered pairs across, maps of one donor or unit first ('unit'), else by name order
    ('order'), each covering another donor where it can (calibration only); and up to PAIRS pairs of maps of different
    units within each of the two conditions ('within'), disjoint where the maps allow."""
    refs = [s for s in samples if s.condition == ref]
    mine = [s for s in samples if s.condition == cond]
    seen, pairs = set(), []
    for a in refs:
        for b in mine:
            if (b.pair_with == a.name or a.pair_with == b.name) and (a.name, b.name) not in seen:
                seen.add((a.name, b.name))
                pairs.append((a, b))
    if pairs:
        out = [('pair', a, b) for a, b in pairs]
    else:
        # the same maps whichever condition is the reference: pairs ordered by their two names, not by side
        sym = lambda ps: sorted(ps, key=lambda p: sorted((p[0].name, p[1].name)))
        same = sym([(a, b) for b in mine for a in refs if a.unit == b.unit])
        rest = [(a, b) for a, b in zip(refs, mine)]
        out = ([('unit', a, b) for a, b in _spread(same, PAIRS)] if same
               else [('order', a, b) for a, b in _spread(rest + sym([(a, b) for b in mine for a in refs if (a, b) not in rest]),
                                                          PAIRS)])
    for c in (ref, cond):
        maps = [s for s in samples if s.condition == c]
        within = [(a, b) for i, a in enumerate(maps) for b in maps[i + 1:] if a.unit != b.unit]
        out += [('within', a, b) for a, b in _spread(within, PAIRS)]
    return out


METRICS = [
    ('held_out_median_depth', 'insulation depth (-log2 score, higher = stronger boundary) at the boundaries each '
                              'reference map called, read on every other map; the mean over callers [selection-free]'),
    ('median_depth', 'insulation depth at the reference condition\'s pooled boundary set [favours the reference: its '
                     'maps made the set]'),
    ('residual_iqr', 'interquartile range of the insulation track after its 2 Mb running mean is taken out, all chosen '
                     'chromosomes (domain-scale contrast of the whole track)'),
    ('residual_iqr' + EQUAL, 'the same on maps drawn to equal depth (noise adds spread, so the full-depth value moves '
                             'with depth)'),
    ('n_boundaries_shared_cutoff', 'insulation boundaries each map has at one strength cutoff for every map (the '
                                   'reference maps\' mean Li cutoff)'),
    ('n_boundaries_shared_cutoff' + EQUAL, 'the same on maps drawn to equal depth (counts rise with depth)'),
    ('n_boundaries_half_cutoff', 'the same count at half the shared cutoff, full depth (by_cutoff.tsv)'),
    ('n_boundaries_double_cutoff', 'the same count at double the shared cutoff, full depth (by_cutoff.tsv)'),
    ('n_boundaries_half_cutoff' + EQUAL, 'the count at half the shared cutoff on maps drawn to equal depth'),
    ('n_boundaries_double_cutoff' + EQUAL, 'the count at double the shared cutoff on maps drawn to equal depth'),
]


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


def _cons_pick(rows, caller, ref, cond):
    """The consensus row of one caller for the pair, the reference on side A (the query passes reference_condition, so
    the recipe lists it first); a row with the condition on side A is an error, not a row to turn round."""
    for r in rows:
        if r.get('caller') != caller:
            continue
        if r.get('condition_a') == ref and r.get('condition_b') == cond:
            return r
        if r.get('condition_a') == cond and r.get('condition_b') == ref:
            raise MeasureError(f'boundary_comparison: the {caller} consensus row has {cond} on side A; the reference '
                               f'{ref} belongs there (reference_condition)')
    return None


def _cons_line(r, suffix=''):
    """One consensus row, the reference on side A (_cons_pick): the counts, shared (the reference's boundaries matched
    in the condition, and the condition's matched in the reference), the not-evaluable counts, the split of each side's
    specific boundaries by the other side's dip (lost, weakened, kept, not readable), its same-type floor (two maps of
    one condition) and the readings beside it (the matched boundaries, the held-out replicates), and the shared count's
    same-condition reading (a held-out replicate's miss of the other replicates' consensus)."""
    if r is None:
        return None
    g = lambda k: _f(r.get(k + suffix))
    out = {'n_ref': g('n_A'), 'n_cond': g('n_B'), 'shared': g('matched_A_in_B'), 'shared_cond': g('matched_B_in_A'),
           'only_ref': g('only_A'), 'only_cond': g('only_B'), 'share_ref': g('share_A_in_B'),
           'share_cond': g('share_B_in_A'), 'ne_ref': g('not_evaluable_A_in_B'), 'ne_cond': g('not_evaluable_B_in_A')}
    for side, s, t in (('ref', 'A', 'B'), ('cond', 'B', 'A')):
        for k in ('lost', 'weakened', 'kept', 'unreadable'):
            out[f'{k}_{side}'] = g(f'only_{s}_{k}_in_{t}')
        for k in ('', '_low', '_high'):
            out[f'floor{k}_{side}'] = g(f'same_{s}_lost_share{k}')
        out[f'matched_lost_{side}'] = g(f'matched_{s}_lost_in_{t}_share')
        out[f'miss_own_{side}'] = g(f'replicate_miss_{s}_own')
        out[f'miss_in_{side}'] = g(f'replicate_miss_{s}_in_{t}')
        out[f'held_{side}'] = g(f'only_{s}_lost_in_{t}_held_out')
    for k in ('matched_A_minus_only_A', 'matched_A_minus_only_B', 'only_A_minus_only_B'):
        out[k] = (g(k + '_block_low'), g(k + '_block_high'))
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
            out[name] = (_f(r.get('Count')), _f(r.get('share')), _f(r.get('n_stronger_in_matrix1')),
                         _f(r.get('n_stronger_in_matrix2')))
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


# the depth at fixed boundaries and the spread of the whole track are two ways to read insulation strength: the page
# declares them as a fork, which opens where their test's directions differ.
FLIP_CHOICE = 'where the track is read (the dips at fixed boundaries or the whole track)'
SPREAD = 'whole-track spread (interquartile range after the 2 Mb running mean)'


def _effect(c, cond):
    """The effect alone, for a clause that lists readings beside the main one."""
    return _signed(_prim(c, cond).get('effect')) if _prim(c, cond) else 'not compared'


def _replaces(rows, ref, cond):
    """The step gates this query's own design replaces (hic.QueryResult.replaces): each per-pair TADCompare step reads
    one map against one map, so it raises 'one unit a condition' for the two conditions; where the query's own tests
    read two units a side or more, that gate is not the query's design and is left on the steps' pages."""
    units = {c: {r['unit'] for r in rows if r['condition'] == c} for c in (ref, cond)}
    if min(len(u) for u in units.values()) < 2:
        return []
    return [{'kind': 'design', 'object': 'one unit a condition', 'items': [ref, cond]}]


def _design_line(comparisons, rows, ref, cond):
    """Units per condition, the test the design allows and its smallest p, from the primary row of the main strength
    comparison (every comparison of this call has the same design)."""
    units = {c: len({r['unit'] for r in rows if r['condition'] == c}) for c in (ref, cond)}
    r = {}
    for key in ('held_out_median_depth', 'residual_iqr', 'n_boundaries_shared_cutoff'):
        r = _prim(comparisons.get(key), cond)
        if r:
            break
    text = f'{ref} {units[ref]} and {cond} {units[cond]} units'
    if r.get('p_counts'):
        text += f' (n counts {r["p_counts"]})'
    if _f(r.get('p')) is None:
        return text + ('; no test over units (one unit a side, or strata that separate the conditions): the comparisons '
                       'give effects and no p')
    return text + f'; {r.get("test")}, smallest p {_fmt(r.get("p_floor"))}; each p is that test over the units'


def _share_basis(r, ref, cond, suffix='', name='only_A_share', what='specific'):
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
    if lo is None or hi is None:
        return f'{ref}-only share of the {what} {_pct(share)} (no block interval: fewer than 3 chromosomes)', ''
    said = f'{ref}-only more' if lo > 0.5 else f'{cond}-only more' if hi < 0.5 else ''
    return (f'{ref}-only share of the {what} {_pct(share)} (chromosome blocks {_pct(lo)} to {_pct(hi)}, '
            f'{_fmt(n)} chromosomes, within one call of each condition)'), said


def _recall_floor(x, ref, cond):
    """The specific counts per replicate against the same where nothing changed, one sentence for the value column:
    the share of one condition's consensus a replicate of the other does not call within the tolerance (the recipe's
    replicate_miss_*_in_*) vs the share of the other replicates' consensus a replicate of the same condition does not
    call (replicate_miss_*_own, the same rule; a domain caller's gap regions included); '' where neither condition has
    two maps."""
    m = []
    for side, own, other in (('ref', ref, cond), ('cond', cond, ref)):
        floor, across = x.get('miss_own_' + side), x.get('miss_in_' + side)
        if floor is None:
            continue
        m.append((f'{other} replicates do not call {_pct(across)} of {own}\'s consensus' if across is not None
                  else f'{own}\'s consensus') + f' vs {own} among themselves {_pct(floor)}')
    return 'per replicate: ' + '; '.join(m) if m else ''


def _lost_value(x, ref, cond, cuts):
    """The specific counts split by the other condition's dip, in the specific count's unit: three counts that add up
    to it (with the not readable apart)."""
    low, high = cuts
    def side(own, other, k):
        n = sum(x[f'{c}_{k}'] or 0 for c in ('lost', 'weakened', 'kept'))
        share = f', {_pct(x["lost_" + k] / n)} of the readable' if n else ''
        floor = (f' vs {own} among themselves {_pct(x["floor_" + k])}' if share and x.get('floor_' + k) is not None
                 else '')
        return (f'of {_fmt(x["only_" + k])} {own}-only, {other}\'s dip there under {low} of {own}\'s at '
                f'{_fmt(x["lost_" + k])}{share}{floor}, {low} to {high} at {_fmt(x["weakened_" + k])}, at least {high} '
                f'at {_fmt(x["kept_" + k])}' + (f' ({_fmt(x["unreadable_" + k])} not readable)'
                                                if x['unreadable_' + k] else ''))
    return f'{side(ref, cond, "ref")}; {side(cond, ref, "cond")}'


def _lost_floor(x, ref, cond, low):
    """What the lost counts' floor is (its number is in the value, _lost_value), then the readings beside it: the
    matched boundaries' share under the low cut (positions both conditions called); one replicate's one-type calls read
    on the same condition's other replicates (the cross-type split again, a sensitivity, not a floor)."""
    floor = []
    for side, own in (('ref', ref), ('cond', cond)):
        lo, hi = x.get('floor_low_' + side), x.get('floor_high_' + side)
        if lo is not None and hi is not None and lo != hi:
            floor.append(f'{own} {_pct(lo)} to {_pct(hi)} over its map pairs')
    parts = [f'among themselves: two maps of one condition, one calls and the other does not, the second\'s dip under '
             f'{low} of the first\'s' + (f' ({"; ".join(floor)})' if floor else '')] \
        if any(x.get('floor_' + side) is not None for side in ('ref', 'cond')) else [
            'no floor: neither condition has two maps (a floor needs two maps of one condition)']
    m = [f'{own} {_pct(x.get("matched_lost_" + side))}' for side, own in (('ref', ref), ('cond', cond))
         if x.get('matched_lost_' + side) is not None]
    if m:
        parts.append('matched boundaries (both conditions called them) under ' + low + ': ' + ', '.join(m))
    h = [f'{own} {_pct(x.get("held_" + side))}' for side, own in (('ref', ref), ('cond', cond))
         if x.get('held_' + side) is not None]
    if h:
        parts.append('sensitivity, not a floor: one replicate\'s one-type calls read on the same condition\'s other '
                     'replicates under ' + low + ': ' + ', '.join(h))
    return '; '.join(parts)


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


GAPS = {('shared', 'only_ref'): 'matched_A_minus_only_A', ('shared', 'only_cond'): 'matched_A_minus_only_B',
        ('only_ref', 'only_cond'): 'only_A_minus_only_B'}


def _largest(x, ref, cond):
    """(value, basis, conclusion) of which class is largest: 'shared n1, then <class> n2 (<class> n3)'; the largest is
    named only where the chromosome-block interval of its gap to the next one leaves out 0 (the recipe's
    *_minus_*_block columns)."""
    name = {'shared': 'shared', 'only_ref': f'{ref}-only', 'only_cond': f'{cond}-only'}
    got = [(k, x.get(k)) for k in ('shared', 'only_ref', 'only_cond') if x.get(k) is not None]
    if len(got) < 2:
        return '', '', ''
    got.sort(key=lambda kv: -kv[1])
    (k1, n1), (k2, n2) = got[0], got[1]
    value = (f'{name[k1]} {_fmt(n1)}, then {name[k2]} {_fmt(n2)}'
             + (f' ({name[got[2][0]]} {_fmt(got[2][1])})' if len(got) > 2 else ''))
    flip = (k1, k2) not in GAPS
    lo, hi = x.get(GAPS[(k2, k1) if flip else (k1, k2)], (None, None))
    if lo is None or hi is None:
        return value, 'no block interval of the gap (fewer than 3 chromosomes)', ''
    if flip:
        lo, hi = -hi, -lo
    basis = f'gap {_fmt(n1 - n2)} (chromosome blocks {_fmt(lo)} to {_fmt(hi)})'
    return value, basis, (f'{name[k1]} largest' if lo > 0 else '')


def _not_run(add, sec, what, why):
    """A row for a branch this call did not run: what it would answer."""
    add(sec, what, 'not run', why)


def _tad_direction(t):
    """(share stronger in matrix 1, n) over the Strength Change rows of one TADCompare result, or (None, 0). Merge,
    Split and the other classes lean one side by their definition (a merge is matrix 2's, a split matrix 1's), so
    they do not enter."""
    v = (t or {}).get('classes', {}).get('Strength Change')
    if not v:
        return None, 0
    m1, m2 = v[2] or 0, v[3] or 0
    return (m1 / (m1 + m2), int(m1 + m2)) if m1 + m2 else (None, 0)


def _part_rows(result, eq=False):
    """The rows of a step's parts table (the autosomes and each sex chromosome or phased copy apart, where the
    chromosomes read hold more than one: recipes/_chroms.split_parts), from its first equal-depth draw when eq."""
    if result is None:
        return []
    res = result.equal_depth[0] if eq and getattr(result, 'equal_depth', None) else result
    return [r for job in res.jobs.values() if job.tables.get('parts') for r in _read(job.tables['parts'])]


def _dosage(tracks):
    """{sample: {part: (value, why)}} for every part beside the autosomes (X, Z, a phased copy) that some map's track
    holds: the map's raw cis contacts per Mb on the part over the same on its autosomes, each map on its own track's
    chromosomes and ends (the chromosomes it read) and its own cis contacts per chromosome (map_depth); value None and
    why the reason where the map lacks the part or its count. {} where no map reads more than one part or the call has
    no depth line."""
    depth = getattr(tracks, 'depth', None) or {}
    own = {}                                          # sample: {chromosome: its last bin end}
    for sample, path in tracks.tables().items():
        ends = {}
        for r in _read(path):
            e = _f(r.get('end'))
            if e is not None:
                ends[r['chrom']] = max(ends.get(r['chrom'], 0), e)
        own[sample] = ends
    parts = _chroms.split_parts([c for ends in own.values() for c in ends])
    if 'autosomes' not in parts or not depth:
        return {}
    beside = [p for p in parts if p != 'autosomes']
    out = {}
    for sample, ends in own.items():
        row = depth.get(sample) or {}
        if not row.get('chroms_table'):
            out[sample] = {p: (None, 'no cis contacts per chromosome for this map') for p in beside}
            continue
        cis = {r['chrom']: _f(r.get('cis_contacts')) for r in _read(row['chroms_table'])}
        where = dict(zip(ends, _chroms.part_of(list(ends), parts)))

        def per_bp(name):
            chroms = [c for c, q in where.items() if q == name]
            if not chroms:
                return None, f'the map has no {name} (its track holds none)'
            counts = [cis.get(c) for c in chroms]
            if any(v is None for v in counts):
                return None, f'no cis count for {name} on this map'
            size = sum(ends[c] for c in chroms)
            return (sum(counts) / size if size else None), ''
        auto, why = per_bp('autosomes')
        out[sample] = {}
        for name in beside:
            v, w = per_bp(name)
            out[sample][name] = (v / auto, '') if v is not None and auto else \
                (None, w or why or 'no cis contacts on the autosomes')
    return out


def _dosage_text(tracks, ref, cond):
    """'chrX dosage (raw cis contacts per Mb over that on the autosomes, per map): ctrl 0.51-0.53 (2 maps), treat 0.90
    (2 maps)' of the two compared conditions' maps (_dosage), with the maps that lack it and why, or ''."""
    dosage = _dosage(tracks)
    of = {r.get('sample'): r.get('condition') for r in tracks.values()}
    out = []
    for part in dict.fromkeys(p for d in dosage.values() for p in d):
        each = []
        for c in (ref, cond):
            got = [d[part] for name, d in dosage.items() if of.get(name) == c and part in d]
            vals = [v for v, _ in got if v is not None]
            if vals:
                each.append(f'{c} {_fmt(min(vals))}' + (f'-{_fmt(max(vals))}' if max(vals) > min(vals) else '')
                            + f' ({len(vals)} map{"s" if len(vals) != 1 else ""})')
            for why in dict.fromkeys(w for v, w in got if v is None):
                n = sum(1 for v, w in got if v is None and w == why)
                each.append(f'{c} not given for {n} map{"s" if n != 1 else ""}: {why}')
        if each:
            out.append(f'{part} dosage (raw cis contacts per Mb over that on the autosomes, per map): ' + ', '.join(each))
    return '; '.join(out)


def _sharing_parts(results, ref, cond, eq_on, main, caller='insulation'):
    """(value, basis) of one caller's consensus counts per chromosome part (boundary_consensus_retention parts.tsv, at
    equal depth when on), or None where the chromosomes read are one part. The basis gives each map's dosage of the
    parts beside the autosomes and whether the autosome row orders the specific counts the other way."""
    rows = [r for r in _part_rows(results.get('consensus'), eq_on) if r.get('caller') == caller
            and r.get('condition_a') == ref and r.get('condition_b') == cond]
    if not rows:
        return None
    value = '; '.join(f'{r["part"]}: {ref} {_fmt(r.get("n_A"))}, {cond} {_fmt(r.get("n_B"))}, shared '
                      f'{_pct(r.get("share_A_in_B"))} of {ref}\'s, {_pct(r.get("share_B_in_A"))} of {cond}\'s, '
                      f'specific {ref} {_fmt(r.get("only_A"))}, {cond} {_fmt(r.get("only_B"))}' for r in rows)
    facts = [_dosage_text(results['tracks'], ref, cond)]
    auto = next((r for r in rows if r['part'] == 'autosomes'), None)
    whole = _sign((main.get('only_ref') or 0) - (main.get('only_cond') or 0))
    part = _sign(_f(auto.get('only_A_minus_only_B'))) if auto else None
    if whole and part and whole != part:
        facts.append('the autosome row orders the specific counts the other way from all chromosomes read')
    return value, '; '.join(f for f in facts if f)


def _count_parts(results, ref, cond, eq_on):
    """(value, basis) of the boundaries at the shared cutoff per chromosome part (boundary_count_change parts.tsv, each
    map's own, from the first equal-depth draw when on): the mean per map of each condition, the difference, and each
    part's share of the whole difference (the mean of every map's whole count, counts.tsv, the condition's less the
    reference's); or None where the chromosomes read are one part. A map whose chromosomes are one part (no X) writes
    no parts.tsv: its whole count is that part's, so it enters that part's row and the whole difference, and not the
    rows of the parts it lacks; the basis then gives each part's maps."""
    count = results.get('count')
    if count is None:
        return None
    res = count.equal_depth[0] if eq_on and getattr(count, 'equal_depth', None) else count
    of = {r.get('sample'): r.get('condition') for r in count.values()}
    by, whole = {}, {}                                # part: {condition: [count per map]}; condition: [whole count]
    for label, job in res.jobs.items():
        c = of.get(label)
        if c not in (ref, cond):
            continue
        total = next((_f(r.get('n_boundaries_shared_cutoff')) for r in _read(job.tables['counts'])), None) \
            if job.tables.get('counts') else None
        if job.tables.get('parts'):
            rows = [(r['part'], _f(r.get('n_boundaries_shared_cutoff'))) for r in _read(job.tables['parts'])]
        else:                                         # one part: the map's chromosomes name it
            chroms = [r['chrom'] for r in _read(job.tables['by_chrom'])] if job.tables.get('by_chrom') else []
            one = list(_chroms.chromosome_parts(chroms))
            rows = [(one[0], total)] if len(one) == 1 else []
        for part, v in rows:
            if v is not None:
                by.setdefault(part, {}).setdefault(c, []).append(v)
        if total is None and job.tables.get('parts'):
            total = sum(v for _, v in rows if v is not None)
        if total is not None:
            whole.setdefault(c, []).append(total)
    diff = {p: _mean(d.get(cond, [])) - _mean(d.get(ref, [])) for p, d in by.items()
            if d.get(cond) and d.get(ref)}
    if len(diff) < 2:
        return None
    total = _mean(whole[cond]) - _mean(whole[ref]) if whole.get(cond) and whole.get(ref) else None
    value = '; '.join(f'{p}: {ref} {_int(_mean(by[p][ref]))}, {cond} {_int(_mean(by[p][cond]))} per map '
                      f'({_signed(round(d))}' + (f', {_pct(d / total)} of the difference' if total else '') + ')'
                      for p, d in diff.items())
    n = {p: f'{len(by[p][ref])} and {len(by[p][cond])}' for p in diff}
    maps = (f'maps per condition: {next(iter(n.values()))}' if len(set(n.values())) == 1 else
            'maps per condition by part: ' + ', '.join(f'{p} {x}' for p, x in n.items()) +
            ' (a map without a part is in the others\' rows and the whole difference)')
    whole_text = (f'whole difference {_signed(round(total))} ({ref} {_int(_mean(whole[ref]))}, {cond} '
                  f'{_int(_mean(whole[cond]))} per map, every map)' if total is not None else '')
    return value, '; '.join(x for x in (('first equal-depth draw' if res is not count else ''), maps, whole_text,
                                        'mean per map, no test per part') if x)


def _tad_parts(result, eq):
    """The pooled TADCompare classes per chromosome part (tadcompare_boundary_classes parts.tsv, at equal depth when
    drawn), as _tad_text per part, or ''."""
    by = {}
    for r in _part_rows(result, eq):
        t = by.setdefault(r['part'], {'classes': {}, 'n': _f(r.get('n_boundaries'))})
        t['classes'][r.get('Type') or 'unclassified'] = (_f(r.get('Count')), _f(r.get('share')),
                                                         _f(r.get('n_stronger_in_matrix1')),
                                                         _f(r.get('n_stronger_in_matrix2')))
    return '; '.join(f'{part}: {_tad_text(t)}' for part, t in by.items())


def _range(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return ''
    return _pct(vals[0]) if len(vals) == 1 else f'{_pct(min(vals))} to {_pct(max(vals))}'


def _median(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    m = len(vals) // 2
    return vals[m] if len(vals) % 2 else (vals[m - 1] + vals[m]) / 2


def _records(results, comparisons, rows, ref, cond, tad, params, partial=False):
    """(readings, forks, gates): one section per part of the comparison (the keys of readings_by_section in the
    definition), each reading with its numbers and what it rests on; where two readings of one thing are declared
    (two callers, two depths, what counts as specific, two boundary sets, the dips or the whole track) a fork, which
    the page opens when their conclusions differ. A reading whose sign differs from the main one says so in its third
    column. p, a test and a direction come from a primary comparison row only (_prim). partial: the call is still
    running (the consensus and the map pairs come later)."""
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
    ins = _cons_pick(cons, 'insulation', ref, cond)
    main = _cons_line(ins, suffix)
    shared_share = None
    if main:
        shared_share = main.get('share_ref')
        ne = ', '.join(f'{c} {_fmt(main[k])}' for c, k in ((ref, 'ne_ref'), (cond, 'ne_cond')) if main.get(k) is not None)
        ne = f'; not evaluable in the other: {ne}' if main.get('ne_ref') or main.get('ne_cond') else ''
        basis, said = _share_basis(ins, ref, cond, suffix)
        k_main = add(sec, f'shared and specific, insulation{tag}',
                     '; '.join(t for t in (_counts_value(main, ref, cond), _recall_floor(main, ref, cond)) if t),
                     basis + ne,
                     key='sharing:insulation', conclusion=said, table='pairs.tsv of boundary_consensus_retention')
        k_lost = None
        if main.get('lost_ref') is not None:
            low = _split_text(params)[0]
            basis, said = _share_basis(ins, ref, cond, suffix, 'only_A_lost_share', 'lost')
            k_lost = add(sec, f'specific and lost in the other, insulation{tag}',
                         _lost_value(main, ref, cond, _split_text(params)),
                         '; '.join(t for t in (basis, _lost_floor(main, ref, cond, low)) if t),
                         key='sharing:insulation lost', conclusion=said)
        per_part = _sharing_parts(results, ref, cond, eq_on, main)
        if per_part:
            add(sec, f'shared and specific per chromosome part, insulation{tag}', *per_part,
                key='sharing:insulation parts', table='parts.tsv of boundary_consensus_retention')
        if eq_on:
            full = _cons_line(ins)
            basis, said = _share_basis(ins, ref, cond)
            k_full = add(sec, 'shared and specific, insulation, full depth',
                         '; '.join(t for t in (_counts_value(full, ref, cond), _recall_floor(full, ref, cond)) if t),
                         basis,
                         key='sharing:insulation full', conclusion=said)
            F.append(hicpage.fork('which condition has more specific boundaries, by depth', [k_main, k_full],
                                  choose_by='calls grow with depth: the equal-depth counts are the ones free of it'))
        by_caller, largest = [k_main], []
        value, basis, said = _largest(main, ref, cond)
        largest.append(add(sec, f'largest class, insulation{tag}', value,
                           '; '.join(x for x in (basis, f'shared = {ref}\'s boundaries with a {cond} boundary within '
                                                 f'the tolerance ({cond}\'s matched the other way: '
                                                 f'{_fmt(main.get("shared_cond"))}); each direction finds its own '
                                                 'neighbours, so the three are not exclusive classes') if x),
                           key='largest:insulation', conclusion=said))
        for caller in sorted({r.get('caller') for r in cons} - {'insulation'}):
            r2 = _cons_pick(cons, caller, ref, cond)
            x = _cons_line(r2, suffix)
            if not x:
                continue
            name = caller_name.get(caller, caller)
            basis, said = _share_basis(r2, ref, cond, suffix)
            # the second caller's counts against the insulation calls': a caller that calls far fewer boundaries reads
            # its shared share on few positions
            few = [f'{own} {_pct(x[k] / main[k])}' for own, k in ((ref, 'n_ref'), (cond, 'n_cond'))
                   if x.get(k) is not None and main.get(k)]
            few = f'{name} consensus boundaries over the insulation ones: ' + ', '.join(few) if few else ''
            by_caller.append(add(sec, f'shared and specific, {name}{tag}',
                                 '; '.join(t for t in (_counts_value(x, ref, cond), _recall_floor(x, ref, cond)) if t),
                                 '; '.join(t for t in (basis, few) if t),
                                 key=f'sharing:{caller}', conclusion=said))
            per_part = _sharing_parts(results, ref, cond, eq_on, x, caller)
            if per_part:
                add(sec, f'shared and specific per chromosome part, {name}{tag}', *per_part,
                    key=f'sharing:{caller} parts', table='parts.tsv of boundary_consensus_retention')
            value, basis, said = _largest(x, ref, cond)
            largest.append(add(sec, f'largest class, {name}{tag}', value, basis, key=f'largest:{caller}',
                               conclusion=said))
        if params['callers'] == 'insulation':
            _not_run(add, sec, 'shared and specific, DI-HMM (Dixon et al. 2012)',
                     'callers=insulation: whether the order of the specific counts and the largest class hold under '
                     'a second caller (callers=insulation+dihmm adds it)')
        if len(by_caller) > 1:
            F.append(hicpage.fork('which condition has more specific boundaries, by caller', by_caller,
                                  choose_by='callers read boundaries differently (insulation minima, or DI-HMM '
                                            'domain starts): give the counts with the caller'))
            F.append(hicpage.fork('which class is largest, by caller', largest,
                                  choose_by='callers read boundaries differently: give the classes with the caller, '
                                            'and the gap between the two largest'))
        if k_lost:
            F.append(hicpage.fork('which condition has more specific boundaries, by what counts as specific',
                                  [k_main, k_lost],
                                  choose_by='a boundary the other condition does not call can still dip there: '
                                            'specific by calls, or lost where the other\'s dip is under the low cut'))

    # change_type
    if params['tadcompare'] == 'none':
        _not_run(add, f'change_type (TADCompare classes, pooled {cond} vs pooled {ref})', 'change classes',
                 'tadcompare=none: how boundaries change (shifted, merged, split, strength changed), beyond kept or not')
    else:
        _change_type(add, G, tad, ref, cond, shared_share, params, partial, results.get('tracks'))

    # insulation_strength (fixed positions: full depth)
    sec = f'insulation_strength ({cond} minus {ref})'
    own = read_at_own_calls(rows, ref)
    labels = {'held_out_median_depth': 'depth at fixed boundaries (centre value, held out, full depth)',
              'median_depth': f'depth at the {ref} pooled set, full depth'}
    # where the positions come from: the main row reads boundaries the reference maps called; the row and the reading
    # groups below say the same thing from the one judgement (own)
    where = POSITIONS[own].format(ref=ref)
    base = _sign(_prim(comparisons.get('held_out_median_depth'), cond).get('effect'))
    depth_keys = []
    for k, label in labels.items():
        c = comparisons.get(k)
        if c is None:
            continue
        s = _sign(_prim(c, cond).get('effect'))
        fact = (f'opposite sign to {labels["held_out_median_depth"]}' if k != 'held_out_median_depth' and s is not None
                and base is not None and s != base else '')
        extra = (f'{where}; the centre value moves with the local dip (held_out_median_local_depth) and can '
                 'differ from it about twofold in size' if k == 'held_out_median_depth' else '')
        depth_keys.append(add(sec, label, _effect(c, cond), '; '.join(x for x in (_p_text(c, cond), fact, extra) if x),
                              key=f'strength:{k}', conclusion=_direction(c, cond)))
    if len(depth_keys) > 1:
        F.append(hicpage.fork('depth at fixed boundaries, by boundary set', depth_keys,
                              choose_by=HELD_BY[own].format(ref=ref)))
    c_v = comparisons.get('residual_iqr' + suffix)
    var_keys = []
    if c_v is not None:
        var_keys.append(add(sec, f'{SPREAD}{tag}', _effect(c_v, cond), _p_text(c_v, cond),
                            key='strength:spread', conclusion=_direction(c_v, cond)))
        if eq_on and comparisons.get('residual_iqr') is not None:
            c_f = comparisons['residual_iqr']
            a, b = _sign(_prim(c_v, cond).get('effect')), _sign(_prim(c_f, cond).get('effect'))
            var_keys.append(add(sec, f'{SPREAD}, full depth', _effect(c_f, cond),
                                '; '.join(x for x in (_p_text(c_f, cond), 'opposite sign to the equal-depth spread'
                                                      if a is not None and b is not None and a != b else '') if x),
                                key='strength:spread full', conclusion=_direction(c_f, cond)))
            F.append(hicpage.fork('whole-track spread, by depth', var_keys,
                                  choose_by='noise adds spread, so the full-depth value follows depth'))
    if depth_keys and var_keys:
        F.append(hicpage.fork(f'insulation strength, by {FLIP_CHOICE}', [depth_keys[0], var_keys[0]],
                              choose_by='the depth reads the dips at the fixed boundaries (how much of these '
                                        'boundaries is left); the spread reads the domain-scale contrast of the whole '
                                        'track (how much of it is left anywhere), with variation slower than 2 Mb '
                                        'taken out: boundaries that move or appear enter the spread and not the '
                                        'depth. ' + STRENGTH_BY[own].format(ref=ref)))

    # lost_or_recovered: per boundary of the reference's fixed set, how much of the dip the condition keeps (main), the
    # same with one rising flank, whether the condition still calls them (consensus), and the test per boundary
    sec = f'lost_or_recovered (which and how many of {ref}\'s boundaries {cond} loses or recovers, per boundary)'
    for label, value, basis in _recovery_rows(results['depth'], cond, ref, _split_text(params)):
        add(sec, label, value, basis)
    still = _still_called(ins, ref, cond, suffix)
    add(sec, f'does {cond} still call {ref}\'s boundaries (insulation consensus{tag if cons else ""})',
        still or ('with the consensus counts (still to run)' if not cons else 'not read'),
        f'calls are each condition\'s own cutoff: whether {cond} still calls the boundary, not how much of its '
        'insulation remains' if still else '')
    row = next((r for r in results['per_boundary'].values() if r.get('condition') == cond), None)
    if row:
        q = _f(row.get('n_q_at_or_below_alpha'))
        add(sec, f'test per boundary ({row.get("design", "")}, BH) over the {_fmt(row.get("n_boundaries"))} fixed '
                 'boundaries, full depth',
            (f'{_fmt(q)} at q <= 0.05' if q is not None else f'none tested ({_fmt(row.get("n_with_p")) or "0"} with a p)'),
            f'median effect {_signed(row.get("median_effect"))} (up {_fmt(row.get("n_effect_positive"))}, down '
            f'{_fmt(row.get("n_effect_negative"))})')

    # count
    _count_section(add, F, results, comparisons, rows, ref, cond, eq_on)
    return R, F, G


def _still_called(ins, ref, cond, suffix):
    """The three bounds of the share of the reference's consensus boundaries (side A) the condition lacks (no consensus
    nearby, no call at all, per replicate beyond calling noise), or ''."""
    if ins is None:
        return ''
    x, y = 'A', 'B'
    g = lambda k: _f(ins.get(k + suffix, ins.get(k)))
    up, low, per = (g(f'share_{x}_lacking_consensus_in_{y}'), g(f'share_{x}_lacking_any_call_in_{y}'),
                    g(f'share_{x}_lacking_in_{y}_per_replicate'))
    across, own = g(f'replicate_miss_{x}_in_{y}'), g(f'replicate_miss_{x}_own')
    if up is None:
        return ''
    return (f'lacks {_pct(up)} with no {cond} consensus nearby (upper bound), {_pct(low)} with no {cond} call (lower '
            f'bound)' + (f'; per replicate {_pct(across)} vs {ref} among themselves {_pct(own)}, {_pct(per)} beyond '
                         'that calling noise' if per is not None and across is not None and own is not None else
                         f', {_pct(per)} per replicate beyond calling noise' if per is not None else '')
            + f' (of {_fmt(g(f"evaluable_{x}_in_{y}"))} {cond} can evaluate)')


def _change_type(add, G, tad, ref, cond, shared_share, params, partial=False, tad_tracks=None):
    """The TADCompare section: the pooled classes (matrix 1 = the reference); the non-differential share of single map
    pairs across the conditions against pairs of two maps of one condition (calibrated only where both conditions have
    such pairs and pairs across ran; a gate where the pairs across are not below them); and which side the Strength
    Change boundaries are stronger in, said from the single pairs only: every registered pair on one side (with the
    chance of that), or every pair across beyond the largest pair within."""
    main_tad = tad.get(('pooled', cond, cond, ''))
    full_t, eq_t = _tad_counts(main_tad) if main_tad is not None else (None, None)
    head_t = eq_t if eq_t is not None else full_t
    sec = f'change_type (TADCompare classes, pooled {cond} vs pooled {ref}; matrix 1 = {ref})'
    add(sec, 'change classes' + (', equal depth' if eq_t is not None else ''), _tad_text(head_t),
        note='A boundary kept in place can still change strength: the non-differential share is not the shared '
             'share' + (f' ({_pct(shared_share)})' if shared_share is not None else '') + '.')
    per_part = _tad_parts(main_tad, eq_t is not None)
    if per_part:
        add(sec, 'change classes per chromosome part' + (', equal depth' if eq_t is not None else ''), per_part,
            _dosage_text(tad_tracks, ref, cond) if tad_tracks is not None else '',
            table='parts.tsv of tadcompare_boundary_classes')
    if eq_t is not None and full_t is not None:
        add(sec, 'non-differential, full depth', _pct(_nondiff(full_t)))
    pick = lambda v: (lambda f, e: e if e is not None else f)(*_tad_counts(v))
    across = [(k, pick(v)) for k, v in tad.items() if k[0] in ('pair', 'unit', 'order')]
    within = {c: [(k[1], pick(v)) for k, v in tad.items() if k[0] == 'within' and k[2] == c] for c in (ref, cond)}
    units = params['tadcompare'] == 'pooled+units'
    pending = units and partial
    label = 'non-differential against two maps of one condition'
    if params['tadcompare'] == 'pooled':
        _not_run(add, sec, label, 'the classes are uncalibrated (tadcompare=pooled): how much classing two maps of one '
                                  'condition give, so whether the classes exceed it (tadcompare=pooled+units adds it)')
    elif pending:
        add(sec, label, 'still to run', 'the map pairs run after the consensus counts')
    elif units:
        cross = [v for v in (_nondiff(t) for _, t in across) if v is not None]
        same = {c: [v for v in (_nondiff(t) for _, t in within[c]) if v is not None] for c in (ref, cond)}
        ranges = '; '.join(f'two {c} maps {_range(same[c])} ({len(same[c])} pairs)' for c in (ref, cond) if same[c])
        missing = [f'no pair of two {c} maps of different units' for c in (ref, cond) if not same[c]]
        missing += [] if cross else ['no single map pair across the conditions']
        if missing:
            add(sec, label, 'uncalibrated', '; '.join(missing + ([ranges] if ranges else [])
                                                      + ([f'map pairs across {_range(cross)}'] if cross else [])))
        else:
            m = _median(cross)
            add(sec, label, f'median of {len(cross)} map pairs across the conditions {_pct(m)} ({_range(cross)})',
                ranges)
            low = min(v for c in same for v in same[c])
            if m >= low:
                G.append(hicpage.gate(
                    'validity', 'change classes', f'the map pairs across the conditions share as many non-differential '
                    f'boundaries ({_pct(m)}) as two maps of one condition do ({ranges})',
                    'the change classes are not distinguishable from the classing two maps of one condition give',
                    'say the change classes do not exceed what two maps of one condition give; read sharing and '
                    'insulation_strength for the change', measure='tadcompare_boundary_classes'))
    share, n = _tad_direction(head_t)
    if share is None:
        return
    pooled = f'pooled {_pct(share)} of {_fmt(n)} Strength Change boundaries'
    side = lambda v: 0 if v is None or v == 0.5 else (1 if v > 0.5 else -1)
    each = lambda xs: ', '.join(f'{name} {_pct(v)} of {_fmt(k)}' for name, v, k in xs if v is not None)
    reg = [(key[1], *_tad_direction(t), key[3]) for key, t in across if key[0] == 'pair']
    reg = [(name, v, k, u) for name, v, k, u in reg if v is not None]
    cross = [(key[1], *_tad_direction(t)) for key, t in across]
    cross = [x for x in cross if x[1] is not None]
    inside = [(name, *_tad_direction(t)) for c in (ref, cond) for name, t in within[c]]
    inside = [x for x in inside if x[1] is not None]
    said, facts = 0, []
    if pending:
        facts.append('the single map pairs are still to run; the pooled share gives no side')
    elif not units:
        facts.append('no single map pair was classed (tadcompare=pooled): the pooled share gives no side')
    else:
        if reg:
            sides = {side(v) for _, v, _, _ in reg}
            donors = len({u for *_, u in reg})
            facts.append(f'registered pairs ({len(reg)}, {donors} donor{"s" if donors != 1 else ""}): '
                         + each([(nm, v, k) for nm, v, k, _ in reg]))
            if len(sides) == 1 and 0 not in sides:
                chance = 0.5 ** (donors - 1)
                facts.append(f'all on one side; with every donor on either side at even odds, all on one side by '
                             f'chance {_pct(chance)} (0.5^{donors - 1})' + (': one donor cannot set a side'
                                                                            if donors < 2 else ''))
                if donors >= 2:
                    said = sides.pop()
            else:
                facts.append('on both sides')
        unreg = [x for x in cross if x[0] not in {r[0] for r in reg}]
        if unreg:
            facts.append('unregistered pairs across (a side only beyond every pair within): ' + each(unreg))
        if inside:
            dev = max(abs(v - 0.5) for _, v, _ in inside)
            facts.append('two maps of one condition (which is matrix 1 is arbitrary there): ' + each(inside)
                         + f', up to {100 * dev:.0f} points from 50%')
            sides = {side(v) for _, v, _ in cross}
            if not said and cross and len(sides) == 1 and 0 not in sides and min(abs(v - 0.5) for _, v, _ in cross) > dev:
                said = sides.pop()
                facts.append('every pair across lies beyond the largest pair within')
        else:
            facts.append('no pair of two maps of one condition')
        pair_sides = {side(v) for _, v, _ in cross} - {0}
        if len(pair_sides) == 1 and side(share) not in (0, *pair_sides):
            facts.append('the pooled maps lean the other way from the single pairs')
    add(sec, f'Strength Change boundaries stronger in {ref} (matrix 1)' + (', equal depth' if eq_t is not None else ''), pooled, '; '.join(facts),
        key='change:direction', conclusion='' if not said else f'stronger in {ref}' if said > 0 else f'stronger in {cond}')


CUT_COLUMNS = ('n_boundaries_half_cutoff', 'n_boundaries_shared_cutoff', 'n_boundaries_double_cutoff')


def _count_section(add, F, results, comparisons, rows, ref, cond, eq_on):
    """The count: boundaries at one strength cutoff for every map, at equal depth (when drawn) and full depth; each
    depth compares the counts at half, the given and double the cutoff over the main comparison's units and gives a
    direction only where its three effects have one sign; the means per map (whole numbers), the evaluable minima they
    are counted from, the draw target, and each map's own cutoff as facts."""
    sec = f'count (insulation, one strength cutoff for every map, {cond} minus {ref})'
    count = results['count']
    own = _own_cutoff(count, ref, cond)
    target = _draw_target(count) if eq_on else ''
    note = '; '.join(x for x in (
        'the count says more or fewer at a strength line, not how many fewer: the size moves with the cutoff', own,
        f'equal depth: every map drawn to {target}' if target else '') if x)
    keys = []
    for sfx, label, key in (((EQUAL, ', equal depth', 'count:main'), ('', ', full depth', 'count:full')) if eq_on
                            else (('', '', 'count:main'),)):
        cs = [comparisons.get(c + sfx) for c in CUT_COLUMNS]
        c_n = cs[1]
        if c_n is None or isinstance(c_n, str):
            continue
        effects = [_f(_prim(c, cond).get('effect')) if c is not None and not isinstance(c, str) else None for c in cs]
        signs = {_sign(e) for e in effects}
        agree = len(signs) == 1 and None not in signs
        d = _direction(c_n, cond)
        mean = lambda col, c: _mean([_f(r.get(col + sfx)) for r in rows if r.get('condition') == c])
        per_map = '; '.join(f'{w}: {ref} {_int(mean(col, ref))}, {cond} {_int(mean(col, cond))}'
                            for w, col in zip(('half', 'given', 'double'), CUT_COLUMNS) if mean(col, ref) is not None)
        minima = (f'evaluable minima counted from: {ref} {_int(mean("n_minima_evaluable", ref))}, {cond} '
                  f'{_int(mean("n_minima_evaluable", cond))} per map' if mean('n_minima_evaluable', ref) is not None
                  else '')
        basis = '; '.join(x for x in (
            _p_text(c_n, cond),
            'effect at half, the given and double the cutoff: ' + ', '.join(_signed(e) if e is not None else 'not compared'
                                                                         for e in effects),
            f'mean per map ({per_map})' if per_map else '', minima,
            '' if agree or not d else 'the direction differs between the three cutoffs') if x)
        keys.append(add(sec, f'boundaries at the shared cutoff{label}', _effect(c_n, cond), basis, key=key,
                        conclusion=d if agree else '', note=note if not keys else ''))
    per_part = _count_parts(results, ref, cond, eq_on)
    if per_part:
        add(sec, f'boundaries at the shared cutoff per chromosome part{", equal depth" if eq_on else ""}', *per_part,
            key='count:parts', table='parts.tsv of boundary_count_change')
    if len(keys) == 2:
        F.append(hicpage.fork('boundary count, by depth', keys,
                              choose_by='counts rise with depth: the equal-depth count is the one free of it'))


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _int(v):
    return '' if v is None else f'{v:,.0f}'


def _draw_target(result):
    """'<n> cis contacts on <m> chromosomes': what every map was drawn to (the step's equal-depth card line), or ''."""
    for line in getattr(result, 'card_lines', None) or []:
        m = re.search(r'\(([0-9][0-9.,e+]*) cis contacts on (\d+) chromosomes', line or '')
        if m:
            return f'{m.group(1)} cis contacts on {m.group(2)} chromosomes'
    return ''


def _own_cutoff(count, ref, cond):
    """Each map's own Li cutoff count as a named fact (it follows each map's depth and noise), with its window and the
    evaluable span."""
    by = {}
    for r in count.values():
        v = _f(r.get('n_boundaries'))
        if v is not None and r.get('condition') in (ref, cond):
            by.setdefault(r['condition'], []).append((v, _f(r.get('evaluable_mb')), _f(r.get('window_bp'))))
    if len(by) < 2:
        return ''
    mean = lambda c, i: sum(x[i] for x in by[c] if x[i] is not None) / max(1, sum(x[i] is not None for x in by[c]))
    w = next((x[2] for c in by for x in by[c] if x[2]), None)
    return (f'each map\'s own Li cutoff (n_boundaries, full depth) gives {ref} {mean(ref, 0):.0f}, {cond} '
            f'{mean(cond, 0):.0f} per map: it follows each map\'s depth and noise'
            + (f'; window {_fmt(w)} bp' if w else '')
            + (f', evaluable {mean(ref, 1):.0f} and {mean(cond, 1):.0f} Mb' if any(x[1] for x in by[ref]) else ''))


# where the held-out depth's positions come from, by read_at_own_calls: True, False, or None (not given)
POSITIONS = {
    True: 'positions: {ref}\'s own calls, read on the {ref} maps that called them (self-selected: it favours {ref})',
    False: 'positions: the boundaries each {ref} map called, each read on the other maps',
    None: 'positions: the boundaries the {ref} maps called (whether a {ref} map is read at its own calls is not given)'}
HELD_BY = {
    True: 'both sets were selected on the {ref} maps read: the held-out set reads each {ref} map at its own calls (no '
          'other {ref} map called them), the {ref} pooled set at the calls of their pooled map',
    False: 'the held-out set reads each {ref} map at the other maps\' calls (selection-free); the {ref} pooled set was '
           'selected on the {ref} maps',
    None: 'the {ref} pooled set was selected on the {ref} maps; whether the held-out set reads a {ref} map at its own '
          'calls is not given'}
STRENGTH_BY = {
    True: 'Here the depth reads each {ref} map at its own calls, which favour {ref}; the spread chooses no positions, '
          'so no selection enters it.',
    False: 'Here each {ref} map is read at calls of the other maps, so neither reading is selected on the map it reads; '
           'the spread chooses no positions at all.',
    None: 'Whether the depth reads a {ref} map at its own calls is not given; the spread chooses no positions, so no '
          'selection enters it.'}


def read_at_own_calls(rows, ref):
    """Whether the held-out depth reads a reference map at positions that map called: True when a reference sample's
    held_out_n_selected_on_read (the depth step's count of held-out positions selected on the map read) is above 0,
    False when every reference sample gives 0, None when the depth step gives no count. The callers are the maps the
    depth step held out, not the units: two maps of one unit are read at each other's calls."""
    got = [_f(r.get('held_out_n_selected_on_read')) for r in rows if r.get('condition') == ref]
    got = [x for x in got if x is not None]
    return None if not got else any(x > 0 for x in got)


def _recovery_rows(depth, cond, ref, cuts):
    """[(label, value, basis)] of the per-boundary split of the depth step (recovery.tsv): the main row (both flanks
    rise, the main rule: the gain from the baseline, or the end-point ratio) and the same with one rising flank (role
    flank), each with its chromosome-block interval; the main one with the reference-replicate floor."""
    low, high = cuts
    try:
        paths = depth.tables('recovery')
    except Exception:
        return []
    out = []
    for label, path in paths.items():
        with open(path) as handle:
            rows = [x for x in csv.DictReader(handle, delimiter='\t') if x.get('condition') == cond]
        tail = f' ({label})' if len(paths) > 1 else ''
        for role in ('main', 'flank'):
            r = next((x for x in rows if x.get('role') == role), None)
            if not r:
                continue
            f = lambda k: _f(r.get(k))
            lo, hi = f('share_not_recovered_block_low'), f('share_not_recovered_block_high')
            what = (f'{cond}\'s gain from {r.get("baseline")} as a share of {ref}\'s' if r.get('rule') == 'gain'
                    else f'{cond}\'s dip as a share of {ref}\'s')
            floor = f('share_not_recovered_reference_replicate') if role == 'main' else None
            value = (f'under {low} {_pct(f("share_not_recovered"))}' + (f' [{_pct(lo)}-{_pct(hi)}]' if lo is not None
                                                                         and hi is not None else '')
                     + (f' vs {ref} among themselves {_pct(floor)}' if floor is not None else '')
                     + f', {low} to {high} {_pct(f("share_partly_recovered"))}, at least {high} {_pct(f("share_recovered"))}')
            if role == 'main':
                if floor is None:
                    said = f'no floor: {ref} has one sample (the floor reads one {ref} sample against another)'
                elif r.get('reference_floor_on') == 'selecting':
                    said = (f'among themselves: one {ref} sample against the other, at the other\'s calls ({ref} has '
                            'two samples, so the calling one is the denominator: its dip at its own calls runs deep by '
                            'selection, the ratio low, and this floor leans high)')
                else:
                    said = f'among themselves: one {ref} sample against its others'
                out.append((f'{what}, per held-out boundary, both flanks rise{tail}', value,
                            '; '.join(x for x in (
                                said, f'of {_fmt(round(f("n_positions")))} positions per calling {ref} sample'
                                if f('n_positions') else '',
                                'full depth; the dip against the highest score within one window on each side') if x)))
            else:
                out.append((f'the same with one rising flank (the higher side){tail}', value,
                            'a boundary with one side rising counts: the two rules part at boundaries between one '
                            'domain and a region without one; the data do not settle which'))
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
        R, _, _ = _records(results, comparisons, rows, ref, cond, tad, params, partial=True)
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
           *([results['tracks'].depth_line] if results['tracks'].depth_line else []),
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
        for (kind, name, _, _), v in tad.items():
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
    L += _md_table(pb, [c for c in pcols if pb and c in pb[0]])
    pjob = next(iter(results['per_boundary'].jobs.values()))
    L += ['', f'Per boundary: {pjob.tables.get("boundaries")}', '']

    L += ['## Per sample', '', f'Per-sample values table: {folder}/values.tsv', '']
    vcols = [c for c in ['sample', 'condition', 'unit', 'held_out_median_depth',
                         'median_depth', 'residual_iqr', 'residual_iqr' + EQUAL, 'iqr', 'variance',
                         'n_boundaries_shared_cutoff', 'n_boundaries_shared_cutoff' + EQUAL, 'n_boundaries',
                         'dihmm_gap_boundaries'] if any(c in r for r in rows)]
    L += _md_table(rows, vcols) + ['']

    L += run
    L += ['## Facts of the steps', '']
    facts = []
    for key, res_ in results.items():
        if hasattr(res_, 'errors'):
            facts += [f'{key}: {x}' for x in res_.notes]
            if res_.weights_line:
                facts.append(f'{key}: {res_.weights_line}')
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
              'reads each reference map\'s calls on the other maps); the pooled TADCompare classes sum raw contacts, '
              'so the deeper side weighs more, and the single map pairs beside them are few; the readings at fixed '
              'positions are at full depth, the counts, consensus, callers, classes and variance have one '
              'equal-depth draw; copy-number changes are not corrected.']
    skipped = _skipped(params)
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
