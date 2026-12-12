"""compartment_segment_change: the verified composition (see compartment_segment_change.yaml). Host-side Python only:
every number comes from a measure's recipe in its image or from compare; this file binds them, averages the two folds
per sample and gives the page as records (hicrun.page)."""
import csv
import dataclasses
import math
from itertools import product
import statistics

from hicrun import page as hicpage
from hicrun.result import compared_row as _prim   # p only from a primary row

PARTS = ('A_centre', 'A_edge', 'B_centre', 'B_edge')
VALUES = PARTS + ('A_centre_minus_edge', 'B_centre_minus_edge')
PROFILE_COLUMNS = ('E1', 'E1_unit_rms', 'log2_to_A', 'log2_to_B')
CONTACT_COLUMNS = ('log2_to_A', 'log2_to_B')
E1_TRACK_FOR_SCALE = {'raw': 'E1', 'unit_rms': 'E1_unit_rms'}
TRACK_LABELS = {'E1': 'raw E1 (change with compartment amplitude, cooltools)',
                'E1_unit_rms': 'unit_rms E1 (shape only, HOMER scale)',
                'contact': 'contact preference'}
WHOLE = (('A_mean', 'A', 1), ('B_mean', 'B (sign turned)', -1), ('segregation', 'segregation (A minus B)', 1))
KEY = ('track', 'scope', 'sample', 'condition', 'weighting', 'pieces', 'min_bins')


def _read(path):
    with open(path) as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def _write(path, rows, fields=None):
    with open(path, 'w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=fields or list(rows[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return path


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _fmt(x, digits=3):
    v = _f(x)
    return '' if v is None else f'{v:.{digits}g}'


def _signed(x, digits=3):
    v = _f(x)
    return '' if v is None else f'{v:+.{digits}g}'


def _check(hic, step, result):
    if result.errors:
        raise hic.MeasureError(f'compartment_segment_change: step {step} failed: '
                               + '; '.join(e.splitlines()[0] for e in result.errors[:3]))
    return result


# ---------------------------------------------------------------------------------------------------- composition
def _half_samples(split, samples, half, res):
    """The samples with their map replaced by one half of their reads (compartment_split_half file half1 or half2)."""
    out = []
    for s in samples:
        path = split.jobs[s.name].files[f'half{half}']
        out.append(dataclasses.replace(s, record={**s.record, 'files': {'cool': {'path': str(path),
                                                                                 'resolutions': [res]}}}))
    return out


def tracks_table(halves, ratios, samples, half, path):
    """One long table of the held-out half: per bin and sample its E1 (halves.tsv E1_half<half>, cooltools
    sqrt(|eigenvalue|)-scaled), its per-chromosome unit-RMS E1 (E1 / RMS_chrom over that sample's finite bins on the
    chromosome, RMS = 1), and its contact components, on the bins where every sample has E1 and a finite upstream
    contact score. Returns (path, {(chrom, start)} of those bins)."""
    per = {}
    for s in samples:
        e1 = {}
        sq_by_chrom = {}
        for r in _read(halves[s.name]):
            v = _f(r.get(f'E1_half{half}'))
            if v is None:
                continue
            k = (r['chrom'], int(r['start']), int(r['end']))
            e1[k] = v
            sq_by_chrom.setdefault(k[0], []).append(v * v)
        rms = {chrom: math.sqrt(sum(sq) / len(sq)) for chrom, sq in sq_by_chrom.items() if sq}
        contacts = {(r['chrom'], int(r['start']), int(r['end'])):
                    (math.log2(float(r['to_A'])), math.log2(float(r['to_B'])))
                    for r in _read(ratios[s.name]) if _f(r['score']) is not None}
        per[s.name] = {k: (e1[k], e1[k] / rms[k[0]], *contacts[k])
                       for k in e1.keys() & contacts.keys() if rms.get(k[0], 0.0) > 0.0}
    shared = sorted(set.intersection(*(set(v) for v in per.values())))
    rows = [{'chrom': k[0], 'start': k[1], 'end': k[2], 'sample': s.name, 'condition': s.condition,
             **dict(zip(PROFILE_COLUMNS, per[s.name][k]))} for s in samples for k in shared]
    _write(path, rows or [{}], ['chrom', 'start', 'end', 'sample', 'condition', *PROFILE_COLUMNS])
    return path, {(k[0], k[1]) for k in shared}


def supported_sites(segs, shared, res, folder, tag, scopes):
    """The centre and edge tables of compartment_segments, kept for the segments whose centre and both edges have a
    value in every sample (every bin of each part in `shared`), so centre and edge are read on the same segments in
    every sample. Returns ({set: path}, [coverage rows])."""
    tables = {p: _read(segs.table(p)) for p in PARTS}
    by_name = {}
    for rows in tables.values():
        for r in rows:
            by_name.setdefault(r['name'], []).append(r)
    good = {n for n, rows in by_name.items()
            if len(rows) == 3 and all((r['chrom'], b) in shared for r in rows for b in range(int(r['start']), int(r['end']), res))}
    sites, cover = {}, []
    for p, rows in tables.items():
        sites[p] = _write(folder / f'{tag}_{p}.tsv', [r for r in rows if r['name'] in good] or [{}],
                          ['chrom', 'start', 'end', 'name'])
    for cls in 'AB':
        for scope in dict.fromkeys(scopes.values()):
            called = [r for r in tables[f'{cls}_centre'] if scopes[r['chrom']] == scope]
            if called:
                cover.append({'fold': tag, 'class': cls, 'scope': scope, 'segments': len(called),
                              'segments_read': sum(r['name'] in good for r in called)})
    return sites, cover


def per_sample(per_site, scopes, *, orient=True):
    """Per (scope, sample, condition, weighting) the four parts and each class's centre minus edge, from the rows of
    site_track_profile per_site.tsv (scale_regions, one body piece: `center` is the part's mean). A segment's two edges
    are one edge (their mean weighted by width); B is read with its sign turned, so for both classes a larger value is
    further into the class. Weighting 'segment' gives every segment one weight, 'bp' weights a segment by its part's
    width."""
    pieces = {}
    for r in per_site:
        v = _f(r.get('center'))
        if v is None:
            continue
        cls, part = r['set'].split('_')
        key = (scopes[r['chrom']], r['sample'], r['condition'], cls, part, r['site'])
        pieces.setdefault(key, []).append((v if cls == 'A' or not orient else -v, int(r['end']) - int(r['start'])))
    parts = {}
    for (scope, sample, cond, cls, part, _), vals in pieces.items():
        width = sum(w for _, w in vals)
        parts.setdefault((scope, sample, cond, f'{cls}_{part}'), []).append((sum(v * w for v, w in vals) / width, width))
    out = {}
    for (scope, sample, cond, part), vals in parts.items():
        for weighting in ('segment', 'bp'):
            row = out.setdefault((scope, sample, cond, weighting), {'scope': scope, 'sample': sample, 'condition': cond,
                                                                     'weighting': weighting})
            row[part] = (statistics.fmean(v for v, _ in vals) if weighting == 'segment' else
                         sum(v * w for v, w in vals) / sum(w for _, w in vals))
    rows = []
    for row in out.values():
        if all(p in row for p in PARTS):
            for cls in 'AB':
                row[f'{cls}_centre_minus_edge'] = row[f'{cls}_centre'] - row[f'{cls}_edge']
            rows.append(row)
    return rows


def profile_values(profiles, scopes):
    """Put both contact terms on the same class orientation and subtract within each library and weighting."""
    yield from ({'track': 'E1', **r} for r in per_sample(profiles['E1'], scopes))
    if 'E1_unit_rms' in profiles:
        yield from ({'track': 'E1_unit_rms', **r} for r in per_sample(profiles['E1_unit_rms'], scopes))
    key_fields = ('scope', 'sample', 'condition', 'weighting')
    by_a, by_b = ({tuple(r[k] for k in key_fields): r for r in per_sample(profiles[c], scopes, orient=False)}
                  for c in CONTACT_COLUMNS)
    for k, a in by_a.items():
        if k not in by_b:
            continue
        b = by_b[k]
        row = {'track': 'contact', **dict(zip(key_fields, k))}
        for v in VALUES:
            same, opposite = (a[v], b[v]) if v.startswith('A_') else (b[v], a[v])
            row.update({v: same - opposite, f'{v}_same': same, f'{v}_opposite': opposite})
        yield row


def average_folds(rows):
    """Each sample's two folds (segments drawn on half 1 and read on half 2, and the reverse) averaged per track,
    scope, weighting and cut (pieces, min_bins); a key read in one fold only is left out."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in KEY), []).append(r)
    out = []
    for key, data in groups.items():
        if len(data) != 2:
            continue
        out.append({**{k: v for k, v in zip(KEY, key) if v is not None},
                    **{v: statistics.fmean(d[v] for d in data) for v in data[0] if v in VALUES or v.endswith(('_same', '_opposite'))}})
    return out


def whole_class(fold_rows):
    """Per sample the whole-class contact preference of the held-out half (ab_contact_ratio summary on the discovery
    half's classes: A_mean, B_mean, segregation, every bin of the class, no segments), both folds averaged; a sample
    read in one fold only is left out."""
    groups = {}
    for r in fold_rows:
        groups.setdefault((r['sample'], r['condition']), []).append(r)
    return [{'sample': s, 'condition': c, **{v: statistics.fmean(_f(d[v]) for d in data) for v, _, _ in WHOLE}}
            for (s, c), data in groups.items() if len(data) == 2 and all(_f(d[v]) is not None for d in data
                                                                          for v, _, _ in WHOLE)]


def cuts(params):
    """(pieces, min_bins) of the main reading first, then the other cuts read beside it: pieces_across at the main
    min_bins (at least the pieces) and min_bins_across at the main pieces, or at as many pieces as bins when the
    length is shorter than the main pieces (a segment needs a bin in each piece)."""
    main = (int(params['pieces']), int(params['min_bins']))
    out = [main]
    for p in params.get('pieces_across') or []:
        cut = (int(p), max(int(p), main[1]))
        if cut not in out:
            out.append(cut)
    for m in params.get('min_bins_across') or []:
        cut = (min(main[0], int(m)), int(m))
        if cut not in out:
            out.append(cut)
    return out


def run(hic, ds, params, folder):
    ref, cond = params['reference'], params['condition']
    if not ref or not cond:
        raise hic.MeasureError('compartment_segment_change: set reference= and condition=')
    res = int(params['resolution'])
    samples = [s for s in ds.samples() if s.condition in (ref, cond) and s.has_layer(res)]
    if params.get('samples') not in (None, 'all'):
        keep = set(params['samples'])
        samples = [s for s in samples if s.name in keep]
    if not any(s.condition == ref for s in samples) or not any(s.condition == cond for s in samples):
        raise hic.MeasureError(f'compartment_segment_change: no map at {res} bp for {ref} or {cond} in {ds.name}')
    common = {'resolution': res, 'chroms': params['chroms']}
    results = {}
    split = results['split'] = _check(hic, 'split', hic.measure(
        'compartment_split_half', ds, samples=samples, seed=int(params['seed']), **common))
    halves = split.tables('halves')
    maps = {h: _half_samples(split, samples, h, res) for h in (1, 2)}
    fold_rows, cover, whole_rows = [], [], []
    settings = cuts(params)
    for found in (1, 2):
        read = 3 - found
        tag = f'half{found}'
        base = results[f'baseline_{tag}'] = _check(hic, f'baseline_{tag}', hic.measure(
            'compartment_baseline', ds, samples=maps[found], balancing='cis_ice', label=f'segments_{tag}',
            **common))
        ratios = _check(hic, 'ratios', hic.measure(
            'ab_contact_ratio', ds, samples=maps[read], classes=base, balancing='cis_ice',
            label=f'segments_read_half{read}', **common))
        results[f'contact_half{read}'] = ratios
        whole_rows += [{'fold': tag, 'sample': r['sample'], 'condition': r.get('condition'),
                        **{v: r.get(v) for v, _, _ in WHOLE}} for r in ratios.values()]
        track, shared = tracks_table(halves, ratios.tables('ab_ratio'), samples, read, folder / f'tracks_half{read}.tsv')
        for k, (pieces, min_bins) in enumerate(settings):
            cut = '' if k == 0 else f'_p{pieces}_m{min_bins}'
            segments = _check(hic, 'segments', hic.measure(
                'compartment_segments', ds, track=base, pieces=pieces, min_bins=min_bins, label=f'segments_{tag}{cut}'))
            results[f'segments_{tag}{cut}'] = segments
            parts = next(iter(segments.jobs.values())).facts['chromosome_parts']
            scopes = {chrom: part for part, chroms in parts.items() for chrom in chroms}
            sites, c = supported_sites(segments, shared, res, folder, f'{tag}{cut}', scopes)
            cover += [{**x, 'pieces': pieces, 'min_bins': min_bins} for x in c]
            profiles = {}
            for column in PROFILE_COLUMNS:
                key = f'profile_{tag}{cut}_{column}'
                prof = results[key] = _check(hic, key, hic.measure(
                    'site_track_profile', ds, tracks=track, sites=sites, mode='scale_regions', flank=0, body_bins=1,
                    bin_size=res, support='every_sample', column=column, permutation='none',
                    label=f'segments_{tag}{cut}_{column}'))
                profiles[column] = _read(prof.table('per_site'))
            fold_rows += [{'fold': tag, 'pieces': pieces, 'min_bins': min_bins, **r} for r in profile_values(profiles, scopes)]
    components = [f'{v}_{part}' for v in VALUES for part in ('same', 'opposite')]
    cols = ['sample', 'condition', 'track', 'scope', 'weighting', 'A_centre', 'A_edge', 'B_centre', 'B_edge',
            'A_centre_minus_edge', 'B_centre_minus_edge']
    value_fields = cols + components
    _write(folder / 'per_sample_by_fold.tsv', fold_rows or [{}], ['fold', 'pieces', 'min_bins', *value_fields])
    _write(folder / 'segments_read.tsv', cover or [{}],
           ['fold', 'pieces', 'min_bins', 'class', 'scope', 'segments', 'segments_read'])
    main_cut = settings[0]
    every = average_folds(fold_rows)
    rows = [{k: v for k, v in r.items() if k not in ('pieces', 'min_bins')} for r in every
            if (r['pieces'], r['min_bins']) == main_cut]
    _write(folder / 'values.tsv', rows or [{}], value_fields)
    whole = whole_class(whole_rows)
    _write(folder / 'whole_class.tsv', whole or [{}], ['sample', 'condition', 'A_mean', 'B_mean', 'segregation'])
    comparisons, effects, grouped = {}, {}, {}
    for r in every:
        key = (r['pieces'], r['min_bins'], r['track'], r['scope'], r['weighting'])
        grouped.setdefault(key, []).append(r)
    for key, mine in sorted(grouped.items()):
        pieces, min_bins, name, scope, weight = key
        for v in VALUES:
            label = f'p{pieces}_m{min_bins}_{name}_{scope}_{weight}_{v}'
            try:
                comparison = hic.compare({r['sample']: r[v] for r in mine}, ds, value=v,
                                         reference=ref, conditions=[cond], label=label)
            except hic.MeasureError as exc:
                comparison = str(exc)
            comparisons[key + (v,)] = comparison
            primary = _prim(comparison, cond)
            ref_values = [r[v] for r in mine if r['condition'] == ref]
            cond_values = [r[v] for r in mine if r['condition'] == cond]
            limits = (min(cond_values) - max(ref_values), max(cond_values) - min(ref_values)) \
                if ref_values and cond_values else (None, None)
            effects[key + (v,)] = {
                'pieces': pieces, 'min_bins': min_bins, 'track': name, 'scope': scope, 'weighting': weight,
                'value': v, 'effect': primary.get('effect'), 'p': primary.get('p'),
                'sample_difference_low': limits[0], 'sample_difference_high': limits[1],
                'reference_libraries': len(ref_values), 'condition_libraries': len(cond_values),
                'main': key[:2] == main_cut}
    for v, _, _ in WHOLE:
        try:
            comparisons[('whole', v)] = hic.compare({r['sample']: r[v] for r in whole}, ds, value=f'whole_{v}',
                                                    reference=ref, conditions=[cond], label=f'whole_class_{v}')
        except hic.MeasureError as exc:
            comparisons[('whole', v)] = str(exc)
    if settings[1:]:
        fields = ['pieces', 'min_bins', 'track', 'scope', 'weighting', 'value', 'effect', 'p',
                  'sample_difference_low', 'sample_difference_high', 'reference_libraries', 'condition_libraries',
                  'main']
        _write(folder / 'across.tsv', list(effects.values()) or [{}], fields)
    results['comparisons'] = comparisons
    e1_scale = params.get('e1_scale') or 'raw'
    if e1_scale not in E1_TRACK_FOR_SCALE:
        raise hic.MeasureError(f'compartment_segment_change: unknown e1_scale={e1_scale!r} (expected raw or unit_rms)')
    readings, forks, columns = _records(rows, [c for c in cover if (c['pieces'], c['min_bins']) == main_cut],
                                        comparisons, ref, cond, settings, effects, e1_scale=e1_scale)
    by_condition = {c: len({r['sample'] for r in rows if r['condition'] == c}) for c in (ref, cond)}
    return hic.QueryResult('compartment_segment_change', folder, results, gates=[], readings=readings, forks=forks,
                           design=f'{ref} {by_condition[ref]} and {cond} {by_condition[cond]} libraries with both '
                                  'folds; condition tests over registered biological units',
                           subject=f'{cond} vs {ref}, pieces {main_cut[0]}, min_bins {main_cut[1]}', columns=columns,
                           more=[('across.tsv', 'both weightings and every compared cut')] if settings[1:] else [],
                           detail=_detail(rows))


# ---------------------------------------------------------------------------------------------------- records
def _reading_turned(c, cond, sign):
    """_reading with the effect's sign turned when sign is -1 (B read so that a larger value is further into B)."""
    r = _prim(c, cond)
    if not r:
        return 'not compared'
    e = _f(r.get('effect'))
    e = '' if e is None else f'{sign * e:+.3g}'
    return f'{e} (no test)' if _f(r.get('p')) is None else f'{e} (p {_fmt(r.get("p"), 3)})'


def _direction(row):
    lo, hi, effect = (_f(row.get(k)) for k in ('sample_difference_low', 'sample_difference_high', 'effect'))
    if lo is None or hi is None or effect is None:
        return None
    return 1 if lo > 0 and effect > 0 else -1 if hi < 0 and effect < 0 else None


# the reading rules a centre-edge change is read under besides the main one (per segment, E1, the main cut): what the
# choice turns on
CHOOSE_BY = {
    'weighting': 'per segment counts each segment once (the many short ones near A/B crossings), per base weighs the '
                 'few long ones: give the one the question means',
    'track': 'E1 reads each half\'s own axis, the contact preference the contacts to A over B on the other half\'s '
             'classes: which one the question means is not settled by the data',
    'cut': 'how a segment is cut into centre and edges, and how short a run still counts (pieces, min_bins): set the '
           'cut the question names'}


def _alternatives(key, settings):
    """Other ways to read the selected per-segment track. The E1 scales answer separate questions."""
    pieces, min_bins, track, scope, weight, value = key
    yield (pieces, min_bins, track, scope, 'bp', value), 'weighting'
    if track != 'contact':
        yield (pieces, min_bins, 'contact', scope, weight, value), 'track'
    for cut in settings[1:]:
        yield (*cut, track, scope, weight, value), 'cut'


def _records(rows, cover, comparisons, ref, cond, settings, effects, *, e1_scale='raw'):
    """Show both E1 scales together for each part and weighting. The selected scale still anchors comparisons
    against contact preference, other cuts and the other weighting."""
    main = settings[0]
    R, F, columns = [], [], {}
    sec = f'whole_class (held-out whole classes, {cond} minus {ref})'
    for v, say, sign in WHOLE:
        c = comparisons.get(('whole', v))
        if not isinstance(c, (str, type(None))):
            R.append(hicpage.reading(say, _reading_turned(c, cond, sign), section=sec, table='whole_class.tsv'))
    folds = {}
    for c in cover:
        folds.setdefault((c['class'], c['scope']), []).append(f'{c["segments_read"]} of {c["segments"]}')
    sec = f'segments (centre and both edges read in every library; pieces {main[0]}, min_bins {main[1]})'
    for (cls, scope), v in sorted(folds.items()):
        R.append(hicpage.reading(f'{cls} {scope}', ', '.join(v) + ' segments (fold 1, fold 2)', section=sec,
                                 table='segments_read.tsv'))
    keys = {}

    def add(key, section):
        row = effects.get(key)
        if not row or key in keys:
            return
        pieces, min_bins, track, scope, weight, value = key
        d = _direction(row)
        k = 'centre_edge:' + ':'.join(map(str, key))
        label = f'{value.replace("_", " ")} · {TRACK_LABELS[track]}'
        if weight == 'bp':
            label += ', per base'
        if key[:2] != main:
            label += f', pieces {pieces}, min_bins {min_bins}'
        lo, hi = (_signed(row.get(f'sample_difference_{end}')) for end in ('low', 'high'))
        basis = f'[{lo}, {hi}]' if lo and hi else ''
        if lo and hi and row.get('reference_libraries') == row.get('condition_libraries') == 1:
            basis = 'single value (one map per side)'
        if track == 'E1_unit_rms' and d:
            raw = effects.get((pieces, min_bins, 'E1', scope, weight, value))
            if raw and _direction(raw) == -d:
                basis += ', opposite direction to raw E1'
        R.append(hicpage.reading(label, _signed(row.get('effect')) or 'unavailable', basis,
                                 section=section, key=k, conclusion={1: 'up', -1: 'down'}.get(d, ''),
                                 table='across.tsv' if key[:2] != main else 'values.tsv'))
        keys[key] = k

    for scope in sorted({r['scope'] for r in rows}):
        sections = {}
        for weight, name in (('segment', 'per segment'), ('bp', 'per base')):
            sec = f'centre_edge, {scope} ({cond} minus {ref}, {name})'
            sections[weight] = sec
            columns[sec] = (f'{cond} minus {ref}', 'sample differences (each condition library minus each reference library)')
            for v, track in product(VALUES, TRACK_LABELS):
                add((*main, track, scope, weight, v), sec)

        for track, v in product((E1_TRACK_FOR_SCALE[e1_scale], 'contact'), VALUES):
            key = (*main, track, scope, 'segment', v)
            direction = _direction(effects.get(key) or {})
            if not direction:
                continue
            beside = {}
            for other, choice in _alternatives(key, settings):
                if _direction(effects.get(other) or {}) != -direction:
                    continue
                if choice == 'cut':
                    for t in (E1_TRACK_FOR_SCALE.values() if track != 'contact' else ('contact',)):
                        add((*other[:2], t, scope, 'segment', v), sections['segment'])
                beside.setdefault(choice, []).append(keys[other])
            for choice, others in beside.items():
                F.append(hicpage.fork(f'{TRACK_LABELS[track]}: {v.replace("_", " ")}, {scope}, by {choice}',
                                      [keys[key], *others], choose_by=CHOOSE_BY[choice]))
    return R, F, columns


def _detail(rows):
    L = ['## Per sample (both folds averaged; values.tsv)', '',
         '| track | scope | weighting | sample | condition | ' + ' | '.join(VALUES) + ' |',
         '|---|---|---|---|---|' + '---|' * len(VALUES)]
    for r in sorted(rows, key=lambda r: (r['track'], r['scope'], r['weighting'], r['condition'], r['sample'])):
        L.append(f'| {r["track"]} | {r["scope"]} | {r["weighting"]} | {r["sample"]} | {r["condition"]} | '
                 + ' | '.join(_fmt(r[v], 4) for v in VALUES) + ' |')
    L += ['', 'Tables: values.tsv (per sample, the main cut), whole_class.tsv (the whole classes), '
              'per_sample_by_fold.tsv (each fold and cut), segments_read.tsv (segments kept), '
              'tracks_half1.tsv and tracks_half2.tsv (the held-out tracks), half*_<class>_<part>.tsv (the intervals read).']
    return '\n'.join(L)
