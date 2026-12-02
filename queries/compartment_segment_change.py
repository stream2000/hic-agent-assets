"""compartment_segment_change: the verified composition (see compartment_segment_change.yaml). Host-side Python only:
every number comes from a measure's recipe in its image or from compare; this file binds them, averages the two folds
per sample and writes REPORT.md."""
import csv
import dataclasses
import math
import statistics

PARTS = ('A_centre', 'A_edge', 'B_centre', 'B_edge')
VALUES = PARTS + ('A_centre_minus_edge', 'B_centre_minus_edge')
TRACKS = (('E1', 'E1', 'E1 of the held-out half (compartment_split_half halves.tsv)'),
          ('contact', 'score', 'contact preference of the held-out half (ab_contact_ratio score: log2 O/E to A minus '
                               'to B, on the discovery half\'s classes)'))
WEIGHTINGS = (('segment', 'per segment'), ('bp', 'per base'))
WHOLE = (('A_mean', 'A', 1), ('B_mean', 'B (sign turned)', -1), ('segregation', 'segregation (A minus B)', 1))
KEY = ('track', 'scope', 'sample', 'condition', 'weighting', 'pieces', 'min_bins')
X_NAMES = ('X', 'chrX')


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


def _scope(chrom):
    return 'X' if str(chrom) in X_NAMES else 'autosomes'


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
    """One long table of the held-out half: per bin and sample its E1 (halves.tsv E1_half<half>) and its contact
    preference (ab_ratio.tsv score), on the bins where every sample has both (one support for every sample and both
    tracks). Returns (path, {(chrom, start)} of those bins)."""
    per = {}
    for s in samples:
        e1 = {(r['chrom'], int(r['start']), int(r['end'])): _f(r.get(f'E1_half{half}')) for r in _read(halves[s.name])}
        sc = {(r['chrom'], int(r['start']), int(r['end'])): _f(r.get('score')) for r in _read(ratios[s.name])}
        per[s.name] = {k: (e1[k], sc.get(k)) for k in e1 if e1[k] is not None and sc.get(k) is not None}
    shared = sorted(set.intersection(*(set(v) for v in per.values())), key=lambda k: (k[0], k[1]))
    rows = [{'chrom': k[0], 'start': k[1], 'end': k[2], 'sample': s.name, 'condition': s.condition,
             'E1': per[s.name][k][0], 'score': per[s.name][k][1]} for s in samples for k in shared]
    _write(path, rows or [{}], ['chrom', 'start', 'end', 'sample', 'condition', 'E1', 'score'])
    return path, {(k[0], k[1]) for k in shared}


def supported_sites(segs, shared, res, folder, tag):
    """The centre and edge tables of compartment_segments, kept for the segments whose centre and both edges have a
    value in every sample (every bin of each part in `shared`), so centre and edge are read on the same segments in
    every sample. Returns ({set: path}, [coverage rows])."""
    tables = {p: _read(segs.table(p)) for p in PARTS}
    by_name = {}
    for rows in tables.values():
        for r in rows:
            by_name.setdefault(r['name'], []).append(r)
    good = {n for n, rows in by_name.items()
            if all((r['chrom'], b) in shared for r in rows for b in range(int(r['start']), int(r['end']), res))}
    sites, cover = {}, []
    for p, rows in tables.items():
        sites[p] = _write(folder / f'{tag}_{p}.tsv', [r for r in rows if r['name'] in good] or [{}],
                          ['chrom', 'start', 'end', 'name'])
    for cls in 'AB':
        for scope in ('autosomes', 'X'):
            called = [r for r in tables[f'{cls}_centre'] if _scope(r['chrom']) == scope]
            if called:
                cover.append({'fold': tag, 'class': cls, 'scope': scope, 'segments': len(called),
                              'segments_read': sum(r['name'] in good for r in called)})
    return sites, cover


def per_sample(per_site):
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
        key = (_scope(r['chrom']), r['sample'], r['condition'], cls, part, r['site'])
        pieces.setdefault(key, []).append((v if cls == 'A' else -v, int(r['end']) - int(r['start'])))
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
                    **{v: statistics.fmean(d[v] for d in data) for v in VALUES}})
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
            'compartment_baseline', ds, samples=maps[found], balance_scope='cis-only', label=f'segments_{tag}',
            **common))
        ratios = _check(hic, 'ratios', hic.measure(
            'ab_contact_ratio', ds, samples=maps[read], classes=base, balance_scope='cis-only',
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
            sites, c = supported_sites(segments, shared, res, folder, f'{tag}{cut}')
            cover += [{**x, 'pieces': pieces, 'min_bins': min_bins} for x in c]
            for name, column, _ in TRACKS:
                prof = results[f'profile_{tag}{cut}_{name}'] = _check(hic, f'profile_{tag}{cut}_{name}', hic.measure(
                    'site_track_profile', ds, tracks=track, sites=sites, mode='scale_regions', flank=0, body_bins=1,
                    bin_size=res, support='every_sample', column=column, permutation='none',
                    label=f'segments_{tag}{cut}_{name}'))
                fold_rows += [{'fold': tag, 'track': name, 'pieces': pieces, 'min_bins': min_bins, **r}
                              for r in per_sample(_read(prof.table('per_site')))]
    _write(folder / 'per_sample_by_fold.tsv', fold_rows)
    _write(folder / 'segments_read.tsv', cover)
    main_cut = settings[0]
    every = average_folds(fold_rows)
    rows = [{k: v for k, v in r.items() if k not in ('pieces', 'min_bins')} for r in every
            if (r['pieces'], r['min_bins']) == main_cut]
    cols = ['sample', 'condition', 'track', 'scope', 'weighting', 'A_centre', 'A_edge', 'B_centre', 'B_edge',
            'A_centre_minus_edge', 'B_centre_minus_edge']
    _write(folder / 'values.tsv', rows or [{}], cols)
    whole = whole_class(whole_rows)
    _write(folder / 'whole_class.tsv', whole or [{}], ['sample', 'condition', 'A_mean', 'B_mean', 'segregation'])
    comparisons = {}
    for r0 in {(r['track'], r['scope'], r['weighting']) for r in rows}:
        mine = [r for r in rows if (r['track'], r['scope'], r['weighting']) == r0]
        for v in VALUES:
            try:
                comparisons[r0 + (v,)] = hic.compare({r['sample']: r[v] for r in mine}, ds, value=v, reference=ref,
                                                     conditions=[cond], label=f'{"_".join(r0)}_{v}')
            except hic.MeasureError as exc:
                comparisons[r0 + (v,)] = str(exc)
    for v, _, _ in WHOLE:
        try:
            comparisons[('whole', v)] = hic.compare({r['sample']: r[v] for r in whole}, ds, value=f'whole_{v}',
                                                    reference=ref, conditions=[cond], label=f'whole_class_{v}')
        except hic.MeasureError as exc:
            comparisons[('whole', v)] = str(exc)
    across = []
    for pieces, min_bins in settings[1:]:
        for name, _, _ in TRACKS:
            for w, _ in WEIGHTINGS:
                mine = [r for r in every if (r['pieces'], r['min_bins'], r['track'], r['scope'], r['weighting'])
                        == (pieces, min_bins, name, 'autosomes', w)]
                for cls in 'AB':
                    v = f'{cls}_centre_minus_edge'
                    try:
                        c = hic.compare({r['sample']: r[v] for r in mine}, ds, value=v, reference=ref,
                                        conditions=[cond], label=f'p{pieces}_m{min_bins}_{name}_{w}_{v}')
                    except hic.MeasureError as exc:
                        c = str(exc)
                    comparisons[('across', pieces, min_bins, name, w, v)] = c
                    prim = _prim(c, cond)
                    across.append({'pieces': pieces, 'min_bins': min_bins, 'track': name, 'weighting': w, 'value': v,
                                   'effect': prim.get('effect'), 'p': prim.get('p')})
    for name, _, _ in TRACKS:
        for w, _ in WEIGHTINGS:
            for cls in 'AB':
                v = f'{cls}_centre_minus_edge'
                prim = _prim(comparisons.get((name, 'autosomes', w, v)), cond)
                across.insert(0, {'pieces': main_cut[0], 'min_bins': main_cut[1], 'track': name, 'weighting': w,
                                  'value': v, 'effect': prim.get('effect'), 'p': prim.get('p'), 'main': True})
    _write(folder / 'across.tsv', across or [{}], ['pieces', 'min_bins', 'track', 'weighting', 'value', 'effect', 'p',
                                                   'main'])
    results['comparisons'] = comparisons
    forks = []
    answer = _answer(params, rows, [c for c in cover if (c['pieces'], c['min_bins']) == main_cut], comparisons, ref,
                     cond, forks, settings)
    _report(params, folder, answer, rows)
    return hic.QueryResult('compartment_segment_change', folder, results, answer='\n'.join(answer),
                           problems=[hic.problem(measure='compartment_segment_change', **f) for f in forks])


# ---------------------------------------------------------------------------------------------------- answer block
def _prim(c, cond):
    if c is None or isinstance(c, str):
        return {}
    rows = [r for r in c.rows if r.get('contrast', '').startswith(cond + ' vs')]
    prim = [r for r in rows if str(r.get('primary', '')).lower() == 'true']
    return (prim or rows or [{}])[0]


def _reading(c, cond):
    r = _prim(c, cond)
    if not r:
        return 'not compared'
    e = _signed(r.get('effect'))
    return f'{e} (no test)' if _f(r.get('p')) is None else f'{e} (p {_fmt(r.get("p"), 3)})'


def _reading_turned(c, cond, sign):
    """_reading with the effect's sign turned when sign is -1 (B read so that a larger value is further into B)."""
    r = _prim(c, cond)
    if not r:
        return 'not compared'
    e = _f(r.get('effect'))
    e = '' if e is None else f'{sign * e:+.3g}'
    return f'{e} (no test)' if _f(r.get('p')) is None else f'{e} (p {_fmt(r.get("p"), 3)})'


def _sign(c, cond):
    v = _f(_prim(c, cond).get('effect'))
    return None if v is None or v == 0 else (1 if v > 0 else -1)


def _across_lines(comparisons, settings, ref, cond, forks):
    """Per track and class, the centre-minus-edge change per segment at the main cut and at every other cut read
    beside it (across.tsv has both weightings), whether its sign holds, and a fork where it turns."""
    if len(settings) < 2:
        return []
    main = settings[0]
    L = []
    for name, _, _ in TRACKS:
        parts = []
        for cls in 'AB':
            v = f'{cls}_centre_minus_edge'
            at = [(main, comparisons.get((name, 'autosomes', 'segment', v)))] + [
                (x, comparisons.get(('across', x[0], x[1], name, 'segment', v))) for x in settings[1:]]
            signs = {x: _sign(c, cond) for x, c in at}
            known = {s for s in signs.values() if s is not None}
            turned = [x for x, sg in signs.items() if sg is not None and signs[main] is not None and sg != signs[main]]
            say = ('the sign holds at every cut' if len(known) == 1 and None not in signs.values() else
                   'the sign turns at ' + ', '.join(f'pieces {x[0]} min_bins {x[1]}' for x in turned) if turned else
                   'not every cut has a value')
            parts.append(f'{cls} centre minus edge ' + ', '.join(
                f'{"main " if x == main else ""}pieces {x[0]} min_bins {x[1]} {_reading(c, cond)}' for x, c in at)
                + f': {say}')
            if turned:
                forks.append(dict(
                    kind='depends on choice', object=f'{cls} centre against edge by cut ({name})',
                    text=f'The change of {cls} centre minus edge per segment on the {name} track turns sign with the cut: '
                         + ', '.join(f'pieces {x[0]} min_bins {x[1]} {_reading(c, cond)}' for x, c in at) + '.',
                    means='where the centre ends and the edge begins (pieces), or which runs count as segments '
                          '(min_bins), moves the answer for this class: the data do not settle it',
                    action='give the main cut and the cut where it turns, each named; set the cut the question names '
                           'when it names one',
                    unit='readings', items=[v]))
        L.append(f'- Across the cut and the segment length ({name}, per segment; both weightings in across.tsv): '
                 + '; '.join(parts) + '. The answer gives the main cut and says whether the direction holds at the '
                 'others; where it turns, it gives both.')
    return L


def _answer(params, rows, cover, comparisons, ref, cond, forks, settings=None):
    """The answer block: the whole classes on the held-out half (no segments: whether the separation changed), then
    per track (E1 and contact preference, both main: which track the question means is a fork the data do not settle)
    each class's centre-minus-edge change per segment and per base, the parts it comes from, and a fork where the two
    weightings or the two tracks give opposite signs; the X apart when it was chosen; the other cuts read beside the
    main one, with a fork where a sign turns."""
    settings = settings or [(int(params['pieces']), int(params['min_bins']))]
    units = {c: len({r['sample'] for r in rows if r['condition'] == c and r['scope'] == 'autosomes'}) for c in (ref, cond)}
    any_c = next((c for c in comparisons.values() if not isinstance(c, str)), None)
    r0 = _prim(any_c, cond)
    design = f'Design: {ref} {units[ref]} and {cond} {units[cond]} samples'
    design += ('; no test over units (fewer than three a side), values only.' if _f(r0.get('p')) is None else
               f'; {r0.get("test")}, smallest p {_fmt(r0.get("p_floor"), 3)}. Each p below is that test.')
    L = ['## For your answer', '', design, '']
    if any(not isinstance(comparisons.get(('whole', v)), (str, type(None))) for v, _, _ in WHOLE):
        L += ['**whole_class**: whether the separation of the classes changed, before where it sits',
              f'- Main reading, the contact preference of the whole classes on the held-out half ({cond} minus {ref}; '
              'ab_contact_ratio on the discovery half\'s classes, every bin of the class, no segments; both folds '
              'averaged; whole_class.tsv): ' + ', '.join(
                  f'{say} {_reading_turned(comparisons.get(("whole", v)), cond, sign)}' for v, say, sign in WHOLE)
              + '. A larger A, a larger B (sign turned) or a larger segregation is a class keeping more to itself.', '']
    folds = {}
    for c in cover:
        folds.setdefault((c['class'], c['scope']), []).append(f'{c["segments_read"]} of {c["segments"]}')
    L += ['**segments**: which segments are read',
          f'- Drawn on the map pooled over every sample\'s half 1 (compartment_baseline), read on each sample\'s half 2, '
          f'then the reverse; each sample\'s two folds averaged. Kept where the centre and both edges have a value in '
          f'every sample (pieces {params["pieces"]}, min_bins {params["min_bins"]}, {int(params["resolution"]) // 1000} '
          f'kb): ' + '; '.join(f'{cls} {scope} ' + ', '.join(v) + ' segments (fold 1, fold 2)'
                               for (cls, scope), v in sorted(folds.items())) + '.', '']
    L.append(f'**centre_edge**: whether a change sits in segment centres or at their edges ({cond} minus {ref}; B with '
             'its sign turned, so for both classes a larger value is further into the class)')
    scopes = ['autosomes'] + (['X'] if any(r['scope'] == 'X' for r in rows) else [])
    for scope in scopes:
        for name, _, what in TRACKS:
            got = lambda w, v: comparisons.get((name, scope, w, v))
            if all(got(w, 'A_centre_minus_edge') is None for w, _ in WEIGHTINGS):
                continue
            head = ('- Main reading, ' if scope == 'autosomes' else f'- The X apart, ') + f'{what}: '
            L.append(head + '; '.join(
                f'{cls} centre minus edge ' + ', '.join(f'{say} {_reading(got(w, f"{cls}_centre_minus_edge"), cond)}'
                                                        for w, say in WEIGHTINGS) for cls in 'AB')
                     + '. Where it comes from (per segment): ' + ', '.join(
                f'{p.replace("_", " ")} {_signed(_prim(got("segment", p), cond).get("effect"))}' for p in PARTS) + '.')
            for cls in 'AB':
                s = {w: _sign(got(w, f'{cls}_centre_minus_edge'), cond) for w, _ in WEIGHTINGS}
                if None not in s.values() and len(set(s.values())) > 1 and scope == 'autosomes':
                    forks.append(dict(
                        kind='depends on choice', object=f'{cls} centre against edge by weighting ({name})',
                        text=f'The change of {cls} centre minus edge on the {name} track has opposite signs per segment '
                             f'({_reading(got("segment", f"{cls}_centre_minus_edge"), cond)}) and per base '
                             f'({_reading(got("bp", f"{cls}_centre_minus_edge"), cond)}).',
                        means='short and long segments move differently: equal weight per segment reads the many short '
                              'ones, per base the few long ones',
                        action='give both and say which one a claim uses; the segment length (min_bins) changes the mix',
                        unit='readings', items=[f'{cls}_centre_minus_edge']))
    for cls in 'AB':
        s = {name: _sign(comparisons.get((name, 'autosomes', 'segment', f'{cls}_centre_minus_edge')), cond)
             for name, _, _ in TRACKS}
        if None not in s.values() and len(set(s.values())) > 1:
            forks.append(dict(
                kind='depends on choice', object=f'{cls} centre against edge by track',
                text=f'The change of {cls} centre minus edge per segment has opposite signs on E1 '
                     f'({_reading(comparisons.get(("E1", "autosomes", "segment", f"{cls}_centre_minus_edge")), cond)}) '
                     f'and on the contact preference ('
                     f'{_reading(comparisons.get(("contact", "autosomes", "segment", f"{cls}_centre_minus_edge")), cond)}).',
                means='E1 is the axis of each half\'s own contact pattern, the contact preference the bin\'s contacts '
                      'to A over B on the discovery half\'s classes: two readings of how far a bin sits in its class',
                action='give the track the question names, or both with their evidence; say which one each claim uses',
                unit='readings', items=[f'{cls}_centre_minus_edge']))
    L += _across_lines(comparisons, settings, ref, cond, forks)
    L += ['', f'Not run: another resolution (a decision, hic describe compartment_segment_change --detail)'
              + ('' if len(settings) > 1 else '; another cut or segment length (pieces_across, min_bins_across)')
              + '. Steps already run are reused.']
    return L


def _report(params, folder, answer, rows):
    L = [f'# Compartment segments, centre against edge: {params["condition"]} vs {params["reference"]}', '', *answer, '',
         '## Per sample (both folds averaged; values.tsv)', '',
         '| track | scope | weighting | sample | condition | ' + ' | '.join(VALUES) + ' |',
         '|---|---|---|---|---|' + '---|' * len(VALUES)]
    for r in sorted(rows, key=lambda r: (r['track'], r['scope'], r['weighting'], r['condition'], r['sample'])):
        L.append(f'| {r["track"]} | {r["scope"]} | {r["weighting"]} | {r["sample"]} | {r["condition"]} | '
                 + ' | '.join(_fmt(r[v], 4) for v in VALUES) + ' |')
    L += ['', 'Tables: values.tsv (per sample, the main cut), whole_class.tsv (the whole classes), across.tsv (every cut), '
              'per_sample_by_fold.tsv (each fold and cut), segments_read.tsv (segments kept), '
              'tracks_half1.tsv and tracks_half2.tsv (the held-out tracks), half*_<class>_<part>.tsv (the intervals read).']
    (folder / 'REPORT.md').write_text('\n'.join(L) + '\n')
