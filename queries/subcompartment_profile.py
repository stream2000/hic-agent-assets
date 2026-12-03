"""subcompartment_profile: the verified composition (see subcompartment_profile.yaml). Host-side Python only: every
number comes from a measure's recipe in its image; this file binds them and writes REPORT.md."""
import csv
import math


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
    return f'{v:.{digits}g}'


def _check(hic, step, result):
    if result.errors:
        raise hic.MeasureError(f'subcompartment_profile: step {step} failed: '
                               + '; '.join(e.splitlines()[0] for e in result.errors[:3]))
    return result


def run(hic, ds, params, folder):
    res = int(params['resolution'])
    samples = [s for s in ds.samples() if s.has_layer(res)]
    if params.get('samples') not in (None, 'all'):
        keep = set(params['samples'])
        samples = [s for s in samples if s.name in keep]
    if not samples:
        raise hic.MeasureError(f'subcompartment_profile: no sample of {ds.name} has a map at {res} bp')
    results = {}
    # one balancing for the whole query: the E1 that orients the states reads the weight the states read (a carried
    # Juicer vector needs no ICE of a .hic map; Juicer's own eigenvector reads KR); the default keeps ICE for both
    same = {'weight': params['weight']} if str(params['weight']) != 'weight' else {}
    # with a gene table the E1 step also reads each region's leading vectors against genes per bin (axes.tsv: the axis
    # stays E1, so where another vector follows genes a class's A/B side there depends on the axis)
    axis_genes = {'genes': params['genes']} if params.get('genes') else {}
    e1 = _check(hic, 'compartment_eigenvector', hic.measure('compartment_eigenvector', ds, samples=samples,
                                                            resolution=res, **same, **axis_genes))
    results['e1'] = e1
    states = _check(hic, 'subcompartment_states', hic.measure(
        'subcompartment_states', ds, samples=samples, e1=e1, resolution=res, n_states=int(params['n_states']),
        weight=params['weight'], sweep=bool(params['sweep']), **_cutoff(params)))
    results['states'] = states
    results.update(_profiles(hic, ds, params, samples, states))
    local = params.get('local_chromosomes') or []
    if isinstance(local, str):
        local = [local]
    # Use one fit per requested chromosome, including when two spellings name the same autosome.
    local = list(dict.fromkeys('chr' + str(chrom).lower().removeprefix('chr') for chrom in local))
    local_k = params['local_n_states'] if params['local_n_states'] is not None else params['n_states']
    for chrom in local:
        prefix = f'local_{chrom}'
        local_states = _check(hic, prefix, hic.measure(
            'subcompartment_states', ds, samples=samples, e1=e1, resolution=res,
            row_scope='single_chromosome', focal_chromosome=str(chrom),
            missing_cutoff=float(params['local_missing_cutoff']), weight=params['weight'],
            n_states=int(local_k), sweep=bool(params['local_sweep'])))
        results[prefix] = local_states
        results.update({f'{prefix}_{key}': value
                        for key, value in _profiles(hic, ds, params, samples, local_states).items()})
    answer = _answer(params, results, samples, local)
    _report(params, folder, results, samples, local, answer)
    return hic.QueryResult('subcompartment_profile', folder, results, answer='\n'.join(answer))


def _cutoff(params):
    # the states measure's own default (0.3) stays out of its call, so a default call keeps its job key
    value = params.get('missing_cutoff')
    return {} if value is None or float(value) == 0.3 else {'missing_cutoff': float(value)}


def _answer(params, results, samples, local):
    """The result answer block: for each sample the fit (call) and its classes by size and A/B side (subclasses), and the
    qualifiers the fit itself gives (the BIC minimum away from k, odd-even pairs that are not mutual best). Naming the
    classes is a reading of the profile tables in the query report, not part of the block."""
    L = ['## For your answer', '',
         'Bins are the units of the signal, interval and expression tests and are not independent: read the ratios, auc '
         'and rho for size. The classes are not named (A1, A2, B1 ...): the profile tables in the query report are for '
         'naming them.', '']
    for sample in samples:
        job = results['states'].jobs[sample.name]
        summary = _read(job.tables['summary'])[0]
        classes = _read(job.tables['classes'])
        L.append(f'**call** ({sample.name}): k = {summary["n_states"]} classes from trans contacts, '
                 f'{summary["bins_classified"]} bins classified ({_fmt(summary["fraction_retained"])} of the chosen '
                 'bins).')
        try:
            kept = float(summary['fraction_retained'])
        except (TypeError, ValueError):
            kept = None
        if kept is not None and kept < 1:
            cut = params.get('missing_cutoff')
            cut = 0.3 if cut is None else float(cut)
            L.append(f'- The other {_fmt(1 - kept)} are on trans rows with more than {_fmt(cut)} of their contacts '
                     'missing (missing_cutoff; Rao et al. 2014 used 0.3) and get no class: the classes and every '
                     'profile below are of the classified bins (per chromosome: retention.tsv). '
                     + ('missing_cutoff=0.5 keeps more sparse rows; say' if cut < 0.5 else 'Say')
                     + ' how the cutoff changes the contrast your question asks for.')
        k = str(summary['n_states'])
        status = dict(x.split(':', 1) for x in str(summary.get('bic_status') or '').split(',') if ':' in x)
        away = [f'{fit} at k = {k_min} ({status.get(fit, "")})' for fit, k_min in
                (x.split(':', 1) for x in str(summary.get('bic_k_min') or '').split(',') if ':' in x)
                if k_min != k and status.get(fit) != 'no_sweep']
        if away:
            L.append(f'- BIC is lowest for {"; ".join(away)}, not at the k = {k} used (Rao et al. 2014 chose five by '
                     'inspection): say which k the classes come from.')
        if str(summary.get('all_selected_converged')) == 'False':
            L.append('- A selected fit did not converge (fits.tsv, converged).')
        if summary.get('mutual_best_pairs') not in (None, '', k):
            L.append(f'- {summary["mutual_best_pairs"]} of {summary["n_states"]} odd-even class pairs are mutual best '
                     'partners (matching.tsv names the others).')
        L.append(f'**subclasses** ({sample.name}): ' + '; '.join(
            f"{c['class']} {_fmt(float(c['n_bases']) / 1e6, 4)} Mb, {c['side'] or c['side_status']}" for c in classes)
                 + '.')
        L.append('')
    if local:
        L.append(f'Local fits ({", ".join(local)}) are in the query report.')
    else:
        L.append('Not run: local fits of single autosomes (local_chromosomes=[...]).')
    L.append('')
    return L


def _profiles(hic, ds, params, samples, states):
    results = {}
    if params.get('signals'):
        results['signals'] = _check(hic, 'signal_by_class', hic.measure(
            'signal_by_class', ds, samples=samples, track=states, signals=dict(params['signals']), classes='labels',
            track_column='class'))
    if params.get('annotations'):
        results['annotations'] = _check(hic, 'interval_class_overlap', hic.measure(
            'interval_class_overlap', ds, samples=samples, track=states, annotations=dict(params['annotations'])))
    if params.get('genes'):
        kw = {'values': params['values']} if params.get('values') else {}
        results['expression'] = _check(hic, 'expression_by_compartment', hic.measure(
            'expression_by_compartment', ds, samples=samples, track=states, genes=params['genes'], classes='labels',
            track_column='class', value_column=params['value_column'], **kw))
    return results


def _report(params, folder, results, samples, local, answer=()):
    L = ['# Subcompartment profile', '', *answer,
         f'Samples: {", ".join(s.name for s in samples)}; {params["resolution"]} bp; k = {params["n_states"]}; '
         f'weight {params["weight"]}.', '',
         'Classes are clusters of trans contact profiles (Gaussian HMM, odd and even autosomes fitted against each '
         'other and paired by contacts). Their A/B side comes from the sample\'s E1. Naming them (A1, A2, B1 ...) is a '
         'reading of the profiles below, not part of the fit. Bins are the units of the tests and are not '
         'independent: read the ratios, auc and rho for size.', '']
    if not local:
        L += ['Set `local_chromosomes` to fit any selected autosome separately and profile its local classes.', '']
    for sample in samples:
        L += [f'## {sample.name}', '', '### Genome-wide classes', '']
        L += _profile_lines(params, results, sample.name, results['states'].jobs[sample.name])
        for chrom in local:
            prefix = f'local_{chrom}'
            L += [f'### Local classes on {chrom}', '',
                  'This fit uses contacts with the other autosomes and labels its own classes S1, S2, and so on.', '']
            profiles = {key: results[f'{prefix}_{key}'] for key in ('signals', 'annotations', 'expression')
                        if f'{prefix}_{key}' in results}
            L += _profile_lines(params, profiles, sample.name, results[prefix].jobs[sample.name], paired=False)
    (folder / 'REPORT.md').write_text('\n'.join(L) + '\n')


def _profile_lines(params, results, sample, job, paired=True):
    L = []
    classes = _read(job.tables['classes'])
    summary = _read(job.tables['summary'])[0]
    retention = (f'{summary["bins_classified"]} bins classified '
                 f'({_fmt(summary["fraction_retained"])} of the chosen bins kept after filtering).')
    L.append(retention)
    if paired:
        L.append(f'{summary["mutual_best_pairs"]} of {summary["n_states"]} odd-even pairs are mutual best '
                 'partners (matching.tsv).')
    L.append(f'BIC lowest at {summary["bic_k_min"]} ({summary["bic_status"]}).')
    L += ['', '| class | bins | Mb | mean E1 | rho(E1, member) | side |', '|---|---|---|---|---|---|']
    for c in classes:
        L.append(f"| {c['class']} | {c['n_bins']} | {_fmt(float(c['n_bases']) / 1e6, 4)} | {_fmt(c['mean_e1'])} | "
                 f"{_fmt(c['e1_correlation'])} | {c['side'] or c['side_status']} |")
    if 'signals' in results:
        rows = _read(results['signals'].jobs[sample].tables['tests'])
        names = list(dict.fromkeys(r['signal'] for r in rows))
        cls = [c['class'] for c in classes]
        L += ['', '#### Signals: class median over the median of all classified bins (difference for signed tracks); '
              '[auc vs the rest]', '', '| signal | ' + ' | '.join(cls) + ' |', '|---|' + '---|' * len(cls)]
        by = {(r['signal'], r['class_a']): r for r in rows}
        for n in names:
            cells = []
            for c in cls:
                r = by.get((n, c), {})
                mark = '' if _f(r.get('q')) is None or _f(r.get('q')) < 0.05 else ' (q>0.05)'
                kind = 'Δ' if r.get('estimate_kind') == 'difference' else ''
                cells.append(f"{kind}{_fmt(r.get('estimate'))} [{_fmt(r.get('auc'), 2)}]{mark}")
            L.append(f'| {n} | ' + ' | '.join(cells) + ' |')
    if 'annotations' in results:
        rows = _read(results['annotations'].jobs[sample].tables['overlap'])
        L += ['', '#### Interval sets: covered bases over the class share (ChromHMM fold) and over random placements',
              '', '| annotation | class | covered Mb | fold vs share | fold vs random | q |', '|---|---|---|---|---|---|']
        for r in rows:
            L.append(f"| {r['annotation']} | {r['class']} | {_fmt(float(r['covered_bp']) / 1e6, 4)} | "
                     f"{_fmt(r['fold_share'])} | {_fmt(r['fold_null'])} | {_fmt(r['q'], 2)} |")
    if 'expression' in results:
        rows = _read(results['expression'].jobs[sample].tables['tests'])
        L += ['', f'#### Expression ({params["value_column"]}) of the class\'s genes against all other classified genes',
              '', 'Two units: per gene (a typical gene of the class) and per bin (the summed values of a bin\'s genes: '
              'gene density times value per gene, a total of transcription only for a linear expression value).', '',
              '| class | genes | median | median of the rest | auc per gene | auc per bin | genes per bin (class / rest) |',
              '|---|---|---|---|---|---|---|']
        for r in rows:
            L.append(f"| {r['class_a']} | {r['n_a']} | {_fmt(r.get('median_a'))} | {_fmt(r.get('median_b'))} | "
                     f"{_fmt(r.get('auc'), 2)} | {_fmt(r.get('bin_auc'), 2)} | "
                     f"{_fmt(r.get('bin_genes_per_bin_a'), 2)} / {_fmt(r.get('bin_genes_per_bin_b'), 2)} |")
    L += ['', f'Tables: {job.folder}' if hasattr(job, 'folder') else '', '']
    return L
