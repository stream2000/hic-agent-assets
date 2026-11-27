"""compartment_comparison: the verified composition (see compartment_comparison.yaml). Host-side Python only: every
number comes from a measure's recipe in its image or from hicrun.compare; this file binds them and writes REPORT.md."""
import csv
import json
import math
import statistics
from pathlib import Path


def _read(path):
    with open(path) as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _fmt(x, digits=4):
    v = _f(x)
    if v is None:
        return '' if x in (None, '') else str(x)
    return f'{v:.{digits}g}'


def _md_table(rows, cols, names=None):
    if not rows:
        return ['(none)']
    names = names or cols
    out = ['| ' + ' | '.join(names) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        out.append('| ' + ' | '.join(_fmt(r.get(c, '')) for c in cols) + ' |')
    return out


def _check(hic, step, result):
    """Stop at a failed step: a sample left out of E1 or a baseline changes the design of every comparison after it."""
    if getattr(result, 'errors', None):
        raise hic.MeasureError(f'compartment_comparison: step {step} failed ({len(result.errors)} job(s)): '
                               + '; '.join(e.splitlines()[0] for e in result.errors[:3]))
    return result


def run(hic, ds, params, folder):
    ref, cond = params['reference'], params['condition']
    for name, value in (('reference', ref), ('condition', cond)):
        if value not in ds.conditions:
            raise hic.MeasureError(f'compartment_comparison: {name}={value!r} is not a condition of {ds.name}; '
                                   f'conditions: {ds.conditions}')
    others = params['others']
    if others in ('all', None):
        others = [c for c in ds.conditions if c not in (ref, cond)]
    elif isinstance(others, str):
        others = [others]
    common = {'resolution': int(params['resolution']), 'chroms': params['chroms']}

    def with_map(cs):
        return [s for s in ds.samples(condition=cs) if s.has_layer(common['resolution'])]

    main = with_map([ref, cond])
    other = with_map(others) if others else []
    if params.get('samples') not in (None, 'all'):
        keep = set(params['samples'])
        main = [s for s in main if s.name in keep]
        other = [s for s in other if s.name in keep]
    samples = main + other
    results = {}

    # a gene annotation only adds genes per bin and the gene rho of each vector to the facts (E1 unchanged); without it
    # the eigenvector jobs keep their keys
    genes = {'genes': params['genes']} if params.get('genes') not in (None, '', 'none') else {}
    e1 = _check(hic, 'compartment_eigenvector', hic.measure('compartment_eigenvector', ds, samples=samples, **common,
                                                            **genes))
    results['e1'] = e1
    ok = [s for s in samples if s.name in e1.tables()]
    missing = [s.name for s in samples if s.name not in e1.tables()]
    if missing:
        why = [n for n in e1.notes if any(m in n for m in missing)]
        raise hic.MeasureError(f'compartment_comparison: no E1 for {", ".join(missing)} (every comparison after this step '
                               'would change design without them): ' + ('; '.join(w.splitlines()[0] for w in why[:3])
                                                                         or 'see the compartment_eigenvector card'))
    ref_s = [s for s in ok if s.condition == ref]
    cond_s = [s for s in ok if s.condition == cond]
    base_ref = hic.measure('compartment_baseline', ds, samples=ref_s, label='reference', **common)
    base_cond = hic.measure('compartment_baseline', ds, samples=cond_s, label='condition', **common)
    # the selection-independent track: E1 of one map pooled over both compared conditions, so no condition alone chose
    # the A/B bins every sample is read on (the reference baseline favours the reference: its samples are members)
    base_all = hic.measure('compartment_baseline', ds, samples=ref_s + cond_s, label='pooled', **common)
    results.update(baseline_reference=base_ref, baseline_condition=base_cond, baseline_pooled=base_all)
    results['profiles'] = hic.measure('compartment_profiles', ds, samples=ok, tracks=e1, reference=base_ref,
                                      chrom=params['profile_chrom'])
    results['concordance'] = hic.measure('e1_concordance', ds, samples=ok, tracks=e1, reference=base_ref,
                                         reference_condition=ref)
    results['ab_ratio'] = hic.measure('ab_contact_ratio', ds, samples=ok, classes=base_ref, **common)
    results['ab_ratio_pooled'] = hic.measure('ab_contact_ratio', ds, samples=ok, classes=base_all, label='pooled',
                                             **common)
    results['strength_own'] = hic.measure('compartment_strength', ds, samples=ok, track=e1, grouping='own',
                                          label='own', **common)
    results['strength_pooled'] = hic.measure('compartment_strength', ds, samples=ok, track=base_all,
                                             grouping='pooled', label='pooled', **common)
    results['strength_baseline'] = hic.measure('compartment_strength', ds, samples=ok, track=base_ref,
                                               grouping='baseline', label='baseline', **common)
    results['contact_change'] = hic.measure('class_contact_change', ds, samples=ref_s + cond_s,
                                            classes={ref: base_ref, cond: base_cond}, plot_chrom=params['contact_chrom'],
                                            reference=ref, condition=cond, **common)
    for step, res in results.items():
        _check(hic, step, res)
    gene_axis = _gene_axis(hic, ds, e1, ok, base_ref, ref, folder)
    if gene_axis.get('result') is not None:
        results['concordance_gene_axis'] = gene_axis['result']

    # one row per sample with every per-sample value
    table = {s.name: {'sample': s.name, 'condition': s.condition, 'unit': s.unit,
                      'stratum': s.stratum(ds.stratum_field(main) or '') if ds.stratum_field(main) else '',
                      'pair_with': s.pair_with} for s in ok}
    for row in results['ab_ratio'].values():
        table[row['sample']].update(segregation=row['segregation'], A_mean_abs=row['A_mean_abs'],
                                    B_mean_abs=row['B_mean_abs'])
    for row in results['ab_ratio_pooled'].values():
        table[row['sample']]['segregation_pooled'] = row['segregation']
    for key in ('strength_own', 'strength_pooled', 'strength_baseline'):
        for row in results[key].values():
            table[row['sample']][key] = row['strength']
    per_chrom = _per_chrom(results, ok, folder)
    for row in results['concordance'].values():
        if row['sample'] in table:
            table[row['sample']].update(r_to_ref_samples=row['mean_r_to_reference'],
                                        switched_to_ref_samples=row['mean_switched_to_reference'],
                                        own_control=row.get('own_control', ''),
                                        r_to_own_control=row.get('r_to_own_control', ''),
                                        switched_to_own_control=row.get('switched_to_own_control', ''))
    conc_job = next(iter(results['concordance'].jobs.values()))
    if conc_job.tables.get('agreement'):
        for row in _read(conc_job.tables['agreement']):
            if row['sample'] in table:
                table[row['sample']].update(same_sign=row['same_sign'], r_with_baseline=row['r_with_reference'])
    for row in results['contact_change'].values():
        if row['sample'] in table:
            tag = 'ref' if row['classes_from'] == ref else 'cond'
            table[row['sample']][f'chr_seg_{tag}_classes'] = row['segregation_ratio']
    rows = list(table.values())
    values_path = folder / 'values.tsv'
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with values_path.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=keys, delimiter='\t')
        w.writeheader()
        w.writerows(rows)

    # comparisons over independent units, with the registry's strata and pairs
    # selection-independent readings first: classes no single condition chose (own E1, or a track pooled over both
    # compared conditions); then the readings on the reference baseline's classes, which favour the reference
    metrics = [('strength_own', 'saddle strength, each sample grouped by its own E1 [classes chosen by no condition]'),
               ('strength_pooled', f'saddle strength, every sample grouped by the E1 of the {ref} + {cond} pooled map '
                                   '[classes chosen by no condition]'),
               ('segregation_pooled', 'mean(A score) - mean(B score) of the A/B contact ratio on the pooled-map classes '
                                      '[classes chosen by no condition]'),
               ('segregation', f'mean(A score) - mean(B score) against the {ref} baseline (A/B contact ratio) '
                               f'[classes chosen on {ref}]'),
               ('strength_baseline', f'saddle strength, every sample grouped by the {ref} baseline [classes chosen on {ref}]'),
               ('A_mean_abs', f'mean |score| of A bins [classes chosen on {ref}]'), ('B_mean_abs', f'mean |score| of B bins [classes chosen on {ref}]'),
               ('r_to_ref_samples', f'mean Pearson r of E1 with the {ref} samples one by one (self and own unit left out)'),
               ('switched_to_ref_samples', f'mean fraction of bins with another A/B sign than each {ref} sample (self and own unit left out)'),
               ('chr_seg_ref_classes', f'(AA+BB)/(2AB) mean O/E, all chosen chromosomes, with the reference baseline classes '
                                       f'[classes chosen on {ref}]'),
               ('chr_seg_cond_classes', f'(AA+BB)/(2AB) mean O/E, all chosen chromosomes, with the condition baseline classes '
                                        f'[classes chosen on {cond}]')]
    strata = None if params['strata'] in (None, 'none') else params['strata']
    comparisons = {}
    for metric, _ in metrics:
        vals = {r['sample']: _f(r.get(metric)) for r in rows if _f(r.get(metric)) is not None}
        conds = [cond] + [c for c in others if any(s.condition == c and s.name in vals for s in ok)]
        if metric.startswith('chr_seg'):
            conds = [cond]
        try:
            comparisons[metric] = hic.compare(vals, ds, value=metric, reference=ref, conditions=conds, strata=strata,
                                              label=metric)
        except hic.MeasureError as exc:
            comparisons[metric] = str(exc)
    results['comparisons'] = comparisons
    _report(hic, ds, params, folder, results, rows, metrics, comparisons, ref, cond, others, ok, per_chrom, gene_axis)
    return hic.QueryResult('compartment_comparison', folder, results)


def _per_chrom(results, ok, folder):
    """{grouping: path} of a sample x chromosome table of saddle strength (by_chrom.tsv of each grouping's jobs), and
    {grouping: {chrom: {condition: [values]}}} for the report."""
    cond_of = {s.name: s.condition for s in ok}
    paths, values = {}, {}
    for key in ('strength_own', 'strength_pooled', 'strength_baseline'):
        res = results[key]
        wide, chroms = {}, []
        for label, job in res.jobs.items():
            if 'by_chrom' not in job.tables:
                continue
            for r in _read(job.tables['by_chrom']):
                wide.setdefault(label, {'sample': label, 'condition': cond_of.get(label, '')})[r['chrom']] = r['strength']
                chroms += [r['chrom']] if r['chrom'] not in chroms else []
                values.setdefault(key, {}).setdefault(r['chrom'], {}).setdefault(cond_of.get(label, ''), []).append(
                    _f(r['strength']))
        if not wide:
            continue
        path = folder / f'per_chrom_{key}.tsv'
        with path.open('w', newline='') as handle:
            w = csv.DictWriter(handle, fieldnames=['sample', 'condition', *chroms], delimiter='\t')
            w.writeheader()
            w.writerows(wide.values())
        paths[key] = path
    return {'paths': paths, 'values': values}


# compartment_eigenvector region facts that carry the gene-density correlation of each leading vector (Spearman rho of
# genes per bin with each E<i>_raw column as written in the e1 table) and the vector that follows gene density best
GENE_RHOS, GENE_BEST = 'gene_rhos', 'best_gene_vector'


def _region_rows(rows, region):
    """Rows of one eigenvector region: the whole chromosome, or start/end when the facts give them (arms)."""
    if region.get('start') is not None and region.get('end') is not None:
        lo, hi = int(region['start']), int(region['end'])
        return [r for r in rows if r['chrom'] == region['chrom'] and lo <= int(r['start']) < hi]
    if region['region'] == region['chrom']:
        return [r for r in rows if r['chrom'] == region['chrom']]
    return None


def _gene_axis(hic, ds, e1, ok, base_ref, ref, folder):
    """Switching under another axis choice (E1 stays the default): per sample, every region where another leading vector
    follows gene density better than the chosen one takes that vector, signed so that it rises with gene density; the
    same e1_concordance call on these tracks gives the switching counts beside the default ones. Off-axis regions by GC
    are listed when the facts carry no gene correlation."""
    info = {'gc_off_axis': {}, 'swapped': {}, 'unplaced': [], 'has_genes': False, 'result': None, 'error': ''}
    tracks = []
    out = folder / 'gene_axis_tracks'
    paths = e1.tables()
    for s in ok:
        job = e1.jobs[s.name]
        facts = job.facts or {}
        regions = facts.get('regions') or []
        off = facts.get('regions_where_another_vector_follows_gc_better') or []
        if off and facts.get('orientation', 'gc') == 'gc':
            info['gc_off_axis'][s.name] = list(off)
        swap = []
        for r in regions:
            rhos, best = r.get(GENE_RHOS), r.get(GENE_BEST)
            if rhos is None and best is None:
                continue
            info['has_genes'] = True
            if best and best != r.get('chosen') and _f((rhos or {}).get(best)) is not None:
                swap.append((r, best, 1.0 if _f(rhos[best]) >= 0 else -1.0))
        if not swap:
            tracks.append((s, paths[s.name]))
            continue
        rows = _read(paths[s.name])
        for r, best, sign in swap:
            within = _region_rows(rows, r)
            if within is None:
                info['unplaced'].append(f'{s.name} {r["region"]}')
                continue
            for row in within:
                v = _f(row.get(f'{best}_raw'))
                row['E1'] = '' if v is None else repr(sign * v)
            info['swapped'].setdefault(s.name, []).append(f'{r["region"]} {best}')
        out.mkdir(exist_ok=True)
        new = out / f'{s.name}.tsv'
        with new.open('w', newline='') as handle:
            w = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
            w.writeheader()
            w.writerows(rows)
        tracks.append((s, new))
    if info['swapped']:
        given = [{'label': s.name, 'path': str(path), 'group': s.condition, 'unit': s.unit, 'pair_with': s.pair_with or ''}
                 for s, path in tracks]
        try:
            info['result'] = _check(hic, 'e1_concordance (gene-density axis)', hic.measure(
                'e1_concordance', ds, samples=ok, tracks=given, reference=base_ref, reference_condition=ref,
                label='gene_axis'))
        except hic.MeasureError as exc:
            info['error'] = str(exc).splitlines()[0]
    return info


def _direction(rows, cond):
    """(A->B bins, B->A bins) of one condition in consensus_switches rows, or None."""
    for r in rows:
        if r['condition'] == cond:
            ab = _f(r.get('n_start_A')) * _f(r.get('A_to_B')) if _f(r.get('n_start_A')) is not None else None
            ba = _f(r.get('n_start_B')) * _f(r.get('B_to_A')) if _f(r.get('n_start_B')) is not None else None
            if ab is not None and ba is not None:
                return round(ab), round(ba)
    return None


def _axis_lines(results, gene_axis, sw, ref):
    """The axis-sensitivity line of the switching section."""
    def side(ab, ba):
        return 'A->B more' if ab > ba else 'B->A more' if ba > ab else 'equal'

    if not gene_axis['has_genes']:
        if not gene_axis['gc_off_axis']:
            return []
        n = len(gene_axis['gc_off_axis'])
        some = sorted({x for v in gene_axis['gc_off_axis'].values() for x in v})
        return ['Axis: in ' + f'{n} sample(s) another leading vector follows GC better than E1 in ' + ', '.join(some[:12])
                + (' ...' if len(some) > 12 else '') + '. Switching counts on those chromosomes follow the vector '
                'chosen there (E1 here, the default). genes=<GTF/GFF or gene table> adds the switch counts with the '
                'vector that follows gene density best there.', '']
    if not gene_axis['swapped']:
        return ['Axis: the vector that follows gene density best is the chosen one in every region of every sample, '
                'so the switching counts have no other axis reading.', '']
    if gene_axis['result'] is None:
        return [f'Axis: switching with the gene-density-aligned vector was not read: {gene_axis["error"]}', '']
    alt = _switching({'concordance': gene_axis['result']}, None, ref, [])
    regions = sorted({x for v in gene_axis['swapped'].values() for x in v})
    L = ['Axis (E1 stays the default): with the leading vector that follows gene density best in the regions where it '
         'is not the chosen one (' + ', '.join(regions[:12]) + (' ...' if len(regions) > 12 else '') +
         f'; {len(gene_axis["swapped"])} sample(s)), replicate-consistent switches from {ref}:']
    for r in sw:
        a, b = _direction(sw, r['condition']), _direction(alt, r['condition'])
        if a is None or b is None:
            continue
        L.append(f'- {r["condition"]}: E1 A->B {a[0]} / B->A {a[1]} ({side(*a)}); gene-density-aligned A->B {b[0]} / '
                 f'B->A {b[1]} ({side(*b)}): the larger direction '
                 + ('is the same' if side(*a) == side(*b) else 'changes') + '.')
    if gene_axis['unplaced']:
        L.append('- regions without coordinates in the facts kept E1: ' + ', '.join(gene_axis['unplaced'][:8]))
    return L + ['']


def _switching(results, cond, ref, others):
    """Rows of the replicate-consistent switching table (e1_concordance consensus_switches.tsv)."""
    conc = results['concordance']
    job = next(iter(conc.jobs.values()))
    if 'consensus_switches' not in job.tables:
        return []
    order = {c: i for i, c in enumerate([cond] + list(others))}
    return sorted(_read(job.tables['consensus_switches']), key=lambda r: order.get(r['condition'], 99))


def _corr_summary(path, groups):
    rows = _read(path)
    names = [k for k in rows[0] if k not in ('', 'Unnamed: 0')]
    index_key = [k for k in rows[0] if k not in names][0] if any(k not in names for k in rows[0]) else None
    out = {}
    for r in rows:
        a = r[index_key] if index_key is not None else r[names[0]]
        for b in names:
            if a >= b:
                continue
            v = _f(r[b])
            if v is None:
                continue
            ga, gb = groups.get(a, '?'), groups.get(b, '?')
            key = ' / '.join(sorted({ga, gb})) if ga != gb else f'within {ga}'
            out.setdefault(key, []).append(v)
    return [{'pairs': k, 'n_pairs': len(v), 'median_r': statistics.median(v), 'min_r': min(v), 'max_r': max(v)}
            for k, v in sorted(out.items())]


def _per_sample_r(conc, conds):
    """One row per sample: median r with each condition's samples (e1_concordance by_condition.tsv), reference first."""
    job = next(iter(conc.jobs.values()))
    if 'by_condition' not in job.tables:
        return []
    rows = _read(job.tables['by_condition'])
    present = list(dict.fromkeys(r['against'] for r in rows))
    order = [c for c in conds if c in present] + [c for c in present if c not in conds]
    wide = {}
    for r in rows:
        wide.setdefault(r['sample'], {'sample': r['sample'], 'condition': r['condition']})[f'r with {r["against"]}'] = (
            r['median_r'] if r['n'] not in ('0', '') else '')
    rank = {c: i for i, c in enumerate(order)}
    out = sorted(wide.values(), key=lambda w: (rank.get(w['condition'], 99), w['sample']))
    return [{'sample': w['sample'], 'condition': w['condition'], **{f'r with {c}': w.get(f'r with {c}', '') for c in order}}
            for w in out]


def _report(hic, ds, params, folder, results, rows, metrics, comparisons, ref, cond, others, ok, per_chrom, gene_axis):
    L = [f'# A/B compartments: {cond} vs {ref} ({ds.name})', '']
    n = {c: sorted({s.unit for s in ok if s.condition == c}) for c in [ref, cond] + list(others)}
    L += [f'Samples with E1: {len(ok)}. Independent units per condition: '
          + '; '.join(f'{c} {len(u)}' for c, u in n.items() if u) + '.',
          *[line for line in {getattr(c, 'design', {}).get('unit_line', '') for c in comparisons.values()} if line][:1],
          f'Strata (from the registry): {ds.stratum_field([s for s in ok if s.condition in (ref, cond)]) or "none"}. '
          f'Registered pairs: ' + (', '.join(f'{s.name}/{s.pair_with}' for s in ok if s.pair_with) or 'none') + '.',
          f'Baseline: E1 of the pooled map of the {len(results["baseline_reference"].params.get("_members", []))} {ref} '
          f'samples (fixed A/B classes for every sample). Resolution {params["resolution"]} bp, chromosomes '
          f'{params["chroms"]}.', '']
    L += ['Read first:',
          f'- Under the comparisons, values marked [classes chosen by no condition] group bins by each sample\'s own E1 '
          f'or by the E1 of one map pooled over {ref} and {cond}; values marked [classes chosen on {ref}] use the {ref} baseline, whose members are '
          f'the {ref} samples, so {ref} reads more segregated by construction there. A change that holds only on the '
          f'{ref} classes is a change of those bins, not of compartmentalization as a whole.',
          f'- One fixed class set for every sample (the A/B contact ratio of Johnstone et al. 2020 is read this way, on the '
          f'{ref} classes): segregation, chr_seg_ref_classes and strength_baseline use the {ref} classes and favour {ref}; '
          f'segregation_pooled and strength_pooled use the classes of the {ref} + {cond} pooled map, which neither '
          f'condition chose; chr_seg_cond_classes uses the {cond} classes and favours {cond}. "The change on fixed class '
          'sets" below puts them side by side: a change of one sign on all of them does not come from the choice of '
          'classes.',
          '- Switching: the primary reading counts bins whose samples agree in each condition (below); the per-sample '
          'switched fractions include the sign noise of bins with E1 near 0, which the mixed shares measure.']
    not_finite = {}
    for metric, _ in metrics:
        bad = tuple(r['sample'] for r in rows if r.get(metric) not in (None, '') and _f(r.get(metric)) is None)
        if bad:
            not_finite.setdefault(bad, []).append(metric)
    for bad, names in not_finite.items():
        L.append(f'- {", ".join(names)} {"is" if len(names) == 1 else "are"} not a finite number for {", ".join(bad)}; '
                 f'those samples are left out of {"its" if len(names) == 1 else "their"} comparison (the measure\'s per-bin '
                 f'table shows which bins are not finite).')
    L.append('')
    sw = _switching(results, cond, ref, others)
    if sw:
        L += [f'## A/B switching that replicates agree on ({ref} -> each condition)', '',
              f'A bin is A (or B) in a condition when every sample of that condition has that E1 sign there, mixed when '
              f'they disagree. Start = the class in {ref}. Fractions of the bins with a class in both conditions.', '']
        L += _md_table(sw, ['condition', 'n_samples_reference', 'n_samples_condition', 'n_start_A', 'A_retained', 'A_to_B',
                            'A_to_mixed', 'n_start_B', 'B_retained', 'B_to_A', 'B_to_mixed', 'consistent_bins',
                            'switched_consistent', 'mixed_share_reference', 'mixed_share_condition', 'weak_bins',
                            'switched_mean_sign_weak', 'switched_mean_sign_all'])
        conc_job = next(iter(results['concordance'].jobs.values()))
        L += ['', 'switched_consistent: among bins consistent in both conditions. weak bins: mixed in either; there '
                  'switched_mean_sign_weak compares condition-mean signs. switched_mean_sign_all: condition-mean sign over '
                  'every bin (the plain reading, noise included). Per bin: '
              f'{conc_job.tables.get("consensus_bins")}; by |E1| quintile: {conc_job.tables.get("switching_by_strength")}.', '']
        L += _axis_lines(results, gene_axis, sw, ref)
    fixed = [('segregation', f'{ref} baseline', ref), ('chr_seg_ref_classes', f'{ref} baseline', ref),
             ('strength_baseline', f'{ref} baseline', ref), ('segregation_pooled', f'{ref} + {cond} pooled map', 'neither'),
             ('strength_pooled', f'{ref} + {cond} pooled map', 'neither'), ('chr_seg_cond_classes', f'{cond} baseline', cond)]
    frow = []
    for metric, classes, favours in fixed:
        c = comparisons.get(metric)
        prim = [] if isinstance(c, str) or c is None else [
            r for r in c.rows if r.get('contrast', '').startswith(cond) and str(r.get('primary', '')).lower() == 'true']
        r = prim[0] if prim else {}
        frow.append({'value': metric, 'classes from': classes, 'favours': favours, 'test': r.get('test', 'not compared'),
                     'n_ref': r.get('n_reference', ''), 'n_cond': r.get('n_condition', ''), 'effect': r.get('effect', ''),
                     'p': r.get('p', ''), 'p_floor': r.get('p_floor', '')})
    L += [f'## The change on fixed class sets ({cond} vs {ref}, primary rows)', '',
          'Every sample read on one set of A/B bins; the classes come from the map named. Effects are condition minus '
          'reference; all rows are in the comparisons table below.', '']
    L += _md_table(frow, ['value', 'classes from', 'favours', 'test', 'n_ref', 'n_cond', 'effect', 'p', 'p_floor'])
    L += ['']
    L += ['## Comparisons (condition vs reference, over independent units)', '',
          'effect = condition minus reference (Hodges-Lehmann shift for rank-sum rows, mean pair difference for pairs). '
          'p_floor is the smallest p the design allows. q_bh: Benjamini-Hochberg within each value\'s call.', '']
    crow = []
    for metric, says in metrics:
        c = comparisons.get(metric)
        if isinstance(c, str) or c is None:
            crow.append({'value': metric, 'scope': 'not compared', 'test': c or ''})
            continue
        for r in c.rows:
            if not r.get('contrast', '').startswith(cond):
                continue
            crow.append({'value': metric, 'scope': r.get('scope', ''), 'test': r.get('test', ''),
                         'primary': 'yes' if str(r.get('primary', '')).lower() == 'true' else '',
                         'n_ref': r.get('n_reference', ''), 'n_cond': r.get('n_condition', ''),
                         'effect': r.get('effect', ''), 'p': r.get('p', ''), 'p_floor': r.get('p_floor', ''),
                         'q_bh': r.get('q_bh', ''), 'pairs': r.get('pair_differences', '')[:200],
                         'note': r.get('note', '')})
    L += _md_table(crow, ['value', 'scope', 'test', 'primary', 'n_ref', 'n_cond', 'effect', 'p', 'p_floor', 'q_bh', 'pairs', 'note'])
    L += ['', 'What the values are:', *[f'- {m}: {s}' for m, s in metrics], '']

    L += ['## Per sample', '', f'All values: {folder}/values.tsv', '']
    cols = ['sample', 'condition', 'unit', 'stratum', 'strength_own', 'strength_pooled', 'segregation_pooled',
            'segregation', 'strength_baseline', 'A_mean_abs', 'B_mean_abs', 'r_to_ref_samples', 'switched_to_ref_samples',
            'switched_to_own_control',
            'same_sign', 'r_with_baseline', 'chr_seg_ref_classes', 'chr_seg_cond_classes']
    order = {c: i for i, c in enumerate([ref, cond] + list(others))}
    L += _md_table(sorted(rows, key=lambda r: (order.get(r['condition'], 99), r.get('stratum', ''), r['sample'])), cols)
    L += ['', f'same_sign and r_with_baseline: agreement of the sample\'s E1 with the {ref} baseline; the {ref} samples '
              'are members of that baseline, so their agreement is higher by construction (not compared). '
              f'r_to_ref_samples and switched_to_ref_samples read every sample the same way against the {ref} samples.', '']
    own = [r for r in rows if r.get('own_control') and _f(r.get('switched_to_own_control')) is not None]
    if own:
        # within a registered pair: the sample against its own control only (no donor difference); one value per
        # (condition, unit), the pairs of one unit averaged; a within-pair difference already, so not sent to compare
        per = {}
        for r in own:
            per.setdefault((r['condition'], r.get('unit') or r['sample']), []).append(
                (_f(r['switched_to_own_control']), _f(r.get('r_to_own_control'))))
        L += [f'## Within registered pairs (each sample against its own {ref} control)', '',
              'One row per condition and unit (pairs of one unit averaged). Read beside switched_to_ref_samples: the '
              'difference between the two is the part of that reading that comes from other donors.', '']
        L += _md_table([{'condition': c, 'unit': u, 'pairs': len(v),
                         'switched_to_own_control': statistics.mean(a for a, _ in v),
                         'r_to_own_control': statistics.mean(b for _, b in v if b is not None) if any(b is not None for _, b in v) else ''}
                        for (c, u), v in sorted(per.items())],
                       ['condition', 'unit', 'pairs', 'switched_to_own_control', 'r_to_own_control'])
        L += ['']

    if others:
        L += [f'## Other conditions against {ref}', '']
        orow = []
        for metric, _ in [m for m in metrics if not m[0].startswith('chr_seg')]:
            c = comparisons.get(metric)
            if isinstance(c, str) or c is None:
                continue
            for r in c.rows:
                if any(r.get('contrast', '').startswith(o + ' vs') for o in others):
                    orow.append({'value': metric, 'contrast': r['contrast'], 'test': r.get('test', ''),
                                 'n_cond': r.get('n_condition', ''), 'effect': r.get('effect', ''),
                                 'values': r.get('values', '')[:160]})
        L += _md_table(orow, ['value', 'contrast', 'test', 'n_cond', 'effect', 'values'])
        L += ['']

    vals = per_chrom['values']
    if vals:
        conds = [c for c in [ref, cond] + list(others) if any(c in v for g in vals.values() for v in g.values())]
        L += ['## Compartment strength per chromosome (median over samples)', '',
              'Each chromosome\'s saddle is the sum of its regions\' own saddles. own and pooled are the classes no '
              f'condition chose; baseline the {ref} classes. Per sample: '
              + ', '.join(f'{k}: {p}' for k, p in per_chrom['paths'].items())
              + ' (one column per chromosome; give a column to hic compare to test it).', '']
        crow = []
        chroms = list(next(iter(vals.values())))
        for ch in chroms:
            r = {'chrom': ch}
            for key, short in (('strength_own', 'own'), ('strength_pooled', 'pooled'), ('strength_baseline', 'baseline')):
                for c in conds:
                    v = [x for x in vals.get(key, {}).get(ch, {}).get(c, []) if x is not None]
                    r[f'{short} {c}'] = statistics.median(v) if v else ''
            crow.append(r)
        L += _md_table(crow, list(crow[0]))
        L += ['']

    conc = results['concordance']
    groups = {s.name: s.condition for s in ok}
    L += ['## Track concordance', '']
    try:
        L += _md_table(_corr_summary(conc.table('correlation'), groups), ['pairs', 'n_pairs', 'median_r', 'min_r', 'max_r'])
        per = _per_sample_r(conc, [ref, cond] + list(others))
        if per:
            L += ['', 'Per sample: the median Pearson r of its E1 with the samples of each condition (itself and its own unit '
                      f'left out; n in by_condition.tsv). A sample\'s r with {ref} reads against the r within {ref}.', '']
            L += _md_table(per, list(per[0]))
        clus = _read(conc.table('clustering'))
        L += ['', 'Clustering leaf order (complete linkage on 1 - r): '
              + ', '.join(f'{r["sample"]} ({r["group"]})' for r in clus), '']
    except Exception as exc:  # report the gap, keep the rest
        L += [f'(concordance tables unreadable: {exc})', '']

    cc = results['contact_change']
    L += [f'## Contact change by class pair ({cond} / {ref}, mean O/E maps, all chosen chromosomes)', '']
    try:
        cc_job = next(iter(cc.jobs.values()))
        L += _md_table([r for r in _read(cc.table('blocks')) if r['scope'] == 'genome'],
                       ['classes_from', 'block', 'mean_log2fc', 'median_log2fc', 'fraction_up', 'pixels'])
        L += ['', f'Per chromosome: {cc.table("blocks")} (scope column). Figure ({cc_job.facts.get("plot_chrom")}): '
              f'{cc_job.files.get("plot")}', '']
    except Exception as exc:
        L += [f'(contact change unreadable: {exc})', '']
    prof = results['profiles']
    prof_job = next(iter(prof.jobs.values()))
    L += [f'## Profiles along {prof_job.facts.get("chrom")}', '',
          f'Figure: {prof_job.files.get("plot")}; values: {prof.table()}', '']

    L += ['## Facts to read', '']
    facts = []
    for key, res in results.items():
        if hasattr(res, 'errors'):
            facts += [f'{key}: FAILED {e.splitlines()[0]}' for e in res.errors]
            facts += [f'{key}: {x}' for x in res.notes]
            for job in res.jobs.values():
                facts += [f'{key} {job.label}: {x}' for x in job.notes]
    e1 = results['e1']
    weak = sorted({j.label for j in e1.jobs.values() if j.facts.get('regions_abs_gc_rho_below_0.2')})
    facts += [f'E1 regions with |rho(GC)| < 0.2 in: {", ".join(weak)}'] if weak else []
    L += [f'- {x}' for x in facts[:80]] or ['- none']
    L += ['', '## Definitions and files', '']
    for key, res in results.items():
        if hasattr(res, 'folder') and hasattr(res, 'record'):
            L.append(f'- {key}: {res.record.get("title")} -- card {res.folder}/CARD.md')
    for metric, c in comparisons.items():
        if not isinstance(c, str):
            L.append(f'- compare {metric}: {c.folder}/CARD.md')
    L += ['', 'Limits: the baseline is the E1 of the reference samples\' pooled map and favours them; the pooled track of '
              'both conditions is weighted by depth; copy-number changes move E1 and contact frequencies and are not '
              'corrected; the replicate-consistent class is stricter with more samples per condition.']
    (folder / 'REPORT.md').write_text('\n'.join(L) + '\n')
