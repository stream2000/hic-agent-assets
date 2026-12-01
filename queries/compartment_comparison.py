"""compartment_comparison: the verified composition (see compartment_comparison.yaml). Host-side Python only: every
number comes from a measure's recipe in its image or from hicrun.compare; this file binds them and writes REPORT.md: the
result answer block first (also the query's run log entry), then the tables."""
import csv
import io
import json
import math
import statistics
from pathlib import Path

from hicrun import blocks as hicblocks, result as hicresult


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


def _count(x):
    """A count as a whole number with thousands separators (13,440, not 1.344e+04)."""
    v = _f(x)
    return '' if v is None else f'{round(v):,}'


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

    # a gene annotation only adds genes per bin and the gene rho of each vector to the facts (E1 unchanged; the call
    # names the regions where another vector follows genes better); without it the eigenvector jobs keep their keys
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
    if e1.params.get('balance_scope') == 'cis-only':
        # one balancing for every step: when the eigenvector call read every map with cis-only weights (one map had
        # nothing else), the pooled maps, ratios, saddles and contact changes read the same weights
        common['balance_scope'] = 'cis-only'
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
    split_samples = _split_samples(params.get('split_half', 'auto'), ok, ref, cond, others)
    if split_samples:
        # within-map reproducibility where replicates cannot give it: each map's reads halved at random
        results['split'] = hic.measure('compartment_split_half', ds, samples=split_samples,
                                       resolution=common['resolution'], chroms=common['chroms'])
    for step, res in results.items():
        _check(hic, step, res)
    gene_axis = _gene_axis(hic, ds, e1, ok, base_ref, ref, folder, strength=common)
    if gene_axis.get('result') is not None:
        results['concordance_gene_axis'] = gene_axis['result']
    if gene_axis.get('strength') is not None:
        results['strength_own_gene_axis'] = gene_axis['strength']
    if any(r.get(GENE_RHOS_PC) is not None for j in e1.jobs.values() for r in (j.facts or {}).get('regions') or []):
        # the same reading with protein-coding genes per bin (the annotation's gene type), so the line can say whether
        # the switching direction depends on which genes are counted
        gene_axis['pc'] = _gene_axis(hic, ds, e1, ok, base_ref, ref, folder, keys=(GENE_RHOS_PC, GENE_BEST_PC),
                                     tag='gene_axis_protein_coding')
        if gene_axis['pc'].get('result') is not None:
            results['concordance_gene_axis_protein_coding'] = gene_axis['pc']['result']
    tracks_used = [(j.facts or {}).get('gene_track') for j in e1.jobs.values() if (j.facts or {}).get('gene_track')]
    gene_axis['track'] = tracks_used[0] if tracks_used else None

    # one row per sample with every per-sample value
    table = {s.name: {'sample': s.name, 'condition': s.condition, 'unit': s.unit,
                      'stratum': s.stratum(ds.stratum_field(main) or '') if ds.stratum_field(main) else '',
                      'pair_with': s.pair_with} for s in ok}
    for row in results['ab_ratio'].values():
        table[row['sample']].update(segregation=row['segregation'], A_mean_abs=row['A_mean_abs'],
                                    B_mean_abs=row['B_mean_abs'],
                                    **{k: row.get(k, '') for k in ('A_to_A', 'A_to_B', 'B_to_A', 'B_to_B')})
    for row in results['ab_ratio_pooled'].values():
        table[row['sample']]['segregation_pooled'] = row['segregation']
    for key in ('strength_own', 'strength_pooled', 'strength_baseline', 'strength_own_gene_axis'):
        for row in (results[key].values() if key in results else []):
            if row['sample'] in table:
                table[row['sample']][key] = row['strength']
    for row in results['strength_baseline'].values():
        # the saddle corners' mean O/E on the reference classes, set against the class-pair pixel means
        if row['sample'] in table:
            table[row['sample']].update({f'corner_{b}': row.get(b) for b in CORNER_BLOCKS})
    per_chrom = _per_chrom(results, ok, folder)
    for row in results['concordance'].values():
        if row['sample'] in table:
            table[row['sample']].update(r_to_ref_samples=row['mean_r_to_reference'],
                                        switched_to_ref_samples=row['mean_switched_to_reference'],
                                        direction_to_ref_samples=row.get('direction_to_reference', ''),
                                        direction_to_own_control=row.get('direction_to_own_control', ''),
                                        n_ref_compared=row.get('n_compared', ''),
                                        ref_same_unit_only=row.get('same_unit_only', ''),
                                        n_ref_other_stratum=row.get('n_other_stratum', ''),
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
    if 'split' in results:
        for row in results['split'].values():
            if row['sample'] in table:
                table[row['sample']].update(split_sign_agreement=row['sign_agreement'],
                                            strength_heldout=row['heldout_strength'],
                                            strength_insample_half=row['insample_strength'])
    field = ds.stratum_field(main)
    stratum_of = {s.name: s.stratum(field) for s in ok} if field else {}
    split_lines, split_rows, split_warn = _split_readings(results.get('split'), ok, ref, cond, others, folder, stratum_of,
                                                          off_axis=_off_axis_regions(e1))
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
               ('direction_to_ref_samples', f'mean (A->B - B->A) / bins against each {ref} sample, A and B on the {ref} '
                                            'sample (self and own unit left out)'),
               ('chr_seg_ref_classes', f'(AA+BB)/(2AB) mean O/E, all chosen chromosomes, with the reference baseline classes '
                                       f'[classes chosen on {ref}]'),
               ('chr_seg_cond_classes', f'(AA+BB)/(2AB) mean O/E, all chosen chromosomes, with the condition baseline classes '
                                        f'[classes chosen on {cond}]')]
    metrics += [(f'corner_{b}', f'mean O/E of the {b} saddle corner (compartment_strength corners) on the {ref} baseline '
                                f'[classes chosen on {ref}]') for b in CORNER_BLOCKS]
    if 'strength_own_gene_axis' in results:
        metrics.insert(1, ('strength_own_gene_axis', 'saddle strength, own classes on the gene axis (each region on the '
                                                     'leading vector that follows genes per bin best) [classes chosen by '
                                                     'no condition]'))
    if 'split' in results and all(s.name in results['split'].tables() for s in ok if s.condition == ref):
        metrics.insert(2, ('strength_heldout', 'saddle strength with the corner bins chosen on the other half of the '
                                               'map\'s reads (compartment_split_half; half depth) [classes chosen by no '
                                               'condition]'))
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
    parts, homologs = _parts(_call_chroms(results, per_chrom), _base_of(ds))
    forks = []
    answer = _answer(params, results, rows, comparisons, ref, cond, gene_axis, split_rows, split_warn, others,
                     per_chrom=per_chrom, parts=parts, homologs=homologs, forks=forks)
    _report(hic, ds, params, folder, results, rows, metrics, comparisons, ref, cond, others, ok, per_chrom, gene_axis,
            split_lines, answer)
    sw = [r for r in _switching(results, cond, ref, []) if r['condition'] == cond]
    return hic.QueryResult('compartment_comparison', folder, results, answer='\n'.join(answer),
                           problems=split_problems(hic.problem, split_rows, split_warn, cond)
                           + exchange_problems(hic.problem, results, comparisons, ref, cond)
                           + parts_problems(hic.problem, results, sw, per_chrom, parts, homologs, ref, cond)
                           + class_set_problems(hic.problem, class_set_rows(rows, ref, cond, others)[1], ref, cond)
                           + baseline_axis_problems(hic.problem, results, ref, cond)
                           + [hic.problem(measure='compartment_comparison', **f) for f in forks])


# the readings each baseline track groups the samples by (the track's own A/B classes)
BASELINE_READINGS = {
    'baseline_pooled': ('pooled', 'strength_pooled, segregation_pooled (the fixed_set main reading)'),
    'baseline_reference': ('reference', 'strength_baseline, segregation, A_mean_abs, B_mean_abs, chr_seg_ref_classes, '
                                        'the class contacts on the {ref} classes and the switching against the {ref} '
                                        'baseline'),
    'baseline_condition': ('condition', 'chr_seg_cond_classes and the class contacts on the {cond} classes'),
}


def baseline_off_axis(result):
    """[(region, chosen, best_gc_vector, {vector: gc rho})] of a compartment_baseline step: the regions of its pooled map
    where another leading vector follows GC per bin better than the axis used (its axes.tsv)."""
    out = []
    for job in (getattr(result, 'jobs', None) or {}).values():
        path = (job.tables or {}).get('axes')
        if not path or not Path(path).is_file():
            continue
        for r in _read(path):
            if r.get('best_gc_vector') not in (None, '', r.get('chosen')):
                rhos = {k[len('gc_rho_'):]: _f(v) for k, v in r.items() if k.startswith('gc_rho_') and _f(v) is not None}
                out.append((r['region'], r['chosen'], r['best_gc_vector'], rhos))
    return out


def baseline_axis_problems(problem, results, ref, cond):
    """a baseline track whose pooled map takes, in some region, a vector that GC follows less than another: every
    sample read on that track is classed there on that vector. The fact is the step's (its axes.tsv); the track is not
    changed here."""
    out = []
    for step, (label, reads) in BASELINE_READINGS.items():
        off = baseline_off_axis(results.get(step))
        if not off:
            continue
        rho = lambda d: ', '.join(f'{v} {x:+.3g}' for v, x in d.items())
        out.append(problem(
            'depends on choice', f'{label} baseline track off the GC axis',
            f'In {len(off)} region(s) of the {label} baseline\'s pooled map ({step}) the axis used is not the leading '
            'vector that follows GC per bin best: ' + '; '.join(f'{reg}: {ch} used, {best} follows GC best (rho with GC '
                                                               f'{rho(r)})' for reg, ch, best, r in off)
            + f'. Every sample read on this track is classed there on that vector: {reads.format(ref=ref, cond=cond)}.',
            'there the classes, and every strength, ratio or switch read on them, follow the vector used, which can be '
            'another pattern than A/B (the centromere, an arm-wide trend, a copy-number change) or a near tie with the '
            'vector GC follows; the readings on each sample\'s own E1 do not use this track',
            'read the regions\' rho in the step\'s axes.tsv; compartment_baseline axis=gc on the same samples gives the '
            'track on the vector that follows GC best in each region; give the readings on the track you choose (or on '
            'both) and say which track each conclusion uses',
            n=len(off), unit='regions', items=[reg for reg, *_ in off], measure='compartment_comparison'))
    return out


def _exchange_row(results, key, cond):
    """The label_exchange.tsv row of {cond} in the step `key` (e1_concordance), or None."""
    res = results.get(key)
    if res is None:
        return None
    job = next(iter(res.jobs.values()))
    if 'label_exchange' not in job.tables:
        return None
    return next((x for x in _read(job.tables['label_exchange']) if x.get('condition') == cond), None)


def _exchange_evidence(results, comparisons, cond):
    """(criterion p, exchange p) when both exist and one is under 0.05 and the other not, else None."""
    x = _exchange_row(results, 'concordance', cond)
    c = _prim(comparisons.get('switched_to_ref_samples'), cond)
    pc, px = (_f(c.get('p')) if c else None), (_f(x.get('p_share')) if x else None)
    if pc is None or px is None or (pc < 0.05) == (px < 0.05):
        return None
    return pc, px


def _exchange_line(results, comparisons, ref, cond):
    """The label exchange under the criterion (e1_concordance label_exchange.tsv): the condition-mean switching against
    exchanged labels within registered units, its direction, the gene axis beside; what it asks against the criterion,
    and, where the two give different evidence, that the answer gives both."""
    x = _exchange_row(results, 'concordance', cond)
    if x is None:
        return []
    n, lab = int(_f(x['units_exchanged'])), int(_f(x['labelings']))
    how = f'all {lab:,} labelings' if str(x.get('exact')) == 'True' else f'{lab - 1:,} random labelings'
    g = _exchange_row(results, 'concordance_gene_axis', cond)
    gene = (f'; on the gene axis {_pct(g.get("switched_share"))} against {_pct(g.get("null_median_share"))}, '
            f'p {_f(g.get("p_share")):.3g}' if g else '')
    both = _exchange_evidence(results, comparisons, cond)
    return [f'- Beside the criterion, exchanging the condition labels within the {n} registered units with samples in '
            f'both ({how}; label_exchange.tsv): the condition means switch in {_pct(x.get("switched_share"))} of bins '
            f'against a median {_pct(x.get("null_median_share"))} under exchanged labels, p {_f(x.get("p_share")):.3g} '
            f'(one-sided, smallest {_f(x.get("smallest_p")):.3g}); direction (A->B - B->A) / bins '
            f'{_f(x.get("direction")):+.2%}, p {_f(x.get("p_direction")):.3g}{gene}. It asks whether the condition '
            f'means differ more than under exchanged labels; the criterion above asks whether each sample differs '
            f'from the {ref} samples more than they differ among themselves.'
            + (f' Here the two give different evidence (criterion p {both[0]:.3g}, exchange p {both[1]:.3g}): the '
               f'answer gives both, each with what it asks.' if both else '')]


def exchange_problems(problem, results, comparisons, ref, cond):
    """A fork where the criterion and the label exchange give different evidence on the switching."""
    both = _exchange_evidence(results, comparisons, cond)
    if not both:
        return []
    pc, px = both
    return [problem(
        'depends on choice', 'switching beyond noise by test',
        f'The two tests of the switching give different evidence: the criterion (each {cond} sample against the {ref} '
        f'samples of other units, over the design) p {pc:.3g}; the condition labels exchanged within registered units '
        f'(label_exchange.tsv) p {px:.3g}.',
        f'whether the switching exceeds noise depends on the test: the criterion asks whether each sample differs from '
        f'the {ref} samples more than they differ among themselves, the exchange whether the condition means differ '
        f'more than under exchanged labels',
        'give both p values, each with what it asks, and say which one a claim about switching beyond noise uses',
        n=1, of=2, unit='tests', items=['criterion', 'label exchange'], measure='compartment_comparison',
        fork=_fork_of('evidence differs', 'criterion', 'label exchange', n=1, of=2, unit='tests'))]


def split_problems(problem, split_rows, split_warn, cond):
    """With one map a side, the switching counts of the concordance part carry that map's own sign noise: where its
    two halves disagree in sign on as many bins as switch (split_warn), a problem of this call, before the answer."""
    mine = [w for w in split_warn if any(w.startswith(f'{r["sample_condition"]} vs ')
                                         for r in split_rows if r['condition'] == cond)]
    if not mine:
        return []
    pairs = [w.split(':')[0] for w in mine]
    return [problem(
        'validity', 'switching on one map a side',
        'The switching counts and the retention by starting class come from one map a side, and a map\'s own sign '
        f'noise reads as switching: ' + '; '.join(mine) + '.',
        'the switched and retained fractions of the concordance part cannot be told from the sign noise of one map; '
        'the switches on both halves (the last figure above) are the part beyond that noise',
        'read the switches that reproduce on both halves (noise_floor; split_switching.tsv) beside those fractions',
        n=len(mine), of=len([r for r in split_rows if r['condition'] == cond]), unit='contrasts', items=pairs,
        measure='compartment_comparison')]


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
GENE_RHOS_PC, GENE_BEST_PC = 'gene_rhos_protein_coding', 'best_gene_vector_protein_coding'


def _region_rows(rows, region):
    """Rows of one eigenvector region: the whole chromosome, or start/end when the facts give them (arms)."""
    if region.get('start') is not None and region.get('end') is not None:
        lo, hi = int(region['start']), int(region['end'])
        return [r for r in rows if r['chrom'] == region['chrom'] and lo <= int(r['start']) < hi]
    if region['region'] == region['chrom']:
        return [r for r in rows if r['chrom'] == region['chrom']]
    return None


def _gene_axis(hic, ds, e1, ok, base_ref, ref, folder, keys=(GENE_RHOS, GENE_BEST), tag='gene_axis', strength=None):
    """Switching under another axis choice (E1 stays the default): per sample, every region where another leading vector
    follows gene density better than the chosen one takes that vector, signed so that it rises with gene density; the
    same e1_concordance call on these tracks gives the switching counts beside the default ones. Off-axis regions by GC
    are listed when the facts carry no gene correlation."""
    info = {'gc_off_axis': {}, 'swapped': {}, 'unplaced': [], 'has_genes': False, 'result': None, 'error': ''}
    tracks = []
    out = folder / f'{tag}_tracks'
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
            rhos, best = r.get(keys[0]), r.get(keys[1])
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
            info['swapped'].setdefault(s.name, []).append(f'{r["region"]} ({best})')
        out.mkdir(exist_ok=True)
        new = out / f'{s.name}.tsv'
        buffer = io.StringIO(newline='')
        w = csv.DictWriter(buffer, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
        # written only when its content changed: the e1_concordance and strength jobs that read it are cached by the
        # file's content and time, so rewriting the same track at every call made them run again
        data = buffer.getvalue().encode()
        if not new.exists() or new.read_bytes() != data:
            tmp = new.with_name(new.name + '.tmp')
            tmp.write_bytes(data)
            tmp.replace(new)
        tracks.append((s, new))
    if info['swapped']:
        given = [{'label': s.name, 'path': str(path), 'group': s.condition, 'unit': s.unit, 'pair_with': s.pair_with or ''}
                 for s, path in tracks]
        try:
            info['result'] = _check(hic, f'e1_concordance ({tag})', hic.measure(
                'e1_concordance', ds, samples=ok, tracks=given, reference=base_ref, reference_condition=ref,
                label=tag))
        except hic.MeasureError as exc:
            info['error'] = str(exc).splitlines()[0]
        if strength is not None:
            # the own-class saddle strength on the same tracks (axis=genes of compartment_eigenvector), beside strength_own
            try:
                info['strength'] = _check(hic, f'compartment_strength ({tag})', hic.measure(
                    'compartment_strength', ds, samples=ok, track={s.name: str(path) for s, path in tracks},
                    grouping='own', label=f'own_{tag}', **strength))
            except hic.MeasureError as exc:
                info['error'] = info['error'] or str(exc).splitlines()[0]
    return info


def _direction(rows, cond):
    """(A->B bins, B->A bins, {chromosome: (A->B, B->A)}) of one condition in consensus_switches rows, or None."""
    for r in rows:
        if r['condition'] == cond:
            ab = _f(r.get('n_start_A')) * _f(r.get('A_to_B')) if _f(r.get('n_start_A')) is not None else None
            ba = _f(r.get('n_start_B')) * _f(r.get('B_to_A')) if _f(r.get('n_start_B')) is not None else None
            if ab is not None and ba is not None:
                return round(ab), round(ba), r.get('_blocks') or {}
    return None


# Switch counts of one axis have a direction only where chromosome draws of the switched bins set A->B and B->A apart
# from equal: the share of A->B over the draws (hicrun.blocks.share_interval, 1,000 draws, seeded) leaves out one
# half. Bins of one chromosome are not independent units: in recorded runs the counts varied between chromosomes 9.5
# to 232 times more than a binomial allows (one stage pair: 4113 against 2092 bins, binomial p about 0, chromosome
# share 0.475 to 0.814, no direction). The exact binomial of the two counts is given beside it: a description under 0.05, and above
# it no direction (necessary, not sufficient). Fewer than three chromosomes holding a switch give no direction.


def _share(ab, ba, blocks=None):
    """(low, high, n chromosomes) of the share of A->B over chromosome draws, or None."""
    return hicblocks.share_interval({c: tuple(v) for c, v in (blocks or {}).items()}) if blocks else None


def _side(ab, ba, blocks=None):
    """'A->B' or 'B->A' where chromosome draws set the counts apart from equal and the exact binomial does too (it is
    necessary, not sufficient: counts it cannot set apart with the bins as independent are not apart, as 5 against 2
    over five chromosomes, whose draws alone leave out one half), else None."""
    got = _share(ab, ba, blocks)
    p = hicresult.binomial_p(ab, ba)
    if got is None or got[0] <= 0.5 <= got[1] or p is None or p >= hicresult.APART_ALPHA:
        return None
    return 'A->B' if ab > ba else 'B->A'


def _counts(ab, ba, blocks=None):
    got = _share(ab, ba, blocks)
    p = hicresult.binomial_p(ab, ba)
    ev = (f'share of A->B {got[0]:.3g} to {got[1]:.3g} over {got[2]} chromosomes' if got else
          'fewer than 3 chromosomes switch: no direction')
    exact = (f'; binomial p={p:.2g}, bins taken as independent' + ('' if p < hicresult.APART_ALPHA else
                                                                    ', not under 0.05 even so')
             if p is not None and (ab or ba) else '')
    side = _side(ab, ba, blocks)
    return f'A->B {ab} / B->A {ba} ' + (f'({side} more: {ev}{exact})' if side else
                                        f'(no direction: {ev}{exact})' if ab or ba else '(no switch)')


def _directions_text(sides):
    """The verdict on the larger switching direction over the axes' sides (None: no direction on that axis)."""
    known = {x for x in sides if x}
    if len(known) > 1:
        return 'depends on the axis: both directions are apart from equal counts on their axes'
    if known and None in sides:
        return (f'has a direction ({next(iter(known))}) on one axis and none on another: give both and say which axis '
                'each conclusion uses')
    if known:
        return 'is the same'
    return ('has no direction on any axis: on no axis do chromosome draws set A->B and B->A apart from equal, so '
            'there is no sign to set against another')


def _axis_lines(results, gene_axis, sw, ref):
    """The axis-sensitivity line of the switching section."""
    if not gene_axis['has_genes']:
        if not gene_axis['gc_off_axis']:
            return []
        n = len(gene_axis['gc_off_axis'])
        some = sorted({x for v in gene_axis['gc_off_axis'].values() for x in v})
        return ['Axis: in ' + f'{n} sample(s) another leading vector follows GC better than E1 in ' + ', '.join(some[:12])
                + (' ...' if len(some) > 12 else '') + '. Switching counts on those chromosomes follow the vector '
                'chosen there (E1 here, the default). genes=<GTF/GFF or gene table> adds the switch counts with the '
                'vector that follows gene density best there.', '']
    if not gene_axis['swapped'] and not (gene_axis.get('pc') or {}).get('swapped'):
        return ['Axis: the vector that follows gene density best is the chosen one in every region of every sample, '
                'so the switching counts have no other axis reading.', '']
    track = gene_axis.get('track') or {}
    named = (f"genes per bin = TSS of {track.get('counted', 'every gene row')} of {track.get('file', 'the gene table')} "
             f"({track.get('genes', '?'):,} genes" if track else 'genes per bin (TSS of the gene table')
    pc = gene_axis.get('pc') or {}
    if track.get('protein_coding'):
        named += f"; protein-coding: {track['protein_coding']:,} by the annotation's gene type"
    named += ')'
    if gene_axis['result'] is None and gene_axis['swapped']:
        return [f'Axis: switching with the gene-density-aligned vector was not read ({named}): {gene_axis["error"]}', '']
    # no region changes vector with every gene counted: that reading is the E1 one
    alt = _switching({'concordance': gene_axis['result']}, None, ref, []) if gene_axis['result'] is not None else sw
    alt_pc = _switching({'concordance': pc['result']}, None, ref, []) if pc.get('result') is not None else None
    regions = sorted({x for v in gene_axis['swapped'].values() for x in v})
    if regions:
        L = ['Axis: with the leading vector that follows gene density best in the regions where it '
             'is not the chosen one (' + ', '.join(regions[:12]) + (' ...' if len(regions) > 12 else '') +
             f'; {len(gene_axis["swapped"])} sample(s); {named}), replicate-consistent switches from {ref}:']
    else:
        L = [f'Axis: E1 already follows genes per bin best in every region ({named}); beside it, '
             f'the same rule with protein-coding genes per bin (the two gene counts can choose differently), '
             f'replicate-consistent switches from {ref}:']
    if pc and pc.get('swapped') and alt_pc is not None:
        regions_pc = sorted({x for v in pc['swapped'].values() for x in v})
        # the sample-regions where the two gene counts pick different vectors (a near tie of rho moves whole regions)
        every = {(s, x) for s, v in gene_axis['swapped'].items() for x in v}
        coding = {(s, x) for s, v in pc['swapped'].items() for x in v}
        differ = ([f'{s} {x} only with protein-coding genes' for s, x in sorted(coding - every)]
                  + [f'{s} {x} only with every gene' for s, x in sorted(every - coding)])
        L.append('With protein-coding genes per bin these regions take another vector: ' + ', '.join(regions_pc[:12])
                 + (' ...' if len(regions_pc) > 12 else '') + f' ({len(pc["swapped"])} sample(s))'
                 + ('; the two gene counts choose differently in ' + ', '.join(differ[:8])
                    + (' ...' if len(differ) > 8 else '') if differ else '; the same regions as with every gene')
                 + '.')
    elif pc and not pc.get('swapped'):
        L.append('With protein-coding genes per bin, the chosen vector already follows gene density best everywhere.')
    for r in sw:
        a, b = _direction(sw, r['condition']), _direction(alt, r['condition'])
        if a is None or b is None:
            continue
        c = _direction(alt_pc, r['condition']) if alt_pc is not None else None
        sides = [_side(*x) for x in (a, b if regions else None, c) if x]
        L.append(f'- {r["condition"]}: axis used {_counts(*a)}'
                 + (f'; gene-density-aligned {_counts(*b)}' if regions else '')
                 + (f'; protein-coding-aligned {_counts(*c)}' if c else '')
                 + ': the larger direction ' + _directions_text(sides) + '.')
    if gene_axis['unplaced']:
        L.append('- regions without coordinates in the facts kept E1: ' + ', '.join(gene_axis['unplaced'][:8]))
    L += _vector_match_lines(gene_axis, ref, sw[0]['condition'] if sw else None)
    return L + ['']


def _switching(results, cond, ref, others):
    """Rows of the replicate-consistent switching table (e1_concordance consensus_switches.tsv)."""
    conc = results['concordance']
    job = next(iter(conc.jobs.values()))
    if 'consensus_switches' not in job.tables:
        return []
    order = {c: i for i, c in enumerate([cond] + list(others))}
    rows = sorted(_read(job.tables['consensus_switches']), key=lambda r: order.get(r['condition'], 99))
    if 'consensus_bins' in job.tables:      # the switched bins per chromosome: the blocks of each direction
        bins = _read(job.tables['consensus_bins'])
        for r in rows:
            a, b = f'class_{r.get("reference_condition")}', f'class_{r["condition"]}'
            blocks = {}
            for x in bins:
                if x.get(a) == 'A' and x.get(b) == 'B':
                    blocks.setdefault(x['chrom'], [0, 0])[0] += 1
                elif x.get(a) == 'B' and x.get(b) == 'A':
                    blocks.setdefault(x['chrom'], [0, 0])[1] += 1
            r['_blocks'] = blocks
    return rows


def _sign_switches(ref_vals, cond_vals):
    """(A->B bins, B->A bins, {chromosome: [A->B, B->A]}, A bins, B bins) of two signed tracks given as
    [(chrom, value)] on the same bins: a bin counts where both have a non-zero value; it starts A (B) on ref_vals."""
    ab = ba = na = nb = 0
    blocks = {}
    for (chrom, a), (_, b) in zip(ref_vals, cond_vals):
        if a is None or b is None or a == 0 or b == 0:
            continue
        if a > 0:
            na += 1
            if b < 0:
                ab += 1
                blocks.setdefault(chrom, [0, 0])[0] += 1
        else:
            nb += 1
            if b > 0:
                ba += 1
                blocks.setdefault(chrom, [0, 0])[1] += 1
    return ab, ba, blocks, na, nb


def _mean_sign_switches(results, ref, cond):
    """The switching by starting class on the condition means of E1 (e1_concordance consensus_bins.tsv mean_E1_*):
    every bin with a mean in both conditions counts, none is set aside because one sample disagrees."""
    job = next(iter(results['concordance'].jobs.values()))
    if 'consensus_bins' not in job.tables:
        return None
    rows = _read(job.tables['consensus_bins'])
    a, b = f'mean_E1_{ref}', f'mean_E1_{cond}'
    if not rows or a not in rows[0] or b not in rows[0]:
        return None
    return _sign_switches([(r['chrom'], _f(r[a])) for r in rows], [(r['chrom'], _f(r[b])) for r in rows])


def _pooled_map_switches(results):
    """The switching by starting class between the pooled map of each condition (compartment_baseline of the
    reference and of the condition: one E1 each, on the same bins)."""
    tracks = []
    for step in ('baseline_reference', 'baseline_condition'):
        res = results.get(step)
        job = next(iter(res.jobs.values()), None) if res is not None else None
        if job is None or 'reference' not in (job.tables or {}):
            return None
        tracks.append({(r['chrom'], r['start']): _f(r.get('E1')) for r in _read(job.tables['reference'])})
    keys = [k for k in tracks[0] if k in tracks[1]]
    return _sign_switches([(k[0], tracks[0][k]) for k in keys], [(k[0], tracks[1][k]) for k in keys])


def _range_text(vals, signed=False):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return ''
    f = (lambda x: f'{100 * x:+.2f}%') if signed else _pct
    if len(vals) == 1:
        return f(vals[0])
    return f'median {f(statistics.median(vals))} ({f(vals[0])} to {f(vals[-1])}, {len(vals)})' if signed else \
        f'median {f(statistics.median(vals))} ({f(vals[0])}-{f(vals[-1])}, {len(vals)})'


def _criterion_lines(rows, comparisons, ref, cond):
    """The criterion of the switching on these data, under the main reading: each sample against the {ref} samples of
    other units (e1_concordance by_sample.tsv), the {ref} samples among themselves beside it, as a switched share and as
    a direction; the {cond} minus {ref} difference over the design (compare) is the switching, and its direction, beyond
    the samples' own variation. Returns (lines, whether a test was read)."""
    mine = [_f(x.get('switched_to_ref_samples')) for x in rows if x['condition'] == cond]
    own = [_f(x.get('switched_to_ref_samples')) for x in rows if x['condition'] == ref]
    if not any(v is not None for v in mine) or not any(v is not None for v in own):
        return [], False
    paired = [_f(x.get('switched_to_own_control')) for x in rows if x['condition'] == cond
              and _f(x.get('switched_to_own_control')) is not None]
    c = _prim(comparisons.get('switched_to_ref_samples'), cond)
    p = _f(c.get('p')) if c else None
    tested = p is not None
    verdict = ('' if not tested else
               f': more switching between the conditions than among the {ref} samples' if p < 0.05 and _f(c.get('effect')) > 0
               else f': no more switching between the conditions than among the {ref} samples')
    # a reference with no second unit is read against its other libraries of the same unit: their difference is one of
    # library or method, not the samples' own variation
    one_unit = all(str(x.get('ref_same_unit_only')) == 'True' for x in rows if x['condition'] == ref)
    L = [f'- On these data, the criterion: per sample, the share of bins with another sign than the {ref} samples of '
         f'other units: {cond} {_range_text(mine)}; '
         + (f'the {ref} libraries of one unit against each other {_range_text(own)} (no second {ref} unit: a library '
            'or method difference, not the samples\' own variation)' if one_unit else
            f'the {ref} samples among themselves {_range_text(own)}')
         + (f'; each {cond} sample against its own registered control {_range_text(paired)}' if paired else '')
         + f'. {cond} minus {ref}: {_reading(comparisons.get("switched_to_ref_samples"), cond)}{verdict}. '
         + ('With one {ref} unit nothing here reads the samples\' own variation: the split halves (noise_floor) are the '
            'floor for the share above.'.format(ref=ref) if one_unit else
            ('This decides whether the share above is switching between the conditions.' if tested else
             'With no test over units, read the two ranges against each other.'))]
    dm = [_f(x.get('direction_to_ref_samples')) for x in rows if x['condition'] == cond]
    dr = [_f(x.get('direction_to_ref_samples')) for x in rows if x['condition'] == ref]
    if any(v is not None for v in dm) and any(v is not None for v in dr):
        d = _prim(comparisons.get('direction_to_ref_samples'), cond)
        pd_ = _f(d.get('p')) if d else None
        eff = _f(d.get('effect')) if d else None
        side = ('A->B' if eff > 0 else 'B->A') if pd_ is not None and pd_ < 0.05 and eff else None
        L.append(f'- Which way, per sample ((A->B - B->A) / bins, A and B on the {ref} sample): {cond} '
                 f'{_range_text(dm, signed=True)}; the {ref} ' + ('libraries of one unit against each other' if one_unit else
                                                   'samples among themselves') + f' {_range_text(dr, signed=True)}. '
                 f'{cond} minus {ref}: {_reading(comparisons.get("direction_to_ref_samples"), cond)}'
                 + ((f': {side} beyond the samples\' own variation' if side else
                     ': no direction beyond the samples\' own variation') if pd_ is not None else '')
                 + '.')
    return L, tested


def _class_rule_lines(results, rows, comparisons, sw, ref, cond):
    """The switching section: the main reading on the condition means and, under it, its criterion on these data (each
    sample against the {ref} samples, the {ref} samples among themselves beside it, as a share and as a direction, with
    the test over the design), where the switching sits by |E1|; then the readings that answer other questions, each
    named by what it answers: the switches every sample shows (a subset that tightens with the number of samples) and
    the pooled maps (the main question read on depth-weighted pooled maps). With one sample a condition the main reading
    is that sample's sign and the split halves are its noise floor. Without a test over units, one line of fact when
    the larger direction differs between the readings (chromosome draws and the binomial, as on the axis line)."""
    L, sides = [], []
    r = sw[0]
    n_ref, n_cond = r.get('n_samples_reference'), r.get('n_samples_condition')
    consistent = _direction(sw, cond)
    single = _f(n_ref) == 1 and _f(n_cond) == 1
    mean = None if single else _mean_sign_switches(results, ref, cond)
    pooled = None if single else _pooled_map_switches(results)
    beyond = _beyond_libraries(_r_groups(results, ref, cond, [x['sample'] for x in rows], col='frac_switched'), ref, cond)
    if mean is not None:
        ab, ba, blocks, na, nb = mean
        L.append(f'- Main reading, the retention of each starting class (answer with A and B apart: the classes differ '
                 f'in size, so one share over every bin hides which class moves): of the {na:,} bins A on the {ref} '
                 f'mean, {_pct(1 - ab / na if na else None)} stay A ({ab:,}, {_pct(ab / na if na else None)}, have a B '
                 f'{cond} mean); of the {nb:,} B, {_pct(1 - ba / nb if nb else None)} stay B ({ba:,}, '
                 f'{_pct(ba / nb if nb else None)}, have an A mean); together {ab + ba:,} of {na + nb:,} bins '
                 f'({_pct((ab + ba) / (na + nb) if na + nb else None)}) switch. On the condition means of E1 (every bin '
                 f'counts, so it does not shrink with the number of samples)'
                 + (f'; on the pooled map of each condition (compartment_baseline) {_pct(pooled[0] / pooled[3] if pooled[3] else None)} '
                    f'of A and {_pct(pooled[1] / pooled[4] if pooled[4] else None)} of B switch' if pooled else '')
                 + (f'. Per pair of samples (pairs.tsv frac_switched): {beyond}' if beyond else '') + '.')
        sides.append(('condition means', (ab, ba, blocks)))
    elif single:
        # retained: e1_concordance A_retained / B_retained (one sample a condition: nothing is mixed)
        stay = lambda k, x: r.get(k) if _f(r.get(k)) is not None else (None if _f(x) is None else 1 - _f(x))
        L.append(f'- Main reading, the retention of each starting class (answer with A and B apart: the classes differ '
                 f'in size, so one share over every bin hides which class moves), on the sign of each condition\'s one '
                 f'sample: of the {_count(r.get("n_start_A"))} bins A in {ref}, {_pct(stay("A_retained", r.get("A_to_B")))} '
                 f'stay A ({_pct(r.get("A_to_B"))} are B in {cond}); of the {_count(r.get("n_start_B"))} B, '
                 f'{_pct(stay("B_retained", r.get("B_to_A")))} stay B ({_pct(r.get("B_to_A"))} are A).')
    crit, tested = _criterion_lines(rows, comparisons, ref, cond)
    L += crit + (_exchange_line(results, comparisons, ref, cond) if crit else [])
    if single:
        L.append('- On these data one sample a condition: no sample of either condition reads the samples\' own '
                 'variation; the noise_floor section gives each map\'s own sign noise.')
    job = next(iter(results['concordance'].jobs.values()))
    if 'switching_by_strength' in job.tables:
        q = [x for x in _read(job.tables['switching_by_strength']) if x.get('condition') == cond]
        if len(q) >= 2:
            lo, hi = q[0], q[-1]
            moved = [(_f(x.get('bins')) or 0) * (_f(x.get('switched_mean_sign')) or 0) for x in q]
            held = (f'; the weakest fifth holds {_pct(moved[0] / sum(moved))} of the switched bins'
                    if sum(moved) and all(x.get('bins') not in (None, '') for x in q) else '')
            L.append(f'- Where it sits, by the {ref} mean |E1| (quintiles; switching_by_strength.tsv): '
                     f'{_pct(lo.get("switched_mean_sign"))} of the weakest fifth (mixed in either condition '
                     f'{_pct(lo.get("mixed_share_either"))}) and {_pct(hi.get("switched_mean_sign"))} of the strongest '
                     f'(mixed {_pct(hi.get("mixed_share_either"))}){held}.')
    if not single:
        if consistent is not None:
            sides.insert(0, ('every sample agrees', consistent))
        L.append(f'- Another question, the switches every sample shows (all '
                 + (f'{_count(n_ref)} + {_count(n_cond)} samples' if n_ref not in (None, '') and n_cond not in (None, '')
                    else 'samples of both conditions')
                 + ' share the sign; the rule tightens with the number of samples, so a small share is no absence of '
                 f'switching): {_pct(r.get("switched_consistent"))} of {_count(r.get("consistent_bins"))} bins'
                 + (f' ({consistent[0]:,} A->B, {consistent[1]:,} B->A)' if consistent else '') + '.')
    if pooled is not None:
        sides.append(('pooled maps', pooled[:3]))
    if not tested and len(sides) > 1:
        got = [(name, _side(x[0], x[1], x[2])) for name, x in sides]
        known = {v for _, v in got if v}
        if len(known) > 1 or (known and any(v is None for _, v in got)):
            L.append('- The larger switching direction differs by what makes a bin A or B in a condition: '
                     + '; '.join(f'{name} {_counts(*x)}' for name, x in sides) + '.')
    return L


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


def _r_groups(results, ref, cond, ok, col='median_chrom_pearson'):
    """{group: [(value, 'a/b', rho)]} of the sample pairs of e1_concordance pairs.tsv on one column (the median over
    chromosomes of the per-chromosome Pearson r, or frac_switched): {cond} vs {ref} (by stratum when the samples carry
    strata), within each condition, and libraries of one unit (of one condition, together and per condition as
    'libraries of one unit, <condition>'; a pair of one unit across the compared conditions is a registered pair, its
    own group). `ok`: the samples, or their names."""
    job = next(iter(results['concordance'].jobs.values()))
    if 'pairs' not in job.tables:
        return {}
    names = {getattr(s, 'name', s) for s in ok}
    groups = {}
    for r in _read(job.tables['pairs']):
        if r['sample_a'] not in names or r['sample_b'] not in names:
            continue
        v = _f(r.get(col))
        if v is None:
            continue
        ca, cb = r['condition_a'], r['condition_b']
        strat = str(r.get('same_stratum', '')).lower()
        if str(r.get('same_unit', '')).lower() == 'true':
            # libraries of one unit: of one condition they differ by library or method only; across the compared
            # conditions they are a registered pair (one donor or line), which differs by its condition too
            if ca == cb:
                key = 'libraries of one unit'
                if ca in (ref, cond):
                    groups.setdefault(f'libraries of one unit, {ca}', []).append(
                        (v, f"{r['sample_a']}/{r['sample_b']}", _f(r.get('median_chrom_spearman'))))
            elif {ca, cb} == {ref, cond}:
                key = f'{cond} vs {ref}, one unit'
            else:
                continue
        elif {ca, cb} == {ref, cond} and strat in ('true', 'false'):
            # with samples in several registered strata a pair across strata differs by its stratum too
            key = f'{cond} vs {ref}, ' + ('one stratum' if strat == 'true' else 'two strata')
        elif {ca, cb} == {ref, cond}:
            key = f'{cond} vs {ref}'
        elif ca == cb and ca in (ref, cond):
            key = f'within {ca}'
        else:
            continue
        groups.setdefault(key, []).append((v, f"{r['sample_a']}/{r['sample_b']}", _f(r.get('median_chrom_spearman'))))
    return groups


def _beyond_libraries(groups, ref, cond):
    """The ruler of the per-pair switched share as one clause of the main reading: libraries of one unit differ by
    their library or method (a restriction enzyme, a protocol, a batch) and not by condition. Set against the {ref} ones
    (else the {cond} ones) the {cond} vs {ref} pairs of one unit (a registered pair: one donor or line), else those
    within one stratum, else every {cond} vs {ref} pair: how many switch more than every library pair. Yes when all
    do, no when none does, else k of K; the {cond} libraries beside it when they give another answer. '' without
    libraries of one unit of a compared condition."""
    side = next((c for c in (ref, cond) if groups.get(f'libraries of one unit, {c}')), None)
    key = next((k for k in (f'{cond} vs {ref}, one unit', f'{cond} vs {ref}, one stratum', f'{cond} vs {ref}')
                if groups.get(k)), None)
    if side is None or key is None:
        return ''
    mine = [v for v, _, _ in groups[key]]

    def verdict(c):
        lib = [v for v, _, _ in groups[f'libraries of one unit, {c}']]
        k = sum(v > max(lib) for v in mine)
        say = 'yes' if k == len(mine) else 'no' if k == 0 else 'partly'
        return say, (f'{say} ({k} of {len(mine)} pairs above {"the highest" if len(lib) > 1 else "it"})'), \
            ', '.join(_pct(v) for v in sorted(lib))

    say, text, lib = verdict(side)
    out = (f'{key} pairs {", ".join(_pct(v) for v in sorted(mine))}; switch more than two libraries of one {side} unit '
           f'(no condition between them, only their library or method; {lib}): {text}')
    other = cond if side == ref and groups.get(f'libraries of one unit, {cond}') else None
    if other:
        say2, text2, lib2 = verdict(other)
        if say2 != say:
            out += f'; against the {other} libraries of one unit ({lib2}): {text2}'
    return out


def _e1_correlation_line(results, ref, cond, ok):
    """The per-chromosome E1 correlation between the compared conditions beside the spread within each condition and
    between libraries of one unit (median over chromosomes of the per-chromosome Pearson r, as e1_concordance
    pairs.tsv gives it per pair). `ok`: the samples, or their names."""
    groups = _r_groups(results, ref, cond, ok)
    if not groups:
        return []

    order = [k for k in (f'{cond} vs {ref}', f'{cond} vs {ref}, one unit', f'{cond} vs {ref}, one stratum',
                         f'{cond} vs {ref}, two strata', f'within {ref}', f'within {cond}', 'libraries of one unit')
             if k in groups]
    # Spearman rho beside Pearson only where it orders the groups of pairs otherwise (by their medians): the same order
    # is the same reading of these tracks, said in one clause
    rank = lambda xs: [x[1] for x in sorted(xs, key=lambda x: x[0])]
    med = lambda k, i: statistics.median(x[i] for x in groups[k]) if all(x[i] is not None for x in groups[k]) else None
    has_rho = all(x[2] is not None for k in order for x in groups[k])
    same = has_rho and rank([(med(k, 0), k) for k in order]) == rank([(med(k, 2), k) for k in order])
    show_rho = has_rho and not same

    def part(key):
        vals = sorted(groups[key])
        if len(vals) <= 3:
            return f'{key}: ' + ', '.join(f'{name} {v:.3f}' + (f' (rho {rho:.3f})' if show_rho else '')
                                          for v, name, rho in vals)
        rho = [x[2] for x in vals if x[2] is not None]
        return (f'{key}: median {statistics.median(v for v, _, _ in vals):.3f} (range {vals[0][0]:.3f}-{vals[-1][0]:.3f}, '
                f'{len(vals)} pairs' + (f'; rho median {statistics.median(rho):.3f}' if show_rho and rho else '') + ')')
    return ['E1 correlation per chromosome (median over chromosomes of the Pearson r of E1'
            + (', Spearman rho beside it: the two order these groups differently' if show_rho else
               '; Spearman rho orders these groups the same way' if same else '')
            + '; e1_concordance pairs.tsv and by_chrom.tsv' + (', by registered stratum' if any('stratum' in k for k in order)
                                                               else '') + '): ' + '; '.join(part(k) for k in order) + '.']


def _conditions_r_line(conc, ref, cond, others):
    """each other condition placed against the ranges of the compared samples, on the statistic of the track
    similarity line (the per-pair median over chromosomes of the Pearson r of E1, pairs.tsv): the range of its samples'
    r with the {ref} samples against the ranges within {ref}, {cond} vs {ref} and within {cond}, below every one,
    overlapping or above. The ranges are the reading: no threshold with a source. One line, or none without other
    conditions or the table."""
    job = next(iter(conc.jobs.values()))
    if not others or 'pairs' not in job.tables:
        return ''
    groups = {}
    for r in _read(job.tables['pairs']):
        v = _f(r.get('median_chrom_pearson'))
        if v is None or str(r.get('same_unit', '')).lower() == 'true':
            continue
        ca, cb = r['condition_a'], r['condition_b']
        key = (f'within {ca}' if ca == cb else f'{cond} vs {ref}' if {ca, cb} == {ref, cond} else
               next((f'{o} vs {x}' for o in others for x in (ref, cond) if {ca, cb} == {o, x} and o != x), None))
        if key:
            groups.setdefault(key, []).append(v)
    ranges = [(k, min(groups[k]), max(groups[k])) for k in (f'within {ref}', f'{cond} vs {ref}', f'within {cond}')
              if groups.get(k)]
    if not ranges:
        return ''
    parts = []
    span = lambda a, b: f'{a:.3f}' if f'{a:.3f}' == f'{b:.3f}' else f'{a:.3f} to {b:.3f}'
    for o in [x for x in others if x not in (ref, cond)]:
        mine = groups.get(f'{o} vs {ref}')
        if not mine:
            continue
        lo, hi = min(mine), max(mine)
        place = [('below' if hi < a else 'above' if lo > b else 'overlapping', k) for k, a, b in ranges]
        kinds = {x for x, _ in place}
        where = (f'below every range of {ref} and {cond} samples' if kinds == {'below'} else
                 '; '.join(f'{x} {", ".join(k for y, k in place if y == x)}' for x in ('below', 'overlapping', 'above')
                           if x in kinds))
        with_cond = groups.get(f'{o} vs {cond}')
        parts.append(f'{o} {span(lo, hi)} ({len(mine)} pair{"s" if len(mine) != 1 else ""}): {where}'
                     + (f' (with {cond} {span(min(with_cond), max(with_cond))})' if with_cond else ''))
    if not parts:
        return ''
    return (f'- Each other condition against {ref} (the statistic of the track similarity line, its samples against the '
            f'{ref} samples; ranges ' + ', '.join(f'{k} {span(a, b)}' for k, a, b in ranges) + '): ' + '; '.join(parts)
            + f'. A condition below every range is less like {ref} than any two of the compared samples are like each '
            'other; overlapping a range, as like as some two of those samples. Johnstone et al. 2020 (Fig. 2B) cluster '
            'samples on their pairwise PC1 r with complete linkage (e1_concordance clustering.tsv, on the genome-wide '
            'r). No threshold with a source: the ranges are the reading.')


def _alike_line(conc, conds):
    """With three or more conditions, the pairs of conditions from most to least alike: per pair of conditions the
    median, over their sample pairs, of the statistic of the track similarity line (pairs.tsv, libraries of one unit
    left out). Every pair up to six, else the three most alike and the least. '' with fewer than three conditions."""
    job = next(iter(conc.jobs.values()))
    conds = list(dict.fromkeys(conds))
    if len(conds) < 3 or 'pairs' not in job.tables:
        return ''
    by, cross = {}, 0
    for r in _read(job.tables['pairs']):
        v = _f(r.get('median_chrom_pearson'))
        ca, cb = r['condition_a'], r['condition_b']
        if v is None or ca == cb or ca not in conds or cb not in conds or str(r.get('same_unit', '')).lower() == 'true':
            continue
        key = tuple(sorted((ca, cb), key=conds.index))
        by.setdefault(key, []).append(v)
        cross += str(r.get('same_stratum', '')).lower() == 'false'
    if len(by) < 3:
        return ''
    ranked = sorted(((statistics.median(v), k, len(v)) for k, v in by.items()), key=lambda x: -x[0])
    shown = ranked if len(ranked) <= 6 else ranked[:3] + ranked[-1:]
    text = '; '.join(f'{a} and {b} {m:.3f}' + (f' ({n} pairs)' if n > 1 else '') for m, (a, b), n in shown)
    return (f'- Which conditions are most alike (per pair of conditions, the median over their sample pairs of the '
            f'statistic of the track similarity line; pairs.tsv), most alike first'
            + ('' if len(shown) == len(ranked) else f', the three most alike and the least of {len(ranked)}') + f': {text}.'
            + (f' {cross} of these sample pairs cross registered strata and differ by their stratum too.' if cross else ''))


def _split_samples(mode, ok, ref, cond, others):
    """The samples whose maps are split in halves: auto = every sample of a compared condition with one unit (no
    replicate gives its reproducibility), all, or none."""
    mode = str(mode or 'auto').lower()
    if mode in ('none', 'off', 'false'):
        return []
    conds = [ref, cond] + list(others)
    if mode == 'all':
        return [s for s in ok if s.condition in conds]
    if mode != 'auto':
        raise ValueError(f'split_half is auto, all or none, got {mode!r}')
    units = {c: {s.unit for s in ok if s.condition == c} for c in conds}
    return [s for s in ok if s.condition in conds and len(units[s.condition]) == 1]


def _halves(result, sample):
    """{(chrom, start): (E1 half 1, E1 half 2)} of a split map, or None."""
    path = result.jobs[sample].tables.get('halves') if sample in result.jobs else None
    if not path:
        return None
    return {(r['chrom'], r['start']): (_f(r['E1_half1']), _f(r['E1_half2'])) for r in _read(path)}


def _sign(x):
    return None if x is None or not math.isfinite(x) or x == 0 else (1 if x > 0 else -1)


def _off_axis_regions(e1):
    """{sample: [(chrom, start, end)]}: the regions of each full map where another leading vector follows GC or genes
    per bin better than the axis used (axes.tsv best_gc_vector, best_gene_vector against chosen). There a wrong axis
    gives a sign of its own to the whole region, which both halves of a map share: a switch there reproduces on both
    halves whether or not it is a compartment switch, so the split halves cannot tell it from a real one."""
    out = {}
    for name, job in (getattr(e1, 'jobs', None) or {}).items():
        path = (job.tables or {}).get('axes')
        if not path or not Path(path).is_file():
            continue
        out[name] = [(r['chrom'], int(float(r['start'])), int(float(r['end']))) for r in _read(path)
                     if r.get('chosen') and any(r.get(k) not in (None, '', r['chosen'])
                                                for k in ('best_gc_vector', 'best_gene_vector'))]
    return out


def _split_switch(ref_t, cond_t, off=()):
    """Switching between a reference map and a condition map read on their split halves: the share of bins whose
    sign differs on half 1 (and on half 2), the share of those that switch the same way on both halves, and each map's
    own sign disagreement between its halves over the same bins (the noise floor of a half-depth switch). `off`: the
    regions off the GC or gene axis in either map (_off_axis_regions); the switches on both halves there are counted
    apart, as the halves cannot catch a wrong axis."""
    off_by = {}
    for chrom, a, b in off:
        off_by.setdefault(str(chrom), []).append((a, b))
    in_off = lambda key: any(a <= int(float(key[1])) < b for a, b in off_by.get(str(key[0]), ()))
    sg, offs = [], []
    for key, (r1, r2) in ref_t.items():
        if key not in cond_t:
            continue
        signs = [_sign(x) for x in (r1, r2, *cond_t[key])]
        if None not in signs:
            sg.append(signs)
            offs.append(bool(off_by) and in_off(key))
    if not sg:
        return None
    n = len(sg)
    s1 = [a != c for a, _, c, _ in sg]
    s2 = [b != d for _, b, _, d in sg]
    same_way = [x and y and c == d for x, y, (_, _, c, d) in zip(s1, s2, sg)]
    a_to_b = sum(1 for w, (a, _, _, _) in zip(same_way, sg) if w and a > 0)
    switched = (sum(s1) + sum(s2)) / 2
    return {'bins': n, 'switched_half1': sum(s1) / n, 'switched_half2': sum(s2) / n,
            'switched_both_halves': sum(same_way) / n,
            'switch_agreement': sum(same_way) / switched if switched else float('nan'),
            'A_to_B_both_halves': a_to_b / n, 'B_to_A_both_halves': (sum(same_way) - a_to_b) / n,
            'disagreement_ref': sum(a != b for a, b, _, _ in sg) / n,
            'disagreement_cond': sum(c != d for _, _, c, d in sg) / n,
            'bins_off_axis': sum(offs) / n,
            'switched_both_halves_off_axis': sum(w and o for w, o in zip(same_way, offs)) / n}


def _split_readings(split, ok, ref, cond, others, folder, stratum_of=None, off_axis=None):
    """First-screen lines of the split halves: each split map's sign agreement and held-out saddle, and for every
    pair of split maps across a contrast (the one map of each side, or the maps of one stratum when the samples carry
    strata) the switches that reproduce across halves against both maps' own noise, those in regions off the GC or
    gene axis of either map counted apart (`off_axis`: _off_axis_regions). With three or more conditions of one split
    map each, every pair of the other conditions too (in call order: a series of stages read pair by pair), in the
    table and in one line (_other_pairs_text)."""
    if split is None:
        return [], [], []
    vals = {r['sample']: r for r in split.values()}
    if not vals:
        return [], [], []
    parts = [f"{n} {_fmt(_f(r['sign_agreement']), 3)} (held-out strength {_fmt(_f(r['heldout_strength']), 3)}, "
             f"in-sample {_fmt(_f(r['insample_strength']), 3)})" for n, r in vals.items()]
    lines = ['Split halves (compartment_split_half: each map\'s reads halved at random, each half balanced; E1 and '
             'the saddle read on half depth): E1 sign agreement between the halves: ' + '; '.join(parts) + '. '
             'Held-out strength takes the corner bins from one half and the contacts from the other.']
    rows, warn = [], []
    stratum_of = stratum_of or {}
    refs = [s.name for s in ok if s.condition == ref and s.name in vals]
    for c in [cond] + list(others):
        conds = [s.name for s in ok if s.condition == c and s.name in vals]
        if len(refs) == 1 and len(conds) == 1:
            pairs = [(refs[0], conds[0])]
        elif stratum_of:
            pairs = [(a, b) for a in refs for b in conds if stratum_of.get(a) and stratum_of.get(a) == stratum_of.get(b)]
        else:
            pairs = []
        for ra, cb in pairs:
            a, b = _halves(split, ra), _halves(split, cb)
            if a is None or b is None:
                continue
            r = _split_switch(a, b, [*(off_axis or {}).get(ra, ()), *(off_axis or {}).get(cb, ())])
            if r is None:
                continue
            rows.append({'condition': c, 'reference_condition': ref, 'stratum': stratum_of.get(ra, ''),
                         'sample_reference': ra, 'sample_condition': cb, **r})
            floor = max(r['disagreement_ref'], r['disagreement_cond'])
            half = (r['switched_half1'] + r['switched_half2']) / 2
            noisy = cb if r['disagreement_cond'] >= r['disagreement_ref'] else ra
            if floor >= half:
                warn.append(f'{cb} vs {ra}: {noisy}\'s two halves disagree in sign on {floor:.1%} of bins, as many as '
                            f'the two maps do ({half:.1%} on a half): these switches are not distinguishable from the '
                            f'map\'s own sign noise; {r["switched_both_halves"]:.1%} of bins switch the same way on both '
                            'halves')
            elif floor >= r['switched_both_halves']:
                # the map disagrees with itself on more bins than switch reproducibly: the per-half or full-map switch
                # fraction is mostly that map's sign noise
                warn.append(f'{cb} vs {ra}: {noisy}\'s two halves disagree in sign on {floor:.1%} of bins, more than '
                            f'switch the same way on both halves ({r["switched_both_halves"]:.1%}; {half:.1%} on a half): '
                            f'the switches that reproduce on both halves are the part beyond that noise, beside the per-half or '
                            'full-map fraction')
    series = list(dict.fromkeys([ref, cond, *others]))
    one = {c: [s.name for s in ok if s.condition == c and s.name in vals] for c in series}
    extra = []
    if len(series) >= 3 and all(len(v) == 1 for v in one.values()):
        for i, ca in enumerate(series[1:], 1):
            for cb in series[i + 1:]:
                a, b = _halves(split, one[ca][0]), _halves(split, one[cb][0])
                r = None if a is None or b is None else _split_switch(
                    a, b, [*(off_axis or {}).get(one[ca][0], ()), *(off_axis or {}).get(one[cb][0], ())])
                if r is not None:
                    extra.append({'condition': cb, 'reference_condition': ca, 'stratum': '',
                                  'sample_reference': one[ca][0], 'sample_condition': one[cb][0], **r})
    if rows or extra:
        path = folder / 'split_switching.tsv'
        with path.open('w', newline='') as handle:
            w = csv.DictWriter(handle, fieldnames=list((rows or extra)[0]), delimiter='\t')
            w.writeheader()
            w.writerows({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()} for r in rows + extra)
    if rows:
        lines.append('Switches on split halves (one map each side, or the maps of one stratum): ' + '; '.join(
            f"{r['sample_condition']} vs {r['sample_reference']}: {r['switched_half1']:.1%} / {r['switched_half2']:.1%} of bins switch on half 1 / "
            f"half 2, {r['switch_agreement']:.0%} of them the same way on both halves ({r['switched_both_halves']:.1%} "
            f"of bins; own sign disagreement {r['sample_reference']} {r['disagreement_ref']:.1%}, "
            f"{r['sample_condition']} {r['disagreement_cond']:.1%})" + _off_axis_text(r) for r in rows)
            + f'. Table: {path}')
    if extra:
        lines.append(_other_pairs_text(extra, series) + f' Table: {path}')
    lines += [f'Split-half noise: {w}.' for w in warn]
    return lines, rows + extra, warn


def _other_pairs_text(extra, series):
    """One sentence on the split switching between the other conditions (rows of _split_readings with another
    reference_condition): every pair up to three, else the pairs next to each other in call order and the pair with
    the most switches on both halves."""
    nxt = {(a, b) for a, b in zip(series[1:], series[2:])}
    top = max(extra, key=lambda r: r['switched_both_halves'])
    shown = extra if len(extra) <= 3 else [r for r in extra if (r['reference_condition'], r['condition']) in nxt
                                            or r is top]
    return ('Between the other conditions (one split map each; ' + ('every pair' if shown is extra else
            f'the pairs next to each other in call order and the one with the most switches, of {len(extra)}')
            + '): ' + '; '.join(
                f"{r['condition']} vs {r['reference_condition']} {r['switched_both_halves']:.1%} of bins switch the same "
                f"way on both halves (own sign disagreement {r['disagreement_ref']:.1%}, {r['disagreement_cond']:.1%})"
                for r in shown) + f'; most switches: {top["condition"]} vs {top["reference_condition"]}.')


def _off_axis_text(r):
    """The part of the reproduced switches in regions off the GC or gene axis, or ''."""
    if not r.get('bins_off_axis'):
        return ''
    return (f"; {r['switched_both_halves_off_axis']:.1%} of bins switch on both halves in regions where another vector "
            f"follows GC or genes better ({r['bins_off_axis']:.1%} of bins; there both halves share the axis, so the "
            "halves cannot tell a wrong axis from a switch)")


def _pct(x):
    v = _f(x)
    return '' if v is None else f'{100 * v:.1f}%'


def _signed(x, digits=3):
    v = _f(x)
    return _fmt(x) if v is None else ('+' if v > 0 else '') + _fmt(v, digits)


def _prim(c, cond):
    """The primary row of one comparison for the condition, or {}."""
    if c is None or isinstance(c, str):
        return {}
    rows = [r for r in c.rows if r.get('contrast', '').startswith(cond + ' vs')]
    prim = [r for r in rows if str(r.get('primary', '')).lower() == 'true']
    return (prim or rows or [{}])[0]


def _reading(c, cond):
    """An effect with its p (the design line says the test once), or with the values when there is no test."""
    r = _prim(c, cond)
    if not r:
        return 'not compared'
    e = _signed(r.get('effect'))
    if _f(r.get('p')) is None:
        vals = r.get('values', '') or r.get('pair_differences', '')
        return f'{e}, no test' + (f' (values {str(vals)[:120]})' if vals else '')
    return f'{e}, p {_fmt(r.get("p"), 3)}'


def _sign_of(c, cond):
    v = _f(_prim(c, cond).get('effect'))
    return None if v is None or v == 0 else (1 if v > 0 else -1)


def _turn(comparisons, keys, cond, extra=()):
    """whether the signs of these readings' effects ({cond} against the reference) are a fork, by the core's one
    admission (hicresult.admit('sign')), as compare judges its own forks: each effect with whether this call's spread
    sets it apart from 0 (hicresult.separated over the comparison's rows). Where no reading gives a spread, the units'
    places against the reference range decide (above under one, below under another), as compare does.
    `extra`: (value, separated) of readings that are no comparison (a log ratio of pooled maps: None). The kind
    ('opposite signs', 'units on opposite sides', 'apart under one only', 'signs differ, no spread') or None: the
    signs agree, or no value of the other sign is apart from 0."""
    vals, sides = [], []
    for k in keys:
        c = comparisons.get(k)
        if c is None or isinstance(c, str):
            continue
        r = _prim(c, cond)
        e = _f(r.get('effect'))
        if e is None or e == 0:
            continue
        vals.append((e, hicresult.separated(r, 'effect', None, getattr(c, 'rows', ()))))
        sides.append(hicresult.unit_side(r))
    vals += [(v, sep) for v, sep in extra if v is not None and v != 0]
    if len({v > 0 for v, _ in vals}) < 2:
        return None
    if not extra and all(sep is None for _, sep in vals) and sides and all(sides):
        return 'units on opposite sides' if {'above', 'below'} <= set(sides) else None
    return hicresult.admit('sign', values=vals)


def _fork_of(kind, base, reading, n=1, of=1, unit='readings'):
    """The fork record of a query fork, for the run log line and the run's problem page (a fork of signs with no spread
    is listed apart from the ones to handle)."""
    return {'base': base, 'reading': reading, 'kinds': [(kind, n, of, unit)]}


NOT_APART = 'the signs differ, but no value of the other sign is apart from 0 in this call\'s spread: no fork'


# ------------------------------------------------------------------------------------------------ chromosome parts
# a chromosome that is itself an object of the question is no draw of one genome. Each homolog contig of a
# phased map (registry contig_base: chrXmat and chrXpat are both chrX) and each sex chromosome beside the autosomes (one
# X in male cells, X inactivation, dosage compensation) is a part of its own. The pooled readings stay as they are; the
# parts are rows beside them (**parts**), and a problem says what the pooled readings mix.

def _base_of(ds):
    """{contig: base chromosome} of the registry's contig_base (phased maps), or {}."""
    return {str(k): str(v) for k, v in ((getattr(ds, 'record', None) or {}).get('contig_base') or {}).items()}


def _parts(chroms, base):
    """([(part, [chromosomes])], {base: [homolog contigs given together]}): the autosomes as one part, then each homolog
    contig and each sex chromosome as a part of its own, when the call holds such a chromosome beside another part
    (two homologs of one base, or a sex chromosome beside autosomes); else no parts."""
    chroms = list(dict.fromkeys(str(c) for c in chroms))
    homologs = {}
    for c in chroms:
        if c in base:
            homologs.setdefault(base[c], []).append(c)
    homologs = {b: cs for b, cs in homologs.items() if len(cs) > 1}
    paired = {c for cs in homologs.values() for c in cs}
    auto = [c for c in chroms if c not in paired and hicresult.AUTOSOME.match(base.get(c, c))]
    own = [c for c in chroms if c in paired or hicresult.SEX_CHROMOSOME.match(base.get(c, c))]
    if not homologs and not (own and auto):
        return [], homologs
    return ([('autosomes', auto)] if auto else []) + [(c, [c]) for c in own], homologs


def _call_chroms(results, per_chrom):
    """The chromosomes the call read, in order: the per-chromosome strength tables, then the switched bins."""
    out = [c for g in ((per_chrom or {}).get('values') or {}).values() for c in g]
    job = next(iter(results['concordance'].jobs.values()))
    if 'consensus_bins' in job.tables:
        out += [r['chrom'] for r in _read(job.tables['consensus_bins'])]
    return list(dict.fromkeys(out))


def _part_switches(blocks, members):
    got = {c: tuple(blocks[c]) for c in members if c in (blocks or {})}
    ab, ba = sum(v[0] for v in got.values()), sum(v[1] for v in got.values())
    if len(members) > 1:
        return _counts(ab, ba, got)
    if not (ab or ba):
        return 'A->B 0 / B->A 0 (no switch)'
    p = hicresult.binomial_p(ab, ba)
    more = 'A->B' if ab > ba else 'B->A' if ba > ab else None
    return (f'A->B {ab} / B->A {ba} (' + (f'{more} more on this one chromosome' if more else 'equal')
            + ': one chromosome gives no chromosome draws, a description'
            + (f'; binomial p={p:.2g}, bins taken as independent' if p is not None else '') + ')')


def _part_strength(per_chrom, key, members, ref, cond):
    """The saddle strength change of a part (condition minus reference, means over samples per chromosome): the values
    of one chromosome, or the median change over the part's chromosomes with how many fall and rise; or None."""
    vals = ((per_chrom or {}).get('values') or {}).get(key) or {}
    got = []
    for c in members:
        v = vals.get(c) or {}
        a = [x for x in v.get(ref, []) if x is not None]
        b = [x for x in v.get(cond, []) if x is not None]
        if a and b:
            got.append((c, statistics.mean(a), statistics.mean(b)))
    if not got:
        return None, None
    if len(members) == 1:
        _, a, b = got[0]
        return f'{ref} {a:.3g}, {cond} {b:.3g} ({b - a:+.3g})', b - a
    d = [b - a for _, a, b in got]
    lower, higher = sum(x < 0 for x in d), sum(x > 0 for x in d)
    p = hicresult.binomial_p(lower, higher)
    return (f'median change {statistics.median(d):+.3g} over {len(d)} chromosomes ({lower} lower, {higher} higher'
            + (f'; sign test p={p:.2g} over chromosomes' if p is not None else '') + ')'), (lower, higher, p, min(d), max(d))


def _part_r(results, members, ref, cond):
    """Median over the {cond} vs {ref} pairs of the per-chromosome Pearson r of E1 (e1_concordance by_chrom.tsv) over a
    part's chromosomes, or None."""
    job = next(iter(results['concordance'].jobs.values()))
    if 'by_chrom' not in job.tables or 'pairs' not in job.tables:
        return None
    cond_of = {}
    for r in _read(job.tables['pairs']):
        cond_of[r['sample_a']], cond_of[r['sample_b']] = r['condition_a'], r['condition_b']
    per = {}
    for r in _read(job.tables['by_chrom']):
        v = _f(r.get('pearson'))
        if r['chrom'] in members and v is not None and {cond_of.get(r['sample_a']), cond_of.get(r['sample_b'])} == {ref, cond}:
            per.setdefault((r['sample_a'], r['sample_b']), []).append(v)
    if not per:
        return None
    meds = [statistics.median(v) for v in per.values()]
    return statistics.median(meds), len(meds)


def _parts_lines(results, sw, per_chrom, parts, homologs, ref, cond):
    """The **parts** section: per part, the switches, the saddle strength change (pooled-map classes) and the E1 r."""
    if not parts:
        return []
    why = ('; '.join(f'{" and ".join(cs)} are the copies of {b} (registry contig_base)' for b, cs in homologs.items())
           or 'the sex chromosomes beside the autosomes (one X in male cells, X inactivation, dosage compensation)')
    L = [f'**parts**: the chromosomes the question may set against each other, read apart ({why}); the readings above '
         'pool them']
    blocks = (sw[0].get('_blocks') if sw else None) or {}
    for name, members in parts:
        bits = []
        if sw:
            bits.append(f'switches {_part_switches(blocks, members)}')
        text, _ = _part_strength(per_chrom, 'strength_pooled', members, ref, cond)
        if text:
            bits.append(f'saddle strength on the pooled-map classes {text}')
        rr = _part_r(results, members, ref, cond)
        if rr:
            bits.append(f'E1 r {cond} vs {ref} {rr[0]:.3f}' + (f' (median of {rr[1]} pairs)' if rr[1] > 1 else ''))
        if bits:
            L.append(f'- {name}' + (f' ({len(members)} chromosomes)' if len(members) > 1 else '') + ': '
                     + '; '.join(bits) + '.')
    return L + ['']


def parts_problems(problem, results, sw, per_chrom, parts, homologs, ref, cond):
    """homolog contigs given together are a design problem (the pooled readings read them as two chromosomes of
    one genome); a sex chromosome whose switches or strength change lean against the autosomes' is a choice the
    data make matter (kind 3: the facts, not a decision)."""
    out = []
    for b, cs in homologs.items():
        out.append(problem(
            'design', f'homolog contigs of {b} pooled',
            f'{", ".join(cs)} are the copies of {b} (registry contig_base) and are given together in chroms: the '
            'genome-wide saddle strength, the median r of E1 over chromosomes and the chromosome draws of the switch '
            'direction read them as two chromosomes of one genome.',
            'the copies are objects the question may compare (an inactive and an active X), not draws: a pooled value '
            'mixes them and a draw over two copies is no interval',
            'read each copy in the parts section of the answer, or call once per copy (chroms=[<one copy>, ...])',
            n=len(cs), unit='contigs', items=cs, measure='compartment_comparison'))
    if not parts or homologs:
        return out
    sex = [m[0] for name, m in parts if name != 'autosomes']
    auto = next((m for name, m in parts if name == 'autosomes'), [])
    facts = []
    blocks = (sw[0].get('_blocks') if sw else None) or {}
    lean = hicresult.sex_lean({c: tuple(v) for c, v in blocks.items() if c in auto or c in sex}) if blocks else None
    if lean:
        ai = lean['auto_interval']
        facts.append('switches: ' + ', '.join(f'{c} A->B {x} against B->A {y}' for c, x, y in lean['sex'])
                     + f' (the other way; one chromosome, no interval), autosomes {lean["autosomes"][0]} against '
                     f'{lean["autosomes"][1]} (share of A->B {ai[0]:.3g} to {ai[1]:.3g} over {ai[2]} chromosomes)')
    _, auto_change = _part_strength(per_chrom, 'strength_pooled', auto, ref, cond)
    if auto_change and auto_change[2] is not None and auto_change[2] < hicresult.APART_ALPHA:
        falls = auto_change[0] > auto_change[1]
        lo, hi = auto_change[3], auto_change[4]
        for c in sex:
            text, d = _part_strength(per_chrom, 'strength_pooled', [c], ref, cond)
            # one chromosome has no spread of its own: the other way only where it lies outside every autosome's
            # change, on the other side from most of them (as compare reads units against a reference range)
            if d is not None and ((d > hi) if falls else (d < lo)):
                facts.append(f'saddle strength on the pooled-map classes: {c} {text}, outside the autosomes\' changes '
                             f'({lo:+.3g} to {hi:+.3g}; {auto_change[0]} lower, {auto_change[1]} higher, sign test '
                             f'p={auto_change[2]:.2g} over chromosomes)')
    if facts:
        out.append(problem(
            'depends on choice', 'sex chromosomes in the compartment change',
            'The sex chromosomes read against the autosomes: ' + '; '.join(facts) + '.',
            'whether the sex chromosomes are read with the autosomes is a choice these values make matter (one X in '
            'male cells, X inactivation, dosage compensation); the readings above keep every chromosome given',
            'report the autosomes and the sex chromosomes apart (the parts section gives each); chroms=autosomes reads '
            'the autosomes alone', n=len(sex), unit='chromosomes', items=sex, measure='compartment_comparison'))
    return out


# -------------------------------------------------------------------------------------------- class-set forks
# a fork inside the query is compared row by row, not only on the total effect: each registered pair's change and
# each other condition's place against the reference range, under each class set of one statistic (saddle strength).
CLASS_SETS = (('strength_own', 'own E1'), ('strength_pooled', 'pooled-map classes'),
              ('strength_baseline', 'reference classes'))


def _pairs_by_class_set(rows, ref, cond):
    """[(pair label, [difference per class set])] of the registered pairs (a {cond} sample and the {ref} sample it is
    paired with), condition minus reference."""
    by = {r['sample']: r for r in rows}
    out = []
    for r in rows:
        mate = by.get(r.get('pair_with') or '')
        if r['condition'] != cond or mate is None or mate['condition'] != ref:
            continue
        d = [(_f(r.get(k)) - _f(mate.get(k))) if _f(r.get(k)) is not None and _f(mate.get(k)) is not None else None
             for k, _ in CLASS_SETS]
        names = f'{r["sample"]}/{mate["sample"]}'
        out.append((names if r.get('unit') in (None, '') or r['unit'] == r['sample'] else str(r['unit']), d, names))
    # a pair is named by its unit unless two pairs share one (two pairs of one donor): those
    # are named by unit and samples, so the reader can tell them apart
    seen = [lab for lab, _, _ in out]
    return [(lab if seen.count(lab) == 1 or lab == names else f'{lab} ({names})', d) for lab, d, names in out]


def _placements(rows, ref, others):
    """{condition: [place per class set]}: above, below or within the range of the reference samples."""
    out = {}
    for c in others:
        places = []
        for k, _ in CLASS_SETS:
            refv = [_f(r.get(k)) for r in rows if r['condition'] == ref and _f(r.get(k)) is not None]
            mine = [_f(r.get(k)) for r in rows if r['condition'] == c and _f(r.get(k)) is not None]
            if not refv or not mine:
                places.append(None)
                continue
            lo, hi = min(refv), max(refv)
            places.append(('above', statistics.median(mine), lo, hi) if min(mine) > hi else
                          ('below', statistics.median(mine), lo, hi) if max(mine) < lo else
                          ('within', statistics.median(mine), lo, hi))
        if any(places):
            out[c] = places
    return out


def _placement_line(rows, ref, cond, keys):
    """Each {cond} sample against the range of the {ref} samples, per reading in `keys` (values.tsv): how many sit below
    the lowest, inside, or above the highest. With registered strata the range is that of the {ref} samples of the
    sample's own stratum (a cohort or batch moves the value too, so the range of every stratum together is wider than
    any one of them); the count against the range of every {ref} sample together is given beside it where it differs.
    '' when no reading has values on both sides."""
    strat = lambda r: str(r.get('stratum') or '')
    by_stratum = any(strat(r) for r in rows if r['condition'] in (ref, cond))
    parts = []
    for key in keys:
        refs = [(strat(r), _f(r.get(key))) for r in rows if r['condition'] == ref and _f(r.get(key)) is not None]
        mine = [(strat(r), _f(r.get(key))) for r in rows if r['condition'] == cond and _f(r.get(key)) is not None]
        if not refs or not mine:
            continue

        def place(pairs, pool):
            n = {'below': 0, 'within': 0, 'above': 0, 'none': 0}
            for st, v in pairs:
                rv = [x for t, x in pool if t == st] if by_stratum else [x for _, x in pool]
                n['none' if not rv else 'below' if v < min(rv) else 'above' if v > max(rv) else 'within'] += 1
            return n
        n = place(mine, refs)
        text = f'{key} {n["below"]} of {len(mine)} below, {n["within"]} within, {n["above"]} above'
        if n['none']:
            text += f', {n["none"]} with no {ref} sample in its stratum'
        if by_stratum:
            per = []
            for st in sorted({t for t, _ in mine}, key=lambda t: (len(t), t)):
                rv = [x for t, x in refs if t == st]
                m = [(t, v) for t, v in mine if t == st]
                if rv:
                    k = place(m, refs)
                    per.append(f'stratum {st or "none"}: {k["below"]} of {len(m)} below the range {_fmt(min(rv), 3)} to '
                               f'{_fmt(max(rv), 3)}')
            text += ' (' + '; '.join(per) + ')' if per else ''
            whole = {'below': sum(v < min(x for _, x in refs) for _, v in mine),
                     'above': sum(v > max(x for _, x in refs) for _, v in mine)}
            if (whole['below'], whole['above']) != (n['below'], n['above']):
                text += (f'; against every {ref} sample together {whole["below"]} below and {whole["above"]} above '
                         f'(range {_fmt(min(x for _, x in refs), 3)} to {_fmt(max(x for _, x in refs), 3)})')
        parts.append(text)
    if not parts:
        return ''
    return (f'- Each {cond} sample against the range of the {ref} samples'
            + (' of its own registered stratum (values.tsv; a stratum moves the value too): ' if by_stratum else
               ' (values.tsv): ') + '; '.join(parts) + '.')


# each registered pair is one map a side, so no pair has an interval; the other pairs' changes give the scale
# beside a pair near 0, so every pair is listed up to PAIRS_LISTED (then the pairs that turn and the two nearest 0)
PAIRS_LISTED = 8
PAIR_SPREAD = ('Each pair is one map a side: no interval per pair, and the other pairs\' changes give the scale beside a '
               'value near 0.')


def _pairs_shown(pairs, turn):
    """(pairs to list, how many are left out): every pair up to PAIRS_LISTED, else the turning pairs and the two others
    nearest 0."""
    if len(pairs) <= PAIRS_LISTED:
        return pairs, 0
    turned = {lab for lab, _ in turn}
    near = sorted((x for x in pairs if x[0] not in turned), key=lambda x: min(abs(v) for v in x[1] if v is not None) if any(v is not None for v in x[1])
                  else 0)
    keep = turned | {lab for lab, _ in near[:2]}
    shown = [x for x in pairs if x[0] in keep]
    return shown, len(pairs) - len(shown)


def _pairs_text(shown):
    return '; '.join(f'{lab} ' + ' / '.join(_signed(v) if v is not None else 'n/a' for v in d) for lab, d in shown)


def class_set_rows(rows, ref, cond, others):
    """(answer lines, facts for problems): the pairs whose sign turns with the class set, and the conditions whose place
    against the reference range turns with it."""
    names = ' / '.join(w for _, w in CLASS_SETS)
    L, facts = [], {}
    pairs = _pairs_by_class_set(rows, ref, cond)
    if pairs:
        # a pair counts only where the core's admission takes its turn; one map a side gives no spread, so a
        # turn is 'signs differ, no spread', said as such
        kinds = {lab: hicresult.admit('sign', values=[(x, None) for x in d if x is not None and x != 0])
                 for lab, d in pairs}
        turn = [(lab, d) for lab, d in pairs if kinds[lab]]
        shown, more = _pairs_shown(pairs, turn)
        L.append(f'- Pairs (registered; saddle strength, {cond} minus its paired {ref}, on {names}): '
                 f'{len(turn)} of {len(pairs)} pairs change sign with the class set'
                 + (f' ({", ".join(lab for lab, _ in turn)}; signs differ, no spread)' if turn else '') + ': '
                 + _pairs_text(shown) + (f'; +{more} more (values.tsv)' if more else '') + '. ' + PAIR_SPREAD)
        if turn:
            facts['pairs'] = (turn, len(pairs), shown, more)
    places = _placements(rows, ref, others)
    # as compare reads a fork without spread: a turn only where the condition lies outside the reference range
    # on opposite sides under two class sets (above under one, below under another); within the range is no side
    turned = {c: p for c, p in places.items() if {'above', 'below'} <= {x[0] for x in p if x}}
    for c, p in turned.items():
        L.append(f'- Placement depends on the class set: {c} ' + '; '.join(
            f'{x[0]} the {ref} range under {w} ({x[1]:.3g} against {x[2]:.3g} to {x[3]:.3g})'
            for x, (_, w) in zip(p, CLASS_SETS) if x) + '.')
    if turned:
        facts['places'] = turned
    return L, facts


def class_set_problems(problem, facts, ref, cond):
    out = []
    if facts.get('pairs'):
        turn, n, shown, more = facts['pairs']
        out.append(problem(
            'depends on choice', 'registered pairs by class set',
            f'{len(turn)} of {n} registered pairs change the sign of their saddle strength change with the class set '
            f'({" / ".join(w for _, w in CLASS_SETS)}; signs differ, no spread: no pair has an interval): {", ".join(lab for lab, _ in turn)}. Every pair, {cond} minus '
            f'its paired {ref}: ' + _pairs_text(shown) + (f'; +{more} more (values.tsv)' if more else '') + '. '
            + PAIR_SPREAD,
            'how many pairs weaken is a count the class set moves: the pooled-map classes ask whether the same regions '
            'segregate less in each pair, each map\'s own E1 how strongly it segregates on its own layout (a change of '
            'the classes is mixed in), and the reference classes favour the reference',
            'give the pair count under the class set the question asks for (class_set), name the pairs that turn with '
            'it, and give both counts when the question does not settle it (fixed_set part)',
            n=len(turn), of=n, unit='pairs', items=[lab for lab, _ in turn], measure='compartment_comparison',
            fork=_fork_of('signs differ, no spread', CLASS_SETS[0][0], ', '.join(k for k, _ in CLASS_SETS[1:]),
                          n=len(turn), of=n, unit='pairs')))
    for c, p in (facts.get('places') or {}).items():
        out.append(problem(
            'depends on choice', f'placement of {c} by class set',
            f'{c} lies ' + ', '.join(f'{x[0]} the {ref} range under {w} ({x[1]:.3g} against {x[2]:.3g} to {x[3]:.3g})'
                                     for x, (_, w) in zip(p, CLASS_SETS) if x)
            + ' (saddle strength, the median of its samples against the range of the ' + ref + ' samples).',
            f'whether {c} is more or less segregated than {ref} is a reading the class set moves',
            f'give its place under the class set the question asks for (class_set) and say that the others move it; a '
            f'condition whose E1 agrees little with the {ref} classes is read on bins that are not its own A and B '
            '(fixed_set part, its fit line)',
            n=1, unit='conditions', items=[c], measure='compartment_comparison',
            fork=_fork_of('units on opposite sides', CLASS_SETS[0][0], ', '.join(k for k, _ in CLASS_SETS[1:]),
                          unit='conditions')))
    return out


def _fit_line(rows, ref, cond, others):
    """how well each condition's own E1 agrees with the reference classes (r of E1 with the {ref} baseline, the
    e1_concordance agreement table), beside the reference samples' own agreement. No threshold with a source: the
    values, and what a low one means for the readings on those classes."""
    got = {}
    for c in [ref, cond, *others]:
        v = [_f(r.get('r_with_baseline')) for r in rows if r['condition'] == c and _f(r.get('r_with_baseline')) is not None]
        if v:
            got[c] = (min(v), max(v), len(v))
    if len(got) < 2:
        return []
    # the reference samples are members of their baseline (their r is raised by construction): an other condition is
    # set against the lowest r of the compared samples, reference and condition
    floor = min((got[c][0] for c in (ref, cond) if c in got), default=None)
    low = [c for c in others if c in got and floor is not None and got[c][1] < floor]
    return [f'- Fit of the {ref} classes (Pearson r of each sample\'s E1 with the {ref} baseline; agreement.tsv): '
            + '; '.join(f'{c} {a:.3f}' + (f' to {b:.3f}' if n > 1 else '') for c, (a, b, n) in got.items())
            + '.' + (f' {", ".join(low)} agree{"s" if len(low) == 1 else ""} with these classes less than every {ref} '
                     f'and {cond} sample: the {ref}-class and pooled-map readings read {"it" if len(low) == 1 else "them"} on bins '
                     f'that are not {"its" if len(low) == 1 else "their"} own A and B, so a strength there is no comparison of segregation; compare the '
                     'tracks (concordance) or its own E1 instead. No threshold with a source: the values are given.'
                     if low else '')]



# A17: the readings of the strength part on one class set; signs that differ inside one are a fork of the statistic
STRENGTH_STATISTICS = (('own E1 classes', ('strength_own', 'strength_heldout')),
                       ('pooled-map classes', ('strength_pooled', 'segregation_pooled')))
# A18: (statistic, class set) of each fixed_set reading
FIXED_KIND = {'segregation': ('A/B contact ratio', 'ref'), 'chr_seg_ref_classes': ('class contact ratio', 'ref'),
              'strength_baseline': ('saddle strength', 'ref'), 'segregation_pooled': ('A/B contact ratio', 'pooled'),
              'strength_pooled': ('saddle strength', 'pooled'), 'chr_seg_cond_classes': ('class contact ratio', 'cond')}


def _answer(params, results, rows, comparisons, ref, cond, gene_axis, split_rows, split_warn, others=(), per_chrom=None,
            parts=(), homologs=None, forks=None):
    """The result answer block: one part per section (the keys of readings_by_section in the definition), each with its
    main reading (the query's readings: retention by starting class with the replicate-consistent switch beside it for
    switching, classes no condition chose for segregation), the qualifiers that change what may be said (readings that
    disagree by sign or order; no cutoffs) as the sentence to carry, and the readings that agree in one clause; then one
    design line and one "Not run" line. `forks`: a list that gains, as problem() keyword arguments, every fork the
    block reports (a sign that depends on the axis, the statistic or the class set), so the call's Problems carry it."""
    forks = [] if forks is None else forks
    units = {c: len({r['unit'] for r in rows if r['condition'] == c}) for c in (ref, cond)}
    r0 = _prim(comparisons.get('strength_pooled'), cond) or _prim(comparisons.get('segregation_pooled'), cond)
    design = f'Design: {ref} {units[ref]} and {cond} {units[cond]} units' + (f' (n counts {r0["p_counts"]})'
                                                                         if r0.get('p_counts') else '')
    design += ('; n <= 2 units on a side, so the comparisons give values and no test over units.'
               + (' One map a condition: the switch directions below come from chromosome draws of the switched bins '
                  'and the split halves give each map\'s own noise floor (within-map: chromosomes of one map paired, '
                  'not biological replicates); they show whether a difference runs through the genome of these maps, '
                  'not whether another sample of the condition would show it.' if max(units.values()) == 1 else '')
               if _f(r0.get('p')) is None else
               f'; {r0.get("test")}, smallest p {_fmt(r0.get("p_floor"), 3)}. Each p below is that test over the units.')
    L = ['## For your answer', '', design, '']

    # concordance: the switching on the condition means with its criterion on these data (each sample against the
    # reference samples, the reference samples among themselves beside it)
    sw = [r for r in _switching(results, cond, ref, []) if r['condition'] == cond]
    L.append(f'**concordance**: which bins switch between A and B ({ref} -> {cond})')
    if sw:
        L += _class_rule_lines(results, rows, comparisons, sw, ref, cond)
        axis = _axis_direction(results, gene_axis, sw, ref, forks)
        if axis:
            L.append(axis)
        L += _vector_match_lines(gene_axis, ref, cond)
    else:
        L.append('- No replicate-consistent switching table (see the e1_concordance measure card).')
    corr = _e1_correlation_line(results, ref, cond, [r['sample'] for r in rows])
    beside = (f'mean r of E1 with the {ref} samples, {cond} minus {ref}: '
              f'{_reading(comparisons.get("r_to_ref_samples"), cond)}')
    cross = {c: [(x['sample'], _f(x.get('n_ref_other_stratum')), _f(x.get('n_ref_compared'))) for x in rows
                 if x['condition'] == c] for c in (ref, cond)}
    if any(n for c in cross.values() for _, n, _ in c):
        # the mean of each sample is over the reference samples it is compared with; some sit in another registered
        # stratum, and the two sides can hold different shares of such pairs
        beside += ('; of the sample pairs these means are taken over, those across registered strata: '
                   + ', '.join(f'{c} {_count(sum(n or 0 for _, n, _ in v))} of {_count(sum(m or 0 for _, _, m in v))}'
                               for c, v in cross.items())
                   + ' (per sample n_ref_other_stratum in values.tsv; the r by stratum before it gives the pairs apart)')
    L.append((f'- Track similarity: {corr[0][:-1]}. ' if corr else '- Track similarity: ')
             + (f'Beside it, the {beside}.' if corr else f'{beside}.'))
    placed = _conditions_r_line(results['concordance'], ref, cond, others)
    if placed:
        L.append(placed)
    alike = _alike_line(results['concordance'], [ref, cond, *others])
    if alike:
        L.append(alike)
    L.append('')

    # noise_floor: split halves, when run
    mine = [r for r in split_rows if r['condition'] == cond and r.get('reference_condition', ref) == ref]
    extra = [r for r in split_rows if r.get('reference_condition', ref) != ref]
    if mine or split_warn or extra:
        L.append('**noise_floor**: sign disagreement from one map\'s own sampling noise (reads halved at random)')
        for r in mine:
            L.append(f'- {r["sample_condition"]} vs {r["sample_reference"]}: {_pct(r["switched_both_halves"])} of bins '
                     f'switch the same way on both halves; each map\'s own sign disagreement '
                     f'{r["sample_reference"]} {_pct(r["disagreement_ref"])}, {r["sample_condition"]} '
                     f'{_pct(r["disagreement_cond"])}' + _off_axis_text(r) + '.')
        L += [f'- {w[0].upper() + w[1:]}.' for w in split_warn]
        if extra:
            L.append('- ' + _other_pairs_text(extra, list(dict.fromkeys([ref, cond, *others]))) + ' split_switching.tsv.')
        L.append('')

    # strength: two questions, one row each (a decision point: class_set). One class set for every sample, chosen by
    # no condition (the pooled map's E1), asks whether the same regions segregate more or less and whether every pair
    # does; each sample's own E1 asks how strongly each map segregates on its own layout, and mixes a change of the
    # classes into the strength where compartments move. class_set=both gives both rows; the A/B contact ratio beside
    # them is another statistic on the pooled-map classes
    chosen = str(params.get('class_set') or 'both')
    rows_of = {'own': ('strength_own', 'each map on its own layout: saddle strength, own E1 classes (a change of the '
                                       'classes is mixed in where compartments move)'),
               'pooled': ('strength_pooled', 'the same regions in every sample: saddle strength on the pooled-map '
                                             'classes (one class set, chosen by no condition)')}
    # class_set names the row the question asks for; the other row is still given, as the other question's
    order = ['own', 'pooled'] if chosen not in ('own', 'pooled') else [chosen, 'pooled' if chosen == 'own' else 'own']
    main_keys = [(rows_of[x][0], ('Main reading, ' if chosen == 'both' or x == chosen else
                                  f'The other question (class_set={x}), ') + rows_of[x][1]) for x in order]
    main_keys.append(('segregation_pooled', 'Beside it, A/B contact ratio on the pooled-map classes'))
    L.append(f'**strength**: how segregated A and B are ({cond} minus {ref}; class_set={chosen}: '
             + ('own E1 and pooled-map classes answer two questions, one main row each' if chosen == 'both' else
                f'the question asks for the {chosen} row; the other is given after it') + ')')
    for key, what in main_keys:
        if comparisons.get(key) is not None:
            line = f'- {what} ({key}): {_reading(comparisons.get(key), cond)}'
            if key == 'strength_own' and comparisons.get('strength_own_gene_axis') is not None:
                # the same reading on the gene axis, in the same line; a sign that differs depends on the axis (A16)
                g, o = _sign_of(comparisons.get('strength_own_gene_axis'), cond), _sign_of(comparisons.get(key), cond)
                gene = _reading(comparisons.get('strength_own_gene_axis'), cond)
                kind = _turn(comparisons, (key, 'strength_own_gene_axis'), cond)
                line += (f'; beside it on the gene axis (strength_own_gene_axis): {gene}'
                         + (f'. The sign depends on the axis ({kind}; E1 or the vector that follows genes per bin): give '
                            'both and say which axis each conclusion uses' if kind else
                            f' ({NOT_APART})' if g is not None and o is not None and g != o else ''))
                if kind:
                    forks.append(dict(fork=_fork_of(kind, key, 'strength_own_gene_axis'),
                        kind='depends on choice', object='strength by axis',
                        text=f'The saddle strength change on own E1 classes ({cond} minus {ref}) has opposite signs by '
                             f'axis: E1 in every region (strength_own) {_reading(comparisons.get(key), cond)}; the gene '
                             f'axis (strength_own_gene_axis) {gene}.',
                        means='the direction of the own-class strength change depends on the axis: E1 in every region, '
                              'or in each map and region the leading vector that follows genes per bin best, which can '
                              'give the compared maps different vectors in a region (the concordance_gene_axis step, '
                              'axis_match.tsv)',
                        action='give the reading on the axis the question\'s A/B definition uses, or both when it does '
                               'not settle it; say which axis each conclusion uses',
                        unit='readings', items=['strength_own', 'strength_own_gene_axis']))
            L.append(line + '.')
    placed = _placement_line(rows, ref, cond, [rows_of[x][0] for x in order])
    if placed:
        L.append(placed)
    signs = {k: _sign_of(comparisons.get(k), cond) for k, _ in main_keys}
    if 'strength_heldout' in comparisons:
        signs['strength_heldout'] = _sign_of(comparisons.get('strength_heldout'), cond)
    if len({v for v in signs.values() if v is not None}) > 1:
        eff = lambda k: _signed(_prim(comparisons.get(k), cond).get('effect'))
        across = signs.get('strength_own') is not None and signs.get('strength_pooled') is not None \
            and signs['strength_own'] != signs['strength_pooled']
        # A17: on one class set, readings of another statistic (or the held-out corners) with another sign: a fork of
        # the statistic, said with each value; no label we cannot infer
        stat = [(w, [k for k in ks if signs.get(k) is not None]) for w, ks in STRENGTH_STATISTICS]
        stat = [(w, ks) for w, ks in stat if len({signs[k] for k in ks}) > 1]
        kinds = {w: _turn(comparisons, ks, cond) for w, ks in stat}
        said = [f'on {w} the readings differ in sign (' + ' against '.join(f'{k} {eff(k)}' for k in ks) + f'): {NOT_APART}'
                for w, ks in stat if not kinds[w]]
        stat = [(w, ks) for w, ks in stat if kinds[w]]
        if across:
            said.append('own E1 and pooled-map classes answer two questions (class_set): give the one the question asks '
                        'for, both when it does not settle it, and say which one each conclusion answers')
        for w, ks in stat:
            said.append(f'on {w} the readings differ in sign (' + ' against '.join(f'{k} {eff(k)}' for k in ks)
                        + f'): a fork of the statistic ({kinds[w]}), each value with its evidence above')
            forks.append(dict(fork=_fork_of(kinds[w], ks[0], ', '.join(ks[1:])),
                kind='depends on choice', object=f'strength by statistic ({w})',
                text=f'On {w} the strength change ({cond} minus {ref}) has opposite signs by reading: '
                     + '; '.join(f'{k} {_reading(comparisons.get(k), cond)}' for k in ks) + '.',
                means='the direction depends on the statistic read on one class set: saddle strength reads the corner '
                      'bins (the extreme quantiles of E1), the A/B contact ratio every classed bin, held-out strength '
                      'the corners chosen on the other half of the map\'s reads; a change in the weak or the strong '
                      'part of the axis can move them apart',
                action='give the statistic the question or its source names, or both with their evidence; say which '
                       'one each conclusion uses',
                unit='readings', items=list(ks)))
        L.append('- The sign differs between these readings (' + ', '.join(
            f'{k} {eff(k)}' for k in signs if signs[k] is not None) + ')' + (': ' + '; '.join(said) if said else
                                                                            ': they differ in class set and statistic at once')
                 + '.')
    elif 'strength_heldout' in comparisons:
        L.append(f'- Agrees: held-out saddle strength on split halves {_reading(comparisons.get("strength_heldout"), cond)}.')
    L.append('')

    # parts: homolog contigs and sex chromosomes read apart, beside the pooled readings
    L += _parts_lines(results, sw, per_chrom, parts, homologs or {}, ref, cond)

    # fixed_set: one class set for every sample
    # the readings of the fixed class sets table below (one set of A/B bins for every sample); one sign on all of them
    # does not come from the choice of classes
    # each entry names its statistic and its class set: the line sets class sets against each other, and three
    # statistics stand in it (the A/B contact ratio, the class contact ratio of class_contact_change, saddle strength)
    fixed = [('segregation', f'A/B contact ratio, {ref} classes'),
             ('chr_seg_ref_classes', f'class contact ratio (AA+BB)/2AB, {ref} classes'),
             ('strength_baseline', f'saddle strength, {ref} classes'),
             ('segregation_pooled', 'A/B contact ratio, pooled-map classes'),
             ('strength_pooled', 'saddle strength, pooled-map classes'),
             ('chr_seg_cond_classes', f'class contact ratio (AA+BB)/2AB, {cond} classes')]
    got = [(k, w, _sign_of(comparisons.get(k), cond)) for k, w in fixed if comparisons.get(k) is not None]
    if got:
        L.append(f'**fixed_set**: the change with every sample read on one class set ({ref} classes favour {ref}, '
                 f'{cond} classes favour {cond}, pooled-map classes neither)')
        text = '; '.join(f'{w} ({k}) {_signed(_prim(comparisons.get(k), cond).get("effect"))}' for k, w, _ in got)
        if len({sg for _, _, sg in got if sg is not None}) > 1:
            # A18: which of the two forks the signs differ by: one statistic on two class sets, or two statistics on
            # one class set (or neither alone, when the readings that differ change both)
            sg = {k: x for k, _, x in got if x is not None}
            by_set = sorted({st for k, (st, _) in FIXED_KIND.items() if k in sg
                             if len({sg[j] for j, (t, _) in FIXED_KIND.items() if t == st and j in sg}) > 1})
            by_stat = sorted({cs for k, (_, cs) in FIXED_KIND.items() if k in sg
                              if len({sg[j] for j, (_, c) in FIXED_KIND.items() if c == cs and j in sg}) > 1})
            what = (['class set'] if by_set else []) + (['statistic'] if by_stat else [])
            kind = _turn(comparisons, [k for k, _, x in got if x is not None], cond)
            L.append(f'- The sign depends on the {" and on the ".join(what) or "class set and statistic at once"} '
                     f'({kind}): {text}. Give the reading on the class set the question asks for (class_set), with the '
                     'statistic it names, and say that the others move it.' if kind else
                     f'- The signs differ by class set or statistic ({text}): {NOT_APART}.')
            names = {'ref': f'{ref} classes', 'pooled': 'pooled-map classes', 'cond': f'{cond} classes'}
            signed = [k for k, _, x in got if x is not None]
            forks += [dict(fork=_fork_of(kind, signed[0], ', '.join(signed[1:]), n=len(signed), of=len(got)),
                kind='depends on choice', object='total change by ' + (' and '.join(what) or 'class set and statistic'),
                text=f'The total change ({cond} minus {ref}) with every sample on one class set has opposite signs: '
                     f'{text}.' + (f' One statistic on two class sets: {", ".join(by_set)}.' if by_set else '')
                     + (' Two statistics on one class set: ' + ', '.join(names[c] for c in by_stat) + '.'
                        if by_stat else ''),
                means=f'{ref} classes favour {ref}, {cond} classes favour {cond}, the pooled-map classes neither; the '
                      'A/B contact ratio reads every classed bin, the class contact ratio the summed contacts by class '
                      'pair, saddle strength the corner bins',
                action='give the reading on the class set the question asks for (class_set) and the statistic it names, '
                       'both when it does not settle it; say which one each conclusion uses',
                unit='readings', items=signed)] if kind else []
        else:
            L.append(f'- The same sign on every class set: {text}; the total change does not come from the choice of '
                     'classes.')
        L += class_set_rows(rows, ref, cond, others)[0]
        L += _fit_line(rows, ref, cond, others)
        L.append('')

    # class_contacts: contact change by class pair, under both class tracks
    blocks = _class_blocks(results)
    if blocks:
        L.append(f'**class_contacts**: contact change by class pair ({cond} / {ref}, mean log2 O/E, all chosen '
                 'chromosomes; a log ratio of pooled maps, no test)')
        for src in (ref, cond):
            if src in blocks:
                L.append(f'- On the {src} classes: ' + ', '.join(f'{b} {_signed(v)}' for b, v in blocks[src].items()) + '.')
        both = [b for b in blocks.get(ref, {}) if b in blocks.get(cond, {})]
        differ = [b for b in both if (_f(blocks[ref][b]) or 0) * (_f(blocks[cond][b]) or 0) < 0]
        if differ:
            L.append(f'- The direction of {", ".join(differ)} differs between the two class tracks: give both and say '
                     'which class track each conclusion uses.')
        elif both:
            L.append('- Agrees: every block has the same direction under both class tracks.')
        L += _corner_lines(blocks.get(ref, {}), comparisons, ref, cond, forks)
        L.append('')

    skipped = []
    if not gene_axis.get('has_genes'):
        skipped.append('switch counts with the vector that follows gene density best (genes=<GTF/GFF or gene table>)')
    if str(params.get('split_half', 'auto')).lower() == 'none':
        skipped.append('split halves of single-unit maps (split_half=auto)')
    L.append(('Not run: ' + '; '.join(skipped) + '. Steps already run are reused when you add one.') if skipped
             else 'Not run: nothing.')
    L.append('')
    return L


def _axis_direction(results, gene_axis, sw, ref, forks=None):
    """The switching axis readings beside the main one (computed only with genes=): the switches when the regions take
    the vector that follows gene density best (every gene, and protein-coding genes); one line, and whether the larger
    direction changes. An axis has a direction only where its counts are apart from equal (_side): 1/0 against 0/1 is
    no flip, and one axis with a direction beside one without is said as such."""
    other = [(gene_axis.get('result'), 'on the gene axis (axis=genes)', 'gene axis')]
    if (gene_axis.get('pc') or {}).get('result') is not None:
        other.append((gene_axis['pc']['result'], 'with the vector chosen by protein-coding genes per bin',
                      'protein-coding gene axis'))
    a = _direction(sw, sw[0]['condition'])
    parts, counts, axes = [], [], ['axis used']
    for result, what, short in other:
        if result is None or a is None:
            continue
        b = _direction(_switching({'concordance': result}, None, ref, []), sw[0]['condition'])
        if b is None:
            continue
        parts.append(f'{what} {_counts(*b)}')
        counts.append(b)
        axes.append(short)
    if not parts:
        return ''
    main = f'switches every sample shows, axis used {_counts(*a)} bins; beside it, '
    counts.insert(0, a)
    if not any(x[0] or x[1] for x in counts):
        return f'- No bin switches on any axis: {main}{"; ".join(parts)}.'
    sides = [_side(*x) for x in counts]
    known = {x for x in sides if x}
    if forks is not None and known and (len(known) > 1 or None in sides):
        forks.append(dict(
            kind='depends on choice', object='switching direction by axis',
            text=f'The larger switching direction ({ref} -> {sw[0]["condition"]}, replicate-consistent bins) '
                 + ('is opposite on two axes' if len(known) > 1 else 'is apart from equal on one axis and not on another')
                 + f': {main}' + '; '.join(parts) + '.',
            means='which direction more bins switch depends on the axis: E1 in every region, or in each map and region '
                  'the leading vector that follows genes per bin best (every gene, or protein-coding genes); where the '
                  'compared maps took different vectors the gene-axis switches set two vectors against each other (the '
                  'concordance_gene_axis step, axis_match.tsv)',
            action='give the direction on the axis the question\'s A/B definition uses, or every axis when it does not '
                   'settle it; say which axis (and gene count) each conclusion uses',
            unit='axes', items=axes))
    if len(known) > 1:
        return (f'- The larger switching direction depends on the axis: {main}' + '; '.join(parts)
                + '. Give both and say which axis (and gene count) each conclusion uses.')
    if known and None in sides:
        return (f'- A switching direction on one axis and none on another: {main}' + '; '.join(parts)
                + '. Give both and say which axis (and gene count) each conclusion uses.')
    if known:
        return f'- Agrees across axes: {main}{"; ".join(parts)}: the larger direction is the same.'
    return (f'- No axis gives a switching direction: {main}{"; ".join(parts)}: on no axis do chromosome draws set '
            'A->B and B->A apart from equal, so the axes have no sign to set against each other.')


def _vector_match_lines(gene_axis, ref, cond):
    """where the gene-axis tracks gave a {cond} or {ref} sample another leading vector than a compared {ref}
    sample in a region (the gene-axis e1_concordance by_sample.tsv, from its axis_match.tsv), one line per gene count:
    the regions, the r of the two axes there and the switched fraction on them and on E1 of both. Nothing where every
    compared map took one vector, or where the step did not run."""
    L = []
    for info, what in ((gene_axis, 'gene axis'), (gene_axis.get('pc') or {}, 'protein-coding gene axis')):
        result = info.get('result')
        jobs = getattr(result, 'jobs', None)
        if not jobs:
            continue
        path = (next(iter(jobs.values())).tables or {}).get('by_sample')
        if not path or not Path(path).is_file():
            continue
        hit = [r for r in _read(path) if r.get('group') in (ref, cond) and (_f(r.get('regions_other_vector')) or 0) > 0]
        if not hit:
            continue
        L.append(f'- On the {what} the compared maps took different leading vectors in some regions (each sample against '
                 f'the {ref} samples; by_sample.tsv and axis_match.tsv of that step): ' + '; '.join(
                     f"{r['sample']} {_count(r['regions_other_vector'])} of {_count(r['regions_compared'])} regions, r of "
                     f"the two axes there {_fmt(r.get('r_other_vector'), 3)}, switched {_pct(r.get('switched_other_vector'))}"
                     f" (E1 of both: r {_fmt(r.get('r_other_vector_E1'), 3)}, {_pct(r.get('switched_other_vector_E1'))})"
                     for r in hit[:6]) + (f'; +{len(hit) - 6} more' if len(hit) > 6 else '')
                 + '. A switch there sets two vectors against each other; they are one pattern only where the two axes '
                   'correlate (the order of eigenvectors can change between maps).')
    return L


CORNER_BLOCKS = ('AA', 'BB', 'AB')


def _corner_lines(pixel, comparisons, ref, cond, forks=None):
    """the class-pair change on the {ref} classes read two ways: the pixel means over every bin of a class
    (class_contact_change, pooled maps) and the saddle corners' mean O/E (the corner_fraction extreme bins of the same
    {ref} baseline, compartment_strength grouping baseline, compared over the samples). A block whose sign differs
    between them is a fork of the summary."""
    corner = {b: comparisons.get(f'corner_{b}') for b in CORNER_BLOCKS}
    got = [b for b in CORNER_BLOCKS if corner[b] is not None and not isinstance(corner[b], str)]
    if not got:
        return []
    L = [f'- At the saddle corners of the {ref} classes (the extreme bins of the {ref} baseline, compartment_strength '
         'corners; mean O/E, condition minus reference): ' + ', '.join(f'{b} {_reading(corner[b], cond)}' for b in got)
         + '.']
    differ = [b for b in got if b in pixel and _sign(_f(pixel[b])) is not None and _sign_of(corner[b], cond) is not None
              and _sign(_f(pixel[b])) != _sign_of(corner[b], cond)]
    kinds = {b: _turn(comparisons, (f'corner_{b}',), cond, extra=[(_f(pixel[b]), None)]) for b in differ}
    if any(not kinds[b] for b in differ):
        L.append(f'- The direction of {", ".join(b for b in differ if not kinds[b])} differs between every classed bin '
                 f'and the saddle corners: {NOT_APART}.')
    differ = [b for b in differ if kinds[b]]
    if differ:
        L.append(f'- The direction of {", ".join(differ)} differs between every classed bin and the saddle corners: give '
                 'both and say which summary each conclusion uses.')
        if forks is not None:
            order = ('opposite signs', 'apart under one only', 'signs differ, no spread')
            worst = min((kinds[b] for b in differ), key=lambda k: order.index(k) if k in order else 9)
            forks.append(dict(
                fork=_fork_of(worst, 'class_contact_change', ', '.join(f'corner_{b}' for b in differ), n=len(differ),
                              of=len(got), unit='blocks'),
                kind='depends on choice', object='class contacts by summary',
                text=f'On the {ref} classes the class-pair change ({cond} against {ref}) has opposite signs by summary: '
                     + '; '.join(f'{b}: every classed bin (class_contact_change, mean log2 O/E of pooled maps, no test) '
                                 f'{_signed(pixel[b])}, saddle corners (corner_{b}) {_reading(corner[b], cond)}'
                                 for b in differ) + '.',
                means='the pixel means weigh every bin of a class (A = baseline E1 > 0), the corners only its extreme '
                      'bins; a change in the weak part of the axis and one in the strong part can move them apart',
                action='give the summary the question or its source names, or both with their evidence; say which one '
                       'each conclusion uses',
                unit='blocks', items=differ))
    return L


def _class_blocks(results):
    """{classes_from: {block: mean_log2fc}} of the genome scope of class_contact_change."""
    cc = results.get('contact_change')
    try:
        rows = [r for r in _read(cc.table('blocks')) if r['scope'] == 'genome']
    except Exception:
        return {}
    out = {}
    for r in rows:
        out.setdefault(r['classes_from'], {})[r['block']] = r.get('mean_log2fc')
    return out


def _report(hic, ds, params, folder, results, rows, metrics, comparisons, ref, cond, others, ok, per_chrom, gene_axis,
            split_lines=(), answer=()):
    L = [f'# A/B compartments: {cond} vs {ref} ({ds.name})', '', *answer]
    n = {c: sorted({s.unit for s in ok if s.condition == c}) for c in [ref, cond] + list(others)}
    run = ['## Run', '']
    run += [f'Samples with E1: {len(ok)}. Independent units per condition: '
          + '; '.join(f'{c} {len(u)}' for c, u in n.items() if u) + '.',
          *[line for line in {getattr(c, 'design', {}).get('unit_line', '') for c in comparisons.values()} if line][:1],
          f'Strata (from the registry): {ds.stratum_field([s for s in ok if s.condition in (ref, cond)]) or "none"}. '
          f'Registered pairs: ' + (', '.join(f'{s.name}/{s.pair_with}' for s in ok if s.pair_with) or 'none') + '.',
          f'Baseline: E1 of the pooled map of the {len(results["baseline_reference"].params.get("_members", []))} {ref} '
          f'samples (fixed A/B classes for every sample). Resolution {params["resolution"]} bp, chromosomes '
          f'{params["chroms"]}.',
          *[line for line in [results['e1'].params.get('_weights_line', '')] if line],
          *_e1_correlation_line(results, ref, cond, ok), *split_lines, '']
    not_finite = {}
    for metric, _ in metrics:
        bad = tuple(r['sample'] for r in rows if r.get(metric) not in (None, '') and _f(r.get(metric)) is None)
        if bad:
            not_finite.setdefault(bad, []).append(metric)
    for bad, names in not_finite.items():
        run.append(f'{", ".join(names)} {"is" if len(names) == 1 else "are"} not a finite number for {", ".join(bad)}; '
                   f'those samples are left out of {"its" if len(names) == 1 else "their"} comparison (the measure\'s '
                   'per-bin table shows which bins are not finite).')
    run.append('')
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
        strata_col = ''
        if not prim and not isinstance(c, str) and c is not None:
            # no test over units (one unit per side): the effect within each stratum (batch, enzyme, cohort) and how
            # many strata share its sign, from compare's within_stratum row
            ws = [x for x in c.rows if x.get('contrast', '').startswith(cond) and x.get('design') == 'within_stratum']
            if ws:
                r = ws[0]
                effects = r.get('stratum_effects', '')
                try:
                    effects = ', '.join(f'{k} {_fmt(v, 3)}' for k, v in json.loads(effects).items())
                except (TypeError, ValueError):
                    pass
                strata_col = f"{r.get('n_same_sign', '')} of {r.get('n_strata', '')} same sign ({effects})"
        frow.append({'value': metric, 'classes from': classes, 'favours': favours, 'test': r.get('test', 'not compared'),
                     'n_ref': r.get('n_reference', ''), 'n_cond': r.get('n_condition', ''), 'effect': r.get('effect', ''),
                     'p': r.get('p', ''), 'p_floor': r.get('p_floor', ''), 'within strata': strata_col})
    L += [f'## The change on fixed class sets ({cond} vs {ref}, primary rows)', '',
          'Every sample read on one set of A/B bins; the classes come from the map named. Effects are condition minus '
          'reference; all rows are in the comparisons table below. Where the units give no test (one per side) and the '
          'samples carry strata, the row is the within-stratum effect: the mean of the effects inside each stratum, '
          'and how many strata share its sign.', '']
    fcols = ['value', 'classes from', 'favours', 'test', 'n_ref', 'n_cond', 'effect', 'p', 'p_floor']
    L += _md_table(frow, fcols + (['within strata'] if any(r['within strata'] for r in frow) else []))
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
            crow.append({'value': metric, 'scope': r.get('scope', ''), 'design': r.get('design', ''), 'test': r.get('test', ''),
                         'primary': 'yes' if str(r.get('primary', '')).lower() == 'true' else '',
                         'n_ref': r.get('n_reference', ''), 'n_cond': r.get('n_condition', ''),
                         'effect': r.get('effect', ''), 'p': r.get('p', ''), 'p_floor': r.get('p_floor', ''),
                         'q_bh': r.get('q_bh', ''), 'pairs': r.get('pair_differences', '')[:200],
                         'note': r.get('note', '')})
    L += _md_table(crow, ['value', 'scope', 'design', 'test', 'primary', 'n_ref', 'n_cond', 'effect', 'p', 'p_floor', 'q_bh', 'pairs', 'note'])
    L += ['', 'What the values are:', *[f'- {m}: {s}' for m, s in metrics], '']

    L += ['## Per sample', '', f'Per-sample values table: {folder}/values.tsv', '']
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

    L += run
    L += ['## Facts of the steps', '']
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
    L += ['', '## Files', '']
    for key, res in results.items():
        if hasattr(res, 'folder') and hasattr(res, 'record'):
            L.append(f'- {key}: {res.record.get("title")}: measure card {res.folder}/CARD.md')
    for metric, c in comparisons.items():
        if not isinstance(c, str):
            L.append(f'- compare {metric}: comparison card {c.folder}/CARD.md')
    L += ['', 'Limits: the baseline is the E1 of the reference samples\' pooled map and favours them; the pooled track of '
              'both conditions is weighted by depth; copy-number changes move E1 and contact frequencies and are not '
              'corrected; the replicate-consistent class is stricter with more samples per condition.']
    (folder / 'REPORT.md').write_text('\n'.join(L) + '\n')
