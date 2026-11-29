"""compartment_comparison: the verified composition (see compartment_comparison.yaml). Host-side Python only: every
number comes from a measure's recipe in its image or from hicrun.compare; this file binds them and writes REPORT.md: the
result answer block first (also the query's run log entry), then the tables."""
import csv
import io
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
                                    B_mean_abs=row['B_mean_abs'])
    for row in results['ab_ratio_pooled'].values():
        table[row['sample']]['segregation_pooled'] = row['segregation']
    for key in ('strength_own', 'strength_pooled', 'strength_baseline', 'strength_own_gene_axis'):
        for row in (results[key].values() if key in results else []):
            if row['sample'] in table:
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
    if 'split' in results:
        for row in results['split'].values():
            if row['sample'] in table:
                table[row['sample']].update(split_sign_agreement=row['sign_agreement'],
                                            strength_heldout=row['heldout_strength'],
                                            strength_insample_half=row['insample_strength'])
    field = ds.stratum_field(main)
    stratum_of = {s.name: s.stratum(field) for s in ok} if field else {}
    split_lines, split_rows, split_warn = _split_readings(results.get('split'), ok, ref, cond, others, folder, stratum_of)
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
    answer = _answer(params, results, rows, comparisons, ref, cond, gene_axis, split_rows, split_warn, others)
    _report(hic, ds, params, folder, results, rows, metrics, comparisons, ref, cond, others, ok, per_chrom, gene_axis,
            split_lines, answer)
    return hic.QueryResult('compartment_comparison', folder, results, answer='\n'.join(answer))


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
        # file's content and time, so rewriting the same track at every call made them run again (NEW-ISSUES #117)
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
    """(A->B bins, B->A bins) of one condition in consensus_switches rows, or None."""
    for r in rows:
        if r['condition'] == cond:
            ab = _f(r.get('n_start_A')) * _f(r.get('A_to_B')) if _f(r.get('n_start_A')) is not None else None
            ba = _f(r.get('n_start_B')) * _f(r.get('B_to_A')) if _f(r.get('n_start_B')) is not None else None
            if ab is not None and ba is not None:
                return round(ab), round(ba)
    return None


# Switch counts of one axis have a direction only where a two-sided exact binomial test of A->B against B->A (equal
# odds) gives p < DIRECTION_ALPHA; the conventional 5 % level, as no parameter of this query sets one. 1/0 or 0/1 is no
# direction (the least p of 5 bins is 0.0625).
DIRECTION_ALPHA = 0.05


def _binom_p(ab, ba):
    """Two-sided exact binomial p of ab A->B bins against ba B->A bins under equal odds (1.0 for 0/0)."""
    n, k = ab + ba, min(ab, ba)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def _side(ab, ba):
    """'A->B' or 'B->A' where the counts are apart from equal (_binom_p < DIRECTION_ALPHA), else None."""
    if _binom_p(ab, ba) >= DIRECTION_ALPHA:
        return None
    return 'A->B' if ab > ba else 'B->A'


def _counts(ab, ba):
    p = _binom_p(ab, ba)
    return f'A->B {ab} / B->A {ba} ' + (f'({_side(ab, ba)} more, binomial p={p:.2g})' if _side(ab, ba) else
                                        f'(no direction, binomial p={p:.2g})' if ab or ba else '(no switch)')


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
    return ('has no direction on any axis: no axis counts A->B and B->A apart from equal (two-sided binomial, '
            f'p >= {DIRECTION_ALPHA:g}), so there is no sign to set against another')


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


def _e1_correlation_line(results, ref, cond, ok):
    """The per-chromosome E1 correlation between the compared conditions beside the spread within each condition and
    between libraries of one unit (median over chromosomes of the per-chromosome Pearson r, as e1_concordance
    pairs.tsv gives it per pair). `ok`: the samples, or their names."""
    job = next(iter(results['concordance'].jobs.values()))
    if 'pairs' not in job.tables:
        return []
    names = {getattr(s, 'name', s) for s in ok}
    groups = {}
    for r in _read(job.tables['pairs']):
        if r['sample_a'] not in names or r['sample_b'] not in names:
            continue
        v = _f(r.get('median_chrom_pearson'))
        if v is None:
            continue
        ca, cb = r['condition_a'], r['condition_b']
        if str(r.get('same_unit', '')).lower() == 'true':
            key = 'libraries of one unit'
        elif {ca, cb} == {ref, cond}:
            key = f'{cond} vs {ref}'
        elif ca == cb and ca in (ref, cond):
            key = f'within {ca}'
        else:
            continue
        groups.setdefault(key, []).append((v, f"{r['sample_a']}/{r['sample_b']}"))
    if not groups:
        return []

    def part(key):
        vals = sorted(groups[key])
        if len(vals) <= 3:
            return f'{key}: ' + ', '.join(f'{name} {v:.3f}' for v, name in vals)
        return (f'{key}: median {statistics.median(v for v, _ in vals):.3f} (range {vals[0][0]:.3f}-{vals[-1][0]:.3f}, '
                f'{len(vals)} pairs)')
    order = [k for k in (f'{cond} vs {ref}', f'within {ref}', f'within {cond}', 'libraries of one unit') if k in groups]
    return ['E1 correlation per chromosome (median over chromosomes of the Pearson r of E1; e1_concordance pairs.tsv '
            f'and by_chrom.tsv): ' + '; '.join(part(k) for k in order) + '.']


def _conditions_r_line(conc, ref, cond, others):
    """Each condition's likeness to the reference beside the reference's own spread: per condition, the median over its
    samples of the sample's median E1 r with the reference samples (by_condition.tsv: itself and its own unit left out),
    and with the condition's samples. One line, or none without other conditions or the table."""
    job = next(iter(conc.jobs.values()))
    if not others or 'by_condition' not in job.tables:
        return ''
    vals = {}
    for r in _read(job.tables['by_condition']):
        v = _f(r.get('median_r'))
        if v is not None and r.get('n') not in ('0', ''):
            vals.setdefault((r['condition'], r['against']), []).append(v)
    med = lambda c, a: statistics.median(vals[(c, a)]) if vals.get((c, a)) else None
    parts = []
    for c in [ref, cond] + [o for o in others if o not in (ref, cond)]:
        x, y = med(c, ref), med(c, cond)
        if x is None and y is None:
            continue
        label = f'within {ref}' if c == ref else c
        parts.append(f'{label} {x:.3f}' if x is not None else f'{label} -')
        if y is not None and c not in (ref, cond):
            parts[-1] += f' (with {cond} {y:.3f})'
    if len(parts) < 2:
        return ''
    return (f'- Each condition against {ref} (median over its samples of the E1 r with the {ref} samples, itself and its '
            f'own unit left out; by_condition.tsv): ' + '; '.join(parts) + f'. A condition far below the r within {ref} is '
            f'unlike {ref} whichever of {ref} and {cond} it is closer to.')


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


def _split_switch(ref_t, cond_t):
    """Switching between a reference map and a condition map read on their split halves: the share of bins whose
    sign differs on half 1 (and on half 2), the share of those that switch the same way on both halves, and each map's
    own sign disagreement between its halves over the same bins (the noise floor of a half-depth switch)."""
    sg = []
    for key, (r1, r2) in ref_t.items():
        if key not in cond_t:
            continue
        signs = [_sign(x) for x in (r1, r2, *cond_t[key])]
        if None not in signs:
            sg.append(signs)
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
            'disagreement_cond': sum(c != d for _, _, c, d in sg) / n}


def _split_readings(split, ok, ref, cond, others, folder, stratum_of=None):
    """First-screen lines of the split halves: each split map's sign agreement and held-out saddle, and for every
    pair of split maps across a contrast (the one map of each side, or the maps of one stratum when the samples carry
    strata) the switches that reproduce across halves against both maps' own noise."""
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
            r = _split_switch(a, b)
            if r is None:
                continue
            rows.append({'condition': c, 'stratum': stratum_of.get(ra, ''), 'sample_reference': ra,
                         'sample_condition': cb, **r})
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
                            f'read the switches that reproduce on both halves, not the per-half or full-map fraction')
    if rows:
        path = folder / 'split_switching.tsv'
        with path.open('w', newline='') as handle:
            w = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
            w.writeheader()
            w.writerows({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
        lines.append('Switches on split halves (one map each side, or the maps of one stratum): ' + '; '.join(
            f"{r['sample_condition']} vs {r['sample_reference']}: {r['switched_half1']:.1%} / {r['switched_half2']:.1%} of bins switch on half 1 / "
            f"half 2, {r['switch_agreement']:.0%} of them the same way on both halves ({r['switched_both_halves']:.1%} "
            f"of bins; own sign disagreement {r['sample_reference']} {r['disagreement_ref']:.1%}, "
            f"{r['sample_condition']} {r['disagreement_cond']:.1%})" for r in rows) + f'. Table: {path}')
    lines += [f'Split-half noise: {w}.' for w in warn]
    return lines, rows, warn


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


def _answer(params, results, rows, comparisons, ref, cond, gene_axis, split_rows, split_warn, others=()):
    """The result answer block: one part per sub-question of the compartments family this query answers, each with its
    main reading (the query's readings: retention by starting class with the replicate-consistent switch beside it for
    switching, classes no condition chose for segregation), the qualifiers that change what may be said (readings that
    disagree by sign or order; no cutoffs) as the sentence to carry, and the readings that agree in one clause; then one
    design line and one "Not run" line."""
    units = {c: len({r['unit'] for r in rows if r['condition'] == c}) for c in (ref, cond)}
    r0 = _prim(comparisons.get('strength_pooled'), cond) or _prim(comparisons.get('segregation_pooled'), cond)
    design = f'Design: {ref} {units[ref]} and {cond} {units[cond]} units' + (f' (n counts {r0["p_counts"]})'
                                                                         if r0.get('p_counts') else '')
    design += ('; n <= 2 units on a side, so the comparisons give values and no test.' if _f(r0.get('p')) is None else
               f'; {r0.get("test")}, smallest p {_fmt(r0.get("p_floor"), 3)}. Each p below is that test over the units.')
    L = ['## For your answer', '', design, '']

    # concordance: retention by starting class, the replicate-consistent switch beside it
    sw = [r for r in _switching(results, cond, ref, []) if r['condition'] == cond]
    L.append(f'**concordance**: which bins switch between A and B ({ref} -> {cond}; a bin is A or B in a condition when '
             'all its samples agree, mixed otherwise)')
    if sw:
        r = sw[0]
        L.append(f'- Main reading, retention by starting class. Of the {_count(r.get("n_start_A"))} bins A in {ref}: {_pct(r.get("A_retained"))} stay A, '
                 f'{_pct(r.get("A_to_B"))} become B, {_pct(r.get("A_to_mixed"))} mixed. Of the '
                 f'{_count(r.get("n_start_B"))} bins B: {_pct(r.get("B_retained"))} stay B, {_pct(r.get("B_to_A"))} '
                 f'become A, {_pct(r.get("B_to_mixed"))} mixed.')
        L.append(f'- Beside it, switches every sample shows: among the {_count(r.get("consistent_bins"))} bins whose samples '
                 f'agree in both conditions {_pct(r.get("switched_consistent"))} switch (with many samples few bins pass, '
                 'so a small share here does not mean that no bin switched); mixed share '
                 f'{ref} {_pct(r.get("mixed_share_reference"))}, {cond} {_pct(r.get("mixed_share_condition"))}. The '
                 'per-sample switched fractions include the sign noise of bins with E1 near 0; these do not.')
        mine_warn = [w for w in split_warn if any(w.startswith(f'{r["sample_condition"]} vs ')
                                                  for r in split_rows if r['condition'] == cond)]
        if mine_warn:
            # with one map a side the full-map counts above carry that map's own sign noise: said where they are read
            L.append('- These counts come from one map a side, and a map\'s own sign noise reads as switching: '
                     f'{mine_warn[0]}. Read the switches that reproduce on both halves (noise_floor below), not the '
                     'fractions above.')
        axis = _axis_direction(results, gene_axis, sw, ref)
        if axis:
            L.append(axis)
    else:
        L.append('- No replicate-consistent switching table (see the e1_concordance measure card).')
    corr = _e1_correlation_line(results, ref, cond, [r['sample'] for r in rows])
    beside = (f'mean r of E1 with the {ref} samples, {cond} minus {ref}: '
              f'{_reading(comparisons.get("r_to_ref_samples"), cond)}')
    L.append(f'- Track similarity: {corr[0][:-1]}. Beside it, the {beside}.' if corr else
             f'- Track similarity: {beside}.')
    placed = _conditions_r_line(results['concordance'], ref, cond, others)
    if placed:
        L.append(placed)
    L.append('')

    # noise_floor: split halves, when run
    mine = [r for r in split_rows if r['condition'] == cond]
    if mine or split_warn:
        L.append('**noise_floor**: sign disagreement from one map\'s own sampling noise (reads halved at random)')
        for r in mine:
            L.append(f'- {r["sample_condition"]} vs {r["sample_reference"]}: {_pct(r["switched_both_halves"])} of bins '
                     f'switch the same way on both halves; each map\'s own sign disagreement '
                     f'{r["sample_reference"]} {_pct(r["disagreement_ref"])}, {r["sample_condition"]} '
                     f'{_pct(r["disagreement_cond"])}.')
        L += [f'- {w[0].upper() + w[1:]}.' for w in split_warn]
        L.append('')

    # strength: classes no condition chose first
    main_keys = [('segregation_pooled', 'A/B contact ratio on the pooled-map classes'),
                 ('strength_own', 'saddle strength, own E1'), ('strength_pooled', 'saddle strength, pooled-map classes')]
    L.append(f'**strength**: how segregated A and B are ({cond} minus {ref}, on classes no condition chose)')
    for key, what in main_keys:
        if comparisons.get(key) is not None:
            line = f'- {what} ({key}): {_reading(comparisons.get(key), cond)}'
            if key == 'strength_own' and comparisons.get('strength_own_gene_axis') is not None:
                # the same reading on the gene axis, in the same line; a sign that differs depends on the axis
                g, o = _sign_of(comparisons.get('strength_own_gene_axis'), cond), _sign_of(comparisons.get(key), cond)
                line += (f'; beside it on the gene axis (strength_own_gene_axis): '
                         f'{_reading(comparisons.get("strength_own_gene_axis"), cond)}'
                         + ('. The sign depends on the axis (E1 or the vector that follows genes per bin): give both and '
                            'say which axis each conclusion uses' if g is not None and o is not None and g != o else ''))
            L.append(line + '.')
    signs = {k: _sign_of(comparisons.get(k), cond) for k, _ in main_keys}
    if 'strength_heldout' in comparisons:
        signs['strength_heldout'] = _sign_of(comparisons.get('strength_heldout'), cond)
    if len({v for v in signs.values() if v is not None}) > 1:
        L.append('- The sign differs between these readings (' + ', '.join(
            f'{k} {_signed(_prim(comparisons.get(k), cond).get("effect"))}' for k in signs if signs[k] is not None)
                 + '): report the segregation change as not robust.')
    elif 'strength_heldout' in comparisons:
        L.append(f'- Agrees: held-out saddle strength on split halves {_reading(comparisons.get("strength_heldout"), cond)}.')
    L.append('')

    # fixed_set: one class set for every sample
    # the readings of the fixed class sets table below (one set of A/B bins for every sample); one sign on all of them
    # does not come from the choice of classes
    fixed = [('segregation', f'{ref} classes'), ('chr_seg_ref_classes', f'{ref} classes'),
             ('strength_baseline', f'{ref} classes'), ('segregation_pooled', 'pooled-map classes'),
             ('strength_pooled', 'pooled-map classes'), ('chr_seg_cond_classes', f'{cond} classes')]
    got = [(k, w, _sign_of(comparisons.get(k), cond)) for k, w in fixed if comparisons.get(k) is not None]
    if got:
        L.append(f'**fixed_set**: the change with every sample read on one class set ({ref} classes favour {ref}, '
                 f'{cond} classes favour {cond}, pooled-map classes neither)')
        text = '; '.join(f'{w} ({k}) {_signed(_prim(comparisons.get(k), cond).get("effect"))}' for k, w, _ in got)
        if len({sg for _, _, sg in got if sg is not None}) > 1:
            L.append(f'- The sign depends on the class set: {text}. Give the pooled-map reading and say that the '
                     'reference or condition classes move it.')
        else:
            L.append(f'- The same sign on every class set: {text}; the change does not come from the choice of classes.')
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
            L.append(f'- The direction of {", ".join(differ)} differs between the two class tracks: report those blocks '
                     'as not robust.')
        elif both:
            L.append('- Agrees: every block has the same direction under both class tracks.')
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


def _axis_direction(results, gene_axis, sw, ref):
    """The switching axis readings beside the main one (computed only with genes=): the switches when the regions take
    the vector that follows gene density best (every gene, and protein-coding genes); one line, and whether the larger
    direction changes. An axis has a direction only where its counts are apart from equal (_side): 1/0 against 0/1 is
    no flip, and one axis with a direction beside one without is said as such."""
    other = [(gene_axis.get('result'), 'on the gene axis (axis=genes)')]
    if (gene_axis.get('pc') or {}).get('result') is not None:
        other.append((gene_axis['pc']['result'], 'with the vector chosen by protein-coding genes per bin'))
    a = _direction(sw, sw[0]['condition'])
    parts, counts = [], []
    for result, what in other:
        if result is None or a is None:
            continue
        b = _direction(_switching({'concordance': result}, None, ref, []), sw[0]['condition'])
        if b is None:
            continue
        parts.append(f'{what} {_counts(*b)}')
        counts.append(b)
    if not parts:
        return ''
    main = f'axis used {_counts(*a)} bins; beside it, '
    counts.insert(0, a)
    if not any(x[0] or x[1] for x in counts):
        return f'- No bin switches on any axis: {main}{"; ".join(parts)}.'
    sides = [_side(*x) for x in counts]
    known = {x for x in sides if x}
    if len(known) > 1:
        return (f'- The larger switching direction depends on the axis: {main}' + '; '.join(parts)
                + '. Give both and say which axis (and gene count) each conclusion uses.')
    if known and None in sides:
        return (f'- A switching direction on one axis and none on another: {main}' + '; '.join(parts)
                + '. Give both and say which axis (and gene count) each conclusion uses.')
    if known:
        return f'- Agrees across axes: {main}{"; ".join(parts)}: the larger direction is the same.'
    return (f'- No axis gives a switching direction: {main}{"; ".join(parts)}: on no axis are A->B and B->A apart '
            f'from equal counts (two-sided binomial, p >= {DIRECTION_ALPHA:g}), so the axes have no sign to set '
            'against each other.')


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
