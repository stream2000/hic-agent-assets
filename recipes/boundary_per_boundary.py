"""boundary_per_boundary_change: at each boundary of a fixed set, every sample's insulation depth and, per condition
against the reference condition, the per-boundary effect with the design's sample-level test and BH over boundaries.

Inputs: tracks ([{label, path, group}] insulation_track tables); boundaries: the fixed set (reference_boundaries, one
sample's insulation_track, or a chrom/start table); design (optional): a TSV with sample, condition, unit and
paired_control (the registry's facts: `hic samples <dataset>` or ds.table()).
Params: reference_condition, min_units, alpha.

Per boundary (positions evaluable in every track), per contrast (condition vs reference):
- values are averaged per independent unit first (design `unit`, else the unit the runtime passes with each track: a
  registered unit, else each library, with `unit_basis` saying which; units='pooled' on the measure call makes a
  condition's replicate libraries one unit);
- registered pairs (paired_control in the reference): the per-pair differences (averaged per unit), exact sign-flip
  test (Fisher 1935; _stats.sign_flip); effect = mean difference;
- otherwise: exact rank-sum over unit means (_stats.rank_sum_samples); effect = difference of the unit means, with the
  Hodges-Lehmann shift beside it;
- fewer than min_units units (or pairs) on a side: no p (_stats.describe_small: values, ranges, floor);
- q: Benjamini-Hochberg over the boundaries of one contrast (_stats.bh), with the design floor beside it;
- n_up / n_down: units (or pairs) whose difference to the reference is > 0 / < 0 (direction agreement).
Units unknown (no design and no unit with the tracks): every sample is its own unit and the p column is left empty
(counting replicate libraries of one unit as independent would overstate the evidence); effects and directions are
still given.

Outputs: boundaries.tsv (one row per boundary and contrast, with reference_mean: the reference condition's depth there,
the mean the effect is taken from: the unit means of the reference, or with registered pairs the paired controls
averaged per unit, so a reading given the starting value (feature_association baseline_column) has it), depth.tsv (one row per boundary: every sample's depth),
summary.tsv (one row per contrast: n boundaries tested, how many have q <= alpha, n with a p, the floor, median effect)."""
import json

import numpy as np
import pandas as pd

import _stats as st
from _boundary import depth_matrix, fixed_positions, read_tracks
from _boundary_calls import check_window
from _hic import Timer, part_of, read_job, split_parts, write_result
from _selection import parse, same_map


def read_design(path, samples, groups, entries=()):
    """{sample: {condition, unit, pair}} and whether units are known. Without a design table the units come from the
    tracks' entries (the runtime passes each sample's registry unit: a registered unit, or one unit for the replicate
    libraries of a condition) and its registered pair (pair_with)."""
    if path is None:
        units = {e['label']: e.get('unit') for e in entries}
        basis = {e['label']: e.get('unit_basis') or 'unit as passed' for e in entries}
        known = bool(samples) and all(units.get(s) not in (None, '') for s in samples)
        return {s: {'condition': groups[s], 'unit': str(units.get(s) or s), 'basis': basis.get(s, 'unit as passed'),
                    'pair': str(next((e.get('pair_with') or e.get('paired_control') or '' for e in entries
                                      if e['label'] == s), ''))}
                for s in samples}, known
    d = pd.read_csv(path, sep='\t', dtype=str).fillna('')
    if 'sample' not in d.columns:
        raise ValueError(f'design {path} needs a sample column (and condition, unit, paired_control)')
    d = d.set_index('sample')
    missing = [s for s in samples if s not in d.index]
    if missing:
        raise ValueError(f'design {path} has no row for {missing}')
    out = {}
    for s in samples:
        r = d.loc[s]
        unit = r.get('unit') or r.get('biological_unit') or r.get('study_sample') or s
        out[s] = {'condition': r.get('condition') or groups[s], 'unit': str(unit), 'basis': 'design table unit',
                  'pair': str(r.get('paired_control', ''))}
    return out, True


def unit_means(values, members):
    """{unit: mean value} over the samples of each unit."""
    by = {}
    for s, u in members:
        if np.isfinite(values[s]):
            by.setdefault(u, []).append(values[s])
    return {u: float(np.mean(v)) for u, v in by.items()}


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    tracks, groups, window, size = read_tracks(job['inputs']['tracks'])
    check_window(p, window, size, 'boundary_per_boundary_change')
    pos, marks, source = fixed_positions(job['inputs']['boundaries'], size)
    called_on = [s for s in tracks if any(same_map(t, s) for m in marks for t, _ in parse(m)[0])]
    design, have_design = read_design(job['inputs'].get('design'), list(tracks), groups, job['inputs']['tracks'])
    ref = p.get('reference_condition')
    conds = []
    for s in tracks:
        if design[s]['condition'] not in conds:
            conds.append(design[s]['condition'])
    if ref not in conds:
        raise ValueError(f'reference_condition={ref!r} is not one of the tracks\' conditions {conds}')
    depth, ok = depth_matrix(tracks, pos)
    joint = ok.all(axis=1).to_numpy()
    pos = pos[joint].reset_index(drop=True)
    depth = depth[joint].reset_index(drop=True)
    wide = pd.concat([pos, depth], axis=1)
    wide.to_csv(out / 'depth.tsv', sep='\t', index=False, float_format='%.17g')
    min_units, alpha = int(p['min_units']), float(p['alpha'])
    ref_samples = [s for s in tracks if design[s]['condition'] == ref]
    rows, summary = [], []
    for cond in [c for c in conds if c != ref]:
        cs = [s for s in tracks if design[s]['condition'] == cond]
        pairs = [(s, design[s]['pair'], design[s]['unit']) for s in cs if design[s]['pair'] in ref_samples]
        paired = have_design and len(pairs) == len(cs) and len(pairs) > 0
        basis = '; '.join(sorted({design[s]['basis'] for s in cs + ref_samples}))
        counts = (f'registered pairs, one difference per unit ({basis})' if paired else f'units: {basis}')
        crow = []
        for i in range(len(pos)):
            v = {s: float(depth.at[i, s]) for s in tracks}
            row = {'chrom': pos.at[i, 'chrom'], 'start': int(pos.at[i, 'start']), 'end': int(pos.at[i, 'end']),
                   'condition': cond, 'reference': ref, 'p_counts': counts}
            if paired:
                diffs = {}
                for s, c, u in pairs:
                    diffs.setdefault(u, []).append(v[s] - v[c])
                d = np.array([np.mean(x) for x in diffs.values()])
                base = {}                 # the paired controls' depth, averaged per unit as the differences are
                for s, c, u in pairs:
                    base.setdefault(u, []).append(v[c])
                row.update(design='paired', n_units=len(d), effect=float(d.mean()), n_up=int((d > 0).sum()),
                           n_down=int((d < 0).sum()), reference_mean=float(np.mean([np.mean(x) for x in base.values()])))
                r = None
                if len(d) >= min_units:
                    try:
                        r = st.sign_flip(differences=d)
                    except st.TooSmallForTest:
                        r = None
                if r is not None:
                    row.update(test='sign_flip', p=r['p'], p_floor=r.get('p_floor', r.get('floor')))
                else:
                    row.update(test='none (too few pairs)', p=np.nan, p_floor=st.sign_flip_floor(len(d)))
            else:
                ru = unit_means(v, [(s, design[s]['unit']) for s in ref_samples])
                cu = unit_means(v, [(s, design[s]['unit']) for s in cs])
                rv, cv = np.array(list(ru.values())), np.array(list(cu.values()))
                d = cv - rv.mean() if rv.size else np.array([])
                row.update(design='unpaired', n_ref_units=len(rv), n_units=len(cv),
                           effect=float(cv.mean() - rv.mean()) if rv.size and cv.size else np.nan,
                           reference_mean=float(rv.mean()) if rv.size else np.nan,
                           n_up=int((d > 0).sum()), n_down=int((d < 0).sum()))
                r = None
                if have_design and min(len(rv), len(cv)) >= min_units:
                    try:
                        r = st.rank_sum_samples(rv, cv)
                    except st.TooSmallForTest:
                        r = None
                if r is not None:
                    row.update(test='rank_sum_units', p=r['p'], p_floor=r['p_floor'], hodges_lehmann=r['effect'])
                else:
                    why = 'units unknown' if not have_design else 'too few units'
                    row.update(test=f'none ({why})', p=np.nan,
                               p_floor=st.exact_floor(len(rv), len(cv)) if len(rv) and len(cv) else np.nan)
            crow.append(row)
        q = st.bh([r['p'] for r in crow], alpha=alpha, floors=[r['p_floor'] for r in crow])
        for r, qq in zip(crow, q['q']):
            r['q_bh'] = np.nan if qq is None else qq
        rows += crow
        eff = np.array([r['effect'] for r in crow], float)
        m = int(np.isfinite([r['p'] for r in crow]).sum())
        floor0 = crow[0]['p_floor'] if crow else np.nan
        # BH arithmetic (Benjamini & Hochberg 1995): the k-th smallest p passes at q <= alpha only if p <= k alpha / m, so
        # with every p at least the design's floor f nothing passes unless at least ceil(f m / alpha) boundaries reach f
        needs = int(np.ceil(floor0 * m / alpha - 1e-9)) if m and np.isfinite(floor0) else np.nan
        at_floor = int(sum(1 for r in crow if np.isfinite(r['p']) and np.isfinite(r['p_floor'])
                           and r['p'] <= r['p_floor'] * (1 + 1e-9)))
        summary.append({'condition': cond, 'reference': ref, 'design': crow[0]['design'] if crow else '', 'p_counts': counts,
                        'n_boundaries': len(crow), 'n_with_p': m,
                        # the tests of the contrast's boundaries ('none (units unknown)' where none has a p): a count
                        # passed at alpha only where some boundary was tested, else empty with this as the reason
                        'test': '; '.join(sorted({str(r.get('test', '')) for r in crow})),
                        'n_q_at_or_below_alpha': (int(sum(1 for r in crow if np.isfinite(r['q_bh']) and r['q_bh'] <= alpha))
                                                  if m else np.nan),
                        'alpha': alpha, 'p_floor': crow[0]['p_floor'] if crow else np.nan,
                        'family_cannot_pass': int(bool(q.get('family_cannot_pass'))), 'bh_needs_at_floor': needs,
                        'n_at_floor': at_floor if m else np.nan, 'median_effect': float(np.nanmedian(eff)) if eff.size else np.nan,
                        'n_effect_positive': int((eff > 0).sum()), 'n_effect_negative': int((eff < 0).sum())})
    pd.DataFrame(rows).to_csv(out / 'boundaries.tsv', sep='\t', index=False, float_format='%.17g')
    pd.DataFrame(summary).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    tables = {'boundaries': out / 'boundaries.tsv', 'summary': out / 'summary.tsv', 'depth': out / 'depth.tsv'}
    parts = split_parts(pos.chrom.astype(str))
    if parts and rows:      # the typical effect per chromosome part (the autosomes and X apart)
        b = pd.DataFrame(rows)
        b['part'] = part_of(b.chrom.astype(str), parts)
        part_rows = []
        for (cond, name), g in b.groupby(['condition', 'part'], sort=False):
            eff = g.effect.to_numpy(float)
            part_rows.append({'condition': cond, 'reference': ref, 'part': name, 'chroms': ', '.join(parts.get(name, [])),
                              'n_boundaries': len(g), 'median_effect': float(np.nanmedian(eff)) if np.isfinite(eff).any()
                              else np.nan, 'n_effect_positive': int((eff > 0).sum()),
                              'n_effect_negative': int((eff < 0).sum())})
        pd.DataFrame(part_rows).to_csv(out / 'parts.tsv', sep='\t', index=False, float_format='%.17g')
        tables['parts'] = out / 'parts.tsv'
    notes = []
    if not have_design:
        notes.append('units unknown (no design table, and the tracks carry no unit): every sample counts as its own unit '
                     'and no p is given; pass design= (sample, condition, unit, paired_control)')
    elif job['inputs'].get('design') is None:
        bases = sorted({design[s]['basis'] for s in tracks})
        notes.append('units and registered pairs from the registry; each p counts ' + '; '.join(bases)
                     + (' (with no unit registered n counts libraries: if they are technical repeats of one source the p '
                        "is too small; units='pooled' on the call averages a condition's libraries into one unit)"
                        if any(b.startswith('library') for b in bases) else ''))
    if called_on:
        notes.append(f'the boundary set was selected on {";".join(called_on)} (its selected_on): those samples are '
                     'measured where the set was selected, which favours them (effects lean toward a loss in the other '
                     'condition)')
    facts = {'window_bp': window, 'bin_size': size, 'positions_source': source, 'n_set': int(len(joint)),
             'n_joint': int(joint.sum()), 'reference_condition': ref, 'design_given': have_design,
             'units': {s: design[s]['unit'] for s in tracks}, 'seconds': timer.seconds(),
             'definition': 'depth = -log2 insulation score (higher = stronger boundary); effect = condition minus '
                           'reference; BH over the boundaries of one contrast'}
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
