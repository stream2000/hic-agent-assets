"""Fixed-column multi-condition PC1 comparison using existing coordinate/sign rules (transitions along one
track are compartment_transitions)."""
from dataclasses import replace
from itertools import combinations, permutations
import numpy as np
import pandas as pd
from . import pc1_group_delta
from .pc1_repeat_comparison import compare
from .overview_science import switch
from ._common import (COORDS, align_chromosomes, data_chroms, identity, one, outputs, read_table,
                      require_bin_matches, with_identity, write_table)
from ._limits import DataUnavailable

SIGN_COLUMNS = ['level', 'condition', 'sample', 'against', 'stratum', 'abs_reference_low', 'abs_reference_high',
                'n_valid', 'n_same_sign', 'frac_same_sign', 'n_switched', 'frac_switched']


def sign_agreement(reference, other, strata, **label):
    """Rows of the fraction of bins where `other` has the sign of `reference`: over bins finite and
    non-zero in both (zero excluded, as switching), then within quantile strata of |reference| (q1 nearest
    zero), so sign noise near zero is told apart from a real A/B change. n_switched / frac_switched are the
    other bins of the same count (opposite sign, A/B switched): frac_switched = 1 - frac_same_sign."""
    reference, other = np.asarray(reference, float), np.asarray(other, float)
    valid = np.isfinite(reference) & np.isfinite(other) & (reference != 0) & (other != 0)
    # library choice [A168]
    size, same = np.abs(reference[valid]), (reference[valid] > 0) == (other[valid] > 0)
    groups = [('all', np.ones(len(size), bool))]
    if len(size):
        stratum = pd.qcut(size, strata, labels=False, duplicates='drop')
        groups += [(f'q{k + 1}', stratum == k) for k in range(int(stratum.max()) + 1)]
    return [dict(label, stratum=name, abs_reference_low=float(size[mask].min()) if mask.any() else np.nan,
                 abs_reference_high=float(size[mask].max()) if mask.any() else np.nan,
                 n_valid=int(mask.sum()), n_same_sign=int(same[mask].sum()),
                 frac_same_sign=float(same[mask].mean()) if mask.any() else np.nan,
                 n_switched=int((~same[mask]).sum()),
                 frac_switched=float((~same[mask]).mean()) if mask.any() else np.nan) for name, mask in groups]


CLASS_SWITCH_COLUMNS = ['level', 'sample_from', 'condition_from', 'sample_to', 'condition_to', 'n_valid', 'n_from_A',
                        'n_A_to_B', 'frac_A_to_B', 'n_from_B', 'n_B_to_A', 'frac_B_to_A']


def class_switches(start, end, **label):
    """One row of the switch rates per starting class: over the bins finite and non-zero in both tracks (zero excluded,
    as sign_agreement), n_from_A bins are A (E1 > 0) in `start`, n_A_to_B of them B (E1 < 0) in `end`, frac_A_to_B their
    share; likewise from B. A rate whose starting class has no bin is NaN. The headline (label_difference, frac_switched)
    divides by every shared bin; these divide by the bins of one starting class."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    valid = np.isfinite(start) & np.isfinite(end) & (start != 0) & (end != 0)
    # library choice [A166]
    a, b = start[valid] > 0, end[valid] > 0
    n_a, n_ab, n_b, n_ba = int(a.sum()), int((a & ~b).sum()), int((~a).sum()), int((~a & b).sum())
    return dict(label, n_valid=int(valid.sum()), n_from_A=n_a, n_A_to_B=n_ab, frac_A_to_B=n_ab / n_a if n_a else np.nan,
                n_from_B=n_b, n_B_to_A=n_ba, frac_B_to_A=n_ba / n_b if n_b else np.nan)


def run(ctx, inputs, params):
    tracks = inputs['tracks']
    seed = params['depth_seed']
    # A depth branch runs this once per seed: each seed gets its own folder and the pairs table the branch and
    # depth_seed columns (pair_contrast judges several seeds from them). Without a seed nothing changes.
    dest = replace(ctx, staging=ctx.staging / 'result/compartment_compare' / (f'depth_seed{seed}' if seed is not None else ''))
    frames = {obj.facts['sample']: read_table(obj.path)[0].astype({'chrom': str}) for obj in tracks}
    if params['chroms']:
        frames = {s: f.loc[f.chrom.isin(params['chroms'])] for s, f in frames.items()}
    objects = {obj.facts['sample']: obj for obj in tracks}
    rows, refused = [], []
    for a, b in combinations(frames, 2):
        row = dict(sample_a=a, condition_a=objects[a].facts['condition'], sample_b=b,
                   condition_b=objects[b].facts['condition'], not_evaluable='')
        try:
            row.update(compare(frames[a], frames[b], params['zero'], ((a, objects[a].facts), (b, objects[b].facts))))
        except Exception as exc:
            # fewer than 3 shared finite E1 bins (E1 withheld or missing in one sample, D112): this pair has no
            # value and says why; the other pairs are compared. pair_contrast reads not_evaluable for the pairs
            # without a value. Only when no pair has a value is the step a limit of the data.
            if not getattr(exc, 'data_unavailable', False):
                raise
            refused.append(str(exc))
            row.update(r=np.nan, label_difference=np.nan, n_valid=0, not_evaluable=str(exc))
        rows.append(row)
    if rows and len(refused) == len(rows):
        raise DataUnavailable(' | '.join(refused))
    pairs = pd.DataFrame(rows, columns=['sample_a', 'condition_a', 'sample_b', 'condition_b',
                                       'r', 'label_difference', 'n_valid', 'not_evaluable'])
    # per starting class, both directions of every pair of samples (which one comes first is the reader's, not ours)
    switches = []
    for a, b in permutations(frames, 2):
        aligned = align_chromosomes(frames[a], frames[b][COORDS + ['E1']],
                                    data_chroms(objects[a]), data_chroms(objects[b]))
        both = frames[a][COORDS + ['E1']].merge(aligned, on=COORDS, suffixes=('_from', '_to'))
        switches.append(class_switches(both.E1_from, both.E1_to, level='pair', sample_from=a,
                                       condition_from=objects[a].facts['condition'], sample_to=b,
                                       condition_to=objects[b].facts['condition']))
    reference = params['reference_condition']
    bins, segments, signs, sample_signs = [], [], [], []
    conditions = list(dict.fromkeys(obj.facts['condition'] for obj in tracks))
    contrasts = list(dict.fromkeys((gene.facts['reference_condition'], gene.facts['condition'])
                                  for gene in inputs.get('contrast_genes', [])))
    unknown = sorted({side for pair in contrasts for side in pair if side not in conditions})
    if unknown:
        raise ValueError(f'RNA contrast conditions have no selected Hi-C tracks: {", ".join(unknown)}')
    if not contrasts or (len(contrasts) == 1 and contrasts[0][0] == reference):
        contrasts = [(reference, condition) for condition in conditions if condition != reference]
    for index, (baseline, condition) in enumerate(contrasts):
        selected = [obj for obj in tracks if obj.facts['condition'] in (baseline, condition)]
        child = replace(ctx, staging=ctx.staging / f'comparison_{index}')
        out = pc1_group_delta.run(child, {'tracks': selected},
            {'reference_condition': baseline, 'exclude_chroms': []})
        frame = read_table(out.files['delta'])[0].rename(columns={f'pc1_{baseline}': 'reference_pc1',
                                                                f'pc1_{condition}': 'pc1'})
        frame = frame.loc[frame.chrom.isin(params['chroms'])] if params['chroms'] else frame
        frame['reference_condition'], frame['condition'] = baseline, condition
        bins.append(frame[COORDS + ['reference_condition', 'condition', 'reference_pc1', 'pc1', 'delta']])
        signs += sign_agreement(frame.reference_pc1, frame.pc1, params['sign_strata'],
                                level='condition', condition=condition, sample='', against=baseline)
        switches.append(class_switches(frame.reference_pc1, frame.pc1, level='condition', sample_from='',
                                       condition_from=baseline, sample_to='', condition_to=condition))
        part = read_table(child.staging / 'segments.parquet')[0]
        if params['chroms']:
            part = part.loc[part.chrom.isin(params['chroms'])]
        part['reference_condition'], part['condition'] = baseline, condition
        segments.append(part[COORDS + ['reference_condition', 'condition', 'direction', 'n_bins']])
    bin_cols = COORDS + ['reference_condition', 'condition', 'reference_pc1', 'pc1', 'delta']
    seg_cols = COORDS + ['reference_condition', 'condition', 'direction', 'n_bins']
    reference_metrics = []
    if inputs.get('reference_track'):
        reference_track = inputs['reference_track'][0]
        shared = read_table(reference_track.path)[0]
        if params['chroms']:
            shared = shared.loc[shared.chrom.isin(params['chroms'])]
        for sample, frame in frames.items():
            aligned = align_chromosomes(frame, shared, data_chroms(objects[sample]), data_chroms(reference_track))
            both = frame.merge(aligned, on=COORDS, suffixes=('', '_reference'))
            require_bin_matches(frame, shared, len(both), 'reference PC1 track')
            sample_signs += sign_agreement(both.E1_reference, both.E1, params['sign_strata'], level='sample', sample=sample,
                condition=objects[sample].facts['condition'], against=reference_track.facts.get('sample', 'reference_track'))
            result = switch(frame, aligned)
            reference_metrics.extend((sample, objects[sample].facts['condition'], metric, value)
                for metric, value in [('switching', result['fraction']),
                                      ('switch_valid_bins', result['valid_bins'])])
    tables = {'reference_metrics': pd.DataFrame(reference_metrics, columns=['sample', 'condition', 'metric', 'value']), 'pairs': pairs, 'bins': pd.concat(bins, ignore_index=True) if bins else pd.DataFrame(columns=bin_cols),
              'segments': pd.concat(segments, ignore_index=True) if segments else pd.DataFrame(columns=seg_cols),
              'sign_agreement': pd.DataFrame(signs + sample_signs, columns=SIGN_COLUMNS),
              'class_switches': pd.DataFrame(switches, columns=CLASS_SWITCH_COLUMNS)}
    # branch (main or depth) and depth_seed on every table: the full-depth and seeded pair tables are judged
    # together by one pair_contrast step, and the delivery merges each table's branches, by these columns.
    tables = {k: with_identity(v, identity(params)) for k, v in tables.items()}
    facts = {'groups': {c: [obj.facts['sample'] for obj in tracks if obj.facts['condition'] == c]
                        for c in dict.fromkeys(obj.facts['condition'] for obj in tracks)},
             'reference_condition': reference, 'zero': params['zero'],
             **({'depth_seed': int(seed)} if seed is not None else {})}
    files = {k: write_table(dest, k + '.parquet', v, facts, tsv=True) for k, v in tables.items()}
    stats = {}
    if refused:
        without = ', '.join(f'{r["sample_a"]} / {r["sample_b"]}' for r in rows if r['not_evaluable'])
        stats['data_notes'] = [f'compartment_compare: {len(refused)} of {len(rows)} PC1 sample pairs have no r '
                               f'(fewer than 3 bins with a finite E1 in both): {without}; why is in not_evaluable of '
                               'pairs.tsv, and the other pairs are compared']
    return outputs(files, {k: facts for k in files}, stats)
