"""Saddle and compartment strength of one sample, within chromosomes (contact_type=cis) or between them (trans).

One definition for both: the bins are grouped by quantiles of one shared reference E1 over the whole view (the same
edges for every sample, cis and trans); O/E is against the sample's expected of the same contact type (expected.py);
strength = (AA+BB)/(AB+BA) over the corner blocks of the most extreme corner_bins groups, the first and last
(out-of-range) groups left out (cooltools saddle_strength on sums/counts[1:-1, 1:-1]). Each region is accumulated
separately: a chromosome (cis) or a pair of chromosomes (trans); the genome value is their sum, and each region also
gets its own strength (the regions table). cooltools masks diagonals only within one region, so min_diag (the weight
column's registered ignore_diags) and max_diag apply to cis only. The saddle is symmetric, so of the AB and BA
blocks only AB is given. No A/B switching here (compartment_compare)."""
from dataclasses import replace
from itertools import combinations

import cooler
import cooltools
import numpy as np
import pandas as pd
from cooltools.api.saddle import digitize, saddle_strength
from cooltools.lib.common import align_track_with_cooler

from ._common import COORDS, balance_scope, identity, one, outputs, read_table, with_identity, write_table
from .overview_science import diagonal_mask, view_for

METRIC = {'cis': 'compartment_strength', 'trans': 'compartment_strength_trans'}
FOLDER = {'cis': 'saddle', 'trans': 'saddle_trans'}
# grouping=own (cis only): each sample grouped by its own E1, a secondary reading under its own metric and folder
OWN_METRIC, OWN_FOLDER = 'compartment_strength_own_e1', 'saddle_own_e1'
REGION_COLUMNS = ['sample', 'condition', 'contact_type', 'region', 'chrom_a', 'chrom_b', 'strength', 'n_pixels']


def reference_source(facts, own=False):
    """Which map the E1 that orders the bins comes from: one sample, or a merged map and its members; own: the
    sample's own E1 (each sample grouped by its own track)."""
    members = facts.get('members') or [facts['sample']]
    if own:
        return f"the own E1 of sample {facts['sample']}; each sample is grouped by its own E1"
    if members == [facts['sample']]:
        return f"the E1 of sample {facts['sample']}; every sample is grouped by it"
    return f"the E1 of the pooled map {facts['sample']} (members {', '.join(members)}); every sample is grouped by it"


def strength(sums, counts, corner):
    return float(saddle_strength(sums[1:-1, 1:-1], counts[1:-1, 1:-1])[corner])


def regions(view, expected, contact_type):
    """(chrom_a, chrom_b, its view rows, its expected rows) for each chromosome (cis) or pair of chromosomes (trans)."""
    if contact_type == 'cis':
        for chrom, rows in view.groupby('chrom', sort=False):
            yield chrom, chrom, rows.reset_index(drop=True), expected.loc[expected.region1.isin(rows.name)].reset_index(drop=True)
        return
    chroms = list(dict.fromkeys(view.chrom))
    if len(chroms) < 2:
        raise ValueError(f'a trans saddle needs at least two chromosomes; the view has {chroms}')
    for a, b in combinations(chroms, 2):
        rows = view.loc[view.chrom.isin([a, b])].reset_index(drop=True)
        names = set(rows.name)
        yield a, b, rows, expected.loc[expected.region1.isin(names) & expected.region2.isin(names)].reset_index(drop=True)


def run(ctx, inputs, params):
    contact_type = params['contact_type']
    if contact_type not in METRIC:
        raise ValueError(f"contact_type is cis or trans; got {contact_type!r}")
    matrix, exp, ref = one(inputs, 'matrix'), one(inputs, 'expected'), one(inputs, 'reference_track')
    given = exp.facts.get('contact_type', 'cis')
    if given != contact_type:
        raise ValueError(f'a {contact_type} saddle needs a {contact_type} expected (expected with contact_type={contact_type}); '
                         f'the expected given is {given}')
    sample, condition = matrix.facts['sample'], matrix.facts['condition']
    own = params.get('grouping', 'shared') == 'own'
    if params.get('grouping', 'shared') not in ('shared', 'own'):
        raise ValueError(f"grouping is shared or own, got {params['grouping']!r}")
    if own and contact_type != 'cis':
        raise ValueError('grouping=own is the secondary reading of cis strength; trans uses the shared E1')
    if own and ref.facts.get('sample') != sample:
        raise ValueError(f"grouping=own needs the sample's own E1; the track given is of {ref.facts.get('sample')!r}, "
                         f"the matrix is {sample!r}")
    seed = params.get('depth_seed')
    # A depth branch runs this on drawn maps of the same samples: each seed gets its own folder, and every table
    # the branch (main / depth) and depth_seed columns, so full-depth and drawn strengths merge and pair apart.
    dest = replace(ctx, staging=ctx.staging / 'result' / (OWN_FOLDER if own else FOLDER[contact_type])
                   / (f'depth_seed{seed}' if seed is not None else '') / sample)
    dest.staging.mkdir(parents=True, exist_ok=True)
    ident = identity({'depth_seed': seed})
    clr = cooler.Cooler(matrix.uri)
    view = view_for(clr, ctx, matrix, params)
    expected = read_table(exp.path)[0]
    track = align_track_with_cooler(read_table(ref.path)[0][COORDS + ['E1']], clr, view_df=view,
                                    clr_weight_name=params['weight'], mask_clr_bad_bins=True,
                                    drop_track_na=params['drop_track_na'])
    # Digitized once on the whole view (the same edges as one genome-wide saddle), then each region accumulated
    # separately: the genome sums/counts are their sum, so the per-region strength costs no second pass.
    digitized = digitize(track.iloc[:, :4], params['n_groups'], qrange=tuple(params['qrange']), digitized_suffix='.d')[0]
    min_diag, mask_source = diagonal_mask(clr, params['weight'])
    diagonal = dict(min_diag=min_diag, max_diag=params['max_diag']) if contact_type == 'cis' else {}
    per_region = {(a, b): cooltools.saddle(
        clr, part, digitized, contact_type, None, view_df=rows, trim_outliers=params['trim_outliers'],
        clr_weight_name=params['weight'], expected_value_col=params['expected_value_col'], **diagonal)
        for a, b, rows, part in regions(view, expected, contact_type)}
    sums = sum(s for s, _ in per_region.values())
    counts = sum(c for _, c in per_region.values())
    corner, metric = params['corner_bins'], OWN_METRIC if own else METRIC[contact_type]
    i, j = np.indices(sums.shape)
    frame = pd.DataFrame({'sample': sample, 'condition': condition, 'group_i': i.ravel(), 'group_j': j.ravel(),
                          'sum': sums.ravel(), 'count': counts.ravel()})
    frame['mean'] = frame['sum'] / frame['count']
    cells = write_table(dest, 'cells.parquet', with_identity(frame, ident), tsv=True)
    rows = [(sample, metric, strength(sums, counts, corner))]
    inner_sums, inner_counts = sums[1:-1, 1:-1], counts[1:-1, 1:-1]
    blocks = {'BB': (slice(0, corner), slice(0, corner)), 'AA': (slice(-corner, None), slice(-corner, None)),
              'AB': (slice(-corner, None), slice(0, corner))}
    for label, selection in blocks.items():
        total, count = np.nansum(inner_sums[selection]), np.nansum(inner_counts[selection])
        rows += [(sample, f'{label}_{q}', v) for q, v in [('sum', total), ('count', count), ('mean', np.divide(total, count))]]
    metrics = pd.DataFrame(rows, columns=['sample', 'metric', 'value'])
    metrics.insert(1, 'condition', condition)
    path = write_table(dest, 'strength.parquet', with_identity(metrics, ident), tsv=True)
    per = pd.DataFrame([(sample, condition, contact_type, a if a == b else f'{a}|{b}', a, b, strength(s, c, corner),
                         int(np.nansum(c[1:-1, 1:-1]))) for (a, b), (s, c) in per_region.items()], columns=REGION_COLUMNS)
    region_path = write_table(dest, 'region_strength.parquet', with_identity(per, ident), tsv=True)
    facts = {'sample': sample, 'reference_track': ref.object_id, 'expected': exp.object_id,
             'contact_type': contact_type, 'parameters': params}
    settings = {'balance_scope': balance_scope(clr, matrix, params['weight']),
                'cooltools.saddle_strength input': 'sums/counts[1:-1, 1:-1]',
                'e1_source': reference_source(ref.facts, own), 'corner_fraction': corner / params['n_groups'],
                **({'cooltools.saddle min_diag': min_diag, 'diagonal mask source': mask_source} if contact_type == 'cis' else
                   {'chromosome_pairs': len(per_region)})}
    return outputs({'cells': cells, 'metrics': path, 'regions': region_path},
                   {name: facts for name in ('cells', 'metrics', 'regions')},
                   {'settings': settings,
                    **({'unused_params': {'max_diag': 'cooltools masks no diagonal in trans blocks'}} if contact_type == 'trans' else {})})
