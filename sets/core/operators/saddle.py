"""Saddle and compartment strength of one sample, within chromosomes (contact_type=cis) or between them (trans).

One definition for both: the bins are grouped by quantiles of one shared reference E1 over the whole view (the same
edges for every sample, cis and trans); O/E is against the sample's expected of the same contact type (expected.py);
strength = (AA+BB)/(AB+BA) over the corner blocks of the most extreme corner_bins groups, the first and last
(out-of-range) groups left out (cooltools saddle_strength on sums/counts[1:-1, 1:-1]). Each region is accumulated
separately: a chromosome (cis) or a pair of chromosomes (trans); the genome value is their sum, and each region also
gets its own strength (the regions table). cooltools masks diagonals only within one region, so min_diag (the weight
column's registered ignore_diags) and max_diag apply to cis only. The saddle is symmetric, so of the AB and BA
blocks only AB is given. No A/B switching here (compartment_compare).

Corner classes (the classes table): per region (genome = the sum of the regions, then each chromosome or pair) the AA,
BB and AB corner sums, pixel counts and pixel-weighted mean O/E, AA/AB, BB/AB and the product strength AA x BB / AB^2
(Gu 2026), from the same sums and counts. Every cis distance is the band low_bp 0, high_bp -1. With distance_bands
(cis only) each band [low_bp, high_bp) is also accumulated, one cooltools.saddle per region and band with the band's
diagonals (interval_class_contacts' band rule: low_bp <= d x bin size < high_bp, d at least the mask), written to its
own folder (saddle_bands), so the step that reads all distances is not changed by it."""
from dataclasses import replace
from itertools import combinations

import bioframe
import cooler
import cooltools
import numpy as np
import pandas as pd
from cooltools.api.saddle import digitize, saddle_strength
from cooltools.lib.common import align_track_with_cooler

from ._common import COORDS, balance_scope, identity, one, outputs, read_table, with_identity, write_table
from ._columns import column_of
from .interval_class_contacts import bands_of, diag_range
from .overview_science import diagonal_mask, view_for

METRIC = {'cis': 'compartment_strength', 'trans': 'compartment_strength_trans'}
FOLDER = {'cis': 'saddle', 'trans': 'saddle_trans'}
# grouping=own (cis only): each sample grouped by its own E1, a secondary reading under its own metric and folder
OWN_METRIC, OWN_FOLDER = 'compartment_strength_own_e1', 'saddle_own_e1'
REGION_COLUMNS = ['sample', 'condition', 'contact_type', 'region', 'chrom_a', 'chrom_b', 'strength', 'n_pixels']
BANDS_FOLDER = 'saddle_bands'
# corner blocks of the inner (out-of-range groups dropped) saddle, with k = corner_bins: BB the lowest-E1 groups, AA the
# highest, AB highest x lowest (BA is its mirror)
BLOCKS = {'BB': lambda k: (slice(0, k), slice(0, k)), 'AA': lambda k: (slice(-k, None), slice(-k, None)),
          'AB': lambda k: (slice(-k, None), slice(0, k))}
CLASS_COLUMNS = ['sample', 'condition', 'contact_type', 'region', 'low_bp', 'high_bp',
                 *[f'{b}_{q}' for b in ('AA', 'BB', 'AB') for q in ('sum', 'count', 'mean')],
                 'AA_over_AB', 'BB_over_AB', 'strength_product']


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


def corners(sums, counts, corner):
    """{AA,BB,AB}_{sum,count,mean} of the corner blocks of the inner saddle, then AA/AB, BB/AB and AA x BB / AB^2 of the
    means (NaN where a mean is missing or AB is 0)."""
    inner_sums, inner_counts = sums[1:-1, 1:-1], counts[1:-1, 1:-1]
    out = {}
    with np.errstate(invalid='ignore', divide='ignore'):
        for label, block in BLOCKS.items():
            total, count = np.nansum(inner_sums[block(corner)]), np.nansum(inner_counts[block(corner)])
            out.update({f'{label}_sum': float(total), f'{label}_count': float(count),
                        f'{label}_mean': float(np.divide(total, count))})
        aa, bb, ab = out['AA_mean'], out['BB_mean'], out['AB_mean']
        ratios = (aa / ab, bb / ab, aa * bb / ab ** 2) if ab else (np.nan, np.nan, np.nan)
    return {**out, **dict(zip(('AA_over_AB', 'BB_over_AB', 'strength_product'), map(float, ratios)))}


def class_rows(per_region, corner, band, **label):
    """Rows of the classes table for one band: the genome (sum of the regions), then each region."""
    genome = (sum(s for s, _ in per_region.values()), sum(c for _, c in per_region.values()))
    named = [('genome', genome)] + [(a if a == b else f'{a}|{b}', sc) for (a, b), sc in per_region.items()]
    return [dict(label, region=name, low_bp=band[0], high_bp=band[1], **corners(s, c, corner)) for name, (s, c) in named]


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


def digitize_track(track, clr, view, params, own):
    digitize_args = dict(n_bins=params['n_groups'], qrange=tuple(params['qrange']))
    if not own:
        # Use each reference bin overlapping the whole view once, before reading the sample's mask.
        in_view = np.zeros(len(track), dtype=bool)
        for region in view[COORDS].itertuples(index=False, name=None):
            in_view |= bioframe.select_mask(track, region)
        groups, edges = digitize(track.loc[in_view], **digitize_args)

    aligned = align_track_with_cooler(track, clr, view_df=view, clr_weight_name=params['weight'],
                                      mask_clr_bad_bins=True, drop_track_na=params['drop_track_na'])
    if own:
        # Each sample supplies its own E1, so its own masked track defines the quantiles.
        return digitize(aligned, **digitize_args)

    group_col = groups.columns[3]
    # Use the cooler's coordinate order and the same missing-bin code as cooltools.digitize.
    aligned = aligned.merge(groups.drop(columns='end'), on=['chrom', 'start'], how='left')
    aligned[group_col] = aligned[group_col].where(aligned['value'].notna()).fillna(-1)
    return aligned[COORDS + [group_col]], edges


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
    bands = bands_of(params['distance_bands']) if params.get('distance_bands') else []
    if bands and contact_type != 'cis':
        raise ValueError('distance_bands are cis distance bands; a trans saddle has no distance')
    folder = BANDS_FOLDER if bands else OWN_FOLDER if own else FOLDER[contact_type]
    if bands and own:
        folder = f'{BANDS_FOLDER}_own_e1'
    dest = replace(ctx, staging=ctx.staging / 'result' / folder
                   / (f'depth_seed{seed}' if seed is not None else '') / sample)
    dest.staging.mkdir(parents=True, exist_ok=True)
    ident = identity({'depth_seed': seed})
    clr = cooler.Cooler(matrix.uri)
    view = view_for(clr, ctx, matrix, params)
    expected = read_table(exp.path)[0]
    params = {**params, 'expected_value_col': column_of(expected.columns, params['expected_value_col'])}
    track = read_table(ref.path)[0][COORDS + ['E1']]
    digitized, _ = digitize_track(track, clr, view, params, own)
    # Each region is accumulated separately and the genome sums/counts are their sum.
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
    for label, block in BLOCKS.items():
        total, count = np.nansum(inner_sums[block(corner)]), np.nansum(inner_counts[block(corner)])
        rows += [(sample, f'{label}_{q}', v) for q, v in [('sum', total), ('count', count), ('mean', np.divide(total, count))]]
    # the corner classes per region: every cis distance (band 0, -1) from the sums above, then each distance band
    label = dict(sample=sample, condition=condition, contact_type=contact_type)
    classes = class_rows(per_region, corner, (0, -1), **label)
    size = int(clr.binsize)
    for lo, hi in bands:
        if (lo, hi) == (0, -1):
            continue
        low, high = diag_range(lo, hi, size, min_diag)
        if params['max_diag'] >= 0:
            high = params['max_diag'] if high is None else min(high, params['max_diag'])
        banded = {(a, b): cooltools.saddle(
            clr, part, digitized, contact_type, None, view_df=rows_, trim_outliers=params['trim_outliers'],
            clr_weight_name=params['weight'], expected_value_col=params['expected_value_col'],
            min_diag=low, max_diag=-1 if high is None else high)
            for a, b, rows_, part in regions(view, expected, contact_type)}
        classes += class_rows(banded, corner, (lo, hi), **label)
    class_path = write_table(dest, 'classes.parquet', with_identity(pd.DataFrame(classes, columns=CLASS_COLUMNS), ident), tsv=True)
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
    if bands:
        settings['distance_bands'] = [[lo, hi] for lo, hi in bands]
    return outputs({'cells': cells, 'metrics': path, 'regions': region_path, 'classes': class_path},
                   {name: facts for name in ('cells', 'metrics', 'regions', 'classes')},
                   {'settings': settings,
                    **({'unused_params': {'max_diag': 'cooltools masks no diagonal in trans blocks'}} if contact_type == 'trans' else {})})
