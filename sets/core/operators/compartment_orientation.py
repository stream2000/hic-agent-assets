"""Deliver the axis taken per region, the correlations of the vectors by their own eigenvalue rank, and why.

orientation.tsv, one row per sample and region, **track-neutral** (the track that oriented E1 is in `orientation_track`):
chosen_index is the eigenvalue rank of the vector stored as E1 (1 = the first computed); abs_rho_e1, abs_rho_e2 and
abs_rho_e3 are the absolute Spearman correlations with the orienting track of the vectors of eigenvalue rank 1, 2 and 3
(never "the chosen axis" and "the other axis"); abs_rho_chosen is that of the stored E1 (the vector taken, whatever its rank); strongest_index is the rank the axis=gc rule
(the largest |rho|) would take, empty when a rank is not recorded;
sign_set marks a positive correlation of the stored E1; e2_stronger is true
where the second computed vector correlates more strongly than the first (it is a switch only when chosen_index is 2);
axis_reason and axis_note say why the stored E1 is the vector it is, and print the sentence for a region that was not
plainly E1 ("axis E2 taken: E1 |rho| 0.021 < floor 0.1 (E2 0.304, margin 0.1)").

An object made before axis_choice existed, or by the Juicer PC1 (one vector), has no per-rank record: its chosen-order
correlations are mapped back to the ranks they belong to (the vector taken swapped places with the first), the ranks it
cannot give are empty, and axis_reason says so.

orientation_agreement.tsv: one row per sample and region with E1's Spearman rho with both phasing tracks (GC and gene
density) when the second one could be made, whether they agree in sign, and for a region with no eigenvector the bins that
had data, the fewest needed and the reason in words. A track without the record (an older object) gives a row with the one
rho it has and agree empty.
"""
from itertools import combinations
from math import sqrt

import numpy as np
import pandas as pd

from ._common import COORDS, align_chromosomes, data_chroms, identity, outputs, read_table, with_identity, write_table

COLUMNS = ['sample', 'condition', 'region', 'bin_size_bp', 'chosen_index', 'orientation_track', 'abs_rho_e1', 'abs_rho_e2', 'abs_rho_e3',
           'abs_rho_chosen', 'rho_orientation', 'n_orientation_bins', 'rho_null_sd', 'rho_e2_over_e1', 'rho_e3_over_e1', 'strongest_index', 'sign_set', 'e2_stronger', 'axis_reason', 'axis_note']
REPLICATE_COLUMNS = ['condition', 'bin_size_bp', 'sample_a', 'sample_b', 'n_valid', 'pearson_r']
AGREEMENT_COLUMNS = ['sample', 'condition', 'region', 'orienting_track', 'n_bins', 'min_n', 'rho_gc', 'rho_gene_density', 'rho_registered_signal',
                     'agree', 'not_evaluable', 'note']


def agreement_rows(obj):
    """The rows of orientation_agreement.tsv of one track: its `orientation_agreement` fact, or (an object made before the
    fact existed) the one correlation it recorded with the track that oriented it."""
    sample, condition = obj.facts['sample'], obj.facts.get('condition')
    record = obj.facts.get('orientation_agreement')
    if record:
        return [dict(sample=sample, condition=condition, region=region, **row) for region, row in record['regions'].items()]
    by_genes = 'gene_density_correlation' in obj.facts
    used = 'gene_density' if by_genes else 'gc'
    recorded = obj.facts['gene_density_correlation' if by_genes else 'gc_correlation']
    return [dict(sample=sample, condition=condition, region=region, orienting_track=used, **{f'rho_{used}': r.get('E1')},
                 note='this track carries no record of the second phasing track') for region, r in recorded.items()]


def by_rank(record, taken, chosen_order):
    """{'E1': |rho|, 'E2': ..., 'E3': ...} by eigenvalue rank, and the reason: from the axis_choice record when the track has
    one; else from the chosen-order correlations (slot E1 = the vector taken, slot E2 = the one that took its place)."""
    if record:
        return {k: record['abs_rho'].get(k) for k in ('E1', 'E2', 'E3')}, record['reason'], record.get('note')
    e1, e2 = (abs(value) if value is not None else None
              for value in (chosen_order.get('E1'), chosen_order.get('E2')))
    ranks = {'E1': None, 'E2': None, 'E3': None}
    if taken in (None, 1):
        ranks.update(E1=e1, E2=e2)
    elif taken == 2:
        ranks.update(E2=e1, E1=e2)
    else:
        ranks.update({f'E{taken}': e1, 'E2': e2} if taken == 3 else {})
    return ranks, 'not_recorded' if taken not in (None, 1) else 'first_in_eigenvalue_order', None


def replicate_correlations(tracks):
    """Pearson r over jointly finite E1 bins for each same-condition pair on the same grid."""
    groups = {}
    for obj in tracks:
        condition, size = obj.facts.get('condition'), obj.facts.get('bin_size_bp')
        if condition is not None and size is not None:
            groups.setdefault((condition, size), {})[obj.facts['sample']] = obj
    rows = []
    for (condition, size), objects in groups.items():
        if len(objects) < 2:
            continue
        frames = {sample: read_table(obj.path)[0][COORDS + ['E1']].astype({'chrom': str})
                  for sample, obj in objects.items()}
        for a, b in combinations(frames, 2):
            right = align_chromosomes(frames[a], frames[b], data_chroms(objects[a]), data_chroms(objects[b]))
            both = frames[a].merge(right, on=COORDS, suffixes=('_a', '_b'), validate='one_to_one')
            finite = both.loc[np.isfinite(both.E1_a) & np.isfinite(both.E1_b), ['E1_a', 'E1_b']]
            rho = finite.E1_a.corr(finite.E1_b) if len(finite) >= 3 and finite.nunique().min() > 1 else None
            rows.append(dict(condition=condition, bin_size_bp=size, sample_a=a, sample_b=b,
                             n_valid=len(finite), pearson_r=rho))
    return pd.DataFrame(rows, columns=REPLICATE_COLUMNS)


def run(ctx, inputs, params):
    rows, agreement = [], []
    for obj in inputs['tracks']:
        agreement += agreement_rows(obj)
        taken = obj.facts.get('eigvec_index') or {}
        by_genes = 'gene_density_correlation' in obj.facts
        track = 'gene_density' if by_genes else 'gc'
        recorded = obj.facts.get('axis_choice') or {}
        if 'registered_signal_correlation' in obj.facts:
            track = obj.facts['orientation_track']
        correlations = (obj.facts.get('registered_signal_correlation') or
                        obj.facts.get('gene_density_correlation') or obj.facts.get('gc_correlation', {}))
        for region, r in correlations.items():
            ranks, reason, note = by_rank(recorded.get(region), taken.get(region), r)
            e1, e2 = ranks['E1'], ranks['E2']
            known = [(v, -k) for k, v in enumerate(ranks.values(), 1) if v is not None]
            # the vector the axis=gc rule would take (the largest |rho|; the lower rank on a tie): what the gc option differs by
            strongest = -max(known)[1] if known and e1 is not None and e2 is not None else None
            chosen = taken.get(region)
            chosen_rho = r.get('E1')   # the stored E1 (the vector taken), whatever its rank
            n = r.get('n')
            rows.append(dict(sample=obj.facts['sample'], condition=obj.facts.get('condition'), region=region,
                             bin_size_bp=obj.facts.get('bin_size_bp'), chosen_index=chosen, orientation_track=track,
                             abs_rho_e1=e1, abs_rho_e2=e2, abs_rho_e3=ranks['E3'], abs_rho_chosen=abs(chosen_rho) if chosen_rho is not None else None, strongest_index=strongest,
                             rho_orientation=chosen_rho, n_orientation_bins=n,
                             rho_null_sd=1 / sqrt(n - 1) if n is not None and n > 1 else None,
                             rho_e2_over_e1=e2 / e1 if e1 and e2 is not None else None,
                             rho_e3_over_e1=ranks['E3'] / e1 if e1 and ranks['E3'] is not None else None,
                             # library choice [A151]
                             sign_set=chosen_rho is not None and chosen_rho > 0,
                             e2_stronger=e1 is not None and e2 is not None and abs(e2) > abs(e1),
                             axis_reason=reason, axis_note=note))
    frame = pd.DataFrame(rows, columns=COLUMNS).astype({'chosen_index': 'Int64', 'strongest_index': 'Int64', 'n_orientation_bins': 'Int64', 'bin_size_bp': 'Int64'})
    seed = params['depth_seed']
    # full depth and each depth seed write their own folder (same file name from several objects keeps only one)
    where = 'result/compartment_orientation/' + (f'depth_seed{seed}/' if seed is not None else '')
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, where + 'orientation.parquet', with_identity(frame, identity(params)), tsv=True)
    both = pd.DataFrame(agreement, columns=AGREEMENT_COLUMNS).astype({'agree': 'boolean', 'n_bins': 'Int64', 'min_n': 'Int64'})
    write_table(ctx, where + 'orientation_agreement.parquet', with_identity(both, identity(params)), tsv=True)
    replicates = replicate_correlations(inputs['tracks'])
    write_table(ctx, where + 'replicate_e1.parquet', with_identity(replicates, identity(params)), tsv=True)
    switched = frame.chosen_index.fillna(1).ne(1)
    return outputs({'orientation': path}, stats={'n_e2_stronger_regions': int(frame.e2_stronger.sum()),
                                                  'n_sign_not_set': int((~frame.sign_set).sum()),
                                                  'n_axis_not_e1_regions': int(switched.sum()),
                                                  'n_orientation_disagree': int(both.agree.eq(False).sum()),
                                                  'n_orientation_one_track': int(both.agree.isna().sum())})
