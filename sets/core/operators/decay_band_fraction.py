"""Measurement verb: the fraction of a sample's cis contacts in each distance band, labelled with the depth branch.

Reads each sample's contact_decay curve (raw cis contacts per diagonal of each chromosome, with the chromosome's raw
cis total) and, per distance band [low_bp, high_bp] (ends included), sums the raw contacts at the distances in the
band over all chromosomes and divides by the sum of the chromosomes' raw cis totals (the main diagonal included,
as in the curve's probability). One table for all samples: branch (+ depth_seed), sample, condition, low_bp,
high_bp, fraction, n_distances. The band is an identity column: the pair table and the verdict are made per band.
It answers "how much of the contacts sits at these distances": a band whose share fell lost contacts there,
whatever the slope inside it did. A second table, chroms, gives the same share within each chromosome (its raw
contacts in the band / its own raw cis total), read on the card as per-chromosome consistency (registry
per_chromosome), not judged."""
from dataclasses import replace

import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table

COLUMNS = ['sample', 'condition', 'low_bp', 'high_bp', 'fraction', 'n_distances']
CHROM_COLUMNS = ['sample', 'condition', 'chrom', 'low_bp', 'high_bp', 'fraction', 'n_distances']


def band_fractions(curve, bands):
    """[{low_bp, high_bp, fraction, n_distances}] of one sample's curve table."""
    totals = curve.groupby('region').cis_total.first().sum()
    rows = []
    for lo, hi in bands:
        inside = curve.loc[curve.distance_bp.ge(lo) & curve.distance_bp.le(hi)]
        rows.append(dict(low_bp=float(lo), high_bp=float(hi),
                         fraction=float(inside.raw_sum.sum() / totals) if totals > 0 else float('nan'),
                         n_distances=int(inside.distance_bp.nunique())))
    return rows


def run(ctx, inputs, params):
    frames, chroms = [], []
    for obj in inputs['curves']:
        curve = read_table(obj.path)[0]
        sample, condition = curve['sample'].iloc[0], curve['condition'].iloc[0]
        frames.append(pd.DataFrame([dict(sample=sample, condition=condition, **r)
                                    for r in band_fractions(curve, params['slope_ranges'])], columns=COLUMNS))
        chroms.append(pd.DataFrame([dict(sample=sample, condition=condition, chrom=region, **r)
                                    for region, part in curve.groupby('region', sort=False)
                                    for r in band_fractions(part, params['slope_ranges'])], columns=CHROM_COLUMNS))
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    per = pd.concat(chroms, ignore_index=True) if chroms else pd.DataFrame(columns=CHROM_COLUMNS)
    per = per.sort_values(['low_bp', 'high_bp', 'sample', 'chrom'], kind='stable').reset_index(drop=True)
    frame = frame.sort_values(['low_bp', 'high_bp', 'sample'], kind='stable').reset_index(drop=True)
    seed = params.get('depth_seed')
    dest = replace(ctx, staging=ctx.staging / 'result/decay_band_fraction' / (f'depth_seed{seed}' if seed is not None else ''))
    facts = {'quantity': 'raw cis contacts at distances in [low_bp, high_bp] / raw cis total, chromosomes summed'}
    path = write_table(dest, 'fractions.parquet', with_identity(frame, identity({'depth_seed': seed})), facts, tsv=True)
    chrom_facts = {'quantity': 'raw cis contacts at distances in [low_bp, high_bp] / raw cis total, within each chromosome'}
    chrom_path = write_table(dest, 'chroms.parquet', with_identity(per, identity({'depth_seed': seed})), chrom_facts, tsv=True)
    return outputs({'fractions': path, 'chroms': chrom_path}, facts={'fractions': facts, 'chroms': chrom_facts},
                   stats={'n_samples': int(frame['sample'].nunique()), 'n_bands': int(len(frame[['low_bp', 'high_bp']].drop_duplicates())),
                          'n_missing': int(frame.fraction.isna().sum())})
