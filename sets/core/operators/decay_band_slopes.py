"""Measurement verb: one P(s) slope per sample and distance band, labelled with the depth branch.

Reads the contact_decay slopes of every sample (one table each) and keeps the range fits of the n_valid-weighted
combined curve (region `combined`, kind `range`: least-squares slope of log10 P on log10 s over the cooltools
log-bins whose mean distance lies in [low_bp, high_bp]). One table for all samples: branch (+ depth_seed),
sample, condition, low_bp, high_bp, slope, n_points. The band (low_bp, high_bp) is an identity column: the
pair table (sample_pair_difference) and the verdict (pair_contrast) are made per band. A second table, chroms, keeps
the same range fit of each chromosome's own curve (contact_decay region = the chromosome): one row per sample,
chromosome and band, read on the card as per-chromosome consistency (registry per_chromosome), not judged."""
from dataclasses import replace

import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table

COLUMNS = ['sample', 'condition', 'low_bp', 'high_bp', 'slope', 'n_points']
CHROM_COLUMNS = ['sample', 'condition', 'chrom', 'low_bp', 'high_bp', 'slope', 'n_points']


def run(ctx, inputs, params):
    frames, chroms = [], []
    for obj in inputs['slopes']:
        table = read_table(obj.path)[0]
        frames.append(table.loc[table.region.eq('combined') & table.kind.eq('range'), COLUMNS])
        chroms.append(table.loc[table.region.ne('combined') & table.kind.eq('range')].rename(columns={'region': 'chrom'})[CHROM_COLUMNS])
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    per = pd.concat(chroms, ignore_index=True) if chroms else pd.DataFrame(columns=CHROM_COLUMNS)
    per = per.sort_values(['low_bp', 'high_bp', 'sample', 'chrom'], kind='stable').reset_index(drop=True)
    frame = frame.sort_values(['low_bp', 'high_bp', 'sample'], kind='stable').reset_index(drop=True)
    seed = params.get('depth_seed')
    dest = replace(ctx, staging=ctx.staging / 'result/decay_band_slopes' / (f'depth_seed{seed}' if seed is not None else ''))
    facts = {'quantity': 'contact_decay range slope of the combined (n_valid-weighted) balanced curve'}
    path = write_table(dest, 'slopes.parquet', with_identity(frame, identity({'depth_seed': seed})), facts, tsv=True)
    chrom_facts = {'quantity': 'contact_decay range slope of each chromosome\'s own balanced curve'}
    chrom_path = write_table(dest, 'chroms.parquet', with_identity(per, identity({'depth_seed': seed})), chrom_facts, tsv=True)
    return outputs({'slopes': path, 'chroms': chrom_path}, facts={'slopes': facts, 'chroms': chrom_facts},
                   stats={'n_samples': int(frame['sample'].nunique()), 'n_bands': int(len(frame[['low_bp', 'high_bp']].drop_duplicates())),
                          'n_missing': int(frame.slope.isna().sum())})
