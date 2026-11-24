"""Measurement verb: each sample's P(s) per log distance bin, all samples in one table, labelled with the depth branch.

Reads the log-bin P(s) table contact_decay writes for every sample (logbins: per chromosome, raw contacts at the
distances of a bin / that chromosome's raw cis total / the bin's pixel count, then the equal-weight mean over
chromosomes; bin edges fixed by bins_per_decade, the same for every sample, so curves of two samples divide bin by bin:
cooltools logbin_expected's "fixed" bin layout). Keeps the bins whose geometric mid-distance lies in ratio_range
[lo, hi] (ends included; default 100 kb-10 Mb, its own setting, not tied to the slope ranges).
One table: branch (+ depth_seed), sample, condition, logbin, low_bp, high_bp, probability. The bin (low_bp, high_bp)
is an identity column: the pair table (sample_pair_difference) and the verdict (pair_contrast) are made per bin.
A second table, chroms, gives the same P(s) per bin on each chromosome alone, from contact_decay's per-diagonal
curve (curves): the chromosome's raw contacts at the distances of the bin / its raw cis total / the bin's pixel count,
the per-chromosome step of contact_decay's log bins before their mean over chromosomes; read on the card as
per-chromosome consistency (registry per_chromosome), not judged."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table

COLUMNS = ['sample', 'condition', 'logbin', 'low_bp', 'high_bp', 'probability']
CHROM_COLUMNS = ['sample', 'condition', 'chrom', 'logbin', 'low_bp', 'high_bp', 'probability']


def chrom_bins(curve, density):
    """Per chromosome (curve region; view=chrom) the log-bin P(s) of contact_decay.decay_logbins before its mean over
    chromosomes: raw contacts in the bin / the chromosome's raw cis total / pixels in the bin (distance 0 not binned).
    A chromosome with no cis contact between weighted bins has no P(s) and no rows, as there."""
    rows = []
    for chrom, part in curve.groupby('region', sort=False):
        total = float(part.raw_sum.sum())
        if total == 0:
            continue
        part = part.loc[part.distance_bp.gt(0)]
        index = np.floor(density * np.log10(part.distance_bp.to_numpy())).astype(int)
        for i, bins in part.groupby(index):
            rows.append(dict(chrom=chrom, logbin=int(i), low_bp=10 ** (i / density), high_bp=10 ** ((i + 1) / density),
                             probability=float(bins.raw_sum.sum()) / total / float(bins.n_total.sum())))
    return rows


def run(ctx, inputs, params):
    lo, hi = (float(v) for v in params['ratio_range'])
    frames = []
    for obj in inputs['logbins']:
        table = read_table(obj.path)[0]
        table = table.assign(condition=table['condition'] if 'condition' in table else obj.facts['condition'])
        mid = np.sqrt(table.low_bp.clip(lower=1) * table.high_bp)
        frames.append(table.loc[mid.ge(lo) & mid.le(hi), COLUMNS])
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    frame = frame.sort_values(['logbin', 'sample'], kind='stable').reset_index(drop=True)
    chroms = []
    for obj in inputs.get('curves') or []:
        curve = read_table(obj.path)[0]
        rows = pd.DataFrame(chrom_bins(curve, params['bins_per_decade']), columns=CHROM_COLUMNS[2:])
        rows.insert(0, 'condition', curve['condition'].iloc[0])
        rows.insert(0, 'sample', curve['sample'].iloc[0])
        mid = np.sqrt(rows.low_bp.clip(lower=1) * rows.high_bp)
        chroms.append(rows.loc[mid.ge(lo) & mid.le(hi), CHROM_COLUMNS])
    per = pd.concat(chroms, ignore_index=True) if chroms else pd.DataFrame(columns=CHROM_COLUMNS)
    per = per.sort_values(['logbin', 'sample', 'chrom'], kind='stable').reset_index(drop=True)
    seed = params.get('depth_seed')
    dest = replace(ctx, staging=ctx.staging / 'result/decay_bin_values' / (f'depth_seed{seed}' if seed is not None else ''))
    facts = {'quantity': 'contact_decay logbins: raw contacts / chromosome raw cis total / pixels, chromosomes averaged',
             'ratio_range': [lo, hi]}
    path = write_table(dest, 'values.parquet', with_identity(frame, identity({'depth_seed': seed})), facts, tsv=True)
    chrom_facts = {'quantity': 'raw contacts in the bin / the chromosome raw cis total / pixels, each chromosome alone',
                   'ratio_range': [lo, hi]}
    chrom_path = write_table(dest, 'chroms.parquet', with_identity(per, identity({'depth_seed': seed})), chrom_facts, tsv=True)
    return outputs({'values': path, 'chroms': chrom_path}, facts={'values': facts, 'chroms': chrom_facts},
                   stats={'n_samples': int(frame['sample'].nunique()), 'n_bins': int(frame.logbin.nunique())})
