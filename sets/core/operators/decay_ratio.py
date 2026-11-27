"""Measurement verb: P(s) of each compared sample and condition against the control, per log distance bin, as log2 ratio.

Reads the per-bin P(s) table of all samples (decay_bin_values). For every bin (and depth branch / seed):
- each sample of a non-control condition against the control mean (mean P(s) of the control samples at that bin):
  against = control_mean, log2_ratio = log2(value / reference_value);
- each such sample against its declared paired control (pairs: {sample: control sample or list}, the registry's
  paired_control or shared biological unit by default), in any condition of the table: against = paired:<control>
  (several controls: their mean);
- each condition (sample empty): against control_mean, log2(mean P(s) of the condition / mean P(s) of the control);
  and, when every sample of the condition has a declared pair, against = paired, the mean of the samples' paired
  log2 ratios.
The control samples get rows against the control mean too (their own spread around it). No verdict: the verdict per
bin is pair_contrast on the pair table of the same values; this table says which way and how much."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table

KEYS = ['branch', 'depth_seed', 'logbin', 'low_bp', 'high_bp']
COLUMNS = ['condition', 'sample', 'against', 'value', 'reference_value', 'log2_ratio', 'not_evaluable']


def log2(a, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        return float(np.log2(a / b)) if b > 0 and a > 0 else np.nan


def ratios(part, reference, pairs):
    """Rows of one bin (module docstring)."""
    controls = part.loc[part.condition.eq(reference)].set_index('sample').probability
    all_values = part.set_index('sample').probability
    base = float(controls.mean()) if len(controls) else np.nan
    rows = []
    for condition, members in part.groupby('condition', sort=False):
        values = members.set_index('sample').probability
        for sample, value in values.items():
            rows.append(dict(condition=condition, sample=sample, against='control_mean', value=value,
                             reference_value=base, log2_ratio=log2(value, base)))
        mean = float(values.mean())
        rows.append(dict(condition=condition, sample='', against='control_mean', value=mean, reference_value=base,
                         log2_ratio=log2(mean, base)))
        paired = []
        for sample, value in values.items():
            mates = [str(x) for x in np.atleast_1d(pairs.get(str(sample), []))]
            if mates:
                missing = [x for x in mates if x not in all_values.index]
                invalid = [x for x in mates if x in all_values.index and not (all_values.loc[x] > 0)]
                reason = (f"{sample} -> {'/'.join(mates)}: missing from this bin: {', '.join(missing)}" if missing else
                          f"{sample} -> {'/'.join(mates)}: paired P(s) missing or non-positive: {', '.join(invalid)}" if invalid else
                          f"{sample} -> {'/'.join(mates)}: sample P(s) missing or non-positive" if not value > 0 else '')
                ref = np.nan if reason else float(all_values.loc[mates].mean())
                rows.append(dict(condition=condition, sample=sample, against='paired:' + '/'.join(mates), value=value,
                                 reference_value=ref, log2_ratio=log2(value, ref), not_evaluable=reason))
                if not reason:
                    paired.append(rows[-1]['log2_ratio'])
        if paired and len(paired) == len(values):
            rows.append(dict(condition=condition, sample='', against='paired', value=mean, reference_value=np.nan,
                             log2_ratio=float(np.mean(paired))))
    for sample, mates in pairs.items():
        if sample not in all_values.index:
            rows.append(dict(condition='', sample=sample, against='paired:' + '/'.join(map(str, np.atleast_1d(mates))),
                             value=np.nan, reference_value=np.nan, log2_ratio=np.nan,
                             not_evaluable=f"{sample}: declared sample missing from this bin"))
    return rows


def run(ctx, inputs, params):
    table = pd.concat([read_table(obj.path)[0] for obj in inputs['values']], ignore_index=True)
    keys = [k for k in KEYS if k in table]
    pairs = {str(k): v for k, v in (params.get('pairs') or {}).items()}
    rows = []
    for key, part in table.groupby(keys, sort=False, dropna=False):
        rows += [dict(zip(keys, key), **row) for row in ratios(part, params['reference_condition'], pairs)]
    frame = pd.DataFrame(rows, columns=keys + COLUMNS)
    seeds = frame['depth_seed'].dropna().unique() if 'depth_seed' in frame else []
    dest = replace(ctx, staging=ctx.staging / 'result/decay_ratio' / (f'depth_seed{int(seeds[0])}' if len(seeds) == 1 else ''))
    facts = {'reference_condition': params['reference_condition'], 'pairs': pairs,
             'unused_pairs': list(dict.fromkeys(frame.not_evaluable.dropna().loc[lambda x: x.ne('')])),
             'quantity': 'log2(P(s) / control P(s)) per log bin; against control_mean or the paired control'}
    path = write_table(dest, 'ratios.parquet', frame, facts, tsv=True)
    return outputs({'ratios': path}, facts={'ratios': facts},
                   stats={'n_rows': len(frame), 'n_bins': int(frame.logbin.nunique()) if len(frame) else 0})
