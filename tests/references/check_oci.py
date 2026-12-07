"""Hand computation following SeqMonk 11e720b9: PairedDataSet.java:257-271 and HiCCisTransQuantitation.java:224-267
count each pair from both ends, including two local ends on a diagonal. The raw ditag cap counts that ditag once.
SmoothingSubtractionQuantitation.java:111-125 includes every bin meeting the window expanded at both ends."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import SET, job, parameters, result_table

root = Path(sys.argv[1])
uri = str(SET / 'tests/data/oci/map.cool')
clr = cooler.Cooler(uri)
bins = clr.bins()[:]
chroms = bins.chrom.to_numpy()
starts, ends = bins.start.to_numpy(), bins.end.to_numpy()


def counts(scope, distance):
    local, distal, ditags = np.zeros((3, len(bins)), dtype=int)
    for a, b, count in clr.pixels()[:].itertuples(index=False, name=None):
        ditags[a] += count
        if a != b:
            ditags[b] += count
        cis = chroms[a] == chroms[b]
        if scope == 'cis' and not cis:
            continue
        target = local if cis and (scope == 'genome' or abs(starts[a] - starts[b]) < distance) else distal
        target[a] += count
        target[b] += count
    return local, distal, ditags


for name, options in (
    ('genome', {}), ('cis', {'distal_scope': 'cis', 'local_distance_bp': 20000}),
    ('plain', {'center_chrom': False, 'smoothing_bp': 0}), ('cap', {'max_count': 65}),
):
    p = parameters('open_chromatin_index', **{'resolution': 1000, 'smoothing_bp': 20000, **options})
    output = job(root / name, 'oci.py', {'map': uri}, p)
    actual = result_table(output, 'track')
    local, distal, ditags = counts(p['distal_scope'], p['local_distance_bp'])
    keep = local + distal > 0
    if p['max_count'] is not None:
        keep &= ditags <= p['max_count']
        assert ((local + distal > p['max_count']) & keep).any(), 'cap must distinguish ditags from ends'
        assert (~keep & (ditags > p['max_count'])).any(), 'cap must exclude bins'
    raw = np.full(len(bins), np.nan)
    raw[keep] = distal[keep] * 100 / (local[keep] + distal[keep])
    ratio = raw.copy()
    half = p['smoothing_bp'] // 2
    for chrom in clr.chromnames:
        on_chrom = (chroms == chrom) & keep
        centered = raw - np.median(raw[on_chrom]) if p['center_chrom'] and on_chrom.any() else raw
        for i in np.flatnonzero(on_chrom):
            nearby = on_chrom & (ends >= starts[i] - half) & (starts <= ends[i] + half)
            ratio[i] = centered[i] - centered[nearby].mean() if half else centered[i]
    np.testing.assert_array_equal(actual[['local_count', 'distal_count', 'total_count']], np.array([local, distal, ditags]).T)
    np.testing.assert_allclose(actual.raw_ratio, raw, atol=1e-10)
    np.testing.assert_allclose(actual.ratio, ratio, atol=1e-10)
    summary = result_table(output, 'summary').iloc[0]
    assert summary.n_kept == keep.sum()
    assert summary.local_count == local[keep].sum() and summary.distal_count == distal[keep].sum()
    np.testing.assert_allclose(summary.distal_percent, 100 * distal[keep].sum() / (local[keep] + distal[keep]).sum())

print('OCI: four modes match SeqMonk endpoint and smoothing arithmetic, with a ditag cap')
