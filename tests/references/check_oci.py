"""Hand computation following SeqMonk 11e720b9: PairedDataSet.java:257-271 and HiCCisTransQuantitation.java:224-267
count each pair from both ends, including two local ends on a diagonal. The raw ditag cap counts that ditag once.
RunningWindowProbeGenerator.java:218-234 numbers bases from 1 and includes the last base of each probe.
SmoothingSubtractionQuantitation.java:127-150 expands those probes and averages overlapping probes."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import SET, job, parameters, result_table
from _oci import subtract_smooth

root = Path(sys.argv[1])
uri = str(SET / 'tests/data/oci/map.cool')
clr = cooler.Cooler(uri)
bins = clr.bins()[:]
chroms = bins.chrom.to_numpy()
starts = bins.start.to_numpy()
probe_first = starts + 1
probe_last = bins.end.to_numpy()

# A 2 kb smoothing window around the central 1 kb probe reaches probes 1, 2 and 3 (zero-based).
values = np.array([100., 0., 20., 0., 100.])
expected_center = values[2] - values[[1, 2, 3]].mean()
edges = np.arange(6) * 1000
subtract_smooth(values, edges[:-1], edges[1:], 2000)
np.testing.assert_allclose(values[2], expected_center)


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
            # Compare the first and last included bases as SeqMonk does for one-based probes.
            first = probe_first[i] - half
            last = probe_last[i] + half
            neighbors = [j for j in np.flatnonzero(on_chrom)
                         if probe_first[j] <= last and probe_last[j] >= first]
            ratio[i] = centered[i] - centered[neighbors].mean() if p['smoothing_bp'] else centered[i]
    np.testing.assert_array_equal(actual[['local_count', 'distal_count', 'total_count']], np.array([local, distal, ditags]).T)
    np.testing.assert_allclose(actual.raw_ratio, raw, atol=1e-10)
    np.testing.assert_allclose(actual.ratio, ratio, atol=1e-10)
    summary = result_table(output, 'summary').iloc[0]
    assert summary.n_kept == keep.sum()
    assert summary.local_count == local[keep].sum() and summary.distal_count == distal[keep].sum()
    np.testing.assert_allclose(summary.distal_percent, 100 * distal[keep].sum() / (local[keep] + distal[keep]).sum())

print('OCI: four modes match SeqMonk endpoint and smoothing arithmetic, with a ditag cap')
