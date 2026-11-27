"""Apply HiC1Dmetrics' dTAD classifier to existing DRF tracks and TAD intervals."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

COORDS = ['chrom', 'start', 'end']
COLUMNS = ['sample', 'condition', *COORDS, 'n_bins', 'n_evaluable', 'class']


def classify(track, domains, bin_size, extract_region, source):
    """Supply the two inputs that extractRegion otherwise computes from matrices."""
    bins = track.sort_values('start')
    evaluable = bins.evaluable & np.isfinite(bins.value)
    drf = bins.value.where(evaluable).reset_index(drop=True)
    # In h1d the first three columns are coordinates and the fourth is the DRF.
    profile = bins[COORDS].reset_index(drop=True).assign(drf=drf)
    intervals = domains[COORDS].drop_duplicates().reset_index(drop=True)
    # extractRegion only passes these attributes to the two replaced providers.
    request = SimpleNamespace(path=None, control_path=None, resolution=bin_size, chr=bins.chrom.iloc[0],
                              sizeIS=None, startDRF=None, sizeDRF=None)
    with patch.object(source, 'TADcallIS', return_value=intervals), patch.object(
        source, 'DirectionalRelativeFreq', return_value=SimpleNamespace(getDRF=lambda: profile)
    ):
        upstream, downstream, _ = extract_region(request)

    bounds = intervals[['start', 'end']].to_numpy() // bin_size
    n_bins = [len(drf.iloc[start:end]) for start, end in bounds]
    n_evaluable = [drf.iloc[start:end].count() for start, end in bounds]
    labels = pd.Series('non-dTAD', index=intervals.index)
    labels.loc[upstream.index] = '5prime_dTAD'
    labels.loc[downstream.index] = '3prime_dTAD'
    return intervals.assign(sample=bins['sample'].iloc[0], condition=bins.condition.iloc[0],
                            n_bins=n_bins, n_evaluable=n_evaluable, **{'class': labels})[COLUMNS]


def main(job_path):
    from h1d import callDirectionalTAD as source

    job = json.loads(Path(job_path).read_text())
    inputs = job['inputs']
    bin_size = job['params']['bin_size']
    domains = pd.read_parquet(inputs['tads'][0]['path'], columns=COORDS)
    domain_chroms = domains.chrom.astype(str).str.removeprefix('chr')
    rows = []
    for obj in inputs['values']:
        track = pd.read_parquet(obj['path'], columns=[*COORDS, 'sample', 'condition', 'value', 'evaluable'])
        for chrom, bins in track.groupby('chrom', sort=False, observed=True):
            intervals = domains.loc[domain_chroms.eq(str(chrom).removeprefix('chr'))].assign(chrom=chrom)
            if len(intervals):
                rows.append(classify(bins, intervals, bin_size, source.DirectionalTAD.extractRegion, source))
    values = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=COLUMNS)
    artifact = Path('result/drf_tad_class/classes.tsv')
    target = Path(job['output_dir']) / artifact
    target.parent.mkdir(parents=True, exist_ok=True)
    values.to_csv(target, sep='\t', index=False)
    Path(job['result']).write_text(json.dumps({'files': {'classes': str(artifact)},
                                              'stats': {'n_tads': len(values)}}))


if __name__ == '__main__':
    main(sys.argv[1])
