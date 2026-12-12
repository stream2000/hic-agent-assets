"""Insulation profiles explain the score once and describe only callers that selected the sites."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _fixture import job, parameters, result_table
from _boundary import crane_boundaries

root = Path(sys.argv[1])
sites = root / 'one.bed'
sites.write_text('chr1\t1500\t1501\tlocus1\n')
params = parameters('insulation_profile', flank=1000)


def track(label, scores, rule=None, col='log2_insulation_score'):
    path = root / f'{label}.tsv'
    starts = np.arange(len(scores)) * 1000
    frame = pd.DataFrame(dict(chrom='chr1', start=starts, end=starts + 1000))
    frame[col] = scores
    if rule is not None:
        frame['threshold_rule'] = rule
    frame.to_csv(path, sep='\t', index=False)
    return {'label': label, 'path': path}


def profile(label, tracks, p=params, bed=sites, **fields):
    return job(root / label, 'site_track_profile.py', {'tracks': tracks, 'sites': {'genes': bed}}, p, **fields)


def reading(result):
    text = ' '.join(result['facts']['on_these_data'])
    assert 'point estimates without intervals' in text and 'chromosome baseline' in text, text
    assert text.count('Higher scores mean more contacts across the locus.') == 1, text
    assert 'score alone does not establish a domain' in text, text
    assert all(word not in text for word in ('positive', 'negative', 'local dip', 'fewer contacts', 'at 0 (')), text
    return text


# With no caller metadata the score alone says nothing about how boundaries were called.
raw = track('raw', [-0.1, 0.21, -0.1])
res = profile('raw-profile', [raw])
text = reading(res)
assert 'offset 0' in text and 'center_minus_flank' in text and '+/-1 kb' in text, text
assert 'boundary_strength' not in text
np.testing.assert_allclose(result_table(res, 'summary')[['center', 'center_minus_flank']], [[0.21, 0.31]])

# Near-zero estimates, both signs and zero remain visible as numbers, even above the old tally threshold.
values = [-0.00928, 0.4, 0, -0.3, 0.2]
tracks = [track(f's{i}', [0, v, 0], 'Li') for i, v in enumerate(values)]
res = profile('mixed-values', tracks)
np.testing.assert_allclose(result_table(res, 'summary').center, values)
for result in [res, profile('otsu', [track('o', [0, -0.2, 0], 'Otsu')]),
               profile('numeric', [track('n', [0, -0.2, 0], 0.1)])]:
    text = reading(result)
    assert 'boundary_strength' not in text and 'prominence' not in text, text

# The two deltas are 2 and -0.5. The crossing selects the second bin of the pair, a local maximum.
delta = track('delta', [3, 0, 1, 0.5], 'crane_delta')
frame = pd.read_csv(delta['path'], sep='\t')
called, _ = crane_boundaries(frame, 1000, 0.1)
assert called.index.tolist() == [2] and called.crane_strength.tolist() == [2.5]
text = reading(profile('genes-mixed-tracks', [tracks[0], delta]))
assert 'boundary_strength' not in text and 'crane_delta' not in text, text

# A boundary site table can select sites by a different rule from the track being profiled.
crossing = root / 'crossing.tsv'
frame['is_boundary'] = frame.index.isin(called.index)
frame.to_csv(crossing, sep='\t', index=False)
text = reading(profile('crossing', [tracks[0]], bed=crossing))
assert 'crane_delta' in text and 'delta zero crossings' in text and 'delta strength' in text, text
assert 'local minima' not in text and 'prominence' not in text, text
peaks = root / 'boundaries.tsv'
for rule in ('Li', 'Otsu', 0.1):
    peaks.write_text(f'chrom\tstart\tend\tevaluable\tthreshold_rule\nchr1\t1000\t2000\t1\t{rule}\n'
                     'chr1\t2000\t3000\t0\tcrane_delta\n')
    text = reading(profile(f'peaks-{rule}', [delta], bed=peaks))
    assert 'local minima' in text and 'prominence' in text and 'crane_delta' not in text, text
text = reading(job(root / 'mixed-callers', 'site_track_profile.py',
                   {'tracks': [delta], 'sites': {'peaks': peaks, 'crossing': crossing}}, params))
assert 'prominence' in text and 'delta strength' in text, text

# The two homologs have opposite signs. Neither has an interval.
phased = root / 'phased.tsv'
pd.DataFrame([
    ('chrX-129S1', 0, 1000, 0.1), ('chrX-129S1', 1000, 2000, 0.65), ('chrX-129S1', 2000, 3000, 0.1),
    ('chrX-cast', 0, 1000, 0.1), ('chrX-cast', 1000, 2000, -0.25), ('chrX-cast', 2000, 3000, 0.1),
], columns=['chrom', 'start', 'end', 'log2_insulation_score']).to_csv(phased, sep='\t', index=False)
x = root / 'x.bed'
x.write_text('chrX\t1500\t1501\tescape1\n')
res = profile('phased', phased, bed=x, contig_base={'chrX-129S1': 'chrX', 'chrX-cast': 'chrX'})
reading(res)
homologs = result_table(res, 'homologs').set_index('homolog')
np.testing.assert_allclose(homologs.loc[['chrX-129S1', 'chrX-cast'], ['center', 'center_minus_flank']],
                           [[0.65, 0.55], [-0.25, -0.35]])

body = root / 'body.bed'
body.write_text('1\t1000\t2000\n')
scaled = parameters('site_track_profile', mode='scale_regions', body_bins=2, flank=1000,
                    column='log2_insulation_score')
text = reading(profile('body', [raw], scaled, body))
assert 'body mean' in text and 'offset 0' not in text, text

other = parameters('site_track_profile', flank=1000, column='value', grid='track_bins')
res = profile('other', [track('other', [0, 0.5, 0], col='value')], other)
assert 'on_these_data' not in res['facts'], res['facts']
