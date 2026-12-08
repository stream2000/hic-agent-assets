"""Registered homologs determine scopes, assigned contact counts and phased BED support."""
import sys
from pathlib import Path

import cooler
import pandas as pd

from _fixture import job, parameters, result_table
from _chroms import is_autosome, scope_names, split_parts
from _hic import raw_cis_trans, reference_contig

root = Path(sys.argv[1])
mapping = {'Xi': 'chrX', 'Xa': 'chrX', 'one-mom': 'chr1', 'one-dad': 'chr1'}
names = list(mapping)
bins = cooler.binnify(pd.Series({c: 2000 for c in names}), 1000)
pixels = pd.DataFrame([(0, 0, 1.5), (0, 2, 2.5), (0, 4, 7), (2, 2, 1), (4, 6, 4)],
                      columns=['bin1_id', 'bin2_id', 'count'])
path = root / 'phased.cool'
cooler.create_cooler(str(path), bins, pixels, dtypes={'count': 'float64'})
params = parameters('map_depth', map_resolution=False)
depth = job(root / 'depth', 'map_depth.py', {'map': str(path)}, params, contig_base=mapping)
row = result_table(depth, 'depth').iloc[0]
assert row.homolog_contacts == 6.5 and row.trans_contacts == 7 and row.total_contacts == 16
assert abs(row.trans_share_nuclear - 7 / 9.5) < 1e-15
assert scope_names(names[:2], 'all_nuclear') == ['Xi', 'Xa']
assert split_parts(names) == {'autosomes': ['one-mom', 'one-dad'], 'Xi': ['Xi'], 'Xa': ['Xa']}
assert is_autosome('one-mom') and not is_autosome('Xi')
assert reference_contig('Xi', 1000, {'chrX': 1000}) == 'chrX'
clr = cooler.Cooler(str(path))
assert raw_cis_trans(clr, names[:2], separate_homologs=True) == (2.5, 0., 2.5)
cis, trans, long_cis, homologs = raw_cis_trans(clr, names, by_bin=True, separate_homologs=True)
assert cis[::2].tolist() == [3., 2., 0., 0.] and trans[::2].tolist() == [7., 0., 7., 0.]
assert not long_cis.any() and homologs[::2].tolist() == [2.5, 2.5, 4., 4.]
zero = root / 'cis.cool'
cooler.create_cooler(str(zero), bins, pixels.loc[pixels.bin1_id.eq(pixels.bin2_id)], dtypes={'count': 'float64'})
result = job(root / 'zero', 'map_depth.py', {'map': str(zero)}, params, contig_base=mapping)
assert result_table(result, 'depth').iloc[0].homolog_contacts == 0

sites = root / 'sites.bed'
sites.write_text('chrX\t1500\t1501\tanchor\n')
track = root / 'track.tsv'
p = parameters('insulation_profile', flank=1000)

def profile(chroms):
    rows = [(c, i * 1000, (i + 1) * 1000, score) for c, center in chroms.items()
            for i, score in enumerate([0, center, 0])]
    pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'log2_insulation_score']).to_csv(track, sep='\t', index=False)
    inputs = {'tracks': [{'label': 'sample', 'group': 'condition', 'path': str(track)}], 'sites': {'anchors': str(sites)}}
    return job(root / 'profile', 'site_track_profile.py', inputs, p, contig_base=mapping)

phased = profile({'Xi': 4, 'Xa': 2})
copies = result_table(phased, 'homologs').set_index('homolog')
assert copies.n_sites.to_dict() == {'Xi': 1, 'Xa': 1}
assert copies.center_minus_flank.to_dict() == {'Xi': 4., 'Xa': 2.}
assert result_table(phased, 'per_site').chrom.tolist() == ['Xi', 'Xa']
with_base = profile({'Xi': 4, 'Xa': 2, 'chrX': 5})
assert result_table(with_base, 'per_site').chrom.tolist() == ['chrX']
assert result_table(with_base, 'summary').iloc[0].center == 5
