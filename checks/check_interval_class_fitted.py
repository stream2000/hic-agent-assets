"""interval_class_contacts on classes fitted on trans contacts (a subcompartment_states bins table: class and fit per
bin): the trans readings leave out the chromosome pairs the fit read (odd x even autosomes), where a class contacts
itself by construction. A class whose within-class contacts are raised only on odd x even pairs reads enriched in
trans from BED files of the same intervals, and not from the fitted table."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
BIN, N = 1_000, 30
CHROMS = ('chr1', 'chr2', 'chr3', 'chr4')
rng = np.random.default_rng(7)
bins = cooler.binnify(pd.Series({c: N * BIN for c in CHROMS}), BIN)
bins['weight'] = 1.0
chrom = np.repeat(np.arange(len(CHROMS)), N)
pos = np.tile(np.arange(N), len(CHROMS))
in_class = (pos % 6) < 3                     # the class: three bins of every six on every chromosome; the rest none
odd = chrom % 2 == 0                         # chr1, chr3


def lam(i, j):
    if chrom[i] == chrom[j]:
        return 200 / (1 + abs(pos[i] - pos[j]))
    planted = in_class[i] and in_class[j] and odd[i] != odd[j]     # only on the pairs the fit read
    return 20 * (3.0 if planted else 1.0)


px = pd.DataFrame([(i, j, int(rng.poisson(lam(i, j)))) for i in range(len(bins)) for j in range(i, len(bins))],
                  columns=['bin1_id', 'bin2_id', 'count'])
uri = str(root / 'map.cool')
cooler.create_cooler(uri, bins, px[px['count'] > 0])
starts = pos * BIN
table = pd.DataFrame({'chrom': np.array(CHROMS)[chrom], 'start': starts, 'end': starts + BIN,
                      'class': np.where(in_class, 'C1', None), 'fit': np.where(odd, 'odd', 'even')})
table.to_csv(root / 'bins.tsv', sep='\t', index=False)
table.loc[table['class'].eq('C1'), ['chrom', 'start', 'end']].to_csv(root / 'C1.bed', sep='\t', index=False, header=False)
p = parameters('interval_class_contacts', resolution=BIN, chroms='all', view='chrom', null_draws=0, by='chromosome_pair')


def trans(name, classes):
    r = job(root / name, 'interval_class_contacts.py', {'map': uri, 'classes': classes}, p)
    e = pd.read_csv(r['tables']['enrichment'], sep='\t').set_index(['contact', 'class_name'])
    return float(e.loc[('trans', 'C1'), 'enrichment']), r


beds, _ = trans('beds', {'C1': str(root / 'C1.bed')})
fitted, r = trans('fitted', {'subcompartments': str(root / 'bins.tsv')})
assert beds > 1.5 and abs(fitted - 1) < 0.2, (beds, fitted)
pairs = pd.read_csv(r['tables']['chromosome_pairs'], sep='\t')
read = {tuple(sorted(x)) for x in pairs[['chrom1', 'chrom2']].itertuples(index=False, name=None)}
assert read == {('chr1', 'chr3'), ('chr2', 'chr4')}, read
assert r['facts']['trans_pairs_left_out']['n'] == 4, r['facts']
print('ok')
