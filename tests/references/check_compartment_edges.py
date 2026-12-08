"""compartment_edge_proximity: edges are the junctions of adjacent classified bins of opposite class (none across an
unclassified gap); a point at a junction is at an edge, a point inside a bin is not; near_bp widens the window; the
switch reading reads the bins touching a point; a headerless BED of labels (an unclassified bin marked NA) and a signed
E1 table give the same edges; the rotated null keeps the count of edges; Fisher of set against set as scipy gives it;
objects with no classified junction in their window are left out; a set nested in another is set against the rest of
it. All by hand on a toy track."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from _fixture import job, parameters

root = Path(sys.argv[1])
W = 1000
# chr1: A A A B B B . B A A (bin 6 unclassified: the B|B across it is no edge, nor any junction across it)
signs = [1, 1, 1, -1, -1, -1, np.nan, -1, 1, 1]
rows = [('chr1', i * W, (i + 1) * W, s) for i, s in enumerate(signs)]
e1 = pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'E1'])
e1.to_csv(root / 'e1.tsv', sep='\t', index=False)
lab = e1.assign(label=[('Strong A' if s > 0 else 'Weak B') if s == s else 'NA' for s in e1.E1])
lab[['chrom', 'start', 'end', 'label']].to_csv(root / 'labels.bed', sep='\t', index=False, header=False)
# the condition: bin 8 turns B
cond = e1.copy()
cond.loc[8, 'E1'] = -1.0
cond.to_csv(root / 'cond.tsv', sep='\t', index=False)
pts = pd.DataFrame([('chr1', 3000, 3001),     # junction A|B: edge
                    ('chr1', 1500, 1501),     # inside an A bin: no edge
                    ('chr1', 8000, 8001),     # junction B|A: edge, and bin 8 switches
                    ('chr1', 6500, 6501)])    # inside the unclassified bin: left out
pts.to_csv(root / 'a.bed', sep='\t', index=False, header=False)
pd.DataFrame([('chr1', 500, 501), ('chr1', 4500, 4501)]).to_csv(root / 'b.bed', sep='\t', index=False, header=False)

p = parameters('compartment_edge_proximity', null_draws=50)
objects = {'a': str(root / 'a.bed'), 'b': str(root / 'b.bed')}
r = job(root / 'e1', 'compartment_edges.py', {'track': str(root / 'e1.tsv'), 'condition_track': str(root / 'cond.tsv'),
                                              'objects': objects}, p)
o = pd.read_csv(r['tables']['objects'], sep='\t')
a = o[o.set == 'a'].set_index('start')
assert list(a.read) == [True, True, True, False], a
assert a.loc[3000, 'at_edge'] == 1 and a.loc[1500, 'at_edge'] == 0 and a.loc[8000, 'at_edge'] == 1, a
assert a.loc[1500, 'distance_bp'] == 1500 and a.loc[3000, 'distance_bp'] == 0, a
assert a.loc[8000, 'at_switch'] == 1 and a.loc[3000, 'at_switch'] == 0, a
assert r['facts']['edges'] == 2 and r['facts']['junctions'] == 7, r['facts']   # 0-1..4-5 and 7-8, 8-9
s = pd.read_csv(r['tables']['sets'], sep='\t').set_index('set')
assert s.loc['a', 'objects_left_out'] == 1 and s.loc['a', 'at_edge'] == 2 and s.loc['a', 'objects_read'] == 3, s
assert s.loc['b', 'at_edge'] == 0, s
pairs = pd.read_csv(r['tables']['pairs'], sep='\t')
edge = pairs[pairs.reading == 'edge'].iloc[0]
odds, pv = fisher_exact([[2, 1], [0, 2]])
assert np.isclose(edge.p_fisher, pv) and (np.isinf(edge.odds_ratio) and np.isinf(odds)), edge
assert edge.comparison == 'a vs b', edge

# all objects of the kind as one set: a nested in it is read against the rest of it (the objects of b)
pd.concat([pts, pd.read_csv(root / 'b.bed', sep='\t', header=None)]).to_csv(root / 'all.bed', sep='\t', index=False,
                                                                           header=False)
rn = job(root / 'nest', 'compartment_edges.py', {'track': str(root / 'e1.tsv'),
                                                 'objects': {**objects, 'all': str(root / 'all.bed')}}, p)
pn = pd.read_csv(rn['tables']['pairs'], sep='\t').set_index('comparison')
row = pn.loc['a vs the rest of all']
assert (row.set_a, row.set_b, row.at_a, row.read_a, row.at_b, row.read_b) == ('a', 'all', 2, 3, 0, 2), row
assert np.isclose(row.p_fisher, pv), row

# labels give the same edges; near_bp 1500 brings the point inside bin 1 to the edge at 3000, 600 does not
r2 = job(root / 'lab', 'compartment_edges.py', {'track': str(root / 'labels.bed'), 'objects': objects},
         {**p, 'near_bp': 1500})
o2 = pd.read_csv(r2['tables']['objects'], sep='\t')
a2 = o2[o2.set == 'a'].set_index('start')
assert r2['facts']['edges'] == 2 and a2.loc[1500, 'at_edge'] == 1, a2
assert 'at_switch' not in o2.columns
r3 = job(root / 'near', 'compartment_edges.py', {'track': str(root / 'labels.bed'), 'objects': objects},
         {**p, 'near_bp': 600})
a3 = pd.read_csv(r3['tables']['objects'], sep='\t').query('set == "a"').set_index('start')
assert a3.loc[1500, 'at_edge'] == 0 and a3.loc[6500, 'read'] and a3.loc[6500, 'at_edge'] == 0, a3  # 6500 +- 600 touches bin 5
print('ok')
