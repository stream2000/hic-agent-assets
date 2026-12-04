"""loop_strength on the inputs a call meets. Maps spelled differently: a map that names its chromosomes chr1, chr2 and
one that names them 1, 2 in one call; the second is read under the first map's names (_hic.respell_maps: a linked
copy, its chroms and bins written again, its pixels read from its own file) and the tables are those of a call on the
same maps both named chr1, chr2; the facts and a note say which map was read so and from which file, and the map's
own file is unchanged. A map that shares no chromosome name with the first is refused, the message saying how each
names its chromosomes. The window at a bin 100 kb is not a multiple of: flank=auto (the default) is 100 kb rounded
up to a multiple of the bin (120 kb at 30 kb), on the Choices line, and gives the tables of flank=120000; a flank
that is not a multiple is refused, the message naming the two nearest multiples."""
import hashlib
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
BIN, N = 1_000, 60
rng = np.random.default_rng(5)
sites = [('chr1', 10, 22), ('chr1', 22, 35), ('chr1', 30, 47), ('chr2', 12, 30), ('chr2', 25, 41)]


def make(path, names, boost, seed, size=BIN):
    """A balanced map of Poisson counts on chromosomes `names` (two of N bins of `size`), loops boosted at `sites`."""
    r = np.random.default_rng(seed)
    bins = cooler.binnify(pd.Series({n: N * size for n in names}), size)
    bins['weight'] = r.uniform(0.5, 1.5, len(bins))
    bins.loc[N + 7, 'weight'] = np.nan
    i, j = np.triu_indices(N)
    rows = []
    for k in range(2):
        lam = 60.0 / (1 + j - i)
        for c, a, b in sites:
            if int(c[-1]) - 1 == k:
                lam = lam + boost * ((abs(i - a) <= 1) & (abs(j - b) <= 1))
        counts = r.poisson(lam)
        keep = counts > 0
        rows.append(pd.DataFrame({'bin1_id': i[keep] + k * N, 'bin2_id': j[keep] + k * N, 'count': counts[keep]}))
    cooler.create_cooler(str(path), bins, pd.concat(rows, ignore_index=True))
    return str(path)


a = make(root / 'a.cool', ['chr1', 'chr2'], 30, 1)
b = make(root / 'b.cool', ['1', '2'], 12, 2)                 # the second map without chr
b_chr = make(root / 'b_chr.cool', ['chr1', 'chr2'], 12, 2)   # the same map with chr
pd.DataFrame([(c, s * BIN, s * BIN + BIN, c, e * BIN, e * BIN + BIN) for c, s, e in sites],
             columns=['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']).to_csv(root / 'loops.bedpe', sep='\t',
                                                                                     index=False, header=False)
own = hashlib.sha256(Path(b).read_bytes()).hexdigest()
p = parameters('loop_strength', resolution=BIN, chroms=['chr1', 'chr2'], flank=3_000, min_distance=10_000,
               max_distance=40_000)
maps = lambda second, first=a: [{'label': 'A', 'path': first, 'group': 'a'}, {'label': 'B', 'path': second, 'group': 'b'}]
bare = job(root / 'bare', 'loop_strength.py', {'maps': maps(b), 'loops': str(root / 'loops.bedpe')}, p)
named = job(root / 'named', 'loop_strength.py', {'maps': maps(b_chr), 'loops': str(root / 'loops.bedpe')}, p)
for key, path in named['tables'].items():
    got, want = pd.read_csv(bare['tables'][key], sep='\t'), pd.read_csv(path, sep='\t')
    pd.testing.assert_frame_equal(got, want, check_exact=True, obj=key)
summary = pd.read_csv(bare['tables']['summary'], sep='\t')
assert set(summary['sample']) == {'A', 'B'} and summary['n_eligible'].gt(0).all(), summary
r = bare['facts']['maps_respelled']
assert list(r) == ['B'] and r['B']['read_from'] == b and r['B']['renamed'] == 2, r
assert '1, 2 (without chr)' in r['B']['names'] and 'chr1, chr2 (with chr)' in r['B']['read_as'], r
assert any(n.startswith('read under the chromosome names of the first map: B') and b in n for n in bare['notes'])
assert 'maps_respelled' not in named['facts']
assert hashlib.sha256(Path(b).read_bytes()).hexdigest() == own            # the map's own file only read
# a map with no chromosome name of the first: refused, both spellings said
other = make(root / 'other.cool', ['scaffold_1', 'scaffold_2'], 12, 3)
try:
    job(root / 'refused', 'loop_strength.py', {'maps': maps(other), 'loops': str(root / 'loops.bedpe')}, p)
    raise AssertionError('a map with other chromosomes ran')
except ValueError as e:
    said = str(e)
    assert 'map B names its chromosomes scaffold_1, scaffold_2 (without chr)' in said, said
    assert 'map A names them chr1, chr2 (with chr)' in said, said

# flank=auto at 30 kb bins: 120 kb (4 bins), the tables of flank=120000; 100000 refused with 90,000 and 120,000
S = 30_000
c30, d30 = make(root / 'c30.cool', ['chr1', 'chr2'], 30, 4, S), make(root / 'd30.cool', ['chr1', 'chr2'], 12, 5, S)
pd.DataFrame([(c, s * S, s * S + S, c, e * S, e * S + S) for c, s, e in sites],
             columns=['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']).to_csv(root / 'loops30.bedpe', sep='\t',
                                                                                     index=False, header=False)
p30 = parameters('loop_strength', resolution=S, chroms=['chr1', 'chr2'])
assert p30['flank'] == 'auto', p30['flank']
auto = job(root / 'auto', 'loop_strength.py', {'maps': maps(d30, c30), 'loops': str(root / 'loops30.bedpe')}, p30)
fixed = job(root / 'fixed', 'loop_strength.py', {'maps': maps(d30, c30), 'loops': str(root / 'loops30.bedpe')},
            dict(p30, flank=120_000))
for key, path in fixed['tables'].items():
    pd.testing.assert_frame_equal(pd.read_csv(auto['tables'][key], sep='\t'), pd.read_csv(path, sep='\t'),
                                  check_exact=True, obj=key)
choice = auto['facts']['choices']['flank']
assert auto['facts']['flank'] == fixed['facts']['flank'] == 120_000 and choice['chosen'] == {'120,000 bp': 1}, choice
assert 'flank' not in fixed['facts'].get('choices', {})
assert pd.read_csv(auto['tables']['summary'], sep='\t').n_eligible.gt(0).all()
try:
    job(root / 'refused-flank', 'loop_strength.py', {'maps': maps(d30, c30), 'loops': str(root / 'loops30.bedpe')},
        dict(p30, flank=100_000))
    raise AssertionError('flank 100000 at 30 kb ran')
except ValueError as e:
    assert 'flank (100,000) must be a multiple of the bin size (30,000): the nearest are 90,000 and 120,000' in str(e), e
# a flank that is not a whole number of bp is refused, not cut to one (the one check of every pileup measure)
try:
    job(root / 'refused-fraction', 'loop_strength.py', {'maps': maps(d30, c30), 'loops': str(root / 'loops30.bedpe')},
        dict(p30, flank=120_000.9))
    raise AssertionError('flank 120000.9 ran')
except ValueError as e:
    assert 'must be a whole number of bp' in str(e), e
# the other pileup measures read flank=auto the same way (_loops.flank_of)
for measure, recipe in (('loop_anchor_pair_contacts', 'loop_anchor_pairs.py'), ('site_pair_contacts', 'site_pairs.py')):
    q = parameters(measure, resolution=S, chroms=['chr1', 'chr2'])
    assert q['flank'] == 'auto', (measure, q['flank'])
    from _loops import flank_of                                       # noqa: E402
    said = {}
    assert flank_of(q['flank'], S, int(q['center_window']), said) == 120_000 and \
        said['choices']['flank']['chosen'] == {'120,000 bp': 1}, (measure, said)
print('ok')
