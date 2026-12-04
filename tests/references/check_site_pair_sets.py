"""site_pair_contacts on oriented site sets in one call: the genome read from a UCSC .2bit gives the sequence and the
motif strands a FASTA gives (_motifs.TwoBit, N and soft-masked blocks included, against a .2bit written here by the
UCSC layout); several site sets combined in the call (shared: present in every set; any: merged); within and across
domains beside every pair (by_relation.tsv: any is the summary, within and across split the eligible pairs and each
is its pairs' summed observed over summed expected); the pairs read by neighbour rank (by_rank.tsv), each with the
chromosome-block interval of center_oe computed here by hand (_stats.block_weights, seed 0), and the reach sentence;
several sets each read on its own (site_sets_combine each): every set's tables are in sets/<name>/ as a call on it
alone gives them, the shared set (here set half's sites) holds the call's tables whatever the order of the sets,
by_site_set(_rank).tsv hold every set's rows (no set main), and the first line of the Result gives each map's reach at
every set. The main reading, center_oe_over_shifted_control,
by hand: the pairs' and their shifted copies' centre 3 x 3 balanced observed and expected (the cooler balanced matrix,
cooltools expected_cis) summed over those complete in every map, O/E of the pairs over O/E of the copies (the copies'
positions are coolpup.py 1.1.0's draws, _loops.shifted_controls); coolpup.py 1.1.0's own enrichment over the same
shifted controls (the reading the call printed before, pooled pixel by pixel) is printed beside it, not asserted.
With main_set the named set holds the tables and only the shared one is read beside it, whatever order the sets are
given in; the default (shared) reads the shared sites alone and its note gives each set's pairs, counted against a
count made here over every two sites, after min_sites_per_bin clusters them (four sites in two bins 20 kb apart: one
pair), none with partners; a set without a reading on some map gives no order of the maps across the sets. Motif class (motif_class auto): with genome the convergent pairs, those of the
motifs planted here (upstream +, downstream -; a site without a motif in no class); without strands every pair, as
motif_class all; with strands and no convergent pair an empty result with the pairs in range and of each class; with
partners every pair. A motif site belongs to the site it lies in only: two overlapping sites [100, 140) and
[130, 180) with one motif at [150, 169) give the second its strand and the first none. The cis expected of the calls (_loops.cis_expected:
cooltools 0.7.0 expected_cis with its chunk sums done on arrays, _loops._diagsum_symm) equals cooltools' own chunk sums
bit for bit, chunk by chunk, on arm regions, a region on part of a chromosome, bins without a weight and no weight;
its O/E windows (_loops.oe_stack, cut on arrays) equal cooltools.pileup's own byte for byte."""
import struct
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters
from _stats import block_weights

BEDPE_COLS = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']

root = Path(sys.argv[1])
BIN, N, FLANK = 1_000, 80, 3_000
CHROMS = ['chr1', 'chr2', 'chr3', 'chr4']
rng = np.random.default_rng(11)

# ---------------------------------------------------------------- the genome: a FASTA and the same as a .2bit
MOTIF = 'TGGCCACCAGGGGGCGCTA'                       # the CTCF consensus (JASPAR MA0139.1), + strand
comp = str.maketrans('ACGTacgtNn', 'TGCAtgcaNn')
seqs = {}
site_bins = {c: list(range(8, N - 8, 7)) for c in CHROMS}      # 10 sites a chromosome, 7 kb apart
for k, c in enumerate(CHROMS):
    s = list(rng.choice(list('ACGT'), N * BIN))
    for n, b in enumerate(site_bins[c]):
        m = MOTIF if (n + k) % 2 == 0 else MOTIF.translate(comp)[::-1]
        at = b * BIN + 490
        s[at:at + len(m)] = list(m)
    s[100:160] = ['N'] * 60                                   # an N block
    s[300:900] = [x.lower() for x in s[300:900]]             # a soft-masked block
    seqs[c] = ''.join(s)
with open(root / 'genome.fa', 'w') as fh:
    for c, s in seqs.items():
        fh.write(f'>{c}\n' + '\n'.join(s[i:i + 60] for i in range(0, len(s), 60)) + '\n')


def runs(flags):
    """(starts, sizes) of the runs of True."""
    d = np.diff(np.r_[0, flags.astype(int), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return starts, ends - starts


def two_bit(path, seqs):
    """The UCSC .2bit layout: header, index, then per sequence its size, N blocks, mask blocks and packed bases."""
    code = {'T': 0, 'C': 1, 'A': 2, 'G': 3}
    names = list(seqs)
    header = struct.pack('<IIII', 0x1A412743, 0, len(names), 0)
    index_len = sum(1 + len(n) + 4 for n in names)
    records, offset = [], 16 + index_len
    for n in names:
        s = seqs[n]
        arr = np.array(list(s))
        ns, nl = runs(np.char.upper(arr) == 'N')
        ms, ml = runs(np.char.islower(arr))
        bases = [code.get(x.upper(), 0) for x in s]
        bases += [0] * (-len(bases) % 4)
        packed = bytes((bases[i] << 6) | (bases[i + 1] << 4) | (bases[i + 2] << 2) | bases[i + 3]
                       for i in range(0, len(bases), 4))
        rec = (struct.pack('<II', len(s), len(ns)) + struct.pack(f'<{len(ns)}I', *ns) + struct.pack(f'<{len(nl)}I', *nl)
               + struct.pack('<I', len(ms)) + struct.pack(f'<{len(ms)}I', *ms) + struct.pack(f'<{len(ml)}I', *ml)
               + struct.pack('<I', 0) + packed)
        records.append((n, offset, rec))
        offset += len(rec)
    with open(path, 'wb') as fh:
        fh.write(header)
        for n, off, _ in records:
            fh.write(bytes([len(n)]) + n.encode() + struct.pack('<I', off))
        for _, _, rec in records:
            fh.write(rec)


two_bit(root / 'genome.2bit', seqs)
from _motifs import open_genome                    # noqa: E402  (recipes on the path through _fixture)
tb = open_genome(root / 'genome.2bit')
assert sorted(tb.keys()) == CHROMS
for c, s in seqs.items():
    assert len(tb[c]) == len(s) and tb[c][0:len(s)] == s, c
    for a in rng.integers(0, len(s) - 50, 40):
        assert tb[c][int(a):int(a) + 37] == s[int(a):int(a) + 37], (c, a)

# ---------------------------------------------------------------- the maps: contacts boosted between the sites
def make(path, boost, seed):
    r = np.random.default_rng(seed)
    bins = cooler.binnify(pd.Series({c: N * BIN for c in CHROMS}), BIN)
    bins['weight'] = r.uniform(0.7, 1.3, len(bins))
    at = {CHROMS.index(c) * N + b for c in CHROMS for b in site_bins[c]}
    px = []
    for i in range(len(bins)):
        for j in range(i, min(len(bins), (i // N + 1) * N)):
            lam = 200 / (1 + j - i)
            if i in at and j in at:
                lam *= boost / (1 + (j - i) / 20_000 * BIN)      # the boost fades with distance
            px.append((i, j, int(r.poisson(lam))))
    px = pd.DataFrame(px, columns=['bin1_id', 'bin2_id', 'count'])
    cooler.create_cooler(str(path), bins, px[px['count'] > 0])
    return str(path)


maps = [{'label': 'A', 'path': make(root / 'a.cool', 4.0, 1), 'group': 'a'},
        {'label': 'B', 'path': make(root / 'b.cool', 2.0, 2), 'group': 'b'}]

# two site sets: set one holds every site, set two all but the last of each chromosome and one site of its own
one = pd.DataFrame([(c, b * BIN + 400, b * BIN + 600) for c in CHROMS for b in site_bins[c]], columns=['chrom', 'start', 'end'])
two = pd.concat([one.groupby('chrom').head(9), pd.DataFrame([('chr1', 4_400, 4_600)], columns=one.columns)])
one.to_csv(root / 'one.bed', sep='\t', header=False, index=False)
two.to_csv(root / 'two.bed', sep='\t', header=False, index=False)
# domains: chr1-chr4 each split at 40 kb
dom = pd.DataFrame([(c, s, s + 40_000) for c in CHROMS for s in (0, 40_000)], columns=['chrom', 'start', 'end'])
dom.to_csv(root / 'domains.bed', sep='\t', header=False, index=False)

base = dict(resolution=BIN, flank=FLANK, min_distance=5_000, max_distance=40_000, shift_controls=2, min_shift=10_000,
            max_shift=20_000, distance_classes=0)
fa = job(root / 'fa', 'site_pairs.py', {'maps': maps, 'site_sets': {'one': str(root / 'one.bed'), 'two': str(root / 'two.bed')},
                                        'genome': str(root / 'genome.fa'), 'domains': str(root / 'domains.bed')},
         parameters('site_pair_contacts', **base, site_sets_combine='shared', neighbour_ranks=3,
         motif_class='all'))
tb2 = job(root / 'tb', 'site_pairs.py', {'maps': maps, 'site_sets': {'one': str(root / 'one.bed'), 'two': str(root / 'two.bed')},
                                         'genome': str(root / 'genome.2bit'), 'domains': str(root / 'domains.bed')},
          parameters('site_pair_contacts', **base, site_sets_combine='shared', neighbour_ranks=3,
         motif_class='all'))
pf, pt = (pd.read_csv(r['tables']['pairs'], sep='\t') for r in (fa, tb2))
assert pf.equals(pt), 'the .2bit and the FASTA give other strands'
assert (pf.strand1.isin(['+', '-'])).mean() > 0.8, pf.strand1.value_counts()
for k in ('summary', 'by_rank', 'by_relation'):
    assert pd.read_csv(fa['tables'][k], sep='\t').equals(pd.read_csv(tb2['tables'][k], sep='\t')), k

# shared: the sites of both sets (9 a chromosome); any: every site of either (10 a chromosome and one more)
assert fa['facts']['site_sets']['n_sites'] == 36 and fa['facts']['n_sites'] == 36, fa['facts']['site_sets']


def n_pairs(frame, lo=5_000, hi=40_000):
    """Every two sites of a chromosome whose midpoints lie lo..hi apart, counted pair by pair."""
    mids = [(r.chrom, (r.start + r.end) // 2) for r in frame.itertuples()]
    return sum(1 for a in range(len(mids)) for b in range(a + 1, len(mids))
               if mids[a][0] == mids[b][0] and lo <= abs(mids[a][1] - mids[b][1]) <= hi)


assert fa['facts']['site_sets']['pairs_by_set'] == {'one': n_pairs(one), 'two': n_pairs(two)}, fa['facts']['site_sets']
anyc = job(root / 'any', 'site_pairs.py', {'maps': maps, 'site_sets': {'one': str(root / 'one.bed'), 'two': str(root / 'two.bed')}},
           parameters('site_pair_contacts', **base, site_sets_combine='any'))
assert anyc['facts']['site_sets']['n_sites'] == 41, anyc['facts']['site_sets']

# by_relation: any is the summary; within and across split the eligible pairs; each is its pairs' sum over sum
summ = pd.read_csv(fa['tables']['summary'], sep='\t').set_index('sample')
rel = pd.read_csv(fa['tables']['by_relation'], sep='\t')
vals = pd.read_csv(fa['tables']['values'], sep='\t').merge(pf[['feature_id', 'rank', 'domain_relation']], on='feature_id')
for label in ('A', 'B'):
    r = rel[rel['sample'] == label].set_index('domain_relation')
    assert np.isclose(r.loc['any', 'center_oe'], summ.loc[label, 'center_oe'], rtol=1e-12)
    assert np.isclose(r.loc['any', 'center_oe_over_shifted_control'], summ.loc[label, 'center_oe_over_shifted_control'],
                      rtol=1e-12)
    assert r.loc['within', 'n_pairs'] + r.loc['across', 'n_pairs'] == r.loc['any', 'n_pairs'] == summ.loc[label, 'n_eligible']
    v = vals[(vals['sample'] == label) & vals.center_oe.notna()]
    for what in ('within', 'across'):
        x = v[v.domain_relation == what]
        assert len(x) == r.loc[what, 'n_pairs'] > 0, what
        assert np.isclose(r.loc[what, 'center_oe'], x.center_obs.sum() / x.center_exp.sum(), rtol=1e-12), what

# a boundary table: each domain runs from one boundary bin through the next (both included), so the pair anchored in
# the two boundary bins of a domain (a TAD corner) is within it; pairs with a site past the last boundary are none
bins = pd.DataFrame([(c, b * BIN, (b + 1) * BIN, b in (8, 29, 50)) for c in CHROMS for b in range(N)],
                    columns=['chrom', 'start', 'end', 'is_boundary'])
bins.to_csv(root / 'boundaries.tsv', sep='\t', index=False)
bd = job(root / 'bd', 'site_pairs.py', {'maps': maps, 'sites': str(root / 'one.bed'), 'domains': str(root / 'boundaries.tsv')},
         parameters('site_pair_contacts', **base))
pb = pd.read_csv(bd['tables']['pairs'], sep='\t')
b_of = lambda x: (x // BIN)
want = {}
for r in pb.itertuples():
    a, b = b_of((r.start1 + r.end1) // 2), b_of((r.start2 + r.end2) // 2)
    dom = lambda x: {d for d, (lo, hi) in enumerate(((8, 29), (29, 50))) if lo <= x <= hi}
    want[r.feature_id] = ('within' if dom(a) & dom(b) else 'across' if dom(a) and dom(b) else 'none')
assert dict(zip(pb.feature_id, pb.domain_relation)) == want, pb
corner = pb[(pb.start1 == 8 * BIN + 400) & (pb.start2 == 29 * BIN + 400)]
assert (corner.domain_relation == 'within').all() and len(corner) == 4, corner
assert set(pd.read_csv(bd['tables']['by_relation'], sep='\t').domain_relation) == {'any', 'within', 'across', 'none'}
assert bd['facts']['domains']['kind'] == 'boundaries', bd['facts']['domains']

# by_rank: ranks 1..3 and 4+; each rank's center_oe and its block interval by hand
rk = pd.read_csv(fa['tables']['by_rank'], sep='\t', dtype={'neighbour_rank': str})
assert set(rk.neighbour_rank) == {'all', '1', '2', '3', '4+'}, rk.neighbour_rank.unique()
for label in ('A', 'B'):
    v = vals[(vals['sample'] == label) & vals.center_oe.notna()]
    for rank, x in (('1', v[v['rank'] == 1]), ('2', v[v['rank'] == 2]), ('4+', v[v['rank'] >= 4])):
        row = rk[(rk['sample'] == label) & (rk.neighbour_rank == rank)].iloc[0]
        assert row.n_pairs == len(x) and np.isclose(row.center_oe, x.center_obs.sum() / x.center_exp.sum(), rtol=1e-12)
        per = x.groupby('chrom1')[['center_obs', 'center_exp']].sum().reindex(CHROMS).fillna(0).to_numpy()
        held = ~(per == 0).all(axis=1)
        w = block_weights(int(held.sum()))
        stat = (w @ per[held])[:, 0] / (w @ per[held])[:, 1]
        lo, hi = np.quantile(stat[np.isfinite(stat)], [0.025, 0.975])
        assert np.isclose(row.center_oe_block_low, lo, rtol=1e-9) and np.isclose(row.center_oe_block_high, hi, rtol=1e-9), (label, rank)
reach = [x for x in fa['facts']['on_these_data'] if 'neighbour ranks' in x]
assert len(reach) == 1 and reach[0].startswith('center_oe_over_shifted_control lies above 1'), fa['facts']['on_these_data']
assert fa['facts']['neighbour_ranks']['pairs_by_rank']['1'] == int((pf['rank'] == 1).sum())
assert "track_peaks' sites" in reach[0], reach[0]
# with neighbour ranks the distance classes stay in by_distance.tsv and their line is left out of the Result
fr = job(root / 'fr', 'site_pairs.py', {'maps': maps, 'site_sets': {'one': str(root / 'one.bed'), 'two': str(root / 'two.bed')},
                                        'genome': str(root / 'genome.2bit')},
         parameters('site_pair_contacts', **dict(base, distance_classes=2), site_sets_combine='shared', neighbour_ranks=3,
         motif_class='all'))
assert 'by_distance' in fr['tables'] and not any('distance class' in x for x in fr['facts']['on_these_data']), fr['facts']
fd = job(root / 'fd', 'site_pairs.py', {'maps': maps, 'site_sets': {'one': str(root / 'one.bed'), 'two': str(root / 'two.bed')},
                                        'genome': str(root / 'genome.2bit')},
         parameters('site_pair_contacts', **dict(base, distance_classes=2), site_sets_combine='shared', motif_class='all'))
assert any('distance class' in x for x in fd['facts'].get('on_these_data', [])), fd['facts']     # without ranks it is said

# neighbour_ranks with partners is refused (a pair of two sets has no rank)
try:
    job(root / 'refused', 'site_pairs.py', {'maps': maps, 'sites': str(root / 'one.bed'), 'partners': str(root / 'two.bed')},
        parameters('site_pair_contacts', **base, neighbour_ranks=2))
    raise AssertionError('neighbour_ranks with partners ran')
except ValueError as e:
    assert 'no rank' in str(e), e
# each: every set read on its own pairs, side by side; set half holds every other site of set one
one.groupby('chrom').nth(slice(None, None, 2)).to_csv(root / 'half.bed', sep='\t', header=False, index=False)
from site_pairs import reach_of, reach_text                         # noqa: E402
ranks = dict(base, neighbour_ranks=3)
alone = {n: job(root / f'alone-{n}', 'site_pairs.py', {'maps': maps, 'sites': str(root / f'{n}.bed')},
                parameters('site_pair_contacts', **ranks)) for n in ('one', 'half')}
ea = job(root / 'each', 'site_pairs.py', {'maps': maps, 'site_sets': {'one': str(root / 'one.bed'), 'half': str(root / 'half.bed')}},
         parameters('site_pair_contacts', **ranks, site_sets_combine='each'))
sets_dir = Path(ea['tables']['summary']).parent / 'sets'


def same(path, alone_path):
    """A set's table read in a sets call is the table of a call on that set alone (the summary names the set)."""
    got = pd.read_csv(path, sep='\t')
    return got.drop(columns=['site_set'], errors='ignore').equals(pd.read_csv(alone_path, sep='\t'))


half = pd.read_csv(root / 'half.bed', sep='\t', header=None, names=['chrom', 'start', 'end'])
for k in ('summary', 'by_rank', 'values', 'pairs'):
    assert same(ea['tables'][k], alone['half']['tables'][k]), k       # the shared sites are set half's
    for n in ('one', 'half'):
        assert same(sets_dir / n / Path(ea['tables'][k]).name, alone[n]['tables'][k]), (n, k)
bs = pd.read_csv(ea['tables']['by_site_set'], sep='\t')
assert list(bs.columns[:2]) == ['site_set', 'site_set_role'] and list(dict.fromkeys(bs.site_set)) == ['one', 'half', 'shared'], bs
assert dict(bs.groupby('site_set').site_set_role.first()) == {'one': 'set', 'half': 'set', 'shared': 'shared'}, bs
assert dict(bs.groupby('site_set').n_sites.first()) == {'one': 40, 'half': 20, 'shared': 20}, bs
by_set = ea['facts']['site_sets']['by_set']
assert {n: v['n_pairs'] for n, v in by_set.items()} == {'one': n_pairs(one), 'half': n_pairs(half), 'shared': n_pairs(half)}, by_set
assert ea['facts']['n_pairs'] == by_set['shared']['n_pairs'] and ea['facts']['site_sets']['combine'] == 'each'
bsr = pd.read_csv(ea['tables']['by_site_set_rank'], sep='\t', dtype={'neighbour_rank': str})
want = {}
for n, src in (('one', 'one'), ('half', 'half'), ('shared', 'half')):
    r = pd.read_csv(alone[src]['tables']['by_rank'], sep='\t', dtype={'neighbour_rank': str})
    got = bsr[bsr.site_set == n].drop(columns=['site_set', 'site_set_role']).reset_index(drop=True)
    assert np.allclose(got.center_oe, r.center_oe, equal_nan=True) and list(got.neighbour_rank) == list(r.neighbour_rank), n
    for label, rows in r[r.neighbour_rank != 'all'].groupby('sample'):
        want.setdefault(label, []).append(reach_text(reach_of(rows, 3, 'center_oe_over_shifted_control')))
line = ea['facts']['on_these_data'][0]
for label, r in want.items():
    assert f'{label} {" / ".join(r)}' in line, (want, line)
assert '(one / half / shared;' in line, line
assert not any(' at neighbour ranks ' in x for x in ea['facts']['on_these_data'][1:]), ea['facts']['on_these_data']
# the order of the sets does not move the call's tables (the shared set's)
ea2 = job(root / 'each-swapped', 'site_pairs.py', {'maps': maps, 'site_sets': {'half': str(root / 'half.bed'), 'one': str(root / 'one.bed')}},
          parameters('site_pair_contacts', **ranks, site_sets_combine='each'))
for k in ('summary', 'by_rank', 'values', 'pairs'):
    assert pd.read_csv(ea['tables'][k], sep='\t').equals(pd.read_csv(ea2['tables'][k], sep='\t')), k
order = lambda path: pd.read_csv(path, sep='\t').sort_values(['site_set', 'sample']).reset_index(drop=True)
assert order(ea['tables']['by_site_set']).equals(order(ea2['tables']['by_site_set']))
# without neighbour ranks: each map's main reading at every set
er = job(root / 'each-r', 'site_pairs.py', {'maps': maps, 'site_sets': {'one': str(root / 'one.bed'), 'half': str(root / 'half.bed')}},
         parameters('site_pair_contacts', **base, site_sets_combine='each'))
line = er['facts']['on_these_data'][0]
s1 = pd.read_csv(alone['one']['tables']['summary'], sep='\t').set_index('sample')
assert '(one / half / shared;' in line and f"A {s1.loc['A', 'center_oe_over_shifted_control']:.3f} / " in line, line
# one set with each: that set, as a call on it alone
e1 = job(root / 'each-one', 'site_pairs.py', {'maps': maps, 'site_sets': {'one': str(root / 'one.bed')}},
         parameters('site_pair_contacts', **base, site_sets_combine='each'))
plain = job(root / 'one-plain', 'site_pairs.py', {'maps': maps, 'sites': str(root / 'one.bed')}, parameters('site_pair_contacts', **base))
assert pd.read_csv(e1['tables']['summary'], sep='\t').equals(pd.read_csv(plain['tables']['summary'], sep='\t'))

# the main reading by hand: the pairs' and the copies' centre O/E, each summed over those complete in every map
from _loops import BEDPE, shifted_controls                           # noqa: E402
import cooltools                                                     # noqa: E402
half_w = FLANK // BIN
pa = pd.read_csv(alone['one']['tables']['pairs'], sep='\t')
copies, owner = shifted_controls(pa[BEDPE], 2, 10_000, 20_000, 0)


def centre_sums(frame, clr, ex):
    """Per window: (complete, O, E) of the centre 3 x 3 (the window, +-flank, inside the chromosome; every pixel
    finite)."""
    out = []
    mats = {c: clr.matrix(balance=True).fetch(c) for c in CHROMS}
    for r in frame.itertuples():
        b1, b2 = (r.start1 + r.end1) // 2 // BIN, (r.start2 + r.end2) // 2 // BIN
        inside = b1 - half_w >= 0 and b2 + half_w < N and b1 + half_w < N and b2 - half_w >= 0
        if not inside:
            out.append((False, 0.0, 0.0))
            continue
        o = mats[r.chrom1][b1 - 1:b1 + 2, b2 - 1:b2 + 2]
        e = np.array([[ex.get((r.chrom1, abs((b2 + x) - (b1 + y))), np.nan) for x in (-1, 0, 1)] for y in (-1, 0, 1)])
        ok = bool(np.isfinite(o).all() and np.isfinite(e).all())
        out.append((ok, float(o.sum()) if ok else 0.0, float(e.sum()) if ok else 0.0))
    return np.array(out, dtype=float)


got = {}
for m in maps:
    clr = cooler.Cooler(m['path'])
    ex = cooltools.expected_cis(clr, ignore_diags=2, smooth=False, aggregate_smoothed=False)
    ex = ex.set_index(['region1', 'dist'])['balanced.avg'].to_dict()
    got[m['label']] = (centre_sums(pa, clr, ex), centre_sums(copies, clr, ex))
pk = np.logical_and.reduce([g[0][:, 0] > 0 for g in got.values()])
ck = np.logical_and.reduce([g[1][:, 0] > 0 for g in got.values()])
s_one = pd.read_csv(alone['one']['tables']['summary'], sep='\t').set_index('sample')
for label, (pp, cc) in got.items():
    want = (pp[pk, 1].sum() / pp[pk, 2].sum()) / (cc[ck, 1].sum() / cc[ck, 2].sum())
    assert s_one.loc[label, 'n_eligible'] == pk.sum() and s_one.loc[label, 'n_control_eligible'] == ck.sum(), label
    assert np.isclose(s_one.loc[label, 'center_oe_over_shifted_control'], want, rtol=1e-9), (label, want)
# coolpup.py 1.1.0's own enrichment over the same shifted controls (pooled pixel by pixel; the reading the call printed
# before this one), beside the main reading: not a reading of the page any more
from coolpuppy import coolpup                                        # noqa: E402
from coolpuppy.lib.puputils import get_enrichment                    # noqa: E402
for m in maps:
    pup = coolpup.pileup(cooler.Cooler(m['path']), one, features_format='bed', flank=FLANK, nshifts=2, minshift=10_000,
                         maxshift=20_000, mindist=5_000, maxdist=40_000, local=False, nproc=1, seed=0)
    amap = np.asarray(pup.loc[pup['group'] == 'all', 'data'].iloc[0], float)
    print(m['label'], 'coolpup.py enrichment over shifted control (old pooled reading)', round(get_enrichment(amap, 3), 6),
          'center_oe_over_shifted_control', round(s_one.loc[m['label'], 'center_oe_over_shifted_control'], 6))

# the default (shared) reads the shared sites only (set half's: every site of it is in set one) and notes each set's
# own pairs, counted
two_sets = {'one': str(root / 'one.bed'), 'half': str(root / 'half.bed')}
au = job(root / 'default', 'site_pairs.py', {'maps': maps, 'site_sets': two_sets}, parameters('site_pair_contacts', **base))
for k in ('summary', 'values', 'pairs'):
    assert same(au['tables'][k], alone['half']['tables'][k]), k
assert 'by_site_set' not in au['tables'] and au['facts']['site_sets']['combine'] == 'shared', au['facts']['site_sets']
want = {n: len(pd.read_csv(alone[n]['tables']['pairs'], sep='\t')) for n in ('one', 'half')}
assert au['facts']['site_sets']['pairs_by_set'] == want, (au['facts']['site_sets'], want)
assert 'site_sets_combine' not in au['facts'].get('choices', {}), au['facts']['choices']
# a set's own pairs are counted on its sites clustered as a read clusters them (min_sites_per_bin): two bins of two
# sites 20 kb apart are one pair, not the four pairs of their sites; with partners the cross pairs are not counted
from site_pairs import set_pairs, sets_reach, sets_reading           # noqa: E402
(root / 'four.bed').write_text('chr1\t100\t120\nchr1\t200\t220\nchr1\t20100\t20120\nchr1\t20200\t20220\n')
q = parameters('site_pair_contacts', **dict(base, min_sites_per_bin=2))
src = cooler.Cooler(maps[0]['path'])
assert set_pairs({'four': str(root / 'four.bed')}, None, src, ['chr1'], q, 10_000, 30_000)[0] == {'four': 1}
assert set_pairs({'four': str(root / 'four.bed')}, None, src, ['chr1'], dict(q, min_sites_per_bin=1), 10_000,
                 30_000)[0] == {'four': 4}
crossed = set_pairs({'four': str(root / 'four.bed')}, 'partners.bed', src, ['chr1'], q, 10_000, 30_000)
assert crossed[0] is None and 'counted when read' in crossed[1], crossed
# a set without a reading on some map: the maps' order across the sets is not given
rows = pd.DataFrame([dict(site_set=k, sample=x, site_bin_share=.2, center_oe=v)
                     for k, vals in (('A', [1., 2.]), ('B', [np.nan, np.nan])) for x, v in zip('XY', vals)])
line = sets_reading(rows, ['A', 'B'], False, 'B')
assert 'order cannot be compared across the sets (B without a reading on every map)' in line, line
assert 'one order' not in line and 'not the same' not in line, line
# the same with neighbour ranks: a set with no pair on the maps (its O/E missing at every rank) has no reach to order
rows = pd.DataFrame([dict(site_set=k, sample=x, neighbour_rank=r, center_oe=v, center_oe_block_low=v)
                     for k, v in (('A', 1.5), ('B', np.nan)) for x in 'XY' for r in ('1', 'all')])
line = sets_reach(rows, ['A', 'B'], 1, False, 'B')
assert 'order of reach cannot be compared across the sets (B without a reading on every map)' in line, line
assert 'X 1 / no reading' in line and 'moves by' not in line and 'one order' not in line, line
# with main_set: the named set holds the tables, only the shared one beside it, in either order of the sets
ms = [job(root / f'main-{i}', 'site_pairs.py', {'maps': maps, 'site_sets': sets},
          parameters('site_pair_contacts', **base, main_set='one'))
      for i, sets in enumerate((two_sets, dict(reversed(list(two_sets.items())))))]
for k in ('summary', 'values', 'pairs', 'by_site_set'):
    assert pd.read_csv(ms[0]['tables'][k], sep='\t').equals(pd.read_csv(ms[1]['tables'][k], sep='\t')), k
assert same(ms[0]['tables']['summary'], alone['one']['tables']['summary'])
mb = pd.read_csv(ms[0]['tables']['by_site_set'], sep='\t')
assert list(dict.fromkeys(mb.site_set)) == ['one', 'shared'] and set(mb.site_set_role) == {'main', 'shared'}, mb
assert ms[0]['facts']['site_sets']['main_set'] == 'one'
for bad, said in ((dict(main_set='three'), 'none of the site sets'),
                  (dict(site_sets_combine='each', main_set='one'), 'no set is the main one'),
                  (dict(site_sets_combine='sets_and_shared'), 'site_sets_combine is one of')):
    try:
        job(root / 'refused-main', 'site_pairs.py', {'maps': maps, 'site_sets': two_sets},
            parameters('site_pair_contacts', **base, **bad))
        raise AssertionError(f'{bad} ran')
    except ValueError as e:
        assert said in str(e), e

# motif_class auto with genome: the convergent pairs of the planted motifs (site n of chromosome k on + when n + k is
# even), on set two's sites narrowed to 40 bp around them (the random sequence of a 200 bp site can hold a motif
# site of its own); the extra site (chr1, 4.4 kb) holds no motif, so its pairs have no class
narrow = two.assign(start=two.start + 80, end=two.start + 120)
narrow.to_csv(root / 'narrow.bed', sep='\t', header=False, index=False)
strand_of = {(c, b * BIN + 480): '+' if (n + k) % 2 == 0 else '-' for k, c in enumerate(CHROMS)
             for n, b in enumerate(site_bins[c])}
ordered = sorted(((r.chrom, r.start, r.end) for r in narrow.itertuples()), key=lambda x: (x[0], x[1]))
conv, classes = set(), {}
for a in range(len(ordered)):
    for b in range(a + 1, len(ordered)):
        (c1, s1_, e1_), (c2, s2_, e2_) = ordered[a], ordered[b]
        if c1 != c2 or not 5_000 <= (s2_ + e2_) // 2 - (s1_ + e1_) // 2 <= 40_000:
            continue
        x, y = strand_of.get((c1, s1_), ''), strand_of.get((c2, s2_), '')
        cls = {('+', '-'): 'convergent', ('-', '+'): 'divergent', ('+', '+'): 'tandem_forward',
               ('-', '-'): 'tandem_reverse'}.get((x, y), 'no strand')
        classes[cls] = classes.get(cls, 0) + 1
        if cls == 'convergent':
            conv.add((c1, s1_, e1_, c2, s2_, e2_))
oa = job(root / 'orient-auto', 'site_pairs.py', {'maps': maps, 'sites': str(root / 'narrow.bed'), 'genome': str(root / 'genome.2bit')},
         parameters('site_pair_contacts', **base))
po = pd.read_csv(oa['tables']['pairs'], sep='\t')
assert set(map(tuple, po[BEDPE_COLS].itertuples(index=False))) == conv and classes.get('no strand'), (len(po), len(conv))
assert oa['facts']['motif_class'] == 'convergent' and oa['facts']['motif_class_rule'] == 'oriented'
assert oa['facts']['pairs_by_motif_class'] == classes, (oa['facts']['pairs_by_motif_class'], classes)
assert oa['facts']['sites_oriented'] == {'n': 36, 'of': 37}, oa['facts']['sites_oriented']
assert oa['facts']['choices']['motif_class']['chosen'] == {'convergent': 1}, oa['facts']['choices']
# without strands: every pair, as motif_class all
on = job(root / 'orient-none', 'site_pairs.py', {'maps': maps, 'sites': str(root / 'two.bed')}, parameters('site_pair_contacts', **base))
explicit = job(root / 'orient-all', 'site_pairs.py', {'maps': maps, 'sites': str(root / 'two.bed')},
               parameters('site_pair_contacts', **base, motif_class='all'))
for k in ('summary', 'values', 'pairs'):
    assert pd.read_csv(on['tables'][k], sep='\t').equals(pd.read_csv(explicit['tables'][k], sep='\t')), k
assert on['facts']['choices']['motif_class']['chosen'] == {'all': 1} and on['facts']['motif_class_rule'] == 'no strands'
# strands and no convergent pair (every site on +): an empty result with the pairs in range and of each class
one.assign(strand='+').to_csv(root / 'plus.tsv', sep='\t', index=False)
oe_ = job(root / 'orient-empty', 'site_pairs.py', {'maps': maps, 'sites': str(root / 'plus.tsv')},
          parameters('site_pair_contacts', **base, strand_column='strand'))
se = pd.read_csv(oe_['tables']['summary'], sep='\t')
assert (se.n_pairs == 0).all() and se.center_oe_over_shifted_control.isna().all(), se
assert oe_['facts']['n_pairs_in_range'] == n_pairs(one) and oe_['facts']['pairs_by_motif_class'] == {'tandem_forward': n_pairs(one)}
assert oe_['facts']['motif_class'] == 'convergent' and oe_['facts']['n_pairs'] == 0, oe_['facts']
# partners: two sets paired across are not cut by orientation
from _sites import cross_pairs_of, motif_strands                    # noqa: E402
pa_ = job(root / 'orient-partners', 'site_pairs.py', {'maps': maps, 'sites': str(root / 'one.bed'), 'partners': str(root / 'half.bed'),
                                                       'genome': str(root / 'genome.2bit')}, parameters('site_pair_contacts', **base))
assert pa_['facts']['motif_class'] == 'all' and pa_['facts']['motif_class_rule'] == 'partners', pa_['facts']
assert pa_['facts']['n_pairs_in_range'] == len(cross_pairs_of(one, half, 5_000, 40_000))
# a motif site belongs to the site it lies in: [100, 140) and [130, 180) overlap, the one motif lies at [150, 169)
small = ''.join(np.random.default_rng(5).choice(list('ACGT'), 400))
small = small[:150] + MOTIF + small[150 + len(MOTIF):]
(root / 'small.fa').write_text('>chrS\n' + small + '\n')
(root / 'small.fa.fai').write_text(f'chrS\t{len(small)}\t6\t{len(small)}\t{len(small) + 1}\n')
over = pd.DataFrame([('chrS', 100, 140), ('chrS', 130, 180)], columns=['chrom', 'start', 'end'])
strands, scan = motif_strands(over, root / 'small.fa', Path(__file__).resolve().parents[2] / 'recipes' / 'motifs' / 'MA0139.1.meme', 1e-4)
assert scan['n_motif_sites'] == 1 and list(strands) == ['', '+'], (list(strands), scan)

# _loops._diagsum_symm against cooltools 0.7.0's own, chunk by chunk (spans of 997 pixels), exactly
assert cooltools.__version__ == '0.7.0', cooltools.__version__     # another version runs its own: no comparison
import cooltools.api.expected as cx                                  # noqa: E402
from _loops import _diagsum_symm, cis_expected                       # noqa: E402

src = cooler.Cooler(maps[0]['path'])
bins = src.bins()[:]
bins.loc[bins.index % 9 == 4, 'weight'] = np.nan                     # bins without a weight
cooler.create_cooler(str(root / 'gaps.cool'), bins, src.pixels()[:])
clr = cooler.Cooler(str(root / 'gaps.cool'))
regions = pd.DataFrame([('chr1', 0, 37_000, 'chr1_p'), ('chr1', 37_000, N * BIN, 'chr1_q'), ('chr2', 0, N * BIN, 'chr2'),
                        ('chr3', 20_000, 61_500, 'chr3_mid')], columns=['chrom', 'start', 'end', 'name'])
spans = [(lo, min(lo + 997, len(clr.pixels()))) for lo in range(0, len(clr.pixels()), 997)]
fields, mine = ['count', 'balanced'], 0
for weight in ('weight', None):
    transforms = {'balanced': lambda p: p['count'] * p['weight1'] * p['weight2']} if weight else {}
    fs = fields if weight else ['count']
    for span in spans:
        a = cx._diagsum_symm(clr, fs, transforms, weight, regions.to_numpy(), span)
        b = _diagsum_symm(clr, fs, transforms, weight, regions.to_numpy(), span)
        assert a.keys() == b.keys(), (span, a.keys(), b.keys())
        for k in a:
            pd.testing.assert_frame_equal(a[k], b[k], check_exact=True)
            mine += len(b[k])
assert mine > 500 and len(spans) > 5, (mine, len(spans))
plain = cooltools.expected_cis(clr, view_df=regions, clr_weight_name='weight', ignore_diags=0, smooth=False,
                               aggregate_smoothed=False, intra_only=True, chunksize=10_000_000)
got = cis_expected(clr, regions, 'weight')
assert cx._diagsum_symm.__module__ == 'cooltools.api.expected'      # cooltools' own put back after the call
keep = got['balanced.avg'].notna()
pd.testing.assert_frame_equal(got[keep], plain[keep], check_exact=True)

# _loops.oe_stack (windows cut on arrays, _loops._pileup) against cooltools.pileup's own, byte for byte: windows near
# the diagonal (below min_diag), past a chromosome's or a region's end, in no region of the view (chr4), at bins
# without a weight, two flanks
from _loops import aliased, oe_stack                                  # noqa: E402

view_a, expected_a = aliased(regions, got)
w = [(c, i, j) for c in ('chr1', 'chr2', 'chr3', 'chr4') for i in range(0, N, 3) for j in (i, i + 1, i + 2, i + 7, i + 30)
     if j < N]
frame = pd.DataFrame([(c, i * BIN, i * BIN + BIN, c, j * BIN, j * BIN + BIN) for c, i, j in w],
                     columns=['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2'])
for flank in (2_000, 5_000):
    mine = oe_stack(clr, frame, view_a, expected_a, flank, 2, 'weight', 'balanced.avg')
    tool = np.asarray(cooltools.pileup(clr, frame, view_df=view_a, expected_df=expected_a, flank=flank, min_diag=2,
                                       clr_weight_name='weight', expected_value_col='balanced.avg', nproc=1), dtype=float)
    assert mine.shape == tool.shape and mine.tobytes() == tool.tobytes(), flank
    assert np.isfinite(mine).any() and np.isnan(mine).all(axis=(1, 2)).any() and (np.isnan(mine).any(axis=(1, 2)) & np.isfinite(mine).any(axis=(1, 2))).any()
import cooltools.api.snipping as cs                                   # noqa: E402
assert cs._pileup.__module__ == 'cooltools.api.snipping'              # cooltools' own put back after the call
print('ok')
