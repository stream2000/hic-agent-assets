"""anchor_set_partners: on three small three-chromosome maps (one reference, two condition maps with a planted stretch
that gains contact with the anchors), the per-window trans O/E against the chromosome pair's mean pixel under each map's
own pixels and the common ones, the change against the reference, the run that passes the null and the ruler and its
anchors, each computed by hand from the matrices; and on smooth series with no planted stretch, the block null of
_stats holds the best run where the single-window shuffle does not."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
BIN, N = 1_000, 120
CHROMS = ('chr1', 'chr2', 'chr3')
ANCHORS = {'a1': ('chr1', 5, 7), 'a2': ('chr2', 10, 12), 'a3': ('chr3', 30, 32)}
PLANT = ('chr3', 40, 50)  # bins gaining contact with a1 and a2 in the condition maps


def make(name, seed, gain, masked=()):
    rng = np.random.default_rng(seed)
    bins = cooler.binnify(pd.Series({c: N * BIN for c in CHROMS}), BIN)
    bins['weight'] = 1.0
    for b in masked:
        bins.loc[b, 'weight'] = np.nan
    lam = np.full((3 * N, 3 * N), 20.0)
    for k in range(3):
        lam[k * N:(k + 1) * N, k * N:(k + 1) * N] = 200.0
    if gain:
        rows = np.arange(2 * N + PLANT[1], 2 * N + PLANT[2])
        for a in ('a1', 'a2'):
            c, s, e = ANCHORS[a]
            cols = np.arange(CHROMS.index(c) * N + s, CHROMS.index(c) * N + e)
            lam[np.ix_(rows, cols)] *= gain
            lam[np.ix_(cols, rows)] *= gain
    counts = np.triu(rng.poisson(lam))
    i, j = np.nonzero(counts)
    px = pd.DataFrame({'bin1_id': i, 'bin2_id': j, 'count': counts[i, j]})
    uri = str(root / f'{name}.cool')
    cooler.create_cooler(uri, bins, px)
    return uri


uris = {'wt': make('wt', 1, None), 'mut_r1': make('mut_r1', 2, 4.0, masked=[2 * N + 12]),
        'mut_r2': make('mut_r2', 3, 4.0)}
maps = [{'label': k, 'path': v, 'group': 'wt' if k == 'wt' else 'mut'} for k, v in uris.items()]
pd.DataFrame([(c, s * BIN, e * BIN, n) for n, (c, s, e) in ANCHORS.items()]).to_csv(
    root / 'anchors.bed', sep='\t', index=False, header=False)
inputs = {'maps': maps, 'anchors': str(root / 'anchors.bed')}
p = parameters('anchor_set_partners', resolution=BIN, chroms='all', window_bp=2 * BIN, reference='wt',
               condition='mut')
r = job(root / 'common', 'anchor_partners.py', inputs, p)
explicit = job(root / 'explicit_common', 'anchor_partners.py', inputs, {**p, 'mask': 'common'})
for table in ('summary', 'stretches', 'stretches_by_mask', 'stretches_by_width'):
    pd.testing.assert_frame_equal(pd.read_csv(r['tables'][table], sep='\t'),
                                  pd.read_csv(explicit['tables'][table], sep='\t'))
win = pd.read_csv(r['tables']['windows'], sep='\t')
dense = {k: cooler.Cooler(v).matrix(balance=True)[:] for k, v in uris.items()}
common = np.logical_and.reduce([np.isfinite(m) for m in dense.values()])


def hand_oe(sample, chrom, b0, b1, mask):
    """Summed observed over summed (pair mean x pixels read) over the anchors on other chromosomes."""
    m = dense[sample]
    k = CHROMS.index(chrom)
    obs = expd = 0.0
    for c, s, e in ANCHORS.values():
        if c == chrom:
            continue
        q = CHROMS.index(c)
        pair = m[k * N:(k + 1) * N, q * N:(q + 1) * N]
        mu = np.nanmean(pair)
        box = m[k * N + b0:k * N + b1, q * N + s:q * N + e]
        read = (common[k * N + b0:k * N + b1, q * N + s:q * N + e] if mask else np.isfinite(box))
        obs += box[read].sum()
        expd += mu * read.sum()
    return obs / expd


def close(got, want, what):
    assert np.isclose(got, want, rtol=1e-9), (what, got, want)


row = lambda t, s, c, st, mk='common': t[(t['sample'] == s) & (t.chrom == c) & (t.start == st) & (t['mask'] == mk)].iloc[0]
for s in uris:
    for c, b0 in (('chr3', 12), ('chr3', 2), ('chr1', 20)):
        close(row(win, s, c, b0 * BIN).trans_oe, hand_oe(s, c, b0, b0 + 2, True), (s, c, b0, 'common'))
        close(row(win, s, c, b0 * BIN, 'each').trans_oe, hand_oe(s, c, b0, b0 + 2, False), (s, c, b0, 'each'))
# the common mask: the window holding the masked bin reads half its pixels in every map; each map's own: only there
assert row(win, 'wt', 'chr3', 12 * BIN).masked_share == 0.5 and row(win, 'wt', 'chr3', 12 * BIN, 'each').masked_share == 0
assert row(win, 'mut_r1', 'chr3', 12 * BIN, 'each').masked_share == 0.5
assert row(win, 'wt', 'chr3', 14 * BIN).masked_share == 0
assert row(win, 'wt', 'chr1', 4 * BIN).role == 'anchor' and row(win, 'wt', 'chr1', 4 * BIN).anchor == 'a1'
# changes: log2 of each condition map over the reference, the smallest
ch = pd.read_csv(r['tables']['changes'], sep='\t')
c12 = ch[(ch.chrom == 'chr3') & (ch.start == 12 * BIN)].iloc[0]
want = min(np.log2(hand_oe(s, 'chr3', 12, 14, True) / hand_oe('wt', 'chr3', 12, 14, True)) for s in ('mut_r1', 'mut_r2'))
close(c12.min_log2fc, want, 'min_log2fc')
assert set(ch.chrom + ':' + ch.start.astype(str)).isdisjoint({'chr1:4000', 'chr1:6000', 'chr2:10000', 'chr3:30000'})
# the planted stretch is the top run and passes the shuffles
st = pd.read_csv(r['tables']['stretches'], sep='\t')
top = st.iloc[0]
assert top.chrom == 'chr3' and top.start <= PLANT[1] * BIN and top.end >= PLANT[2] * BIN, top.to_dict()
assert top['mask'] == 'common' and bool(top.above_null) and top.score > top.null_block_95 >= 0
assert bool(top.above_ruler) and top.single_map_gain > top.ruler >= top.ruler_local and top.single_map_gain >= top.score and top.block_windows >= 1
assert not st.iloc[1:].above_null.any(), st
# its anchors: a1 and a2 gain (planted), a3 lies on the run's own chromosome and is not read
sa = pd.read_csv(r['tables']['stretch_anchors'], sep='\t')
sa = sa[(sa['mask'] == 'common') & (sa.stretch == top.stretch)]
assert set(sa.anchor) == {'a1', 'a2', 'a3'} and sa[sa.anchor == 'a3'].oe.isna().all()
assert int(top.n_anchors_gaining) == 2
od = r['facts']['on_these_data']
assert od[0].startswith('Runs above the null and the ruler, over 6 widths x masks') and 'chr3:' in od[0] and 'With one reference map' in od[0], od[0]
assert 'Above the null and the ruler: chr3:' in od[1] and 'blocks of' in od[1], od[1]
assert 'mask=each' in od[2], od[2]
bm = pd.read_csv(r['tables']['stretches_by_mask'], sep='\t')
assert set(bm['mask']) == {'each', 'common'}
# one condition, no comparison: windows and summary only
r3 = job(root / 'one', 'anchor_partners.py', {**inputs, 'maps': maps[1:]}, {**p, 'reference': None, 'condition': None})
assert set(r3['tables']) == {'windows', 'summary'} and 'on_these_data' not in r3['facts']
sm = pd.read_csv(r3['tables']['summary'], sep='\t').set_index('sample')
assert sm.loc['mut_r2', 'top_window'].startswith('chr3:4'), sm
# the block null on smooth series with no planted stretch: neighbouring values move together, so runs are long; the
# single-value shuffle breaks them and lets the best run pass, the block null of the correlation length does not
from _stats import best_run, block_shuffle_max_run, correlation_length
rng = np.random.default_rng(5)
series = []
for _ in range(5):
    x = np.zeros(300)
    for i in range(1, 300):
        x[i] = 0.9 * x[i - 1] + rng.normal(0, 0.1)
    series.append(x)
L = correlation_length(series)
observed = max(best_run(x) for x in series)
assert L > 3, L
assert observed > block_shuffle_max_run(series, 1)['cut'], 'single shuffle should let the smooth run pass'
assert observed <= block_shuffle_max_run(series, L)['cut'] * 1.5, (observed, block_shuffle_max_run(series, L))
# span_sums: every placement of n windows with no gap inside, |sum|, pooled over the pairs
import anchor_partners as ap
got = np.sort(ap.span_sums([[np.array([1.0, -2.0, np.nan, 3.0, 1.0, 1.0])], [np.array([0.5, 0.5])]], 2))
assert np.allclose(got, [1.0, 1.0, 2.0, 4.0]), got
# the rulers on two maps a condition (synthetic, the planted stretch chr3 bins 40-50):
# A true gain in both condition maps passes it; B one reference map short at the stretch (no gain) makes a gain against
# the reference mean that the reference maps' own disagreement there exceeds; C a gain large in one condition map and
# small in the other fails it (the smaller gain is below what the two condition maps differ by there)
def plant_rows(name, kind, by_maps):
    ms = [{'label': k, 'path': make(f'{name}_{k}', seed, g), 'group': k.split('_')[0]} for k, (seed, g) in by_maps.items()]
    rr = job(root / name, 'anchor_partners.py', {'maps': ms, 'anchors': str(root / 'anchors.bed')},
             parameters('anchor_set_partners', resolution=BIN, chroms='all', window_bp=2 * BIN, reference='wt',
                        condition='mut'))
    bw = pd.read_csv(rr['tables']['stretches_by_width'], sep='\t')
    on = bw[(bw.chrom == PLANT[0]) & (bw.start < PLANT[2] * BIN) & (bw.end > PLANT[1] * BIN)]
    ok = on.above_null.astype(bool) & on.above_ruler.eq(True)
    return rr, bw, on, ok


rA, bwA, onA, okA = plant_rows('A', 'gain', {'wt_r1': (11, None), 'wt_r2': (12, None), 'mut_r1': (13, 4.0), 'mut_r2': (14, 4.0)})
assert sorted(set(bwA.window_bp)) == [1000, 2000, 4000] and set(bwA['mask']) == {'each', 'common'}, bwA
assert okA.all() and len(okA) == 6, onA          # every width x mask: the run passes both
assert rA['facts']['on_these_data'][0].count(' at 6 of 6 ') == 1, rA['facts']['on_these_data'][0]
assert onA.above_ruler_max.eq(True).all() and (onA.ruler == np.fmax(onA.ruler_local, onA.ruler_span_95)).all()
assert (onA.ruler_span_95 <= onA.ruler_max).all()
rB, bwB, onB, okB = plant_rows('B', 'replicate', {'wt_r1': (21, None), 'wt_r2': (22, 0.4), 'mut_r1': (23, None), 'mut_r2': (24, None)})
assert len(onB) and onB.score.max() > 0 and not okB.any(), onB   # a run against the reference mean, not past the ruler
assert (onB.ruler_local > onB.single_map_gain).all(), onB
rC, bwC, onC, okC = plant_rows('C', 'uneven', {'wt_r1': (31, None), 'wt_r2': (32, None), 'mut_r1': (33, 4.0), 'mut_r2': (34, 1.3)})
assert len(onC) and not okC.any(), onC
# one block length a call, in bp: the windows of each width carry it in their own size
L = rA['facts']['correlation_length_bp']
assert all(bwA[bwA.window_bp == W].block_windows.eq(max(1, int(round(L / W)))).all() for W in (1000, 2000, 4000)), bwA
# integrated_correlation_length: 1 for independent values, (1 + phi) / (1 - phi) for an autoregression of phi
from _stats import integrated_correlation_length
assert abs(integrated_correlation_length([rng.normal(size=20000)]) - 1) < 0.1
ar = np.zeros(200000)
for i in range(1, len(ar)):
    ar[i] = 0.6 * ar[i - 1] + rng.normal()
assert abs(integrated_correlation_length([ar]) - 4.0) < 0.4, integrated_correlation_length([ar])
print('anchor_set_partners: per-window trans O/E, common mask, change and runs match the hand computation')
