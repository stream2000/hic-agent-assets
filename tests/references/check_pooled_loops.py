"""reference_loops pool full_depth and equal_depth (caller dots, the default): each condition's maps summed into one
map, balanced again as its members were, and called; with equal_depth every condition first drawn to the cis contacts
of the shallowest. Both loop measures default to dots at the finest layer of at least 10 kb and ask for the GPU with
caller hiccups only, which refuses a layer other than 5 kb before pooling.

Three balanced maps of chr17 (2 Mb, 10 kb bins; Poisson counts on a power-law decay, planted dots): WT1 and WT2 (the
WT condition, three dots in both; WT2 at 0.7 of WT1's depth) and KO1 (the KO condition, 0.6 of WT1's depth, two
dots shared with WT and one its own). References:
- full_depth: the WT pooled map holds the pixel sums of WT1 and WT2 (cooler.merge_coolers), its weights those of
  cooler.balance_cooler on that sum with the members' stored settings; the KO condition of one map is that map, not
  drawn; each condition's calls are cooltools 0.7.0 dots on its map (cooltools expected_cis, ignore_diags of the
  weight) with loop_calls' settings; the set is their union, samples 'WT (pooled)' and 'KO1', selected_on the members;
  no draw anywhere;
- equal_depth: the WT members drawn by the share KO cis / WT cis (the target), KO1 not drawn; the drawn contacts within
  five binomial standard deviations of the target; the WT pooled map holds exactly the drawn contacts, balanced as
  above; its calls cooltools dots on it; selected_on '<member>~<share>'."""
import sys
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd
import yaml
from _fixture import job, parameters
from _loops import BEDPE, CALL_DEFAULTS

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
SET = Path(__file__).resolve().parents[2]
DATA = SET / 'tests' / 'data' / 'pooled_loops'
B, L = 10_000, 2_000_000
BALANCE = dict(cis_only=True, ignore_diags=2, mad_max=0, min_nnz=0)
WT_DOTS = [(40, 70), (100, 130), (150, 185)]
KO_DOTS = [(40, 70), (100, 130), (60, 110)]


def make(path, scale, dots, seed):
    """A balanced chr17 map: Poisson counts at scale * 400 / (d + 1), eight times that at the dots."""
    bins = cooler.binnify(pd.Series({'chr17': L}), B)
    i, j = np.triu_indices(len(bins))
    rate = scale * 400.0 / (j - i + 1)
    for a, b in dots:
        rate = np.where((i == a) & (j == b), rate * 8, rate)
    counts = np.random.default_rng(seed).poisson(rate)
    keep = counts > 0
    cooler.create_cooler(str(path), bins, pd.DataFrame({'bin1_id': i[keep], 'bin2_id': j[keep], 'count': counts[keep]}))
    clr = cooler.Cooler(str(path))
    cooler.balance_cooler(clr, store=True, **BALANCE)
    return str(path)


def dots(uri):
    """cooltools dots on one map as loop_calls calls it (the reference: the library called directly)."""
    clr = cooler.Cooler(uri)
    view = cooltools.lib.make_cooler_view(clr)
    expected = cooltools.expected_cis(clr, view_df=view, clr_weight_name='weight', ignore_diags=2, smooth=False,
                                      aggregate_smoothed=False, nproc=1)
    d = cooltools.dots(clr, expected=expected, expected_value_col='balanced.avg', clr_weight_name='weight', view_df=view,
                       max_loci_separation=CALL_DEFAULTS['max_loci_separation'],
                       max_nans_tolerated=CALL_DEFAULTS['max_nans_tolerated'],
                       n_lambda_bins=CALL_DEFAULTS['n_lambda_bins'], lambda_bin_fdr=CALL_DEFAULTS['lambda_bin_fdr'],
                       clustering_radius=CALL_DEFAULTS['clustering_radius'], nproc=1)
    return {tuple(r) for r in d[BEDPE].astype(str).to_numpy()}


def coords(frame):
    return {tuple(r) for r in frame[BEDPE].astype(str).to_numpy()}


def same_weights(uri, members_sum_of=None):
    """The map's weights against cooler.balance_cooler on its own counts with the members' settings."""
    got = cooler.Cooler(uri).bins()[:]['weight'].to_numpy()
    ref_path = root / f'rebalanced-{abs(hash(uri))}.cool'
    cooler.fileops.cp(uri, str(ref_path))
    clr = cooler.Cooler(str(ref_path))
    want, _ = cooler.balance_cooler(clr, store=False, **BALANCE)
    ok = np.isfinite(want)
    assert (np.isfinite(got) == ok).all(), uri
    dev = np.max(np.abs(got[ok] / want[ok] - 1))
    assert dev < 1e-4, (uri, dev)
    return dev


wt1 = make(root / 'wt1.cool', 1.0, WT_DOTS, 1)
wt2 = make(root / 'wt2.cool', 0.7, WT_DOTS, 2)
ko1 = make(root / 'ko1.cool', 0.6, KO_DOTS, 3)
total = {k: int(cooler.Cooler(u).info['sum']) for k, u in (('WT1', wt1), ('WT2', wt2), ('KO1', ko1))}
maps = [{'label': 'WT1', 'path': str(DATA / 'wt1.cool'), 'group': 'WT'},
        {'label': 'WT2', 'path': str(DATA / 'wt2.cool'), 'group': 'WT'},
        {'label': 'KO1', 'path': str(DATA / 'ko1.cool'), 'group': 'KO'}]
for m in maps:          # the archived maps are these
    a, b = cooler.Cooler(m['path']), cooler.Cooler(str(root / Path(m['path']).name))
    assert a.pixels()[:].equals(b.pixels()[:]) and a.bins()[:].equals(b.bins()[:]), m['label']
p = parameters('reference_loops', resolution=B)
assert p['pool'] == 'full_depth' and p['set'] == 'union' and p['caller'] == 'dots', p
# the default caller is dots at the finest layer of at least 10 kb, in both measures; the GPU is asked for by
# caller hiccups only, which reads the 5 kb raw counts of a cooler and refuses another layer before pooling
for name in ('reference_loops', 'loop_calls'):
    spec = yaml.safe_load((SET / 'measures' / f'{name}.yaml').read_text())
    assert spec['parameters']['caller']['default'] == 'dots' and spec['parameters']['resolution']['finest'] == {'min': 10_000}
    assert all(w['caller'] == 'hiccups' for w in spec['cost']['gpu']['when']), spec['cost']
try:
    job(root / 'hiccups-layer', 'reference_loops.py', {'maps': maps}, dict(p, caller='hiccups'))
    raise AssertionError('caller hiccups ran on a layer other than 5 kb')
except ValueError as e:
    assert 'give resolution=5000' in str(e), e

# full depth
res = job(root / 'full', 'reference_loops.py', {'maps': maps}, p)
cond = res['facts']['conditions']
wt, ko = cond['WT'], cond['KO']
assert wt['members'] == ['WT1', 'WT2'] and wt['pooled'] and not ko['pooled'] and ko['map'] == 'KO1', cond
assert wt['cis_contacts'] == total['WT1'] + total['WT2'] and ko['cis_contacts'] == total['KO1'], cond
assert not any(k.startswith('draw') for r in cond.values() for k in r), cond
merged = root / 'merged.cool'
cooler.merge_coolers(str(merged), [str(DATA / 'wt1.cool'), str(DATA / 'wt2.cool')], mergebuf=10**6)
pooled = cooler.Cooler(wt['map'])
assert pooled.pixels()[:][['bin1_id', 'bin2_id', 'count']].equals(cooler.Cooler(str(merged)).pixels()[:]), 'pixels'
dev_full = same_weights(wt['map'])
want_wt, want_ko = dots(wt['map']), dots(str(DATA / 'ko1.cool'))
loops = pd.read_csv(res['tables']['loops'], sep='\t', keep_default_na=False)
by_caller = {c: coords(loops.loc[loops.samples.str.split(',').map(lambda s: c in s)]) for c in ('WT (pooled)', 'KO1')}
# the union's rows are seeds: a call of one condition taken by the other's seed is written at the seed's coordinates,
# so compare the calls of each condition through n_sets and the per-condition count
assert wt['n_loops'] == len(want_wt) and ko['n_loops'] == len(want_ko), (wt['n_loops'], len(want_wt), ko['n_loops'])
assert wt['call']['n_called'] == len(want_wt), wt['call']
planted = lambda ds: {('chr17', str(a * B), str(a * B + B), 'chr17', str(b * B), str(b * B + B)) for a, b in ds}
assert planted(WT_DOTS) <= want_wt and planted(KO_DOTS) <= want_ko, (want_wt, want_ko)
assert by_caller['WT (pooled)'] <= want_wt and by_caller['KO1'] <= want_ko | want_wt, by_caller
only = loops.loc[loops.samples.eq('WT (pooled)')]
assert len(only) and only.selected_on.eq('WT1;WT2').all(), only
assert loops.loc[loops.samples.eq('KO1')].selected_on.eq('KO1').all()
both = loops.loc[loops.samples.eq('WT (pooled),KO1') | loops.samples.eq('KO1,WT (pooled)')]
assert both.selected_on.isin(['WT1;WT2;KO1', 'KO1;WT1;WT2']).all() and len(both) >= 2, both
assert '~' not in ''.join(loops.selected_on)
print('full depth: WT pooled', wt['cis_contacts'], 'cis;', wt['n_loops'], 'calls; KO1', ko['n_loops'], 'calls;',
      len(loops), 'in the union; weights within', f'{dev_full:.1e}')

# equal depth
res = job(root / 'equal', 'reference_loops.py', {'maps': maps}, dict(p, pool='equal_depth'))
cond = res['facts']['conditions']
wt, ko = cond['WT'], cond['KO']
share = total['KO1'] / (total['WT1'] + total['WT2'])
assert abs(wt['draw_share_target'] - share) < 1e-6 and ko['draw_share_target'] == 1, cond
n = wt['cis_contacts']
assert abs(wt['cis_contacts_drawn'] - share * n) < 5 * np.sqrt(n * share * (1 - share)), wt
assert ko['cis_contacts_drawn'] == total['KO1'] and ko['map'] == 'KO1' and not ko['pooled'], ko
assert int(cooler.Cooler(wt['map']).info['sum']) == wt['cis_contacts_drawn'], wt
dev_equal = same_weights(wt['map'])
want_wt = dots(wt['map'])
assert wt['n_loops'] == len(want_wt), (wt['n_loops'], len(want_wt))
loops = pd.read_csv(res['tables']['loops'], sep='\t', keep_default_na=False)
token = f'{round(share, 6):g}'
only = loops.loc[loops.samples.eq('WT (pooled)')]
assert only.selected_on.eq(f'WT1~{token};WT2~{token}').all(), (only, token)
lines = res['facts']['condition_lines']
assert f'drawn to {token} of them' in lines['WT'] and 'not drawn (the shallowest condition' in lines['KO'], lines
print('equal depth: WT drawn to', token, f'(actual {wt["draw_share_actual"]:g});', wt['n_loops'], 'calls;',
      len(loops), 'in the union; weights within', f'{dev_equal:.1e}')
