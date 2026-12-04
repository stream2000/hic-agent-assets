"""loop_calls pool full_depth and equal_depth (caller dots, the default), and reference_loops on the calls: each
condition's maps summed into one map, balanced again as its members were, and called, one job per condition (hicrun
binds the condition's maps; with equal_depth it passes the deeper conditions the shallowest's cis contacts, draw_cis);
reference_loops unites the conditions' calls. Both loop measures default to dots at the finest layer of at least 10 kb
and ask for the GPU with caller hiccups only; reference_loops reads calls only (made by loop_calls when not given) and
is light; a layer the caller cannot call is refused before a map is pooled (dots: 4-28 kb; hiccups on a cooler: 5 kb);
dots clusters within at least one bin.

Three balanced maps of chr17 (2 Mb, 10 kb bins; Poisson counts on a power-law decay, planted dots): WT1 and WT2 (the
WT condition, three dots in both; WT2 at 0.7 of WT1's depth) and KO1 (the KO condition, 0.6 of WT1's depth, two
dots shared with WT and one its own). References:
- full_depth: the WT pooled map holds the pixel sums of WT1 and WT2 (cooler.merge_coolers), its weights those of
  cooler.balance_cooler on that sum with the members' stored settings; the KO condition of one map is that map, not
  drawn; each condition's calls are cooltools 0.7.0 dots on its map (cooltools expected_cis, ignore_diags of the
  weight) with loop_calls' settings; the set is their union, samples 'WT (pooled)' and 'KO', selected_on the members;
  no draw anywhere;
- equal_depth: the WT members drawn by the share KO cis / WT cis (the target), KO1 not drawn (its job is its
  full_depth job); the drawn contacts within five binomial standard deviations of the target; the WT pooled map holds
  exactly the drawn contacts, balanced as above; its calls cooltools dots on it; selected_on '<member>~<share>';
- a 25 kb map: cooltools dots with clustering_radius 25 kb (one bin);
- two layers (hicrun hands loop_calls each layer's calls as layers): the 10 kb calls of WT1 and the 25 kb calls of
  the 25 kb map united by hand: every 10 kb call is kept; a 25 kb call is kept unless both ends of both its anchors lie
  within 35 kb (10 + 25 kb, the sum of the anchor widths) of a 10 kb call's, which then names both layers."""
import sys
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd
import yaml
from _fixture import job, parameters
from _loops import BEDPE

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
SET = Path(__file__).resolve().parents[2]
DATA = SET / 'tests' / 'data' / 'pooled_loops'
B, L = 10_000, 2_000_000
BALANCE = dict(cis_only=True, ignore_diags=2, mad_max=0, min_nnz=0)
WT_DOTS = [(40, 70), (100, 130), (150, 185)]
KO_DOTS = [(40, 70), (100, 130), (60, 110)]
P = {k: v for k, v in parameters('loop_calls', resolution=B).items() if k != 'pool'}   # hicrun keys no pool


def make(path, scale, dots, seed, size=B):
    """A balanced chr17 map: Poisson counts at scale * 400 / (d + 1), eight times that at the dots."""
    bins = cooler.binnify(pd.Series({'chr17': L}), size)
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


def dots(uri, radius=P['clustering_radius']):
    """cooltools dots on one map as loop_calls calls it (the reference: the library called directly)."""
    clr = cooler.Cooler(uri)
    view = cooltools.lib.make_cooler_view(clr)
    expected = cooltools.expected_cis(clr, view_df=view, clr_weight_name='weight', ignore_diags=2, smooth=False,
                                      aggregate_smoothed=False, nproc=1)
    d = cooltools.dots(clr, expected=expected, expected_value_col='balanced.avg', clr_weight_name='weight', view_df=view,
                       max_loci_separation=P['max_loci_separation'], max_nans_tolerated=P['max_nans_tolerated'],
                       n_lambda_bins=P['n_lambda_bins'], lambda_bin_fdr=P['lambda_bin_fdr'], clustering_radius=radius,
                       nproc=1)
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
def condition(name, members, params=P):
    """loop_calls of one condition's pooled map, as hicrun runs it: (result, loops table)."""
    res = job(root / name, 'loop_calls.py', {'maps': members}, params)
    return res, pd.read_csv(res['tables']['loops'], sep='\t', keep_default_na=False)


def refused(name, inputs, params, words):
    try:
        job(root / name, 'loop_calls.py', inputs, params)
    except ValueError as e:
        assert words in str(e) and 'loop list' in str(e), e
        assert not (root / name / 'out' / 'pooled.cool').exists(), 'pooled before the refusal'
        return
    raise AssertionError(f'{name}: not refused')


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
WT, KO = maps[:2], maps[2:]

# the definitions: dots at the finest layer of at least 10 kb by default; the GPU and the .hic with caller hiccups only;
# loop_calls pools per condition (pool none by default); reference_loops reads calls, made by loop_calls with pool,
# caller and resolution when not given, as a light job
spec = {n: yaml.safe_load((SET / 'measures' / f'{n}.yaml').read_text()) for n in ('loop_calls', 'reference_loops')}
for s in spec.values():
    assert s['parameters']['caller']['default'] == 'dots' and s['parameters']['resolution']['finest'] == {'min': 10_000}
assert all(w['caller'] == 'hiccups' for w in spec['loop_calls']['cost']['gpu']['when']), spec['loop_calls']['cost']
assert spec['loop_calls']['pooled_by'] == 'pool' and spec['loop_calls']['parameters']['pool']['default'] == 'none'
assert spec['loop_calls']['inputs_when'] == {'hic': {'caller': 'hiccups'}}
made = spec['reference_loops']['made_by']['calls']
assert made == {'measure': 'loop_calls', 'params': ['pool', 'caller', 'resolution', 'dots_resolutions', 'chroms']}, made
layers = spec['loop_calls']['made_by']['layers']      # dots at 10 and 25 kb, each layer its own loop_calls call
assert layers == {'measure': 'loop_calls', 'when': {'caller': 'dots'}, 'each': {'resolution': 'dots_resolutions'},
                  'params': 'all'}, layers
assert spec['loop_calls']['parameters']['dots_resolutions']['default'] == [10_000, 25_000]
assert set(spec['reference_loops']['inputs']) == {'calls', 'domains'} and 'gpu' not in spec['reference_loops']['cost']
assert spec['reference_loops']['parameters']['pool']['choices'] == ['full_depth', 'equal_depth']
for k in made['params']:     # the parameters handed on take loop_calls' values
    assert set(spec['reference_loops']['parameters'][k].get('choices') or []) <= \
        set(spec['loop_calls']['parameters'][k].get('choices') or []), k

# a layer the caller cannot call is refused before anything is pooled or computed, naming the ways out
coarse = make(root / 'coarse.cool', 1.0, [], 4, size=50_000)
refused('dots-50kb', {'maps': [{'label': 'C', 'path': coarse, 'group': 'C'}] * 2}, P, 'caller dots calls maps of 4-28 kb')
refused('dots-50kb-one', {'map': coarse}, P, 'caller dots calls maps of 4-28 kb')
refused('hiccups-10kb', {'maps': WT}, dict(P, caller='hiccups'), 'give resolution=5000')

# full depth
res, wt_loops = condition('full-WT', WT)
pool = res['facts']['pool']
assert pool['members'] == ['WT1', 'WT2'] and pool['pooled'] and pool['selected_on'] == 'WT1;WT2', pool
assert pool['cis_contacts'] == total['WT1'] + total['WT2'] and not any(k.startswith('draw') for k in pool), pool
merged = root / 'merged.cool'
cooler.merge_coolers(str(merged), [str(DATA / 'wt1.cool'), str(DATA / 'wt2.cool')], mergebuf=10**6)
pooled = cooler.Cooler(pool['map'])
assert pooled.pixels()[:][['bin1_id', 'bin2_id', 'count']].equals(cooler.Cooler(str(merged)).pixels()[:]), 'pixels'
dev_full = same_weights(pool['map'])
ko_res, ko_loops = condition('full-KO', KO)
assert not ko_res['facts']['pool']['pooled'] and ko_res['facts']['pool']['map'] == KO[0]['path'], ko_res['facts']['pool']
want_wt, want_ko = dots(pool['map']), dots(KO[0]['path'])
assert coords(wt_loops) == want_wt and coords(ko_loops) == want_ko, (coords(wt_loops) ^ want_wt, coords(ko_loops) ^ want_ko)
assert res['facts']['dots_parameters']['clustering_radius'] == 20_000
planted = lambda ds: {('chr17', str(a * B), str(a * B + B), 'chr17', str(b * B), str(b * B + B)) for a, b in ds}
assert planted(WT_DOTS) <= want_wt and planted(KO_DOTS) <= want_ko, (want_wt, want_ko)
assert wt_loops.selected_on.eq('WT1;WT2').all() and ko_loops.selected_on.eq('KO1').all()
calls = [{'label': 'WT', 'path': res['tables']['loops'], 'group': 'WT'},
         {'label': 'KO', 'path': ko_res['tables']['loops'], 'group': 'KO'}]
united = job(root / 'union', 'reference_loops.py', {'calls': calls}, parameters('reference_loops'))
loops = pd.read_csv(united['tables']['loops'], sep='\t', keep_default_na=False)
only = loops.loc[loops.samples.eq('WT (pooled)')]
assert len(only) and only.selected_on.eq('WT1;WT2').all(), only
assert loops.loc[loops.samples.eq('KO')].selected_on.eq('KO1').all()
both = loops.loc[loops.samples.isin(['WT (pooled),KO', 'KO,WT (pooled)'])]
assert both.selected_on.isin(['WT1;WT2;KO1', 'KO1;WT1;WT2']).all() and len(both) >= 2, both
assert '~' not in ''.join(loops.selected_on)
print('full depth: WT pooled', pool['cis_contacts'], 'cis;', len(wt_loops), 'calls; KO1', len(ko_loops), 'calls;',
      len(loops), 'in the union; weights within', f'{dev_full:.1e}')

# equal depth: hicrun passes the deeper condition the shallowest's cis contacts (all cis here: chr17 only)
res, wt_loops = condition('equal-WT', WT, dict(P, draw_cis=total['KO1']))
pool = res['facts']['pool']
share = total['KO1'] / (total['WT1'] + total['WT2'])
assert abs(pool['draw_share_target'] - share) < 1e-6 and pool['draw_cis'] == total['KO1'], pool
n = pool['cis_contacts']
assert abs(pool['cis_contacts_drawn'] - share * n) < 5 * np.sqrt(n * share * (1 - share)), pool
assert int(cooler.Cooler(pool['map']).info['sum']) == pool['cis_contacts_drawn'], pool
dev_equal = same_weights(pool['map'])
assert coords(wt_loops) == dots(pool['map'])
token = f'{round(share, 6):g}'
assert wt_loops.selected_on.eq(f'WT1~{token};WT2~{token}').all(), (wt_loops.selected_on.unique(), token)
assert any(f'drawn to {token} of them' in x for x in res['notes']), res['notes']
calls[0]['path'] = res['tables']['loops']
united = job(root / 'equal-union', 'reference_loops.py', {'calls': calls}, parameters('reference_loops'))
loops = pd.read_csv(united['tables']['loops'], sep='\t', keep_default_na=False)
assert loops.loc[loops.samples.eq('WT (pooled)')].selected_on.eq(f'WT1~{token};WT2~{token}').all(), loops
print('equal depth: WT drawn to', token, f'(actual {pool["draw_share_actual"]:g});', len(wt_loops), 'calls;',
      len(loops), 'in the union; weights within', f'{dev_equal:.1e}')

# 25 kb: dots clusters within one bin (25 kb), not the 20 kb default that joins no neighbouring pixel
wide = make(root / 'wide.cool', 4.0, [(16, 28), (40, 52)], 5, size=25_000)
res = job(root / 'wide', 'loop_calls.py', {'map': wide}, dict(P, resolution=25_000))
assert res['facts']['dots_parameters']['clustering_radius'] == 25_000, res['facts']['dots_parameters']
got = coords(pd.read_csv(res['tables']['loops'], sep='\t'))
assert got == dots(wide, 25_000), (got, dots(wide, 25_000))
print('25 kb: clustering radius 25 kb,', len(got), 'calls as cooltools dots with it')

# two layers: the 10 kb calls kept, a 25 kb call joined to a 10 kb call matching it at all four ends within 35 kb
ten = job(root / 'ten', 'loop_calls.py', {'map': wt1}, P)
ten_calls, wide_calls = (pd.read_csv(r['tables']['loops'], sep='\t') for r in (ten, res))
res2 = job(root / 'layers', 'loop_calls.py', {'map': wt1, 'layers': {'10000': ten['tables']['loops'],
                                                                     '25000': res['tables']['loops']}}, P)
got = pd.read_csv(res2['tables']['loops'], sep='\t')
near = lambda a, b: all(abs(a[k] - b[k]) <= 35_000 for k in ('start1', 'end1', 'start2', 'end2'))
joined = {i for i, w in wide_calls.iterrows() if any(near(w, t) for _, t in ten_calls.iterrows())}
want = coords(ten_calls) | coords(wide_calls.drop(index=list(joined)))
assert coords(got) == want, (coords(got), want)
both = got.loc[got.layers.astype(str).eq('10000,25000')]
assert (len(both) > 0) == bool(joined) and len(both) <= len(joined), (both, joined)
assert {int(k): v for k, v in res2['facts']['layers'].items()} == {10_000: len(ten_calls), 25_000: len(wide_calls)}
# the union records the chromosomes its layers read (the map's, chosen by chroms), as each layer does, not those holding
# a loop: a measure joining the calls with other objects reads them on these (joined_inputs)
assert res2['facts']['chroms'] == ten['facts']['chroms'] == cooler.Cooler(wt1).chromnames, res2['facts']['chroms']
print('two layers:', len(ten_calls), 'at 10 kb,', len(wide_calls), 'at 25 kb,', len(joined), 'joined,', len(got), 'loops')
