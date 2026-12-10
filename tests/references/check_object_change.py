"""object_change: objects= counts each box's raw contacts as cooler's own matrix fetch does (BEDPE rectangles; BED
boxes as the upper triangle without the diagonal), the library size is the summed counts of the chosen chromosomes,
edgeR's QL test runs with two units per condition and blocks on a shared unit, one unit per side gives no test; the
share that fell is given three ways (any fall, a fall of at least min_fold, the FDR call), with the FDR call's test in
the On these data line and with no test the fold calls as the class files; the selection gate reads the objects'
selected_on against the maps read (a table of states); and tables= gives the per-stratum change with the agreement count."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
BIN, N = 1_000, 60
rng = np.random.default_rng(7)
bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN)
pairs = [(i, j) for i in range(2 * N) for j in range(i, min(2 * N, i + 30))]
pairs += [(i, j) for i in range(0, N, 5) for j in range(N, 2 * N, 7)]        # some trans pixels
base = pd.DataFrame(sorted(set(pairs)), columns=['bin1_id', 'bin2_id'])
loops = pd.DataFrame([(a, a + d) for a in range(2, 50, 3) for d in (6, 11)], columns=['i', 'j'])
loops = loops[loops.j < N]
lost = set(map(tuple, loops.iloc[::2].to_numpy()))                          # half the loops lose contacts in KO


def make(name, ko, scale):
    lam = 80.0 * scale * np.ones(len(base))
    if ko:
        hit = np.array([(a, b) in lost for a, b in zip(base.bin1_id, base.bin2_id)])
        lam[hit] *= 0.4
    px = base.assign(count=rng.poisson(lam * rng.gamma(30, 1 / 30, len(base))).astype(np.int64))
    px = px[px['count'] > 0]
    path = root / f'{name}.cool'
    cooler.create_cooler(str(path), bins, px)
    return str(path)


uris = {('WT', 'u1'): make('wt1', False, 1.0), ('WT', 'u2'): make('wt2', False, 1.3),
        ('KO', 'u1'): make('ko1', True, 0.9), ('KO', 'u2'): make('ko2', True, 1.1)}
bedpe = pd.DataFrame({'chrom1': 'chr1', 'start1': loops.i * BIN, 'end1': loops.i * BIN + BIN,
                      'chrom2': 'chr1', 'start2': loops.j * BIN, 'end2': loops.j * BIN + BIN})
# where the loops were selected (as reference_loops writes it: the union of every sample's calls)
bedpe.assign(selected_on='WT_u1;WT_u2;KO_u1;KO_u2').to_csv(root / 'loops.bedpe', sep='\t', index=False)
bed = pd.DataFrame({'chrom': ['chr1', 'chr1', 'chr2'], 'start': [3000, 20000, 5000], 'end': [12000, 41000, 30000]})
bed.to_csv(root / 'domains.bed', sep='\t', index=False, header=False)


def maps(shared_unit=True, units_per_side=2):
    out = []
    for (cond, unit), uri in uris.items():
        if units_per_side == 1 and unit == 'u2':
            continue
        out.append({'label': f'{cond}_{unit}', 'path': uri, 'group': cond,
                    'unit': unit if shared_unit else f'{cond}_{unit}', 'pair_with': ''})
    return out


p = parameters('object_change', reference_condition='WT', resolution=BIN, chroms='all', stratum_field='none')
r = job(root / 'loops', 'object_change.py', {'objects': str(root / 'loops.bedpe'), 'maps': maps()}, p)
counts = pd.read_csv(r['tables']['counts'], sep='\t')
for (cond, unit), uri in uris.items():
    m = cooler.Cooler(uri).matrix(balance=False)
    want = [m.fetch(('chr1', s1, e1), ('chr1', s2, e2)).sum() for s1, e1, s2, e2 in
            bedpe[['start1', 'end1', 'start2', 'end2']].itertuples(index=False)]
    assert np.array_equal(counts[f'{cond}_{unit}'].to_numpy(), np.array(want)), (cond, unit)
lib = {x['library']: x['lib_size'] for x in r['facts']['libraries']}
assert lib['WT_u1'] == cooler.Cooler(uris[('WT', 'u1')]).pixels()[:]['count'].sum(), lib
objs = pd.read_csv(r['tables']['objects'], sep='\t')
assert r['facts']['test'] == 'edgeR QL' and r['facts']['fit']['design'] == '~ block + condition', r['facts']
called = {(a // BIN, b // BIN) for a, b in objs.loc[objs.direction.eq('decreased'), ['start1', 'start2']].to_numpy()}
assert called and called <= lost, (sorted(called), sorted(lost))
is_lost = np.array([(a // BIN, b // BIN) in lost for a, b in objs[['start1', 'start2']].to_numpy()])
assert objs.logFC[is_lost].mean() < -0.9 and abs(objs.logFC[~is_lost].mean()) < 0.3, objs.groupby(is_lost).logFC.mean()
# both scales every call: the log2 change is change itself, the difference is counts per million library contacts
assert (objs.change_log2_ratio == objs.change).all() and objs.change_scale.eq('log2_ratio').all()
Lr, Lc = lib['WT_u1'] + lib['WT_u2'], lib['KO_u1'] + lib['KO_u2']
assert np.allclose(objs.change_difference, (objs.condition_count / Lc - objs.reference_count / Lr) * 1e6)
summary = pd.read_csv(r['tables']['summary'], sep='\t').iloc[0]
assert summary.n_decreased_fdr == len(called) and summary.fraction_decreased > 0.5, summary.to_dict()
assert len(pd.read_csv(r['tables']['decreased'], sep='\t')) == len(called)
# selected_on: the objects' own value, then this call's choice with its direction (decreased: high on the reference's
# libraries, low on the condition's; increased the other way)
for way, want in (('decreased', 'WT_u1;WT_u2;KO_u1;KO_u2;KO_u1:low;KO_u2:low'),
                  ('increased', 'WT_u1;WT_u2;KO_u1;KO_u2;WT_u1:low;WT_u2:low')):
    t = pd.read_csv(r['tables'][way], sep='\t')
    assert (t.selected_on == want).all() if len(t) else 'selected_on' in t.columns, (way, t)
# objects with no selected_on column, or unknown in it: unknown is kept beside this call's choice
from object_change import chosen_on
libs = pd.DataFrame({'condition': ['WT', 'KO'], 'library': ['WT_u1', 'KO_u1']})
one = pd.DataFrame({'condition': ['KO'], 'direction': ['increased']})
assert chosen_on(one, libs, 'WT') == ['unknown;KO_u1;WT_u1:low'], chosen_on(one, libs, 'WT')
assert chosen_on(one.assign(selected_on='unknown;stim'), libs, 'WT') == ['unknown;stim;KO_u1;WT_u1:low']
# the called objects split by where they were selected (their own selected_on), by hand: every loop here was selected
# on all four maps (both sides); four objects of one contrast: WT alone and decreased (toward its selection), WT alone
# and increased (away), both sides, unknown
n_inc = len(pd.read_csv(r['tables']['increased'], sep='\t'))
assert [summary[c] for c in ('n_called', 'n_called_selected_both', 'n_called_selected_one')] == \
    [len(called) + n_inc, len(called) + n_inc, 0], summary.to_dict()
from object_change import SPLIT, called_split
four = pd.DataFrame({'condition': ['KO'] * 4, 'FDR': [0.01] * 4,
                     'direction': ['decreased', 'increased', 'decreased', 'increased'],
                     'selected_on': ['WT_u1', 'WT_u1:low;WT_u1', 'WT_u1;KO_u1~0.5', 'unknown']})
split = called_split(four, libs, 'WT', ['KO'], pd.DataFrame({'condition': ['KO'], 'stratum': ['all']}))
assert split.loc[0, SPLIT].tolist() == [4, 1, 2, 1, 1], split.loc[0, SPLIT].to_dict()
# what counts as fallen, three ways side by side: any fall, a fall of at least min_fold (2) on logFC, the FDR call
want = np.select([objs.logFC <= -1, objs.logFC >= 1, objs.logFC.notna()], ['decreased', 'increased', 'within'], '')
assert (objs.fold_call.fillna('').to_numpy() == want).all(), objs[['logFC', 'fold_call']]
n_l2 = int(objs.logFC.notna().sum())
assert (summary.min_fold, summary.n_with_log2_ratio) == (2, n_l2), summary.to_dict()
assert summary.n_decreased_fold == int((objs.logFC <= -1).sum()) > 0, summary.to_dict()
assert np.isclose(summary.fraction_decreased_fold, summary.n_decreased_fold / n_l2)
assert summary.n_decreased_fold < summary.n_decreased, summary.to_dict()      # the fold is the stricter definition
line, = r['facts']['on_these_data']
assert line.startswith(f'KO against WT: the count test at FDR 0.05 (~ block + condition): {len(called)} fell'), line
assert 'counting noise not given' in line and summary.n_tested > 0, line      # with a test: the fitted logFC
assert all(pd.isna(summary[f'{c}_counting']) for c in ('fraction_decreased', 'fraction_decreased_fold',
                                                         'fraction_increased_fold')), summary.to_dict()
assert (pd.read_csv(r['tables']['decreased'], sep='\t').called_by == 'fdr').all()

# units not shared across conditions: no pairing term
r = job(root / 'unpaired', 'object_change.py', {'objects': str(root / 'loops.bedpe'), 'maps': maps(shared_unit=False)}, p)
assert r['facts']['fit']['design'] == '~ condition', r['facts']['fit']

# BED boxes: the upper triangle of the interval with itself, diagonal left out; one unit per side: no test
r = job(root / 'boxes', 'object_change.py', {'objects': str(root / 'domains.bed'), 'maps': maps(units_per_side=1)}, p)
counts = pd.read_csv(r['tables']['counts'], sep='\t')
m = cooler.Cooler(uris[('WT', 'u1')]).matrix(balance=False)
want = [np.triu(m.fetch((c, s, e)), 1).sum() for c, s, e in bed.itertuples(index=False)]
assert np.array_equal(counts['WT_u1'].to_numpy(), np.array(want)), (counts['WT_u1'].tolist(), want)
objs = pd.read_csv(r['tables']['objects'], sep='\t')
assert r['facts']['test'] == 'none' and 'logFC' not in objs.columns and objs.change.notna().all()
assert 'no count test (it needs two units in each condition)' in r['facts']['on_these_data'][0], r['facts']

# with no test the class files are the fold calls (called_by fold), each with its own selection and this call's choice
assert not len(pd.read_csv(r['tables']['decreased'], sep='\t').dropna(how='all'))  # no domain falls 2-fold
r = job(root / 'classes_fold', 'object_change.py', {'objects': str(root / 'loops.bedpe'), 'maps': maps(units_per_side=1)}, p)
objs = pd.read_csv(r['tables']['objects'], sep='\t')
dec = pd.read_csv(r['tables']['decreased'], sep='\t')
assert len(dec) == int((objs.fold_call == 'decreased').sum()) > 0 and (dec.called_by == 'fold').all(), dec
assert (dec.selected_on == 'WT_u1;WT_u2;KO_u1;KO_u2;KO_u1:low').all(), dec.selected_on
inc = pd.read_csv(r['tables']['increased'], sep='\t')
assert (inc.fold_call == 'increased').all() and (inc.selected_on == 'WT_u1;WT_u2;KO_u1;KO_u2;WT_u1:low').all(), inc

# the selection gate, one table of states: the objects' selected_on against the maps read (one unit a side); mixed:
# the maps read were not selected alike, and then no counting value is given. A class file of an earlier call
# carries its selection (inherited); a half of a named split read against the other half of that split is another map
loops1 = pd.read_csv(root / 'loops.bedpe', sep='\t').drop(columns='selected_on')
first = job(root / 'gate_parent', 'object_change.py', {'objects': str(root / 'loops.bedpe'), 'maps': maps(units_per_side=1)},
            dict(p, selected_on='none'))
parent = first['tables']['decreased']
halves = [dict(m, label=m['label'] + ':half2@ab12') for m in maps(units_per_side=1)]
states = [  # name, selected_on of the objects (None: the parent's class file), maps, mixed, how
    ('independent', '', None, 0, 'table'),
    ('alike', 'WT_u1;KO_u1', None, 0, 'table'),
    ('one side', 'KO_u1', None, 1, 'table'),
    ('unknown', 'unknown', None, 0, 'table'),
    ('inherited', None, None, 1, 'table'),
    ('other half of the split', 'KO_u1:half1@ab12', halves, 0, 'table'),
    ('half of another split', 'KO_u1:half1@cd34', halves, 1, 'table'),
    ('no column', 'drop', None, 0, 'unknown')]
for name, mark, ms, mixed, how in states:
    src = root / f'gate_{name.replace(" ", "_")}.bedpe'
    if mark is None:
        src = Path(parent)
    elif mark == 'drop':
        loops1.to_csv(src, sep='\t', index=False)
    else:
        loops1.assign(selected_on=mark).to_csv(src, sep='\t', index=False)
    g = job(root / f'gate_{name.replace(" ", "_")}', 'object_change.py', {'objects': str(src), 'maps': ms or maps(units_per_side=1)}, p)
    row = pd.read_csv(g['tables']['summary'], sep='\t').iloc[0]
    assert row.selected_on_read_mixed == mixed and g['facts']['selected_on_from'] == how, (name, row.to_dict())
    assert pd.isna(row.fraction_decreased_counting) == bool(mixed), (name, row.fraction_decreased_counting)
    line, = g['facts']['on_these_data']
    assert ('counting noise not given: the objects were selected on' in line) == bool(mixed), (name, line)
    unknown = (g['facts'].get('choices') or {}).get('selected_on')
    assert bool(unknown) == (name in ('unknown', 'no column')), (name, unknown)

# tables: the change within each stratum and how many objects agree in sign across strata
items = []
for cond, shift in (('WT', 0.0), ('KO', -0.1)):
    for stratum, extra in (('E1', 0.0), ('E2', 0.05)):
        t = pd.DataFrame({'chrom': 'chr1', 'start': [0, 1000, 2000], 'end': [1000, 2000, 3000],
                          'score': np.array([1.0, 2.0, 3.0]) + shift + (extra if cond == 'KO' else 0) * np.array([1, 1, 3])})
        path = root / f'{cond}_{stratum}.tsv'
        t.to_csv(path, sep='\t', index=False)
        items.append({'label': f'{cond}_{stratum}', 'path': str(path), 'group': cond, 'unit': f'{cond}_line',
                      'pair_with': '', 'stratum': stratum})
p = parameters('object_change', reference_condition='WT', value='score', stratum_field='batch')
r = job(root / 'tables', 'object_change.py', {'tables': items}, p)
strata = pd.read_csv(r['tables']['strata'], sep='\t')
assert 'no count test from tables=' in r['facts']['on_these_data'][0], r['facts']
e1 = strata[strata.stratum.eq('E1')].change.to_numpy()
e2 = strata[strata.stratum.eq('E2')].change.to_numpy()
assert np.allclose(e1, -0.1) and np.allclose(e2, [-0.05, -0.05, 0.05]), (e1, e2)
objs = pd.read_csv(r['tables']['objects'], sep='\t')
assert objs.n_strata_same_sign.tolist() == [2, 2, 1] and objs.rank_change.notna().all(), objs.to_dict('list')
# both scales every call, whichever change= picks; change itself stays the chosen one
assert objs.change_scale.eq('difference').all() and np.allclose(objs.change, objs.change_difference)
assert np.allclose(objs.change_difference, objs.condition_mean - objs.reference_mean)
assert np.allclose(objs.change_log2_ratio, np.log2(objs.condition_mean / objs.reference_mean))
ratio = pd.read_csv(job(root / 'tables_ratio', 'object_change.py', {'tables': items}, dict(p, change='log2_ratio'))
                    ['tables']['objects'], sep='\t')
assert ratio.change_scale.eq('log2_ratio').all() and np.allclose(ratio.change, objs.change_log2_ratio)
assert np.allclose(ratio.change_difference, objs.change_difference)
# a dict {name: path} carries no condition: refused with what to give instead
try:
    job(root / 'tables_dict', 'object_change.py', {'tables': {x['label']: x['path'] for x in items}}, p)
    raise AssertionError('a dict of tables should be refused')
except ValueError as e:
    assert 'carries no condition' in str(e) and 'group' in str(e), e
summary = pd.read_csv(r['tables']['summary'], sep='\t')
assert set(summary.stratum) == {'all', 'E1', 'E2'}
assert any('2 of 3 objects change in the same direction in every stratum' in n for n in r['notes']), r['notes']
# the agreement and its chance expectation on the stratum=all row: E1 falls at every object (p 1, q 0), E2 at 2 of 3
# (p 2/3, q 1/3), so were the signs unrelated 1 * 2/3 + 0 * 1/3 of the objects would agree
pooled = summary[summary.stratum.eq('all')].iloc[0]
assert (pooled.n_strata_objects, pooled.n_same_sign_all_strata) == (3, 2), pooled.to_dict()
assert np.isclose(pooled.same_sign_share, 2 / 3) and np.isclose(pooled.same_sign_expected, 2 / 3), pooled.to_dict()
assert summary[summary.stratum.ne('all')].same_sign_expected.isna().all() and summary.within_stratum.eq(1).sum() == 2
# the readings: each stratum's share and the agreement are Main lines of the call; without strata there are none
from types import SimpleNamespace  # noqa: E402
import yaml  # noqa: E402
from hicrun import result as rs  # noqa: E402
record = yaml.safe_load((Path(__file__).resolve().parents[2] / 'measures' / 'object_change.yaml').read_text())


def also_rows(res):
    jobs = [SimpleNamespace(label='job', error='', tables=res['tables'])]
    values = pd.read_csv(res['tables']['summary'], sep='\t').astype(str).to_dict('records')
    items = rs.readings(record, values, jobs)
    return {i['column'] + ' ' + str(i['where']): [v for _, v in i['rows'] if rs.num(v) is not None]
            for i in items if i.get('also')}


got = also_rows(r)
assert np.allclose(sorted(map(float, got["fraction_decreased {'within_stratum': 1}"])), [2 / 3, 1.0]), got
assert np.isclose(float(got["same_sign_expected {'stratum': 'all'}"][0]), 2 / 3), got
one = [{**x, 'stratum': ''} for x in items if x['label'].endswith('E1')]       # no strata: those rows are not made
assert all(not v for v in also_rows(job(root / 'tables_none', 'object_change.py', {'tables': one}, p)).values())
print('object_change checks pass')
