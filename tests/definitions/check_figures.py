"""The figures of figures/ (the pictures a session's report is drawn with, hicrun.figures): every definition names a
measure of the set and output files that measure writes, and every parameter has a default, a type, a level and a
source; every figure draws from a small synthetic set of its measure's tables (below, one fixture per figure: a new
figure needs one), and the drawn panels hold what the figure says they hold: the number its measure reports on each
condition's panel, one shared colour scale for the conditions, and a ratio panel that is the log2 ratio to the
reference. Run on the host with hicrun on PYTHONPATH and matplotlib (the HiCAgent Conda environment)."""
import csv
import math
import sys
import tempfile
from pathlib import Path

import matplotlib
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from hicrun import figures  # noqa: E402
from _profile_figures import profile_fixtures  # noqa: E402

root = Path(__file__).resolve().parents[2]
# the fixtures' tables go in the folder given, else a temporary one (never the folder it is run from)
tmp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix='check-figures-'))
bad = []
catalog = figures.catalog(root)
measures = {p.stem: yaml.safe_load(p.read_text()) for p in (root / 'measures').glob('*.yaml')}

for name, figure in catalog.items():
    for key in ('name', 'title', 'measure', 'reads', 'look_for'):
        if not figure.get(key):
            bad.append(f'figure {name}: no {key}')
    named = figures.measures_of(figure)
    if isinstance(figure.get('reads'), dict) and set(figure['reads']) != set(named):
        bad.append(f'figure {name}: reads names {sorted(figure["reads"])}, measure {named}')
    for measure_name in named:
        measure = measures.get(measure_name)
        if measure is None:
            bad.append(f'figure {name}: measure {measure_name!r} is not in measures/')
            continue
        files = {out.get('file') for kind in ('outputs', 'files') for out in (measure.get(kind) or {}).values()}
        for read in figures.reads_of(figure, measure_name):
            if read not in files:
                bad.append(f'figure {name}: {measure_name} writes no {read} (it writes {", ".join(sorted(files))})')
    if figure.get('tracks') and figure.get('track_scope') not in ('call', 'session'):
        bad.append(f'figure {name}: track_scope must be call or session')
    for measure_name, spec in (figure.get('tracks') or {}).items():
        out = {o.get('file'): o for o in (measures.get(measure_name, {}).get('outputs') or {}).values()}
        if measure_name not in measures or spec.get('file') not in out:
            bad.append(f'figure {name}: track {measure_name} {spec.get("file")} is no output of a measure')
        elif not any(spec.get('column') in key.split('/') or spec.get('column') == key
                     for key in (out[spec['file']].get('columns') or {})):
            bad.append(f'figure {name}: track {measure_name} {spec["file"]} has no column {spec.get("column")!r}')
    for key, spec in (figure.get('parameters') or {}).items():
        missing = [k for k in ('default', 'type', 'level', 'source') if k not in (spec or {})]
        if missing:
            bad.append(f'figure {name}: parameter {key} has no {", ".join(missing)}')
    if not figure['_script'].is_file():
        bad.append(f'figure {name}: no {figure["_script"].name}')


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)


def job(label, condition=None, params=None):
    return figures.Job(label, tmp / label / 'out', params or {}, condition)


def title(axis):
    return axis.get_title() or axis.get_title(loc='left')


def titles(fig):
    return [title(a) for a in fig.axes if title(a)]


def panel(fig, start):
    """The image array of the first panel whose title starts with `start`."""
    axis = next(a for a in fig.axes if a.get_title().startswith(start))
    return np.ma.filled(axis.images[0].get_array().astype(float), np.nan), axis.images[0].get_clim()


def loop_pileup():
    # two maps a condition; the pileup is 1 everywhere, 4 (Control) and 8 (TNF) at the centre pixel
    half, rows, summary = 2, [], []
    for sample, cond, centre, oe in (('C1', 'Control', 4, 3.1), ('C2', 'Control', 4, 3.2), ('T1', 'TNF', 8, 3.3),
                                     ('T2', 'TNF', 8, 3.4)):
        summary.append(dict(sample=sample, condition=cond, center_oe=oe, n_eligible=50))
        rows += [dict(sample=sample, offset_x=x, offset_y=y, value_aggregate=centre if x == y == 0 else 1.0)
                 for y in range(-half, half + 1) for x in range(-half, half + 1)]
    j = job('loops', params={'resolution': 10000, 'center_window': 3})
    write(j.out / 'pileup.tsv', rows)
    write(j.out / 'summary.tsv', summary)
    entry = figures.render(catalog['loop_pileup'], [j], tmp / 'loop_pileup.png')       # as a report draws it
    assert entry['file'] == 'loop_pileup.png' and (tmp / 'loop_pileup.png').stat().st_size > 1000, entry
    module = load('loop_pileup')
    fig, left = module.draw([j], figures.parameters(catalog['loop_pileup']), plt, figures._read)
    t = titles(fig)
    assert t[0].startswith('Control (2 maps)\ncenter_oe 3.10, 3.20') and t[1].startswith('TNF (2 maps)\ncenter_oe 3.30, 3.40'), t
    ctrl, clim = panel(fig, 'Control')
    tnf, clim2 = panel(fig, 'TNF')
    ratio, _ = panel(fig, 'log2 TNF / Control')
    assert clim == clim2 == (-3.0, 3.0), (clim, clim2)          # one scale: the largest |log2|, log2(8)
    assert ctrl[half, half] == 2.0 and tnf[half, half] == 3.0 and ratio[half, half] == 1.0 and ratio[0, 0] == 0.0
    assert 'first condition' in fig._suptitle.get_text()
    j.query = {'reference': 'TNF'}
    fig, _ = module.draw([j], figures.parameters(catalog['loop_pileup']), plt, figures._read)
    assert panel(fig, 'log2 Control / TNF')[0][half, half] == -1.0
    assert 'TNF (query)' in fig._suptitle.get_text()
    # An explicit denominator wins over the one in the query.
    j.query = {'reference': 'Control'}
    fig, _ = module.draw([j], figures.parameters(catalog['loop_pileup'], {'reference': 'TNF'}), plt, figures._read)
    assert panel(fig, 'log2 Control / TNF')[0][half, half] == -1.0


def _map_job(label, spans, pixels, ratio=False, **params):
    j = job(label, params={'values': 'observed', 'normalization': 'NONE', 'resolution': 100, **params})
    maps = [dict(map='A', condition='WT')]
    if ratio:
        maps.append(dict(map='B', condition='KO'))
    write(j.out / 'maps.tsv', maps)
    write(j.out / 'axes.tsv', [dict(map=row['map'], chrom=c, start=start, end=end, bin_size=100)
                               for row in maps for c, start, end in spans])
    write(j.out / ('ratios.tsv' if ratio else 'pixels.tsv'), pixels)
    return j


def region_map():
    # Empty bins at the edges of an asymmetric region pair still take up space.
    pix = dict(map='A', condition='WT', chrom1='1', start1=1100, chrom2='2', start2=2300, value=10)
    j = _map_job('pair', [('1', 1050, 1300), ('2', 2000, 2490)], [pix], region='1:1050-1300', region2='2:2000-2490')
    module = load('region_map')
    fig, _ = module.draw([j], figures.parameters(catalog['region_map']), plt, figures._read)
    data, _ = panel(fig, 'WT')
    assert data.shape == (3, 5) and data[1, 3] == 1 and np.isfinite(data).sum() == 1
    # One chromosome with no contacts between two others, including a partial final bin.
    j = _map_job('genome', [('1', 0, 250), ('3', 0, 100), ('2', 0, 200)],
                 [dict(pix, start1=100, start2=0, value=100)], region='genome')
    fig, _ = module.draw([j], figures.parameters(catalog['region_map']), plt, figures._read)
    data, _ = panel(fig, 'WT')
    assert data.shape == (6, 6) and data[1, 4] == data[4, 1] == 2 and np.isfinite(data).sum() == 2


def correlation_map():
    j = _map_job('pearson', [('chr1', 1000, 1300)] * 2,
                 [dict(map='A', condition='WT', chrom1='chr1', start1=1000, chrom2='chr1', start2=1200, value=-0.75)],
                 region='chr1:1000-1300')
    fig, _ = load('correlation_map').draw([j], {}, plt, figures._read)
    data, limits = panel(fig, 'WT')
    assert data[0, 2] == data[2, 0] == -0.75 and limits == (-1, 1)


def ratio_map():
    # An isolated log2 ratio of 4 removed by the recipe's 3x3 median must stay removed on both figures.
    rows = [dict(map='B', condition='KO', reference_condition='WT', values='observed', chrom1='chr1', chrom2='chr1',
                 start1=100*i, start2=100*k, value=0, value_a=31 if i == k == 2 else 1, value_b=1)
            for i in range(5) for k in range(i, 5)]
    j = _map_job('filtered', [('chr1', 0, 500)] * 2, rows, ratio=True, region='chr1:0-500',
                 reference_condition='WT', median_filter=3, pseudocount=1)
    module = load('ratio_map')
    fig, _ = module.draw([j], figures.parameters(catalog['ratio_map'], {'ratio_limit': 2.5}), plt, figures._read)
    data, limits = panel(fig, 'KO / WT')
    assert data[2, 2] == 0 and limits == (-2.5, 2.5)
    assert 'table median 3x3' in fig._suptitle.get_text()
    fig, _ = module.draw([j], figures.parameters(catalog['ratio_map'], {'shape': 'triangle'}), plt, figures._read)
    assert fig.axes[0].get_xlim() == (0, 500) and fig.axes[0].collections[0].get_array().size == 25
    tracks = load('region_tracks')
    for settings in ({}, {'ratio_bins': 2}, {'ratio_layer': 1, 'ratio_smooth': 1, 'ratio_mask': 'none'}):
        params = figures.parameters(catalog['region_tracks'], settings)
        _, panels, *_ = tracks.maps_of(j, figures._read, params)
        title, _, matrix, _, binsize, _ = panels[-1]
        assert 'table median 3x3' in title and binsize == 100
        np.testing.assert_array_equal(matrix, data)


def region_tracks():
    # contact_map_ratio on a 3-bin region (upper triangle stored): Control (value_b) 1, 2, 4 by distance, TNF (value_a)
    # twice that, the ratio 1; an E1 track of each condition on the region and one on another chromosome (left out);
    # insulation: C1 run on a drawn copy (first) and on its own map, C2 with another window, T1 like C1; C2 has no E1
    rows = []
    for i in range(3):
        for k in range(i, 3):
            b = 2.0 ** (k - i)
            rows.append(dict(condition='TNF', map='merged_TNF', reference_condition='Control', reference_map='merged_C',
                             values='observed', chrom1='chr1', start1=1000 + 100 * i, end1=1100 + 100 * i,
                             chrom2='chr1', start2=1000 + 100 * k, end2=1100 + 100 * k, value=1.0, value_a=2 * b,
                             value_b=b))
    j = job('region', params={'region': 'chr1:1000-1300', 'region2': None, 'ratio_limit': 1.0, 'equal_depth': True})
    j.call, j.dataset = 12, 'maps'
    j.params['resolution'] = 100
    write(j.out / 'ratios.tsv', rows)
    pixels = list(rows)
    write(j.out / 'maps.tsv', [dict(map='merged_C', condition='Control', members='C1, C2'),
                               dict(map='merged_TNF', condition='TNF', members='T1')])
    e1 = []
    for sample, cond in (('C1', 'Control'), ('T1', 'TNF'), ('X1', 'Other')):
        t = job(sample + '-e1', cond, {'resolution': 400})
        t.call, t.dataset = (9 if sample == 'X1' else 4), 'maps'   # call 9 has no sample on the map
        t.label = sample
        write(t.out / 'e1.tsv', [dict(chrom=c, start=s, end=s + 100, E1=0.5 if cond == 'TNF' else -0.5)
                                 for c in ('chr1', 'chr2') for s in range(1000, 1300, 100)])
        e1.append(t)
    ins = []
    for name, sample, cond, window, value, source in (('C1-drawn', 'C1', 'Control', 300, -9, '/w/jobs/map_draw/x.cool'),
                                                      ('C1-ins', 'C1', 'Control', 300, -1, '/data/C1.mcool'),
                                                      ('C2-ins', 'C2', 'Control', 500, -2, '/data/C2.mcool'),
                                                      ('T1-ins', 'T1', 'TNF', 300, -3, '/data/T1.mcool')):
        t = job(name, cond, {'window': window})
        t.call, t.dataset = (6 if window == 500 else 5), 'maps'
        t.label, t.inputs = sample, {'map': source}
        write(t.out / 'track.tsv', [dict(chrom='chr1', start=s, end=s + 100, log2_insulation_score=value)
                                    for s in range(1000, 1300, 100)])
        ins.append(t)
    tracks = figures._tracks_for(catalog['region_tracks'], [j], {'compartment_eigenvector': e1, 'insulation_track': ins})
    module = load('region_tracks')
    exact = {'ratio_layer': '1', 'ratio_smooth': 1, 'ratio_mask': 'none', 'loops': 'none'}     # the call's own ratio
    fig, meta = module.draw([j], figures.parameters(catalog['region_tracks'], exact), plt, figures._read, tracks)
    assert meta == {'calls': [4, 5, 6, 12], 'left_out': 0}, meta
    assert fig._supxlabel.get_text().startswith('Calls 4, 5, 6, 12  ·')
    t = titles(fig)
    assert t == ['Control', 'TNF', 'log2 TNF / Control (median +1.000)'], t
    meshes = [a.collections[0] for a in fig.axes if title(a) in ('Control', 'TNF')]
    assert meshes[0].get_clim() == meshes[1].get_clim()                 # one scale for the conditions
    ctrl = np.ma.filled(meshes[0].get_array().astype(float), np.nan).reshape(3, 3)
    assert ctrl[0, 0] == 0.0 and ctrl[0, 2] == np.log10(4) and np.isnan(ctrl[2, 0]), ctrl   # upper triangle, log10
    rows = {a.get_ylabel(): a for a in fig.axes if a.get_ylabel()}
    data = {k: [(l.get_ydata().tolist(), l.get_linestyle(), l.get_color()) for l in a.get_lines() if len(l.get_xdata()) == 3]
            for k, a in rows.items()}
    # every sample of the maps once a track, one style a sample in every track (its condition's colour, a dash a replicate)
    assert [y for y, _, _ in data['log2 insulation']] == [[-1.0] * 3, [-2.0] * 3, [-3.0] * 3], data
    assert [y for y, _, _ in data['E1']] == [[-0.5] * 3, [0.5] * 3], data          # chr1 only; X1's condition left out
    assert rows['E1'].get_title(loc='right') == 'call 4'
    assert rows['log2 insulation'].get_title(loc='right') == 'call 5 (C1, T1), call 6 (C2)'
    (_, s1, c1), (_, s2, c2), (_, s3, c3) = data['log2 insulation']
    assert c1 == c2 != c3 and s1 != s2 and data['E1'][1][1:] == (s3, c3)
    notes = [t.get_text() for t in rows['log2 insulation'].texts]
    assert notes == ['C2: other settings'], notes                     # C1's own map before its drawn copy
    assert [t.get_text() for t in rows['E1'].texts] == ['no run on C2']
    legend = [t.get_text() for a in fig.axes if a.get_legend() for t in a.get_legend().get_texts()]
    assert legend == ['Control', 'C1', 'C2', 'TNF', 'T1', ''], legend
    assert fig.axes[0].get_xlim() == (1000.0, 1300.0)
    plt.close('all')
    # A call eliminated by the line cap does not enter the page caption either.
    entry = figures.render(catalog['region_tracks'], [j], tmp / 'map.png', dict(exact, max_samples=1), tracks)
    assert entry['calls'] == [4, 5, 12] and entry['left_out'] == 0, entry
    fig, meta = module.draw([j], figures.parameters(catalog['region_tracks'], exact), plt, figures._read, {})
    assert meta['calls'] == [12] and 'hic figure render region_tracks 12' in fig._supxlabel.get_text()
    plt.close('all')
    # the defaults draw the ratio readable: empty pixels blank, merged to at most ratio_bins bins, a 3x3 median; the
    # registered loops of the maps' samples ring their pixel on the map of their condition and every loop on the ratio
    loops = tmp / 'loops.bedpe'
    loops.write_text('#chr1\tx1\tx2\tchr2\ty1\ty2\n1\t1000\t1100\t1\t1200\t1300\n')
    params = figures.parameters(catalog['region_tracks'], {'ratio_bins': 2})
    fig, _ = module.draw([j], params, plt, figures._read, tracks, features={'C1': {'hiccups_KR': str(loops)}})
    ratio_title = next(x for x in titles(fig) if x.startswith('log2 TNF'))
    assert '200 bp bins' in ratio_title and 'median of 3x3' in ratio_title and 'empty pixels blank' in ratio_title, ratio_title
    ratio_axis = next(a for a in fig.axes if title(a).startswith('log2 TNF'))
    assert ratio_axis.collections[0].get_array().size == 4                         # 3 bins merged in blocks of 2
    # each 2x2 block's means (TNF twice Control: 3 / 1.5, 6 / 3, 6 / 3, 2 / 1), the pseudocount, the log2 ratio, then
    # the median of each 3x3 square (here all four blocks)
    expected = np.median(np.log2((np.array([3, 6, 6, 2]) + 1) / (np.array([1.5, 3, 3, 1]) + 1)))
    assert any(abs(v - expected) < 1e-9 for v in np.ma.compressed(ratio_axis.collections[0].get_array())), expected
    ringed = {title(a): [c for c in a.collections[1:] if c.get_offsets().size] for a in fig.axes if title(a)}
    assert ringed['Control'] and not ringed['TNF'] and ringed[ratio_title]           # C1's loop: Control and the ratio
    assert np.allclose(ringed['Control'][0].get_offsets()[0], [1150 + 50 * 0, 100])  # x = anchors' mean, y = half apart
    assert 'registered loop calls' in fig._suptitle.get_text()
    plt.close('all')
    # contact_map with units='samples': one map a library, rows titled `<condition>: <library>`, both of a condition in
    # its colour; a library's loops on its own row
    lib = job('libraries', params={'region': 'chr1:1000-1300', 'values': 'observed'})
    write(lib.out / 'pixels.tsv', [dict(map=m, condition=c, chrom1='chr1', start1=1000 + 100 * i, end1=1100 + 100 * i,
                                        chrom2='chr1', start2=1000 + 100 * k, end2=1100 + 100 * k, value=1.0 + i)
                                   for m, c in (('C1', 'Control'), ('C2', 'Control'), ('T1', 'TNF'))
                                   for i in range(3) for k in range(i, 3)])
    write(lib.out / 'maps.tsv', [dict(map=m, condition=c, members=m) for m, c in (('C1', 'Control'), ('C2', 'Control'),
                                                                                    ('T1', 'TNF'))])
    fig, _ = module.draw([lib], figures.parameters(catalog['region_tracks'], {'loops': 'auto'}), plt, figures._read, {},
                         features={'C2': {'hiccups_KR': str(loops)}})
    assert titles(fig) == ['Control: C1', 'Control: C2', 'TNF: T1'], titles(fig)
    ringed = {title(a): [c for c in a.collections[1:] if c.get_offsets().size] for a in fig.axes if title(a)}
    assert ringed['Control: C2'] and not ringed['Control: C1'] and not ringed['TNF: T1']
    plt.close('all')
    # several regions of one setup are one figure: a column each, the same conditions in the same rows
    k = job('region-b', params={'region': 'chr2:1000-1300', 'region2': None, 'ratio_limit': 1.0, 'equal_depth': True})
    k.call, k.dataset, k.reading = 13, 'maps', 'GENE'
    write(k.out / 'ratios.tsv', [dict(r, chrom1='chr2', chrom2='chr2') for r in pixels])
    write(k.out / 'maps.tsv', [dict(map='merged_C', condition='Control', members='C1'),
                               dict(map='merged_TNF', condition='TNF', members='T1')])
    fig, meta = module.draw([j, k], figures.parameters(catalog['region_tracks']), plt, figures._read, tracks)
    heads = [x for x in titles(fig) if '\n' in x and not x.startswith('log2')]     # the ratio titles wrap too
    assert heads == ['chr1:1000-1300\nControl', 'GENE: chr2:1000-1300\nControl'], heads
    assert [a.get_xlabel() for a in fig.axes if a.get_xlabel()] == ['chr1 (Mb)', 'chr2 (Mb)']
    assert meta == {'left_out': 0, 'calls': [4, 5, 6, 12, 13]}
    fig, meta = module.draw([j, k], figures.parameters(catalog['region_tracks'], {'max_loci': 1}), plt, figures._read,
                            tracks)
    assert meta == {'left_out': 1, 'calls': [4, 5, 6, 12]}
    # the grouping hicrun makes: two calls that differ only in region are one figure; another resolution is not
    groups = figures._groups([figures.Job('group', '/a', {'region': 'chr1:1-2', 'resolution': 1}),
                              figures.Job('group', '/b', {'region': 'chr2:1-2', 'resolution': 1}),
                              figures.Job('group', '/c', {'region': 'chr3:1-2', 'resolution': 2})],
                             catalog['region_tracks']['across'])
    assert [len(g) for g in groups] == [2, 1]


def scc_heatmap():
    # A1, A2 close (0.99), B1, B2 close (0.98), across 0.9; the main reading is at equal depth (branch depth)
    rows = []
    for (a, b), v in {('A1', 'A2'): 0.99, ('B1', 'B2'): 0.98, ('A1', 'B1'): 0.9, ('A1', 'B2'): 0.9, ('A2', 'B1'): 0.9,
                      ('A2', 'B2'): 0.9}.items():
        rows.append(dict(branch='depth', sample_a=a, sample_b=b, chrom='ALL', scc=v))
        rows.append(dict(branch='main', sample_a=a, sample_b=b, chrom='ALL', scc=0.5))
        rows.append(dict(branch='depth', sample_a=a, sample_b=b, chrom='chr1', scc=0.1))
    j = job('scc')
    j.conditions = {'A1': 'A', 'A2': 'A', 'B1': 'B', 'B2': 'B'}
    write(j.out / 'scc.tsv', rows)
    module = load('scc_heatmap')
    fig, _ = module.draw([j], figures.parameters(catalog['scc_heatmap']), plt, figures._read)
    heat = next(a for a in fig.axes if a.get_title() == 'SCC')
    labels = [x.get_text() for x in heat.get_yticklabels()]
    assert sorted(labels[:2]) in (['A1', 'A2'], ['B1', 'B2']), labels             # replicates cluster together
    m = heat.images[0].get_array()
    assert m[labels.index('A1'), labels.index('A2')] == 0.99 and m[labels.index('A1'), labels.index('B1')] == 0.9
    colour = {x.get_text(): x.get_color() for x in heat.get_yticklabels()}
    assert colour['A1'] == colour['A2'] != colour['B1']
    fig, _ = module.draw([j], figures.parameters(catalog['scc_heatmap'], {'branch': 'main'}), plt, figures._read)
    heat = next(a for a in fig.axes if a.get_title() == 'SCC')
    assert 'own depth' in fig._suptitle.get_text() and heat.images[0].get_array()[0, 1] == 0.5
    # A tie and a missing score must give the same labels and blanks as the reading matrix.
    from hicrun.reading_text import pair_matrix
    tied = [r.copy() for r in rows if r['branch'] == 'main']
    tied[0]['scc'] = 'NaN'
    write(j.out / 'scc.tsv', tied)
    item = {'rows': [((('sample_a', r['sample_a']), ('sample_b', r['sample_b'])), r['scc']) for r in tied]}
    order, _ = pair_matrix(item)
    fig, _ = module.draw([j], figures.parameters(catalog['scc_heatmap']), plt, figures._read)
    heat = next(a for a in fig.axes if a.get_title() == 'SCC')
    assert [x.get_text() for x in heat.get_yticklabels()] == order
    assert np.ma.is_masked(heat.images[0].get_array()[order.index('A1'), order.index('A2')])
    write(j.out / 'scc.tsv', [dict(r, scc='NaN') for r in tied])
    with np.testing.assert_raises_regex(ValueError, 'no valid SCC pairs'):
        module.draw([j], figures.parameters(catalog['scc_heatmap']), plt, figures._read)
    # replicate_reproducibility: one panel a score
    r = job('repro')
    write(r.out / 'summary.tsv', [dict(sample_a=a, sample_b=b, genomedisco=v, hic_spector=v - 0.1, quasar_rep=v - 0.2)
                                  for (a, b), v in ((('A1', 'A2'), 0.95), (('A1', 'B1'), 0.8), (('A2', 'B1'), 0.8))])
    fig, _ = module.draw([r], figures.parameters(catalog['scc_heatmap']), plt, figures._read)
    assert [a.get_title() for a in fig.axes if a.get_title()] == ['GenomeDISCO', 'HiC-Spector', 'QuASAR-Rep']


def domain_pileup():
    jobs = []
    for sample, cond, inside in (('C1', 'Control', 2.0), ('T1', 'TNF', 4.0)):
        j = job(sample, cond, {'rescale_flank': 1.0})
        write(j.out / 'pileup.tsv', [dict(row=r, col=c, value=inside if 3 <= r < 6 and 3 <= c < 6 else 1.0)
                                     for r in range(9) for c in range(9)])
        write(j.out / 'summary.tsv', [dict(domain_oe=inside, flank_oe=0.8, n_domains=10, n_windows=9)])
        jobs.append(j)
    fig, _ = load('domain_pileup').draw(jobs, figures.parameters(catalog['domain_pileup']), plt, figures._read)
    t = titles(fig)
    assert len(fig.axes) - 2 == 3            # one row: two conditions, one ratio (and two colour bars)
    assert t[0] == 'Control (1 map)\ndomain/flank O/E 2.00/0.80' and t[1] == 'TNF (1 map)\ndomain/flank O/E 4.00/0.80', t
    ratio, _ = panel(fig, 'log2 TNF / Control')
    assert ratio[4, 4] == 1.0 and ratio[0, 0] == 0.0
    jobs[0].query = {'reference': 'TNF'}
    fig, _ = load('domain_pileup').draw(jobs, figures.parameters(catalog['domain_pileup']), plt, figures._read)
    assert panel(fig, 'log2 Control / TNF')[0][4, 4] == -1.0
    # five conditions do not fit one row: each ratio goes under its condition
    many = []
    for k, cond in enumerate(('Control', 'A', 'B', 'C', 'D')):
        j = job(f'm{k}', cond, {'rescale_flank': 1.0})
        write(j.out / 'pileup.tsv', [dict(row=r, col=c, value=1.0 + k) for r in range(9) for c in range(9)])
        write(j.out / 'summary.tsv', [dict(domain_oe=1.0, flank_oe=0.8, n_domains=10, n_windows=9)])
        many.append(j)
    fig, left = load('domain_pileup').draw(many, figures.parameters(catalog['domain_pileup']), plt, figures._read)
    assert left == 0 and len([x for x in titles(fig) if x.startswith('log2 ')]) == 4
    below = next(a for a in fig.axes if title(a) == 'log2 A / Control').get_position().y0
    above = next(a for a in fig.axes if title(a).startswith('A (1 map)')).get_position().y0
    assert below < above


def decay_curve():
    # Control twice the contacts of TNF at every distance (P(s) 10^-k and half that), C2 1.5x C1
    jobs = []
    for sample, cond, scale in (('C1', 'Control', 1.0), ('C2', 'Control', 1.5), ('T1', 'TNF', 0.5), ('T2', 'TNF', 0.75)):
        j = job(sample, cond)
        write(j.out / 'curve.tsv', [dict(distance_bp=10 ** k, ps=scale * 10.0 ** -k) for k in range(3, 8)])
        write(j.out / 'derivative.tsv', [dict(distance_bp=10 ** k, slope=-1.0) for k in range(3, 8)])
        write(j.out / 'summary.tsv', [dict(deriv_max_below_1mb_bp=1e5)])
        jobs.append(j)
    module = load('decay_curve')
    fig, _ = module.draw(jobs, figures.parameters(catalog['decay_curve']), plt, figures._read)
    left, middle, right = fig.axes[:3]
    lines = [l for l in left.get_lines() if not l.get_label().startswith('_')]
    assert [l.get_label() for l in lines] == ['Control (2 maps)', 'TNF (2 maps)']          # one line a condition
    assert np.allclose(lines[0].get_ydata()[0], np.sqrt(1.5) * 1e-3)                        # geometric mean
    assert len(left.collections) == 2                                                       # the replicates' bands
    ratio = [l for l in right.get_lines() if l.get_label() == 'TNF'][0].get_ydata()
    assert np.allclose(ratio, -1.0) and 'over Control' in right.get_title(loc='left')       # TNF / Control mean
    jobs[0].query = {'reference': 'TNF'}
    fig, _ = module.draw(jobs, figures.parameters(catalog['decay_curve']), plt, figures._read)
    assert 'over TNF (query' in title(fig.axes[2])
    assert np.allclose(next(l for l in fig.axes[2].get_lines() if l.get_label() == 'Control').get_ydata(), 1.0)
    with np.testing.assert_raises_regex(ValueError, 'absent'):
        module.draw(jobs, figures.parameters(catalog['decay_curve'], {'reference': 'absent'}), plt, figures._read)
    jobs[0].query = {}
    # registered pairs: each map over its own control
    design = {'T1': {'paired_control': 'C1'}, 'T2': {'paired_control': 'C2'}}
    fig, _ = module.draw(jobs, figures.parameters(catalog['decay_curve']), plt, figures._read, design=design)
    right = fig.axes[2]
    assert np.allclose([l for l in right.get_lines() if l.get_label() == 'TNF'][0].get_ydata(), -1.0)
    assert right.get_title(loc='left') == 'each map over its paired control'
    with np.testing.assert_raises_regex(ValueError, 'paired control'):
        module.draw(jobs, figures.parameters(catalog['decay_curve'], {'reference': 'TNF'}), plt, figures._read,
                    design=design)
    fig, _ = module.draw(jobs[1:], figures.parameters(catalog['decay_curve']), plt, figures._read, design=design)
    assert '1 missing control' in title(fig.axes[2])
    fig, _ = module.draw(jobs, figures.parameters(catalog['decay_curve'], {'lines': 'sample'}), plt, figures._read)
    lines = fig.axes[0].get_lines()
    assert lines[0].get_color() == lines[1].get_color() != lines[2].get_color()     # one colour a condition
    assert lines[0].get_linestyle() != lines[1].get_linestyle()


def heads(fig):
    """The headings of a figure's parts (subfigures), up to their colon."""
    return [f._suptitle.get_text().split(':')[0] for f in fig.subfigs if f._suptitle]


def compartment_saddle():
    jobs = []
    for sample, cond, corner in (('C1', 'WT', 2.0), ('C2', 'WT', 4.0), ('T1', 'KO', 1.0)):
        j = job(sample, cond)
        write(j.out / 'saddle.tsv', [dict(bin='', a=0, b=1), dict(bin=0, a=corner, b=0.5),
                                     dict(bin=1, a=0.5, b='' if sample == 'T1' else 2.0)])   # an empty cell: blank
        write(j.out / 'strength.tsv', [dict(strength=4.0, strength_product=corner * 8)])
        j.reading = 'own'          # the query step that made the job (hicrun.figures.jobs_of)
        jobs.append(j)
    module = load('compartment_saddle')
    fig, _ = module.draw(jobs, figures.parameters(catalog['compartment_saddle']), plt, figures._read)
    # one saddle a condition, the mean of its maps, with each map's strength_product; the row is named by what its
    # class set answers (the main reading); both axes run from B to A
    assert titles(fig)[:2] == ['WT (2 maps)\nAA×BB/AB² 16, 32', 'KO\nAA×BB/AB² 8'], titles(fig)
    first = next(a for a in fig.axes if title(a).startswith('WT'))
    assert heads(fig) == ["Each map's own E1 classes (main reading)"]
    assert [t.get_text() for t in first.get_xticklabels()] == ['B', 'A'] and first.get_xlabel() == 'E1 quantile bin'
    wt, _ = panel(fig, 'WT')
    assert wt[1, 0] == np.log2(3.0) and np.isnan(panel(fig, 'KO')[0][2, 1])        # table rows after the header
    dots = next(a for a in fig.axes if a.get_ylabel() == 'AA×BB/AB² per map (own)')
    assert [t.get_text() for t in dots.get_xticklabels()] == ['WT', 'KO'] and dots.get_lines()[0].get_ydata().tolist() == [16, 32]
    # a query's class sets are rows, the main first; the reference of the query first in each row; a held-out set
    # not named in the definition is left out and named under the figure
    steps = []
    for reading in ('baseline-without-1', 'pooled', 'own'):
        for j in jobs:
            k = job(f'{j.label}-{reading}', j.condition)
            k.label, k.reading, k.query = j.label, reading, {'reference': 'KO', 'condition': 'WT'}
            k.out.mkdir(parents=True, exist_ok=True)
            (k.out / 'saddle.tsv').write_text((j.out / 'saddle.tsv').read_text())
            # each class set its own strength (pooled one tenth of own): a row prints its own set's numbers
            own = figures._read(j, 'strength.tsv')[0]['strength_product']
            write(k.out / 'strength.tsv', [dict(strength=4.0, strength_product=float(own) / (10 if reading == 'pooled' else 1))])
            steps.append(k)
    fig, left = module.draw(steps, figures.parameters(catalog['compartment_saddle']), plt, figures._read)
    assert heads(fig) == ["Each map's own E1 classes (main reading)", 'Classes of the map pooled over KO and WT (sensitivity reading)']
    assert titles(fig)[:4] == ['KO\nAA×BB/AB² 8', 'WT (2 maps)\nAA×BB/AB² 16, 32', 'KO\nAA×BB/AB² 0.8',
                               'WT (2 maps)\nAA×BB/AB² 1.6, 3.2'] and left == 3, titles(fig)
    assert 'baseline-without-1' in fig._supxlabel.get_text()
    # A second class set does not use up the sample cap. A class set only on a later map has no row.
    later = job('extra', 'KO')
    later.reading = 'baseline'
    for mode in ('map', 'condition'):
        params = figures.parameters(catalog['compartment_saddle'], {'max_samples': 2, 'panels': mode})
        fig, left = module.draw(steps + [later], params, plt, figures._read)
        assert heads(fig) == ["Each map's own E1 classes (main reading)", 'Classes of the map pooled over KO and WT (sensitivity reading)']
        assert left == 6 and len([a for a in fig.axes if a.images]) == (4 if mode == 'map' else 2)
        assert 'baseline' in fig._supxlabel.get_text().split(', ')
    params = figures.parameters(catalog['compartment_saddle'], {'max_samples': 0})
    fig, left = module.draw(jobs, params, plt, figures._read)
    assert not fig.axes and left == len(jobs)
    # with by_chrom.tsv, each chromosome's strength of each map under the saddles, weakest first
    for j, values in zip(jobs, ({'chr10': 5.0, 'chr2': 1.0, 'chrX': 2.0, 'chr1': 3.0},
                                {'chr1': 4.0, 'chr2': 2.0}, {'chr1': 1.0, 'chr2': 0.5})):
        write(j.out / 'by_chrom.tsv', [dict(chrom=c, strength_product=v) for c, v in values.items()])
    fig, _ = module.draw(jobs, figures.parameters(catalog['compartment_saddle']), plt, figures._read)
    strip = next(a for a in fig.axes if a.get_ylabel().startswith('AA×BB/AB² per chromosome'))
    assert [t.get_text() for t in strip.get_xticklabels()] == ['chr1', 'chr2', 'chr10', 'chrX']      # genome order
    assert strip.get_lines()[0].get_ydata().tolist() == [3.0, 1.0, 5.0, 2.0]
    # panels map: each map's own saddle, in rows of per_row
    wide = []
    for k in range(8):
        j = job(f'w{k}')
        write(j.out / 'saddle.tsv', [dict(bin='', a=0, b=1), dict(bin=0, a=2.0, b=0.5), dict(bin=1, a=0.5, b=2.0)])
        write(j.out / 'strength.tsv', [dict(strength=4.0, strength_product=16.0)])
        wide.append(j)
    fig, left = module.draw(wide, figures.parameters(catalog['compartment_saddle'], {'panels': 'map'}), plt,
                            figures._read)
    assert left == 0 and len({round(a.get_position().y0, 3) for a in fig.axes if a.images}) == 2


def boundary_profile():
    # boundaries at 1000 and 3000 (bin 100); WT dips to -1 at a boundary, KO to -0.5; counts 40, 42 (WT) and 30 (KO)
    ref = job('ref')
    write(ref.out / 'boundaries.tsv', [dict(chrom='chr1', start=s, end=s + 100, strength=1, evaluable=1)
                                       for s in (1000, 3000)] + [dict(chrom='chr1', start=5000, end=5100, strength=1,
                                                                      evaluable=0)])
    tracks, counts = [], []
    for sample, cond, depth, n in (('W1', 'WT', -1.0, 40), ('W2', 'WT', -1.0, 42), ('K1', 'KO', -0.5, 30)):
        t = job(sample + '-track', cond)
        t.label = sample
        write(t.out / 'track.tsv', [dict(chrom='chr1', start=s, end=s + 100,
                                         log2_insulation_score=depth if s in (1000, 3000) else 0.0)
                                    for s in range(0, 6000, 100)])
        tracks.append(t)
        c = job(sample + '-count', cond)
        c.label = sample
        c.inputs['track'] = str(t.out / 'track.tsv')
        write(c.out / 'counts.tsv', [dict(n_boundaries_shared_cutoff=n)])
        counts.append(c)
    other = job('other-layer', 'WT')
    other.label = 'W1'
    other.inputs['track'] = '/other/layer/out/track.tsv'
    write(other.out / 'counts.tsv', [dict(n_boundaries_shared_cutoff=999)])
    counts.insert(0, other)
    for item in [ref, *tracks, *counts]:
        item.call, item.dataset = 3, 'maps'
        item.params.update(resolution=100, window=500)
    wrong = [figures.Job('W1', tmp / f'wrong-{i}', params, call=n, dataset='maps')
             for i, (n, params) in enumerate([(2, ref.params), (3, dict(ref.params, resolution=25)),
                                             (3, dict(ref.params, window=200))])]
    spec = figures._tracks_for(catalog['boundary_profile'], [ref], {'insulation_track': wrong + tracks,
                                                                    'boundary_count_change': counts})
    assert spec['insulation_track']['jobs'] == tracks
    fig, _ = load('boundary_profile').draw([ref], figures.parameters(catalog['boundary_profile']), plt, figures._read,
                                           spec)
    left, right = fig.axes[:2]
    lines = {l.get_label(): l.get_ydata() for l in left.get_lines() if not l.get_label().startswith('_')}
    assert set(lines) == {'WT (2 maps)', 'KO (1 map)'} and lines['WT (2 maps)'][10] == -1.0
    assert lines['KO (1 map)'][10] == -0.5 and lines['WT (2 maps)'][0] == 0.0
    assert left.get_title(loc='left') == '2 reference boundaries'                 # the one not evaluable left out
    assert [b.get_height() for b in right.patches] == [41.0, 30.0]
    assert right.get_lines()[0].get_ydata().tolist() == [40, 42]


def differential_overview():
    # chr1 (3 Mb) and chr2 (2 Mb) at 1 Mb; KO over WT: chr1-chr1 pairs +1 (one called increased), chr2 pairs -2 (one
    # called decreased), the trans pairs 0
    rows = []
    for c1, s1, c2, s2, fc, d in (('chr1', 0, 'chr1', 0, 1.0, 'increased'), ('chr1', 0, 'chr1', 1000000, 1.0, 'not_at_fdr'),
                                  ('chr1', 1000000, 'chr1', 2000000, 1.0, 'not_at_fdr'),
                                  ('chr2', 0, 'chr2', 1000000, -2.0, 'decreased'), ('chr1', 0, 'chr2', 0, 0.0, 'not_at_fdr')):
        rows.append(dict(condition='KO', reference_condition='WT', chrom1=c1, start1=s1, end1=s1 + 1000000, chrom2=c2,
                         start2=s2, end2=s2 + 1000000, contact='cis' if c1 == c2 else 'trans', logFC=fc, logCPM=2.0,
                         FDR=0.01, direction=d))
    j = job('diff')
    write(j.out / 'bin_pairs.tsv', rows)
    fig, left = load('differential_overview').draw([j], figures.parameters(catalog['differential_overview']), plt,
                                                   figures._read)
    ma, overview = fig.axes[:2]
    labels = [t.get_text() for t in ma.get_legend().get_texts()]
    assert labels == ['not at the FDR (3)', 'increased (1)', 'decreased (1)'], labels
    m = np.ma.filled(overview.images[0].get_array().astype(float), np.nan)
    assert m.shape == (5, 5) and m[0, 1] == 1.0 and m[1, 0] == 1.0 and m[3, 4] == -2.0 and m[0, 3] == 0.0
    assert np.isnan(m[2, 4]) and left == 0                         # no tested pair there
    assert [t.get_text() for t in overview.get_xticklabels()] == ['1', '2']
    # a run of cis pairs near the diagonal is drawn by position and distance (the trans pair named, not drawn)
    fig, _ = load('differential_overview').draw([j], figures.parameters(catalog['differential_overview'],
                                                                        {'overview': 'distance', 'distance_bins': 2}),
                                                plt, figures._read)
    overview = fig.axes[1]
    assert overview.images[0].get_array().shape == (2, 5) and '1 trans pairs not drawn' in overview.get_title(loc='left')


def library_qc():
    # two conditions, the pipeline QC beside A's maps only; the bars are the samples' rows
    j = job('qc')
    rows = []
    for sample, cond, total, cis in (('A1', 'A', 4e6, 0.8), ('B1', 'B', 2e6, 0.6), ('A2', 'A', 3e6, 0.7)):
        rows.append(dict(sample=sample, condition=cond, cis_fraction=cis, cis_share_lt_20kb=0.4, cis_share_ge_20kb=0.6,
                         pairs_total=total if cond == 'A' else '', mapped_fraction=0.9 if cond == 'A' else '',
                         dup_fraction=0.1 if cond == 'A' else '', valid_pairs=total * 0.5 if cond == 'A' else '',
                         valid_fraction=0.6 if cond == 'A' else '', pairs_cis_fraction=0.85 if cond == 'A' else '',
                         qc_why_empty='' if cond == 'A' else 'pipeline QC not available: none registered'))
    write(j.out / 'samples.tsv', rows)
    fig, left = load('library_qc').draw([j], figures.parameters(catalog['library_qc']), plt, figures._read)
    axes = {title(a): a for a in fig.axes if title(a)}
    assert set(axes) == {'Read pairs', 'Rates', 'Cis and trans', 'Cis by distance'}, axes
    assert [t.get_text() for t in axes['Read pairs'].get_xticklabels()] == ['A1', 'A2', 'B1']     # by condition
    sequenced = [b.get_height() for b in axes['Read pairs'].containers[0]]
    assert sequenced[:2] == [4.0, 3.0] and np.isnan(sequenced[2])                     # millions; B1 has no QC
    assert [round(b.get_height()) for b in axes['Cis and trans'].containers[0]] == [80, 70, 60]
    colour = {t.get_text(): t.get_color() for t in axes['Rates'].get_xticklabels()}
    assert colour['A1'] == colour['A2'] != colour['B1'] and left == 0


def insulation_profile():
    j = job('ins')
    write(j.out / 'profile.tsv', [dict(set='boundaries', sample=s, condition=c, offset_bp=o, mean=-0.5 if o == 0 else 0)
                                  for s, c in (('C1', 'Control'), ('T1', 'TNF')) for o in (-100, 0, 100)])
    fig, _ = load('insulation_profile').draw([j], figures.parameters(catalog['insulation_profile']), plt, figures._read)
    assert [line.get_label() for line in fig.axes[0].get_lines() if not line.get_label().startswith('_')] == \
        ['Control', 'TNF']


def compartment_transitions():
    # two Control maps and one KO map read against the Control pooled classes: Control keeps every Strong A bin in
    # Strong A (C1) or 3/4 of them (C2); KO keeps half and moves half to Weak A; the reference condition (the query's)
    # is drawn first
    jobs = []
    for sample, cond, kept in (('K1', 'KO', 0.5), ('C1', 'Control', 1.0), ('C2', 'Control', 0.75)):
        j = job(sample, cond)
        j.query = {'reference': 'Control'}
        rows = []
        for r in ('StrongA', 'WeakA', 'WeakB', 'StrongB'):
            for c in ('StrongA', 'WeakA', 'WeakB', 'StrongB'):
                v = (kept if c == r else 1 - kept if (r, c) == ('StrongA', 'WeakA') else 0.0) if r == 'StrongA' else \
                    float(c == r)
                rows.append(dict(level='class', reference_class=r, **{'class': c}, bins=int(100 * v),
                                 share_of_reference_class=v, share=v / 4))
        rows.append(dict(level='AB', reference_class='A', **{'class': 'A'}, bins=200, share_of_reference_class=1.0, share=0.5))
        write(j.out / 'transitions.tsv', rows)
        write(j.out / 'summary.tsv', [dict(n_compared=400, same_class_share=(3 + kept) / 4, ab_changed_share=0.0)])
        jobs.append(j)
    module = load('compartment_transitions')
    fig, left = module.draw(jobs, figures.parameters(catalog['compartment_transitions']), plt, figures._read)
    assert left == 0 and titles(fig) == ['Strong A of the reference', 'Weak A of the reference',
                                         'Weak B of the reference', 'Strong B of the reference'], titles(fig)
    first = fig.axes[0]
    names = [t.get_text() for t in first.get_yticklabels()]
    assert names == ['Control: C1  (same class 100%)', 'Control: C2  (same class 94%)', 'KO: K1  (same class 88%)'], names
    # the Strong A panel: the first segment (Strong A) of each bar is the share kept, the second (Weak A) the rest
    widths = [p.get_width() for p in first.patches]
    assert widths[:3] == [1.0, 0.75, 0.5] and widths[3:6] == [0.0, 0.25, 0.5], widths


def oci_change():
    j = job('oci')
    panels = [dict(condition=c, reference_condition='control', x=x, y='signal', spearman=rho)
              for c, rho in [('A', 1), ('B', -1)] for x in ('corrected_oci_change', 'raw_oci_change')]
    write(j.out / 'associations.tsv', panels)
    write(j.out / 'paired.tsv', [dict(condition=r['condition'], reference_condition='control', x=r['x'],
                                     feature='signal', feature_value=k, delta=r['spearman'] * k * scale)
                                 for r, scale in zip(panels, [1, 2, 1, 2]) for k in [1, 2, 3]])
    fig, left = load('oci_change').draw([j], {}, plt, figures._read)
    assert not left and len(fig.axes) == 4
    for ax, slope in zip(fig.axes, [1, 2, -1, -2]):
        np.testing.assert_allclose(ax.collections[0].get_offsets(), [(k, k * slope) for k in [1, 2, 3]])
        assert ('A − control' if slope > 0 else 'B − control') in title(ax)


def load(name):
    return figures.load(catalog[name])                 # as hicrun renders it: its helpers on the path


FIXTURES = {f.__name__: f for f in (region_map, ratio_map, correlation_map, loop_pileup, region_tracks,
                                    scc_heatmap, domain_pileup, decay_curve,
                                    compartment_saddle, insulation_profile, library_qc, boundary_profile,
                                    differential_overview, compartment_transitions, oci_change)}
FIXTURES.update(profile_fixtures(job, write, load))
for name in catalog:
    if name not in FIXTURES:
        bad.append(f'figure {name}: no fixture in {Path(__file__).name} (every figure is drawn here once)')
        continue
    try:
        FIXTURES[name]()
    except Exception as error:      # noqa: BLE001 - every figure is reported
        import traceback
        bad.append(f'figure {name}: {type(error).__name__}: {error}\n{traceback.format_exc(limit=3)}')
    finally:
        plt.close('all')

if bad:
    print('\n'.join(bad))
    sys.exit(1)
print(f'{len(catalog)} figures checked')
