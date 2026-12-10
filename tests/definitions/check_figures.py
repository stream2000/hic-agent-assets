"""The figures of figures/ (the pictures a session's report is drawn with, hicrun.figures): every definition names a
measure of the set and output files that measure writes, and every parameter has a default, a type, a level and a
source; every figure draws from a small synthetic set of its measure's tables (below, one fixture per figure: a new
figure needs one), and the drawn panels hold what the figure says they hold: the number its measure reports on each
condition's panel, one shared colour scale for the conditions, and a ratio panel that is the log2 ratio to the
reference. Run on the host with hicrun on PYTHONPATH and matplotlib (the HiCAgent Conda environment)."""
import csv
import math
import sys
from pathlib import Path

import matplotlib
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from hicrun import figures  # noqa: E402

root = Path(__file__).resolve().parents[2]
tmp = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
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
        files = {out.get('file') for out in (measure.get('outputs') or {}).values()}
        for read in figures.reads_of(figure, measure_name):
            if read not in files:
                bad.append(f'figure {name}: {measure_name} writes no {read} (it writes {", ".join(sorted(files))})')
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
    # reference= puts another condition in the denominator
    fig, _ = module.draw([j], figures.parameters(catalog['loop_pileup'], {'reference': 'TNF'}), plt, figures._read)
    assert panel(fig, 'log2 Control / TNF')[0][half, half] == -1.0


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
    write(j.out / 'ratios.tsv', rows)
    write(j.out / 'maps.tsv', [dict(map='merged_C', condition='Control', members='C1, C2'),
                               dict(map='merged_TNF', condition='TNF', members='T1')])
    e1 = []
    for sample, cond in (('C1', 'Control'), ('T1', 'TNF'), ('X1', 'Other')):
        t = job(sample + '-e1', cond)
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
        t.label, t.inputs = sample, {'map': source}
        write(t.out / 'track.tsv', [dict(chrom='chr1', start=s, end=s + 100, log2_insulation_score=value)
                                    for s in range(1000, 1300, 100)])
        ins.append(t)
    tracks = figures.track_jobs(catalog['region_tracks'], {'compartment_eigenvector': e1, 'insulation_track': ins}.get)
    tracks = {m: dict(spec, jobs=spec['jobs'] or []) for m, spec in tracks.items()}
    module = load('region_tracks')
    fig, left = module.draw([j], figures.parameters(catalog['region_tracks']), plt, figures._read, tracks)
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
    (_, s1, c1), (_, s2, c2), (_, s3, c3) = data['log2 insulation']
    assert c1 == c2 != c3 and s1 != s2 and data['E1'][1][1:] == (s3, c3)
    notes = [t.get_text() for t in rows['log2 insulation'].texts]
    assert notes == ['C2: other settings'], notes                     # C1's own map before its drawn copy
    assert [t.get_text() for t in rows['E1'].texts] == ['no run on C2']
    legend = [t.get_text() for a in fig.axes if a.get_legend() for t in a.get_legend().get_texts()]
    assert legend == ['Control', 'C1', 'C2', 'TNF', 'T1', ''], legend
    assert fig.axes[0].get_xlim() == (1000.0, 1300.0)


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
    assert t[0] == 'Control (1 map)\ndomain/flank O/E 2.00/0.80' and t[1] == 'TNF (1 map)\ndomain/flank O/E 4.00/0.80', t
    ratio, _ = panel(fig, 'log2 TNF / Control')
    assert ratio[4, 4] == 1.0 and ratio[0, 0] == 0.0


def decay_curve():
    jobs = []
    for sample, cond in (('C1', 'Control'), ('C2', 'Control'), ('T1', 'TNF')):
        j = job(sample, cond)
        write(j.out / 'curve.tsv', [dict(distance_bp=10 ** k, ps=10.0 ** -k) for k in range(3, 8)])
        write(j.out / 'derivative.tsv', [dict(distance_bp=10 ** k, slope=-1.0) for k in range(3, 8)])
        write(j.out / 'summary.tsv', [dict(deriv_max_below_1mb_bp=1e5)])
        jobs.append(j)
    fig, _ = load('decay_curve').draw(jobs, figures.parameters(catalog['decay_curve']), plt, figures._read)
    lines = fig.axes[0].get_lines()
    assert lines[0].get_color() == lines[1].get_color() != lines[2].get_color()     # one colour a condition
    assert lines[0].get_linestyle() != lines[1].get_linestyle()


def compartment_saddle():
    jobs = []
    for sample in ('C1', 'T1'):
        j = job(sample)
        write(j.out / 'saddle.tsv', [dict(bin='', a=0, b=1), dict(bin=0, a=2.0, b=0.5), dict(bin=1, a=0.5, b=2.0)])
        write(j.out / 'strength.tsv', [dict(strength=4.0, strength_product=16.0)])
        j.reading = 'own'          # the query step that made the job (hicrun.figures.jobs_of)
        jobs.append(j)
    fig, _ = load('compartment_saddle').draw(jobs, figures.parameters(catalog['compartment_saddle']), plt,
                                            figures._read)
    # the panel names the map and its reading, and prints the number the page reads (strength_product)
    assert titles(fig)[0] == 'C1 (own)\nAA×BB/AB² 16', titles(fig)


def insulation_profile():
    j = job('ins')
    write(j.out / 'profile.tsv', [dict(set='boundaries', sample=s, condition=c, offset_bp=o, mean=-0.5 if o == 0 else 0)
                                  for s, c in (('C1', 'Control'), ('T1', 'TNF')) for o in (-100, 0, 100)])
    fig, _ = load('insulation_profile').draw([j], figures.parameters(catalog['insulation_profile']), plt, figures._read)
    assert [line.get_label() for line in fig.axes[0].get_lines() if not line.get_label().startswith('_')] == \
        ['Control', 'TNF']


def load(name):
    return figures.load(catalog[name])                 # as hicrun renders it: its helpers on the path


FIXTURES = {f.__name__: f for f in (loop_pileup, region_tracks, scc_heatmap, domain_pileup, decay_curve,
                                    compartment_saddle, insulation_profile)}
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
