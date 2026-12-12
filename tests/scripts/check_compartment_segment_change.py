"""Held-out folds share complete segments and class-oriented contact terms. Both E1 scales appear together for
both weightings. Opposite directions are marked on the scale row. Comparisons with other tracks, cuts or
weightings still open forks when the sample-difference ranges support opposite directions."""
import csv
import importlib.util
import sys
import math
from pathlib import Path

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('sc', here.parents[1] / 'queries' / 'compartment_segment_change.py')
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)
RES = 100000
scopes = {"chr1": "autosomes"}


def write(path, rows):
    with path.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    return path


# four segments a class on chr1, five bins each (pieces 5: one bin a part), the last B segment 10 bins (two a part)
segs, start = [], 0
for cls in 'AB':
    for i in range(4):
        n = 10 if (cls == 'B' and i == 3) else 5
        segs.append((cls, start, n))
        start += n * RES


def part_rows(cls, part):
    out = []
    for c, s, n in segs:
        if c != cls:
            continue
        w = n // 5 * RES
        name = f'chr1:{s}-{s + n * RES}'
        if part == 'centre':
            out.append({'chrom': 'chr1', 'start': s + 2 * w, 'end': s + 3 * w, 'name': name})
        else:
            out += [{'chrom': 'chr1', 'start': s, 'end': s + w, 'name': name},
                    {'chrom': 'chr1', 'start': s + 4 * w, 'end': s + 5 * w, 'name': name}]
    return out


class Segs:
    def table(self, name):
        cls, part = name.split('_')
        return write(root / f'seg_{name}.tsv', part_rows(cls, part))


every = {('chr1', b) for b in range(0, start, RES)}
first_a2 = segs[1][1]
sites, cover = sc.supported_sites(Segs(), every - {('chr1', first_a2)}, RES, root, 'half1', scopes)
a = next(c for c in cover if c['class'] == 'A')
assert (a['segments'], a['segments_read']) == (4, 3)
dropped = f'chr1:{first_a2}-{first_a2 + 5 * RES}'
assert all(dropped not in sites[part].read_text() for part in ('A_centre', 'A_edge'))

samples = [('c1', 'ctrl'), ('c2', 'ctrl'), ('c3', 'ctrl'), ('k1', 'kd'), ('k2', 'kd'), ('k3', 'kd')]


def per_site(shift):
    out = []
    for name, cond in samples:
        for cls in 'AB':
            for part in ('centre', 'edge'):
                for r in part_rows(cls, part):
                    v = {('A', 'centre'): 0.8, ('A', 'edge'): 0.4, ('B', 'centre'): -0.8, ('B', 'edge'): -0.4}[cls, part]
                    if cond == 'kd' and (cls, part) == ('B', 'edge'):
                        v -= shift
                    out.append({'set': f'{cls}_{part}', 'site': r['name'], 'chrom': 'chr1', 'start': r['start'],
                                'end': r['end'], 'sample': name, 'condition': cond, 'center': v})
    return out


fold_rows = []
for fold, shift in (('half1', 0.1), ('half2', 0.3)):
    e1 = per_site(shift)
    e1_rms = [{**r, 'center': r['center'] * 2.0} for r in e1]
    to_a = [{**r, 'center': r['center'] + 1.0} for r in e1]
    to_b = [{**r, 'center': 1.0} for r in e1]
    fold_rows.extend({'fold': fold, **r} for r in sc.profile_values(
        {'E1': e1, 'E1_unit_rms': e1_rms, 'log2_to_A': to_a, 'log2_to_B': to_b}, scopes))
rows = sc.average_folds(fold_rows)
by = {(r['sample'], r['track'], r['weighting']): r for r in rows}
for weighting in ('segment', 'bp'):
    for track in ('E1', 'contact'):
        ref = by['c1', track, weighting]
        cond = by['k1', track, weighting]
        assert math.isclose(ref['B_centre'] - ref['B_edge'], 0.4)
        assert math.isclose(cond['B_centre_minus_edge'], 0.2)
    assert math.isclose(by['c1', 'E1_unit_rms', weighting]['B_centre_minus_edge'], 0.8)
    assert math.isclose(by['k1', 'E1_unit_rms', weighting]['B_centre_minus_edge'], 0.4)
    for r in (by[sample, 'contact', weighting] for sample, _ in samples):
        for v in sc.VALUES:
            assert math.isclose(r[v], r[f'{v}_same'] - r[f'{v}_opposite'], abs_tol=1e-12)

# tracks_table: per-chromosome unit_rms removes any positive chromosome scale factor and sets RMS = 1
from types import SimpleNamespace
h_s1 = write(root / 'h_s1.tsv', [
    {'chrom': 'chr1', 'start': 0, 'end': RES, 'E1_half1': 0.3},
    {'chrom': 'chr1', 'start': RES, 'end': 2 * RES, 'E1_half1': -0.4},
    {'chrom': 'chr2', 'start': 0, 'end': RES, 'E1_half1': 0.6},
    {'chrom': 'chr2', 'start': RES, 'end': 2 * RES, 'E1_half1': -0.8},
])
h_s2 = write(root / 'h_s2.tsv', [
    {'chrom': 'chr1', 'start': 0, 'end': RES, 'E1_half1': 0.6},   # 2x scaled chr1 -> identical unit_rms
    {'chrom': 'chr1', 'start': RES, 'end': 2 * RES, 'E1_half1': -0.8},
    {'chrom': 'chr2', 'start': 0, 'end': RES, 'E1_half1': 0.15},  # 0.25x scaled chr2 -> identical unit_rms
    {'chrom': 'chr2', 'start': RES, 'end': 2 * RES, 'E1_half1': -0.2},
])
r_common = [
    {'chrom': 'chr1', 'start': 0, 'end': RES, 'to_A': 2.0, 'to_B': 1.0, 'score': 1.0},
    {'chrom': 'chr1', 'start': RES, 'end': 2 * RES, 'to_A': 1.0, 'to_B': 2.0, 'score': -1.0},
    {'chrom': 'chr2', 'start': 0, 'end': RES, 'to_A': 2.0, 'to_B': 1.0, 'score': 1.0},
    {'chrom': 'chr2', 'start': RES, 'end': 2 * RES, 'to_A': 1.0, 'to_B': 2.0, 'score': -1.0},
]
r_s1 = write(root / 'r_s1.tsv', r_common)
r_s2 = write(root / 'r_s2.tsv', r_common)
t_path, shared = sc.tracks_table(
    {'s1': h_s1, 's2': h_s2}, {'s1': r_s1, 's2': r_s2},
    [SimpleNamespace(name='s1', condition='ctrl'), SimpleNamespace(name='s2', condition='kd')],
    1, root / 'tracks_test.tsv',
)
assert len(shared) == 4
t_rows = list(csv.DictReader(t_path.open(), delimiter='\t'))
for chrom in ('chr1', 'chr2'):
    for samp in ('s1', 's2'):
        vals = [float(r['E1_unit_rms']) for r in t_rows if r['chrom'] == chrom and r['sample'] == samp]
        assert math.isclose(math.sqrt(sum(v * v for v in vals) / len(vals)), 1.0, rel_tol=1e-12), vals
    s1_vals = [float(r['E1_unit_rms']) for r in t_rows if r['chrom'] == chrom and r['sample'] == 's1']
    s2_vals = [float(r['E1_unit_rms']) for r in t_rows if r['chrom'] == chrom and r['sample'] == 's2']
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(s1_vals, s2_vals)), (s1_vals, s2_vals)

# A missing contact in one sample drops the bin from both profiles but not from either E1 denominator.
r_masked = write(root / 'r_masked.tsv', [{**r_common[0], 'score': ''}, *r_common[1:]])
t_path, shared = sc.tracks_table(
    {'s1': h_s1, 's2': h_s2}, {'s1': r_masked, 's2': r_s2},
    [SimpleNamespace(name='s1', condition='ctrl'), SimpleNamespace(name='s2', condition='kd')],
    1, root / 'tracks_masked.tsv',
)
assert len(shared) == 3 and ('chr1', 0) not in shared
kept = [r for r in sc._read(t_path) if r['chrom'] == 'chr1']
assert len(kept) == 2
assert all(math.isclose(float(r['E1_unit_rms']), -0.4 / math.sqrt(0.125)) for r in kept)

from hicrun import page as hicpage  # noqa: E402
from _fixture import page_of  # noqa: E402


def effect(cut, value, estimate, low, high):
    return {'pieces': cut[0], 'min_bins': cut[1], 'track': 'E1', 'scope': 'autosomes',
            'weighting': 'segment', 'value': value, 'effect': estimate,
            'sample_difference_low': low, 'sample_difference_high': high}


main, alternate = (5, 5), (3, 5)
assert sc.cuts({'pieces': 5, 'min_bins': 5}) == [main]
assert alternate in sc.cuts({'pieces': 5, 'min_bins': 5, 'pieces_across': [3]})
edge, contrast = 'B_edge', 'B_centre_minus_edge'
key = lambda cut, value: (*cut, 'E1', 'autosomes', 'segment', value)
reading_key = lambda cut, value: 'centre_edge:' + ':'.join(map(str, key(cut, value)))


def records(effects):
    """{reading key: conclusion}, the forks: the records of the centre-edge section."""
    R, F, _ = sc._records([{'scope': 'autosomes'}], [], {}, 'ctrl', 'kd', [main, alternate], effects)
    page_of(R, F)
    return {r['key']: r['conclusion'] for r in R if r['key'].startswith('centre_edge:')}, F, {r['key']: r for r in R}


# both ranges hold 0: no conclusion, the other cut not beside it, no fork
effects = {key(main, edge): effect(main, edge, -0.1, -0.2, 0.1),
           key(alternate, edge): effect(alternate, edge, 0.1, -0.1, 0.2)}
said, F, _ = records(effects)
assert said == {reading_key(main, edge): ''} and F == [], (said, F)
# the main range leaves out 0 (down), the other cut's holds it: a direction, no fork
effects[key(main, edge)]['sample_difference_high'] = -0.05
said, F, _ = records(effects)
assert said == {reading_key(main, edge): 'down'} and F == [], (said, F)
# the other cut goes up: it stands beside the main one, one fork of the two, open on the page; the contrast whose two
# cuts agree (both down) has no fork
effects[key(alternate, edge)]['sample_difference_low'] = 0.05
effects[key(main, contrast)] = effect(main, contrast, -0.2, -0.3, -0.1)
effects[key(alternate, contrast)] = effect(alternate, contrast, -0.1, -0.2, -0.05)
said, F, by_key = records(effects)
assert said == {reading_key(main, edge): 'down', reading_key(alternate, edge): 'up', reading_key(main, contrast): 'down'}, said
assert [f['readings'] for f in F] == [[reading_key(main, edge), reading_key(alternate, edge)]], F
assert F[0]['status'] == 'open' and F[0]['choose_by'] and hicpage.opens(F[0], by_key), F

# Both scales appear even on agreement and when one range crosses zero.
def effect_track(track, value, estimate, low, high):
    return {'pieces': main[0], 'min_bins': main[1], 'track': track, 'scope': 'autosomes',
            'weighting': 'segment', 'value': value, 'effect': estimate,
            'sample_difference_low': low, 'sample_difference_high': high}


k_raw = (*main, 'E1', 'autosomes', 'segment', edge)
k_rms = (*main, 'E1_unit_rms', 'autosomes', 'segment', edge)
k_raw_c = (*main, 'E1', 'autosomes', 'segment', contrast)
k_rms_c = (*main, 'E1_unit_rms', 'autosomes', 'segment', contrast)
rk = lambda k: 'centre_edge:' + ':'.join(map(str, k))
e_scale = {
    k_raw: effect_track('E1', edge, -0.01, -0.02, -0.005),
    k_rms: effect_track('E1_unit_rms', edge, +0.02, +0.01, +0.03),
    k_raw_c: effect_track('E1', contrast, -0.05, -0.08, -0.02),
    k_rms_c: effect_track('E1_unit_rms', contrast, -0.07, -0.10, -0.04),
}
k_bp = (*k_raw[:4], 'bp', edge)
k_bp_rms = (*k_rms[:4], 'bp', edge)
k_contact = (*main, 'contact', 'autosomes', 'segment', edge)
e_scale[k_bp] = dict(e_scale[k_raw], weighting='bp')
e_scale[k_bp_rms] = dict(e_scale[k_rms], weighting='bp')
e_scale[k_contact] = effect_track('contact', edge, -0.03, -0.04, -0.02)
for scale in ('raw', 'unit_rms'):
    R, F, _ = sc._records([{'scope': 'autosomes'}], [], {}, 'ctrl', 'kd', [main], e_scale, e1_scale=scale)
    page = page_of(R, F).text
    assert [r['key'] for r in R] == list(map(rk, (k_raw, k_rms, k_contact, k_raw_c, k_rms_c, k_bp, k_bp_rms)))
    assert 'compartment amplitude' in R[0]['label'] and 'shape only' in R[1]['label']
    assert 'per base' in R[-1]['section'] and all(r['table'] == 'values.tsv' for r in R)
    assert [r['key'] for r in R if 'opposite direction to raw E1' in r['basis']] == [rk(k_rms), rk(k_bp_rms)]
    assert page.count('opposite direction to raw E1') == 2
    # The parameter still selects which track to compare against contact preference.
    assert [f['readings'] for f in F] == ([[rk(k_rms), rk(k_contact)]] if scale == 'unit_rms' else [])
    assert all('by track' in f['by'] for f in F)

e_scale[k_rms]['sample_difference_low'] = -0.01
said, _, by_key = records(e_scale)
assert said[rk(k_rms)] == '' and 'opposite direction' not in by_key[rk(k_rms)]['basis']
assert by_key[rk(k_rms)]['basis'] == '[-0.01, +0.03]'

# With a single map per side both scales still report a number, without a degenerate range.
single = {k: dict(e_scale[k], reference_libraries=1, condition_libraries=1,
                  sample_difference_low=e_scale[k]['effect'], sample_difference_high=e_scale[k]['effect'])
          for k in (k_bp, k_bp_rms)}
_, F, by_key = records(single)
assert not F and [r['value'] for r in by_key.values()] == ['-0.01', '+0.02']
assert all('single value (one map per side)' in r['basis'] and '[' not in r['basis'] for r in by_key.values())
assert 'opposite direction' in by_key[rk(k_bp_rms)]['basis']
print('ok')
