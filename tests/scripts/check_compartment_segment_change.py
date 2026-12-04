"""Two held-out folds share complete segments, class-oriented contact terms and a single direction rule."""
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
    to_a = [{**r, 'center': r['center'] + 1.0} for r in e1]
    to_b = [{**r, 'center': 1.0} for r in e1]
    fold_rows.extend({'fold': fold, **r} for r in sc.profile_values(
        {'E1': e1, 'log2_to_A': to_a, 'log2_to_B': to_b}, scopes))
rows = sc.average_folds(fold_rows)
by = {(r['sample'], r['track'], r['weighting']): r for r in rows}
for weighting in ('segment', 'bp'):
    for track in ('E1', 'contact'):
        ref = by['c1', track, weighting]
        cond = by['k1', track, weighting]
        assert math.isclose(ref['B_centre'] - ref['B_edge'], 0.4)
        assert math.isclose(cond['B_centre_minus_edge'], 0.2)
    for r in (by[sample, 'contact', weighting] for sample, _ in samples):
        for v in sc.VALUES:
            assert math.isclose(r[v], r[f'{v}_same'] - r[f'{v}_opposite'], abs_tol=1e-12)

def effect(cut, value, estimate, low, high):
    return {'pieces': cut[0], 'min_bins': cut[1], 'track': 'E1', 'scope': 'autosomes',
            'weighting': 'segment', 'value': value, 'effect': estimate,
            'sample_difference_low': low, 'sample_difference_high': high}

main, alternate = (5, 5), (3, 5)
assert sc.cuts({'pieces': 5, 'min_bins': 5}) == [main]
assert alternate in sc.cuts({'pieces': 5, 'min_bins': 5, 'pieces_across': [3]})
edge = 'B_edge'
key = lambda cut, value: (*cut, 'E1', 'autosomes', 'segment', value)
effects = {key(main, edge): effect(main, edge, -0.1, -0.2, 0.1),
           key(alternate, edge): effect(alternate, edge, 0.1, -0.1, 0.2)}
assert not list(sc._direction_forks(effects, [main, alternate]))
effects[key(main, edge)]['sample_difference_high'] = -0.05
assert not list(sc._direction_forks(effects, [main, alternate]))
effects[key(alternate, edge)]['sample_difference_low'] = 0.05
contrast = 'B_centre_minus_edge'
effects[key(main, contrast)] = effect(main, contrast, -0.2, -0.3, -0.1)
effects[key(alternate, contrast)] = effect(alternate, contrast, -0.1, -0.2, -0.05)
assert {tuple(r['items']) for r in sc._direction_forks(effects, [main, alternate])} == {(edge,)}
print('ok')
