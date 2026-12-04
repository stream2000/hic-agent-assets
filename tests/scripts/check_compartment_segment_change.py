"""compartment_segment_change: the two held-out folds share complete segments and class-oriented contact terms; the
records the query gives for a centre-edge change: each reading's conclusion is its direction where the range of the
sample differences leaves out 0 (none where it holds 0); a reading under another rule (per base, the contact
preference, another cut) stands beside it only where its direction is the opposite one, declared with it as one
fork, which the page opens because the two conclusions differ."""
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
print('ok')
