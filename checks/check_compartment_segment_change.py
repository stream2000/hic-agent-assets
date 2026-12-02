"""compartment_segment_change: the host-side steps between the measures. Segments are kept only where the centre and
both edges have a value in every sample; per sample a segment's two edges are one edge, B is read with its sign turned
(so a larger value is further into the class), per segment and per base; the two folds are averaged per sample; a
change put only at the B edges reads as a B centre-minus-edge change and nothing in A; the answer block names a class
whose sign differs by weighting or by track. The measures are stubbed: they have their own checks."""
import csv
import importlib.util
import sys
from pathlib import Path

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('sc', here.parent / 'queries' / 'compartment_segment_change.py')
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)
RES = 100000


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
sites, cover = sc.supported_sites(Segs(), every, RES, root, 'half1')
assert all(c['segments_read'] == c['segments'] == 4 for c in cover), cover
# one edge bin of the second A segment missing in some sample: that segment leaves the centre and the edge sets
first_a2 = segs[1][1]
sites, cover = sc.supported_sites(Segs(), every - {('chr1', first_a2)}, RES, root, 'half1')
a = next(c for c in cover if c['class'] == 'A')
assert (a['segments'], a['segments_read']) == (4, 3), cover
kept = {r['name'] for r in csv.DictReader(open(sites['A_centre']), delimiter='\t')}
assert f'chr1:{first_a2}-{first_a2 + 5 * RES}' not in kept and len(kept) == 3
assert len(list(csv.DictReader(open(sites['A_edge']), delimiter='\t'))) == 6

# per_site rows: A centre 0.8, edge 0.4; B centre -0.8, edge -0.4; the condition goes further into B at the B edges only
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


rows = sc.per_sample(per_site(0.2))
by = {(r['sample'], r['weighting']): r for r in rows}
for w in ('segment', 'bp'):
    assert abs(by['c1', w]['B_centre'] - 0.8) < 1e-9 and abs(by['c1', w]['B_edge'] - 0.4) < 1e-9, by['c1', w]
    assert abs(by['c1', w]['B_centre_minus_edge'] - 0.4) < 1e-9 and abs(by['k1', w]['B_centre_minus_edge'] - 0.2) < 1e-9
    assert abs(by['k1', w]['A_centre_minus_edge'] - by['c1', w]['A_centre_minus_edge']) < 1e-9
# per base against per segment: a longer segment weighs more per base only
uneven = per_site(0.0)
for r in uneven:
    if r['set'] == 'B_centre' and r['site'].startswith(f'chr1:{segs[7][1]}-'):
        r['center'] = -2.0                      # the long B segment's centre
one = {(r['sample'], r['weighting']): r for r in sc.per_sample(uneven)}
assert abs(one['c1', 'segment']['B_centre'] - (0.8 * 3 + 2.0) / 4) < 1e-9, one['c1', 'segment']
assert abs(one['c1', 'bp']['B_centre'] - (0.8 * 3 + 2.0 * 2) / 5) < 1e-9, one['c1', 'bp']

# the two folds averaged per sample; a key read in one fold only is left out
fold = [{'fold': f, 'track': 'E1', **r} for f in ('half1', 'half2') for r in rows]
fold += [{'fold': 'half1', 'track': 'contact', **rows[0]}]
avg = sc.average_folds(fold)
assert len(avg) == len(rows) and all(r['track'] == 'E1' for r in avg)


# the answer block on stubbed comparisons: the B change reads, A does not; opposite signs by weighting name a fork
class Compared:
    def __init__(self, effect, p=None):
        self.rows = [{'contrast': 'kd vs ctrl', 'primary': 'True', 'effect': effect, 'p': '' if p is None else p,
                      'test': 'exact permutation', 'p_floor': 0.1}]


def comparisons(b_bp=-0.2):
    out = {}
    for track in ('E1', 'contact'):
        for w in ('segment', 'bp'):
            for v in sc.VALUES:
                e = 0.0
                if v in ('B_centre_minus_edge',):
                    e = -0.2 if w == 'segment' else b_bp
                if v == 'B_edge':
                    e = 0.2
                out[(track, 'autosomes', w, v)] = Compared(e, p=0.1)
    return out


params = {'pieces': 5, 'min_bins': 5, 'resolution': RES}
cover = [{'fold': 'half1', 'class': 'A', 'scope': 'autosomes', 'segments': 4, 'segments_read': 4},
         {'fold': 'half2', 'class': 'A', 'scope': 'autosomes', 'segments': 4, 'segments_read': 3}]
forks = []
block = '\n'.join(sc._answer(params, avg, cover, comparisons(), 'ctrl', 'kd', forks))
print(block)
main = next(x for x in block.splitlines() if x.startswith('- Main reading, E1'))
assert 'A centre minus edge per segment +0 (p 0.1)' in main and 'B centre minus edge per segment -0.2 (p 0.1), per base -0.2 (p 0.1)' in main, main
assert 'B edge +0.2' in main, main
assert 'A autosomes 4 of 4, 3 of 4 segments (fold 1, fold 2)' in block, block
assert '- Main reading, contact preference' in block and not forks, forks
sc._answer(params, avg, cover, comparisons(b_bp=0.1), 'ctrl', 'kd', forks)
assert [f['object'] for f in forks] == ['B centre against edge by weighting (E1)', 'B centre against edge by weighting (contact)'], forks

# the whole classes of the held-out half: each sample's two folds averaged, B read with its sign turned in the answer
whole = sc.whole_class([{'fold': f, 'sample': 'c1', 'condition': 'ctrl', 'A_mean': a, 'B_mean': b, 'segregation': a - b}
                        for f, a, b in (('half1', 0.4, -0.5), ('half2', 0.6, -0.3))]
                       + [{'fold': 'half1', 'sample': 'k1', 'condition': 'kd', 'A_mean': 1, 'B_mean': -1, 'segregation': 2}])
assert len(whole) == 1 and abs(whole[0]['A_mean'] - 0.5) < 1e-12 and abs(whole[0]['segregation'] - 0.9) < 1e-12, whole

# the cuts: the main one first, then pieces_across at the main min_bins and min_bins_across at the main pieces; a
# length shorter than the main pieces is read at as many pieces (a segment needs a bin in each piece)
settings = sc.cuts({'pieces': 5, 'min_bins': 5, 'pieces_across': [3, 5], 'min_bins_across': [3, 10]})
assert settings == [(5, 5), (3, 5), (3, 3), (5, 10)], settings
assert sc.cuts({'pieces': 3, 'min_bins': 3, 'pieces_across': [5], 'min_bins_across': []}) == [(3, 3), (5, 5)]
assert sc.cuts({'pieces': 5, 'min_bins': 5, 'pieces_across': [], 'min_bins_across': []}) == [(5, 5)]


def with_cuts(turn_at=None):
    out = {**comparisons(), ('whole', 'A_mean'): Compared(-0.05, p=0.1), ('whole', 'B_mean'): Compared(-0.02, p=0.4),
           ('whole', 'segregation'): Compared(-0.03, p=0.2)}
    for pc, mb in settings[1:]:
        for track in ('E1', 'contact'):
            for w in ('segment', 'bp'):
                for cls in 'AB':
                    e = -0.2 if cls == 'B' else 0.05
                    if (pc, mb) == turn_at and cls == 'B':
                        e = 0.1
                    out[('across', pc, mb, track, w, f'{cls}_centre_minus_edge')] = Compared(e, p=0.1)
    return out


forks = []
block = '\n'.join(sc._answer(params, avg, cover, with_cuts(), 'ctrl', 'kd', forks, settings))
lines = block.splitlines()
first = next(i for i, x in enumerate(lines) if x.startswith('- '))
assert lines[first].startswith('- Main reading, the contact preference of the whole classes'), lines[first]
assert 'A -0.05 (p 0.1), B (sign turned) +0.02 (p 0.4), segregation (A minus B) -0.03 (p 0.2)' in lines[first], lines[first]
across = next(x for x in lines if x.startswith('- Across the cut and the segment length (E1'))
assert 'B centre minus edge main pieces 5 min_bins 5 -0.2 (p 0.1), pieces 3 min_bins 5 -0.2 (p 0.1)' in across, across
assert 'B centre minus edge' in across and across.count('the sign holds at every cut') == 1, across  # A is 0 at main
assert 'The answer gives the main cut and says whether the direction holds' in across and not forks, forks
assert 'Not run: another resolution' in block and 'pieces_across' not in block, block
forks = []
sc._answer(params, avg, cover, with_cuts(turn_at=(5, 10)), 'ctrl', 'kd', forks, settings)
assert [f['object'] for f in forks] == ['B centre against edge by cut (E1)', 'B centre against edge by cut (contact)'], forks
assert 'pieces 5 min_bins 10 +0.1' in forks[0]['text'], forks[0]
print('ok')
