"""Cross-file BED joins, including the coordinate-only gene input and the rotation background."""
import sys
from pathlib import Path

from _fixture import job, parameters, result_table
from _hic import name_map

root = Path(sys.argv[1])
params = parameters('genes_near_boundaries', max_distance=0, n_permutations=5, rotation_draws=5)


def check(label, gene, bed, start=110, extra='', background='', disjoint=None):
    inputs = {}
    for key, text in {
        'genes': f'chrom\tstart\tend\tstrand\tgene_id\n{gene}\t100\t200\t+\tA\n{gene}\t300\t400\t-\tB\n',
        'test_genes': f'{bed}\t100\t200\n',
        'boundaries': f'{bed}\t{start}\t{start + 10}\n' + extra,
        'background_boundaries': f'{gene}\t{start}\t{start + 10}\n{gene}\t350\t360\n' + background,
    }.items():
        path = root / (key + '.tsv')
        path.write_text('scaffold\t300\t310\n' if key == disjoint else text)
        inputs[key] = path
    res = job(root / label, 'genes_near_boundaries.py', inputs, params)
    if extra or background:
        assert res['facts']['n_test_boundaries'] == 1 + bool(extra)
        assert res['facts']['n_background_boundaries'] == 2 + bool(background)
        kind, n = ('test', 2) if extra else ('background', 3)
        assert any(f'1 of {n} {kind} boundaries' in note for note in res['notes']), res['notes']
    return result_table(res, 'profile').iloc[0]


for i, (gene, bed) in enumerate([('1', 'chr1'), ('chr1', '1'), ('MT', 'chrM')]):
    row = check(str(i), gene, bed)
    assert row.n_genes_near == row.n_test_genes_near == 1 and row.rotation_null_mean >= 0
assert check('apart', 'chr1', '1', start=210).n_genes_near == 0
for key in ('extra', 'background'):
    partial = check('partial-' + key, '1', 'chr1', **{key: 'scaffold\t300\t310\n'})
    assert partial.n_genes_near == partial.n_test_genes_near == 1
# Keep test_genes valid so the disjoint check actually reaches each of the two boundary joins.
for key in ('boundaries', 'background_boundaries'):
    try:
        check('disjoint-' + key, '1', 'chr1', disjoint=key)
    except ValueError as exc:
        assert str(exc).startswith(key + ' ') and 'scaffold' in str(exc) and '1 (without chr)' in str(exc), exc
    else:
        raise AssertionError(key)

assert name_map(['1', 'chr1'], ['chr1', '1']) == {'1': '1', 'chr1': 'chr1'}
assert name_map(['Xmat', 'Xpat', 'X'], ['chrXmat', 'chrXpat']) == {'Xmat': 'chrXmat', 'Xpat': 'chrXpat'}
try:
    name_map(['M'], ['MT', 'chrM'])
except ValueError as exc:
    assert 'MT' in str(exc) and 'chrM' in str(exc)
else:
    raise AssertionError('an ambiguous alias must not pick the first contig')

# Averaging tracks should count the same bin twice even where the second file uses another spelling.
tracks = []
for label, chrom, value in [('a', '1', 1), ('b', 'chr1', 3)]:
    path = root / f'{label}.tsv'
    path.write_text(f'chrom\tstart\tend\tE1\n{chrom}\t0\t100\t{value}\n')
    tracks.append({'label': label, 'path': path})
mean = job(root / 'mean', 'track_mean.py', {'tracks': tracks}, {'column': 'E1', 'min_samples': 2})
bins = result_table(mean, 'reference')
assert len(bins) == 1 and bins.iloc[0].E1 == 2 and bins.iloc[0].n_samples == 2

# The subset is an exact member even across spellings. The remaining item shares its chromosome block.
sites, loops = {}, {}
for name, chrom in [('subset', 'chr1'), ('all', '1')]:
    sites[name], loops[name] = root / f'{name}.bed', root / f'{name}.bedpe'
    sites[name].write_text(f'{chrom}\t10\t20\n' + ('1\t50\t60\n' if name == 'all' else ''))
    loops[name].write_text(f'{chrom}\t10\t20\t{chrom}\t30\t40\n' +
                           ('1\t70\t80\t1\t90\t100\n' if name == 'all' else ''))
for direction in ('sites_at_anchors', 'loops_at_sites'):
    res = job(root / direction, 'anchor_overlap.py', {'sites': sites, 'loops': loops},
              parameters('anchor_overlap', direction=direction, against='all', anchor_flank_bp=0))
    tests = result_table(res, 'tests')
    assert len(tests) == 2 and (tests.comparison == 'subset vs the rest of all').all(), tests
    assert (tests.a_overlapping == 1).all() and (tests.b_not == 1).all() and (tests.b_overlapping == 0).all()
    assert (tests.share_difference_blocks == 1).all()
    assert 'exact coordinates 1/1, overlap of at least 1 bp 1/1' in res['facts']['on_these_data'][0]

# Aliases in a single set are ambiguous, even when the two names occur on different ends of a loop.
for kind, data, spellings in [('sites', '1\t10\t20\nchr1\t50\t60\n', ('1', 'chr1')),
                              ('loops', 'chrM\t10\t20\tMT\t30\t40\n', ('chrM', 'MT'))]:
    path = root / f'mixed-{kind}.tsv'
    path.write_text(data)
    inputs = {'sites': sites, 'loops': loops, kind: {'mixed': path}}
    try:
        job(root / f'mixed-{kind}', 'anchor_overlap.py', inputs, parameters('anchor_overlap'))
    except ValueError as exc:
        assert f'{kind} mixed' in str(exc) and all(repr(c) in str(exc) for c in spellings), exc
    else:
        raise AssertionError(f'two spellings merged within {kind} mixed')

# Check a partial miss even when the shorter track comes first. Sites outside every track still count as left out.
p = parameters('site_track_profile', column='E1', flank=0, grid='track_bins')
loci = root / 'loci.bed'
loci.write_text('chr1\t10\t20\nchr3\t10\t20\n')
inputs = {'sites': {'loci': loci}, 'tracks': tracks}
profile = result_table(job(root / 'aliases', 'site_track_profile.py', inputs, p), 'summary')
assert profile.center.tolist() == [1, 3] and profile.n_left_out.tolist() == [1, 1]
loci.write_text('chr1\t10\t20\nchr2\t10\t20\n')
tracks[0]['path'].write_text('chrom\tstart\tend\tE1\n1\t0\t100\t1\n2\t0\t100\t2\n')
for i in range(2):
    try:
        job(root / f'miss{i}', 'site_track_profile.py', inputs, p)
    except ValueError as exc:
        assert 'track b lacks chromosome 2' in str(exc) and 'set loci' in str(exc), exc
        assert 'assembly' not in str(exc), exc
    else:
        raise AssertionError('track b lacks chromosome 2')
    tracks.reverse()
tracks[1]['path'].write_text('chrom\tstart\tend\tE1\n1\t0\t100\t1\nchr1\t0\t100\t3\n')
try:
    job(root / 'duplicate', 'site_track_profile.py', inputs, p)
except ValueError as exc:
    assert 'track b' in str(exc) and "'1'" in str(exc) and "'chr1'" in str(exc), exc
else:
    raise AssertionError('a duplicate spelling overwrote the track')

# Exact names win even when stripping the prefix a second time would change the contig.
tracks[0]['path'].write_text('chrom\tstart\tend\tE1\nchrChromosome1\t0\t100\t7\n')
loci.write_text('chrChromosome1\t10\t20\n')
res = job(root / 'exact', 'site_track_profile.py', dict(inputs, tracks=tracks[:1]), p)
assert result_table(res, 'summary').center.tolist() == [7]
