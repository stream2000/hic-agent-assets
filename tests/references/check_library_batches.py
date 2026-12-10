"""library_batches: cis_fraction, the band shares and the long-range cis shares (long_cis_share of the cis contacts,
long_cis_fraction of all contacts, at long_range_bp and at every band edge in far_cis.tsv) equal a direct count over
the cooler pixel table; a long_range_bp between two edges leaves the band shares as they were.

Pipeline QC (row pipeline-qc): a small .pairs file run through `pairtools dedup --mark-dups --output-stats` as
CustardPy runs it (custardpy_cooler_subfunc.sh:34-37), and that stats file through CustardPy's get_qc.py (subfunc.sh:43)
to mapping_stats.txt. Given s0 the pairtools stats and s1 the mapping_stats.txt (s2 none), the recipe's dup_fraction
and pairs_cis_fraction equal pairtools' summary/frac_dups and summary/frac_cis, and mapped_fraction, valid_fraction
and the counts equal get_qc.py's rows (its percentages to their two decimals); s2 says "not available"; the
per-condition table holds the mean of each column over the condition's samples. The stats files are copied to
tests/data/library_batches/ for the row."""
import subprocess
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import BIN, N, job, parameters, result_table

root = Path(sys.argv[1])
rng = np.random.default_rng(5)
bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN)
maps = []
for k, trans_scale in enumerate((1, 3, 6)):
    pixels = [(i, j, int(rng.poisson(30 / (1 + j - i))) + 1) for c in range(2) for i in range(c * N, (c + 1) * N)
              for j in range(i, (c + 1) * N)]
    pixels += [(i, j, int(rng.poisson(trans_scale)) + 1) for i in range(N) for j in range(N, 2 * N)]
    pixels = pd.DataFrame(pixels, columns=['bin1_id', 'bin2_id', 'count'])
    path = root / f'map{k}.cool'
    cooler.create_cooler(str(path), bins, pixels)
    maps.append({'label': f's{k}', 'path': str(path), 'group': 'A' if k < 2 else 'B'})


def direct(path, low):
    """(cis / all, cis at bin-start distance >= low / cis) from the pixel table."""
    clr = cooler.Cooler(path)
    px = clr.pixels(join=True)[:]
    cis = px[px.chrom1 == px.chrom2]
    far = cis[(cis.start2 - cis.start1) >= low]
    return cis['count'].sum() / px['count'].sum(), far['count'].sum() / cis['count'].sum()


edges = [2000, 5000, 10000]
for long_bp, tag in ((5000, 'on-edge'), (3000, 'between-edges')):
    p = parameters('library_batches', resolution=BIN, distance_edges=edges, long_range_bp=long_bp)
    result = job(root / f'job-{tag}', 'library_batches.py', {'maps': maps}, p)
    samples = result_table(result, 'samples').set_index('sample')
    far = result_table(result, 'far_cis')
    assert sorted(far.min_bp.unique()) == sorted(set(edges) | {long_bp}), far
    for m in maps:
        row = samples.loc[m['label']]
        fraction, share = direct(m['path'], long_bp)
        assert np.isclose(row.cis_fraction, fraction, rtol=1e-12), (tag, m['label'])
        assert np.isclose(row.long_cis_share, share, rtol=1e-12), (tag, m['label'], row.long_cis_share, share)
        assert np.isclose(row.long_cis_fraction, fraction * share, rtol=1e-12), (tag, m['label'])
        for low in far.min_bp.unique():
            r = far[(far['sample'] == m['label']) & (far.min_bp == low)].iloc[0]
            f, sh = direct(m['path'], low)
            assert np.isclose(r.long_cis_share, sh, rtol=1e-12) and np.isclose(r.long_cis_fraction, f * sh, rtol=1e-12), \
                (tag, m['label'], low)
        # the band shares sum to 1 and their tail equals the share at the last edge, whatever long_range_bp is
        shares = [c for c in samples.columns if c.startswith('cis_share_')]
        assert np.isclose(row[shares].sum(), 1.0)
        assert np.isclose(row['cis_share_ge_10kb'], direct(m['path'], 10000)[1], rtol=1e-12)
        assert np.isclose(row['cis_share_2kb_5kb'], direct(m['path'], 2000)[1] - direct(m['path'], 5000)[1], rtol=1e-9)
    if tag == 'on-edge':
        first = samples
    else:
        cols = ['cis_fraction'] + [c for c in first.columns if c.startswith('cis_share_')] + ['library_group']
        pd.testing.assert_frame_equal(first[cols], samples[cols])

# ------------------------------------------------------------------------------------------- pipeline QC beside a map
def pairs_file(path):
    """A sorted 4DN .pairs file: cis pairs at several distances, trans pairs, PCR duplicates of some, and pairs with an
    unmapped or multi-mapped side (pair types as pairtools parse writes them)."""
    rows = []
    k = 0
    for pos2 in (500, 800, 3000, 25000, 400000):              # cis: below and above 1 kb
        for r in range(3):
            k += 1
            rows.append(('chr1', 1000 + 37 * k, 'chr1', 1000 + 37 * k + pos2, '+', '-', 'UU'))
    for r in range(4):                                          # trans
        k += 1
        rows.append(('chr1', 5000 + 41 * k, 'chr2', 9000 + 13 * k, '+', '+', 'UU'))
    dup = list(rows[:3]) + [rows[-1]]                           # exact duplicates of three cis and one trans pair
    rows += [(*d[:6], 'UU') for d in dup]
    rows += [('!', 0, '!', 0, '-', '-', 'NN'), ('!', 0, 'chr1', 7000, '-', '+', 'NU'), ('!', 0, 'chr2', 300, '-', '+', 'MU')]
    rows.sort(key=lambda r: (r[0], r[2], r[1], r[3]))
    with open(path, 'w') as fh:
        fh.write('## pairs format v1.0.0\n#sorted: chr1-chr2-pos1-pos2\n#shape: upper triangle\n'
                 f'#chromsize: chr1 {N * BIN}\n#chromsize: chr2 {N * BIN}\n'
                 '#columns: readID chrom1 pos1 chrom2 pos2 strand1 strand2 pair_type\n')
        for i, r in enumerate(rows):
            fh.write('\t'.join(map(str, (f'r{i}', *r))) + '\n')


def run(command):
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


qc_dir = root / 'qc'
qc_dir.mkdir()
pairs_file(qc_dir / 'mapped.pairs')
stats = qc_dir / 'pairtools_dedup.stats.txt'
run(['pairtools', 'dedup', '--mark-dups', '--output', str(qc_dir / 'dedup.pairs'), '--output-stats', str(stats),
     str(qc_dir / 'mapped.pairs')])
table = qc_dir / 'mapping_stats.txt'
table.write_text(run(['get_qc.py', '-p', str(stats)]))
pairtools = dict(line.rstrip('\n').split('\t') for line in stats.read_text().splitlines())
rows = {}
for line in table.read_text().splitlines():
    *label, count, percent = line.split()
    rows[' '.join(label)] = (int(count.replace(',', '')), float(percent.rstrip('%')))
p = parameters('library_batches', resolution=BIN, distance_edges=edges, long_range_bp=3000)
given = [{**maps[0], 'alignment_stats': str(stats)}, {**maps[1], 'alignment_stats': str(table)}, maps[2]]
result = job(root / 'job-pipeline-qc', 'library_batches.py', {'maps': given}, p)
samples = result_table(result, 'samples').set_index('sample')
for label in ('s0', 's1'):
    row = samples.loc[label]
    assert np.isclose(row.dup_fraction, float(pairtools['summary/frac_dups']), rtol=1e-12), (label, row.dup_fraction)
    assert np.isclose(row.pairs_cis_fraction, float(pairtools['summary/frac_cis']), rtol=1e-12), label
    assert row.pairs_total == rows['Total Read Pairs'][0]
    assert round(row.mapped_fraction * 100, 2) == rows['Mapped Read Pairs'][1]
    assert row.valid_pairs == rows['No-Dup Valid Read Pairs (cis >= 1kb + trans)'][0]
    assert round(row.valid_fraction * 100, 2) == rows['No-Dup Valid Read Pairs (cis >= 1kb + trans)'][1]
    assert round(row.pairs_cis_fraction * 100, 2) == rows['No-Dup Cis Read Pairs'][1]
assert result['facts']['read']['s0']['pipeline_qc'] == str(stats) and result['facts']['read']['s1']['pipeline_qc'] == str(table)
assert np.isnan(samples.loc['s2'].dup_fraction) and 'not available' in samples.loc['s2'].qc_why_empty
assert samples[['qc_why_empty']].isna().loc[['s0', 's1']].all().all()
by_condition = result_table(result, 'condition_features').set_index(['condition', 'feature'])
assert np.isclose(by_condition.loc[('A', 'dup_fraction'), 'mean'], samples.loc[['s0', 's1'], 'dup_fraction'].mean())
assert by_condition.loc[('B', 'dup_fraction'), 'n_samples'] == 0
assert np.isclose(by_condition.loc[('B', 'cis_fraction'), 'mean'], samples.loc['s2', 'cis_fraction'])
print('library_batches shares equal a direct count of the pixel table; its pipeline QC equals pairtools dedup stats and '
      'CustardPy get_qc.py')
