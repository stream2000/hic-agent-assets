"""tadcompare_boundary_classes in its own image, R included (check_tadcompare_scope stubs R): two small maps (written
here) that spell their chromosomes 'chr1'/'chrX'/'chrY' and '1'/'X'/'Y'. The all_nuclear default scores chr1 and X (not Y) through the
names R reads; a list given in the other spelling ('1', 'X') scores the same rows; with the other map as the reference
R writes its spelling, and parts.tsv still counts every row: each part's class counts sum to its rows, the parts to the
whole table. A pair of maps with one chromosome scores it and writes no parts.tsv; maps whose chromosomes are not
numbered (LGI, LGII) take the registration's nuclear chromosomes and the result says so."""
# image: bioconductor-tadcompare-1.20.0
import csv
import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
RECIPE = Path(__file__).resolve().parents[2] / 'recipes' / 'tadcompare_boundary_classes.py'
DATA = root / 'maps'

# Small cooler files with the groups the recipe reads (chroms, bins/start, pixels, indexes, the bin-size attribute),
# written with rhdf5 (the image has no cooler): 60 bins of 10 kb per chromosome, counts falling with distance plus
# blocks of 20 bins, the second map's blocks shifted by one bin.
MAKE = r"""
suppressPackageStartupMessages({library(jsonlite); library(rhdf5)})
for (m in fromJSON(commandArgs(trailingOnly = TRUE)[[1]], simplifyVector = FALSE)) {
  chroms <- unlist(m$chroms); n <- 60L; k <- length(chroms)
  ij <- which(upper.tri(matrix(0, n, n), diag = TRUE), arr.ind = TRUE); ij <- ij[order(ij[, 1], ij[, 2]), ]
  a <- ij[, 1] - 1L; b <- ij[, 2] - 1L
  count <- as.integer(1 + floor(30 / (1 + b - a)) + 5 * ((a + m$shift) %/% 20 == (b + m$shift) %/% 20))
  f <- m$path; h5createFile(f)
  for (g in c("chroms", "bins", "pixels", "indexes")) h5createGroup(f, g)
  h5write(chroms, f, "chroms/name"); h5write(rep(n * 10000L, k), f, "chroms/length")
  h5write(rep(seq(0L, (n - 1L) * 10000L, 10000L), k), f, "bins/start")
  h5write(as.integer(rep(a, k) + rep(seq(0L, k - 1L) * n, each = length(a))), f, "pixels/bin1_id")
  h5write(as.integer(rep(b, k) + rep(seq(0L, k - 1L) * n, each = length(b))), f, "pixels/bin2_id")
  h5write(rep(count, k), f, "pixels/count")
  h5write(as.integer(seq(0L, k) * n), f, "indexes/chrom_offset")
  first <- cumsum(c(0L, rep(tabulate(a + 1L, n), k)))
  h5write(as.integer(first), f, "indexes/bin1_offset")
  fid <- H5Fopen(f); h5writeAttribute(10000L, fid, "bin-size"); H5Fclose(fid)
}
"""
DATA.mkdir(parents=True)
spec = [{'path': str(DATA / name), 'chroms': chroms, 'shift': shift} for name, chroms, shift in (
    ('ucsc.cool', ['chr1', 'chrX', 'chrY'], 0), ('ensembl.cool', ['1', 'X', 'Y'], 1), ('one_a.cool', ['chr1'], 0),
    ('one_b.cool', ['chr1'], 1), ('lg_a.cool', ['LGI', 'LGII'], 0), ('lg_b.cool', ['LGI', 'LGII'], 1))]
(root / 'maps.json').write_text(json.dumps(spec))
subprocess.run(['Rscript', '--vanilla', '-', str(root / 'maps.json')], input=MAKE, text=True, check=True)


def run(case, a, b, chroms, reference='A', **extra):
    folder = root / case
    folder.mkdir(parents=True)
    job = dict(params=dict(chroms=chroms, reference_condition=reference, resolution=10000, window_size=7, z_thresh=2,
                           gap_thresh=0.2),
               inputs=dict(maps=[dict(label='A', group='A', path=str(DATA / a)), dict(label='B', group='B', path=str(DATA / b))]),
               out_dir=str(folder / 'out'), tmp=str(folder), result=str(folder / 'result.json'), **extra)
    (folder / 'job.json').write_text(json.dumps(job))
    done = subprocess.run([sys.executable, str(RECIPE), str(folder / 'job.json')], capture_output=True, text=True)
    assert done.returncode == 0, (case, done.stdout[-3000:], done.stderr[-3000:])
    result = json.loads((folder / 'result.json').read_text())
    with open(result['tables']['boundaries']) as h:
        rows = list(csv.DictReader(h, delimiter='\t'))
    parts = None
    if 'parts' in result['tables']:
        with open(result['tables']['parts']) as h:
            parts = list(csv.DictReader(h, delimiter='\t'))
    return result, rows, parts


def check_parts(rows, parts, names):
    """every part's counts sum to its rows, the parts to the whole table, and each part holds its own chromosome's rows"""
    by = {}
    for p in parts:
        by.setdefault(p['part'], []).append(p)
    assert list(by) == names, list(by)
    for name, lines in by.items():
        n = int(lines[0]['n_boundaries'])
        assert sum(int(x['Count']) for x in lines) == n, lines
        assert n == sum(r['chrom'] in lines[0]['chroms'].split(', ') for r in rows) > 0, (name, lines[0])
    assert sum(int(lines[0]['n_boundaries']) for lines in by.values()) == len(rows), (by, len(rows))


result, rows, parts = run('nuclear', 'ucsc.cool', 'ensembl.cool', 'all_nuclear')
assert result['facts']['chroms'] == 'all_nuclear' and result['facts']['chromosomes_scored'] == ['chr1', 'chrX'], result
assert {r['chrom'] for r in rows} == {'chr1', 'chrX'}, rows
check_parts(rows, parts, ['autosomes', 'chrX'])
whole = len(rows)

result, rows, parts = run('alias', 'ucsc.cool', 'ensembl.cool', ['1', 'X'])
assert result['facts']['chroms'] == ['1', 'X'] and len(rows) == whole, (result['facts'], len(rows))
check_parts(rows, parts, ['autosomes', 'chrX'])

result, rows, parts = run('reference', 'ucsc.cool', 'ensembl.cool', 'all_nuclear', reference='B')
assert result['facts']['chromosomes_scored'] == ['1', 'X'] and {r['chrom'] for r in rows} == {'1', 'X'}, result
check_parts(rows, parts, ['autosomes', 'X'])

result, rows, parts = run('one', 'one_a.cool', 'one_b.cool', 'all_nuclear')
assert result['facts']['chromosomes_scored'] == ['chr1'] and rows and parts is None, (result, parts)

result, rows, parts = run('lg', 'lg_a.cool', 'lg_b.cool', 'all_nuclear', nuclear_chromosomes=['LGI', 'LGII'])
assert result['facts']['chromosomes_scored'] == ['LGI', 'LGII'], result
assert any("the registration's nuclear chromosomes are used: LGI, LGII" in n for n in result['notes']), result['notes']
print('ok')
