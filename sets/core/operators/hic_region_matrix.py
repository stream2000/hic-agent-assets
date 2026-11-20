#!/usr/bin/env python3
"""hic_region_matrix: the contacts of one region pair of a .hic, written by Juicer's own `dump` (juicer_tools 1.22.01);
with values=pearson the entries of Juicer's own `pearsons` matrix of the region's chromosome.

A script entry (D72): it runs directly in the CustardPy image as `python3 hic_region_matrix.py <job.json>`. It reads
the job file (inputs, params, output_dir, result) and writes the pixel table and the result file the job names.
Standard library only: the image's python3 has no pyarrow, so the table is a TSV."""
import json
import math
from pathlib import Path
import subprocess
import sys

JAR = '/opt/juicer/juicer_tools.1.22.01.jar'
HEAP = '-Xmx4g'
MAX_PEARSON_BINS = 6000   # bins per chromosome that pearsons holds in the 4 GB heap (measured, see the operator's settings);
# the default of max_pearson_bins (D110, 11-20): a larger value is the caller's, and the heap grows with it (pearson_heap)


def pearson_heap(nbins):
    """The Java heap for pearsons on a chromosome of nbins bins: measured 1.7 GB at 4,990 bins (chr1 at 50 kb), so about
    0.068 GB x (bins / 1000)^2; given 1.6 times that, and never less than the 4 GB of a dump."""
    return max(4, math.ceil(0.11 * (nbins / 1000) ** 2))


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(2)


def region(text, sizes):
    """chrom:start-end (bp, 0-based half-open; commas allowed), or a whole chromosome."""
    chrom, _, span = text.replace(',', '').partition(':')
    if chrom not in sizes:
        fail(f'region {text!r}: {chrom} is not a chromosome of the registered assembly ({", ".join(sizes)})')
    start, _, end = span.partition('-')
    start, end = (int(start), int(end)) if span else (0, sizes[chrom])
    if not 0 <= start < end <= sizes[chrom]:
        fail(f'region {text!r}: need 0 <= start < end <= {sizes[chrom]} (the length of {chrom})')
    return chrom, start, end


def pearson_rows(sink, hic, norm, resolution, sizes, first, second, tmp, commands, resolutions, max_bins=MAX_PEARSON_BINS):
    """values=pearson: `juicer_tools pearsons -p <norm> <hic> <chrom> BP <resolution> <out>` for the whole chromosome (the
    matrix is correlated over all of it), then the entries of the first region's rows and the second region's columns that
    are finite, as the stored upper triangle (bin1 <= bin2). -p is the tool's own switch for the resolutions it does not
    compute by default (it refuses 100 kb without it). Returns the number of entries written."""
    chrom, size = first[0], sizes[first[0]]
    nbins = -(-size // resolution)
    if nbins > max_bins:
        least = -(-size // max_bins)
        coarser = sorted(r for r in resolutions if r >= least)   # only the bin sizes this .hic holds can be asked for
        advice = (f'the smallest bin size this .hic holds that is allowed is {coarser[0]} bp' if coarser else
                  f'this .hic holds no bin size of {least} bp or more (its resolutions: {sorted(resolutions)})')
        fail(f'{chrom} has {nbins} bins at {resolution} bp: juicer_tools pearsons holds the {nbins} x {nbins} matrix in memory '
             f'(max_pearson_bins {max_bins}); a bin size of at least {least} bp is needed for this chromosome, and {advice}; '
             f'or give max_pearson_bins={nbins}, which runs pearsons with a {pearson_heap(nbins)} GB Java heap')
    out = tmp / 'pearsons.txt'
    command = ['java', f'-Xmx{pearson_heap(nbins)}g', '-jar', JAR, 'pearsons', '-p', norm, hic['path'], chrom, 'BP', str(resolution), str(out)]
    print(' '.join(command), flush=True)
    code = subprocess.run(command, stdout=sys.stdout, stderr=subprocess.STDOUT).returncode
    if code or not out.is_file():
        fail(f'juicer_tools pearsons exited with code {code}' + ('' if out.is_file() else ' and wrote no output'))
    commands.append(' '.join(command[:-1]) + ' <out>')
    rows1 = range(first[1] // resolution, -(-first[2] // resolution))
    cols = range(second[1] // resolution, -(-second[2] // resolution))
    wanted = set(rows1)
    written = 0
    with out.open() as source:
        for i, line in enumerate(source):
            if i not in wanted:
                continue
            values = line.split()
            if len(values) != nbins:
                fail(f'juicer_tools pearsons wrote a row of {len(values)} values for {chrom} ({nbins} bins expected)')
            for j in cols:
                if j < i:
                    continue
                value = values[j]
                if value.lower() == 'nan':
                    continue
                x, y = i * resolution, j * resolution
                sink.write(f'{chrom}\t{x}\t{min(x + resolution, size)}\t{chrom}\t{y}\t{min(y + resolution, size)}\t{value}\n')
                written += 1
    out.unlink()
    if not written:
        fail(f"juicer_tools pearsons gave no finite correlation for {first[0]}:{first[1]}-{first[2]} x "
             f"{second[0]}:{second[1]}-{second[2]} ({norm}, {resolution} bp)")
    return written


def main(job_path):
    job = json.loads(Path(job_path).read_text())
    (hic,), params = job['inputs']['hic'], job['params']
    facts = hic['facts']
    sizes = {str(c): int(n) for c, n in facts['reference']['chroms']}
    resolution, norm, kind = int(params['resolution']), params['normalization'], params['values']
    if resolution not in [int(r) for r in facts['resolutions']]:
        fail(f"resolution {resolution} is not in the .hic of {facts['sample']} (it has {facts['resolutions']})")
    if norm != 'NONE' and norm not in facts['normalizations']:
        fail(f"the .hic of {facts['sample']} has no normalization {norm} (it has {facts['normalizations']}, or NONE)")
    if kind not in ('observed', 'oe', 'pearson'):
        fail(f'values must be observed, oe or pearson, not {kind!r}')
    if kind == 'pearson' and params.get('map_kind', 'contact') != 'correlation':
        fail('a correlation map is not a contact map: values=pearson is only for the correlation-map measures (contact_correlation_map for cooler/mcool, contact_correlation_map_juicer for .hic); a contact map takes values observed or oe')
    many = isinstance(params['region'], list)
    if many and params['region2']:
        fail('region2 must be null when region is a list (each listed region is dumped against itself)')
    pairs = ([(region(r, sizes), region(r, sizes)) for r in params['region']] if many else
             [(region(params['region'], sizes), region(params['region2'] or params['region'], sizes))])
    if kind == 'pearson' and any(a[0] != b[0] for a, b in pairs):
        fail('values=pearson is the correlation of the rows of one chromosome (juicer_tools pearsons): both regions must be '
             'on one chromosome')
    tmp, out = Path(job['tmp']), Path(job['output_dir'])
    table = out / 'result' / 'hic_region_matrix.tsv'
    table.parent.mkdir(parents=True, exist_ok=True)
    rows, commands = 0, []
    with table.open('w') as sink:
        sink.write('chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tvalue\n')
        for first, second in pairs:
            if kind == 'pearson':
                rows += pearson_rows(sink, hic, norm, resolution, sizes, first, second, tmp, commands,
                                    [int(r) for r in facts['resolutions']],
                                    int(params.get('max_pearson_bins') or MAX_PEARSON_BINS))
                continue
            dump = tmp / 'dump.txt'
            command = ['java', HEAP, '-jar', JAR, 'dump', kind, norm, hic['path'],
                       f'{first[0]}:{first[1]}:{first[2] - 1}', f'{second[0]}:{second[1]}:{second[2] - 1}',
                       'BP', str(resolution), str(dump)]
            print(' '.join(command), flush=True)
            code = subprocess.run(command, stdout=sys.stdout, stderr=subprocess.STDOUT).returncode
            if code or not dump.is_file():
                fail(f'juicer_tools dump exited with code {code}' + ('' if dump.is_file() else ' and wrote no output'))
            commands.append(' '.join(command[:-1]) + ' <out>')
            before = rows
            with dump.open() as source:
                for line in source:
                    x, y, value = line.split()
                    x, y = int(x), int(y)
                    sink.write(f'{first[0]}\t{x}\t{min(x + resolution, sizes[first[0]])}\t'
                               f'{second[0]}\t{y}\t{min(y + resolution, sizes[second[0]])}\t{value}\n')
                    rows += 1
            dump.unlink()
            if rows == before:
                fail(f"juicer_tools dump wrote no {norm}-normalized contacts for {first[0]}:{first[1]}-{first[2]} x "
                     f"{second[0]}:{second[1]}-{second[2]} at {resolution} bp in the .hic of {facts['sample']}")
    settings = {'java_heap': HEAP}   # the declared settings only (the operator's `settings:`)
    Path(job['result']).write_text(json.dumps({
        'files': {'pixels': 'result/hic_region_matrix.tsv'},
        'facts': {'pixels': {'region': params['region'], 'region2': params['region2'] or params['region'],
                             'bin_size': resolution, 'normalization': norm, 'values': kind}},
        'stats': {'n_pixels': rows, 'command': commands[0] if len(commands) == 1 else commands, 'settings': settings}}))


if __name__ == '__main__':
    main(sys.argv[1])
