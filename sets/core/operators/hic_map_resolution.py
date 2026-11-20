#!/usr/bin/env python3
"""hic_map_resolution: the map resolution (Rao et al. 2014) of each sample's .hic, from Juicer's own `dump`.

A script entry (D72): it runs directly in the CustardPy image as `python3 hic_map_resolution.py <job.json>`.
Rao et al. 2014: "map resolution [is] the smallest locus size such that 80% of loci have at least 1000 contacts";
Juicer's misc/calculate_map_resolution.sh counts the read ends in each bin (a contact once in the bin of each end,
cis and trans). Here, for each resolution the .hic stores, coarse to fine: juicer_tools dump observed NONE of every
pair of chromosomes with an analysed one on at least one side (each pair once, a chromosome with itself included, so
trans contacts to the other chromosomes count as in the Juicer script), each pixel's count added to the bin of each
of its ends on an analysed chromosome (a diagonal pixel twice), the denominator the bins of the analysed chromosomes; a resolution
passes when at least min_fraction of the bins have at least min_contacts. The map resolution is the smallest stored
resolution that passes; the search stops at the first that fails. The cooler counterpart (map_resolution) writes the
same columns. Standard library only, Python 3.8 (the image's python3 has no pandas)."""
import json
import math
from pathlib import Path
import subprocess
import sys

JAR = '/opt/juicer/juicer_tools.1.22.01.jar'
HEAP = '-Xmx8g'
COLUMNS = ['sample', 'condition', 'bin_size', 'n_bins', 'n_bins_enough', 'fraction_enough', 'passes', 'map_resolution',
           'min_contacts', 'min_fraction', 'median_contacts', 'n_chroms', 'not_evaluable']


def size_text(bin_size):
    """20000 -> '20 kb' (as map_resolution.size_text: this script runs in the Juicer image and cannot import it)."""
    n = int(bin_size)
    return f'{n / 1e6:g} Mb' if n % 1_000_000 == 0 else f'{n / 1e3:g} kb' if n % 1000 == 0 else f'{n} bp'


def unresolved(row):
    """Why a sample has no map resolution (as map_resolution.unresolved): the coarsest stored bin size already fails."""
    return (f"cannot be estimated from this input: the coarsest bin size it holds, {size_text(row['bin_size'])}, has "
            f"{row['fraction_enough']:.1%} of bins with at least {row['min_contacts']:g} contacts (needs {row['min_fraction']:.0%}); "
            'the map resolution is coarser than that')


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(2)


def bare_name(chrom):
    """The chromosome name without a leading chr (the image's python3 is 3.8: no str.removeprefix)."""
    return chrom[3:] if chrom.startswith('chr') else chrom


def median(values):
    s = sorted(values)
    n = len(s)
    return float('nan') if not n else float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def counts_at(hic, chroms, sizes, resolution, tmp):
    """{chrom: [read-end count per bin]} at one resolution, from juicer_tools dump observed NONE: every block that
    has an analysed chromosome on one side (trans contacts to the other chromosomes count too, as in the Juicer
    script), each pair of chromosomes once; only the ends on analysed chromosomes are counted."""
    cov = {c: [0.0] * math.ceil(sizes[c] / resolution) for c in chroms}
    every = list(sizes)
    for i, a in enumerate(every):
        for b in every[i:]:
            if a not in cov and b not in cov:
                continue
            out = tmp / f'dump.{resolution}.{a}.{b}.txt'
            command = ['java', HEAP, '-jar', JAR, 'dump', 'observed', 'NONE', hic, a, b, 'BP', str(resolution), str(out)]
            code = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if code.returncode:
                fail(f'juicer_tools dump {a} {b} at {resolution} bp exited with code {code.returncode}: {code.stderr[-500:]}')
            if not out.is_file():   # an empty block (no contacts between the two chromosomes)
                continue
            with out.open() as source:
                for line in source:
                    x, y, value = line.split()
                    v = float(value)
                    if not math.isfinite(v):
                        continue
                    if a in cov:
                        cov[a][int(x) // resolution] += v
                    if b in cov:
                        cov[b][int(y) // resolution] += v
            out.unlink()
    return cov


def main(job_path):
    job = json.loads(Path(job_path).read_text())
    params = job['params']
    need, share = float(params['min_contacts']), float(params['min_fraction'])
    tmp, out = Path(job['tmp']), Path(job['output_dir'])
    rows, commands = [], []
    for hic in job['inputs']['hic']:
        facts = hic['facts']
        sizes = {str(c): int(n) for c, n in facts['reference']['chroms'] if str(c).lower() != 'all'}
        given = [str(c) for c in params.get('chroms') or []]
        bare = {bare_name(c) for c in given}
        chroms = [c for c in sizes if not given or bare_name(c) in bare]
        if not chroms:
            fail(f"none of the chromosomes {given} is in the .hic of {facts['sample']} ({', '.join(sizes)})")
        found = []
        for resolution in sorted((int(r) for r in facts['resolutions']), reverse=True):
            cov = counts_at(hic['path'], chroms, sizes, resolution, tmp)
            values = [v for c in chroms for v in cov[c]]
            enough = sum(1 for v in values if v >= need)
            fraction = enough / len(values) if values else float('nan')
            found.append(dict(sample=facts['sample'], condition=facts.get('condition'), bin_size=resolution,
                              n_bins=len(values), n_bins_enough=enough, fraction_enough=fraction,
                              passes=fraction >= share, min_contacts=need, min_fraction=share,
                              median_contacts=median(values), n_chroms=len(chroms)))
            if not found[-1]['passes']:
                break
        passing = [r['bin_size'] for r in found if r['passes']]
        best = float(min(passing)) if passing else float('nan')
        rows += [dict(r, map_resolution=best, not_evaluable='' if passing else unresolved(r)) for r in found]
        commands.append(f"java {HEAP} -jar {JAR} dump observed NONE {hic['path']} <chrA> <chrB> BP <res> <out>")
    table = out / 'result' / 'map_resolution' / 'resolutions.tsv'
    table.parent.mkdir(parents=True, exist_ok=True)

    def cell(v):
        if isinstance(v, bool):
            return 'True' if v else 'False'
        if isinstance(v, float):
            return '' if math.isnan(v) else repr(v)
        return '' if v is None else str(v)
    with table.open('w') as sink:
        sink.write('\t'.join(COLUMNS) + '\n')
        for r in rows:
            sink.write('\t'.join(cell(r[c]) for c in COLUMNS) + '\n')
    Path(job['result']).write_text(json.dumps({
        'files': {'resolutions': 'result/map_resolution/resolutions.tsv'},
        'facts': {'resolutions': {'quantity': 'map resolution (Rao et al. 2014) from juicer_tools dump observed NONE',
                                  'format': 'juicer_hic', 'chroms': params.get('chroms') or 'all chromosomes of the file'}},
        'stats': {'n_rows': len(rows), 'commands': commands, 'settings': {'java_heap': HEAP}}}))


if __name__ == '__main__':
    main(sys.argv[1])
