#!/usr/bin/env python3
"""matrix_correlation: Pearson or Spearman correlation of every pair of samples' contact matrices, by HiCExplorer 3.7.2
hicCorrelate run unchanged in the HiCExplorer image.

A script entry (D72): `python3 matrix_correlation.py <job.json>` in the image. For each matrix it writes the raw counts
at the asked resolution as HiCExplorer h5 with the tool's own converter (hicConvertFormat --load_raw_values: hicmatrix
would otherwise multiply a cool's counts by its weight column on loading, and on cooler-balanced values, which sum to
about 1 per row, hicCorrelate's pair filter "value_a + value_b > 1" keeps no pixel). Then it calls hicCorrelate's own
main() with every matrix at once; hicCorrelate writes only plots, so its plot_correlation is wrapped to keep a copy of
the coefficient matrix main() passes to it (the tool's numbers, unchanged). Standard library + the image's numpy only.
"""
import json
import os
from pathlib import Path
import subprocess
import sys


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(2)


def main(job_path):
    job = json.loads(Path(job_path).read_text())
    params, tmp, out = job['params'], Path(job['tmp']), Path(job['output_dir'])
    os.environ.setdefault('MPLCONFIGDIR', str(tmp / 'mpl'))
    matrices = sorted(job['inputs']['matrices'], key=lambda m: m['facts']['sample'])
    if len(matrices) < 2:
        fail('matrix_correlation compares samples: it needs at least two matrices')
    method, log1p, distance = params['method'], bool(params['log1p']), params['distance_range']
    if method not in ('pearson', 'spearman'):
        fail(f'method must be pearson or spearman (hicCorrelate --method), not {method!r}')
    bin_size = int(params['bin_size'])
    names = [m['facts']['sample'] for m in matrices]
    h5 = tmp / 'h5'
    h5.mkdir(parents=True, exist_ok=True)
    commands = []
    for m in matrices:
        uri = m['path'] + (f"::{m['internal']}" if m.get('internal') else '')
        if m['path'].endswith('.mcool') and not m.get('internal'):
            uri = f"{m['path']}::/resolutions/{bin_size}"
        target = h5 / f"{m['facts']['sample']}.h5"
        command = ['hicConvertFormat', '-m', uri, '--inputFormat', 'cool', '--outputFormat', 'h5',
                   '--load_raw_values', '-o', str(target)]
        code = subprocess.run(command, stdout=sys.stdout, stderr=subprocess.STDOUT).returncode
        if code or not target.is_file():
            fail(f"hicConvertFormat exited with code {code} for {m['facts']['sample']} ({uri})")
        commands.append(' '.join(command[:-1]) + ' <h5>')
    import numpy as np
    from hicmatrix import HiCMatrix as hm
    from hicexplorer import hicCorrelate as hc
    for name in names:
        got = hm.hiCMatrix(str(h5 / f'{name}.h5')).getBinSize()
        if int(got) != bin_size:
            fail(f'{name}: the matrix read has bin size {got}, not the asked {bin_size}')
    args = ['--matrices', *[str(h5 / f'{n}.h5') for n in names], '--labels', *names, '--method', method,
            '-oh', str(tmp / 'heatmap.png'), '-os', str(tmp / 'scatter.png')]
    if log1p:
        args.append('--log1p')
    if distance:
        args += ['--range', f'{int(distance[0])}:{int(distance[1])}']
    if params.get('chroms'):
        args += ['--chromosomes', *[str(c) for c in params['chroms']]]
    kept = {}
    original = hc.plot_correlation

    def plot_and_keep(corr_matrix, labels, *rest, **kw):
        kept['r'] = np.array(corr_matrix, dtype=float, copy=True)
        return original(corr_matrix, labels, *rest, **kw)

    hc.plot_correlation = plot_and_keep
    hc.main(args)
    r = kept['r']
    condition = {m['facts']['sample']: m['facts'].get('condition') for m in matrices}
    # Equal-depth inputs (downsample_matrix draws) carry their sampling record: that run writes under depth/ and its
    # rows say branch=depth with the draw's seed; the maps as they are write branch=main (as replicate_similarity).
    draws = {m['facts']['sample']: m['facts']['sampling'] for m in matrices if m['facts'].get('sampling')}
    branch, seed = ('depth', int(next(iter(draws.values()))['seed'])) if draws else ('main', '')
    where = Path('result') / 'matrix_correlation' / ('depth' if draws else '')
    (out / where).mkdir(parents=True, exist_ok=True)
    with (out / where / 'correlation.tsv').open('w') as sink:
        sink.write('sample_a\tsample_b\tcondition_a\tcondition_b\tmethod\tbranch\tdepth_seed\tr\n')
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j:
                    sink.write(f'{a}\t{b}\t{condition[a] or ""}\t{condition[b] or ""}\t{method}\t{branch}\t{seed}\t'
                               f'{float(r[i, j])!r}\n')
    if draws:
        with (out / where / 'depth.tsv').open('w') as sink:
            sink.write('sample\tscope\tdepth_seed\tregion_id\tsource_contacts\ttarget_contacts\trealized_contacts\n')
            for s, d in sorted(draws.items()):
                for region, c in d['counts'].items():
                    sink.write(f"{s}\t{d['scope']}\t{d['seed']}\t{region}\t{c['source']}\t{c['target']}\t{c['realized']}\n")
    (out / where / 'README.md').write_text(
        f'{method.capitalize()} correlation of the contact counts of every pair of samples, HiCExplorer 3.7.2 '
        'hicCorrelate (not HiCRep SCC): intra-chromosomal pixels of the upper triangle without the main diagonal, raw '
        'counts' + (' (log1p)' if log1p else '') + (f', distances {distance[0]}-{distance[1]} bp' if distance else '')
        + f', at {bin_size} bp; bins empty in any compared sample are left out, and each pair keeps the pixels whose two '
        'values sum to more than 1. One row per ordered pair (a != b). '
        + ('Inputs were downsampled to one depth first (branch=depth); depth.tsv gives source, target and realized '
           'contacts and the seed.\n' if draws else 'Inputs were compared at their own depths (branch=main).\n'))
    Path(job['result']).write_text(json.dumps({
        'files': {'correlation': str(where / 'correlation.tsv')},
        'facts': {'correlation': {'method': method, 'bin_size': bin_size, 'values': 'raw counts', 'log1p': log1p,
                                  'distance_range': distance, 'samples': names, 'branch': branch, 'tool': 'HiCExplorer 3.7.2 hicCorrelate'}},
        'stats': {'n_samples': len(names), 'n_pairs': len(names) * (len(names) - 1) // 2,
                  'command': ['hicCorrelate', *[a for a in args if not a.startswith(str(tmp))]], 'convert': commands[0]}}))


if __name__ == '__main__':
    main(sys.argv[1])
