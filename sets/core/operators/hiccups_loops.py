#!/usr/bin/env python3
"""hiccups_loops: a sample's loops called by Juicer HiCCUPS on its .hic (juicer_tools 1.22.01 hiccups --cpu).

A script entry (D72): it runs directly in the CustardPy image as `python3 hiccups_loops.py <job.json>`. The call is
CustardPy's call_HiCCUPS.sh (`juicertools.sh hiccups -r <res> -k <norm> <hic> <dir> --ignore-sparsity`, the lab
pipeline's own) with `--cpu`, because no lab host has a GPU: the jar's CPU path (it warns that it is experimental and
searches only within 8 Mb of the diagonal). The loop set is Juicer's merged_loops.bedpe (all resolutions merged by
Juicer), as a TSV loop table. Standard library only (the image's python3 has no pandas)."""
import json
from pathlib import Path
import subprocess
import sys

JAR = '/opt/juicer/juicer_tools.1.22.01.jar'
HEAP = '-Xmx16g'
RENAME = {'#chr1': 'chrom1', 'x1': 'start1', 'x2': 'end1', 'chr2': 'chrom2', 'y1': 'start2', 'y2': 'end2'}
DROP = {'name', 'score', 'strand1', 'strand2', 'color'}


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(2)


def main(job_path):
    job = json.loads(Path(job_path).read_text())
    (hic,), params = job['inputs']['hic'], job['params']
    facts = hic['facts']
    stored = [int(r) for r in facts['resolutions']]
    resolutions = [int(r) for r in params['resolutions']]
    missing = [r for r in resolutions if r not in stored]
    if missing:
        fail(f"HiCCUPS resolutions {missing} are not in the .hic of {facts['sample']} (it has {stored})")
    norm = params['normalization']
    if norm not in facts['normalizations']:
        fail(f"the .hic of {facts['sample']} has no normalization {norm} (it has {facts['normalizations']})")
    sizes = {str(c): int(n) for c, n in facts['reference']['chroms']}
    chroms = [str(c) for c in params['chroms']]
    unknown = [c for c in chroms if c not in sizes]
    if unknown:
        fail(f"chromosomes {unknown} are not in the .hic of {facts['sample']} ({', '.join(sizes)})")
    tmp, out = Path(job['tmp']), Path(job['output_dir'])
    calls = tmp / 'hiccups'
    command = ['java', f'-Djava.io.tmpdir={tmp}', HEAP, '-jar', JAR, 'hiccups', '--cpu', '--threads', str(job['nproc']),
               *(['-c', ','.join(chroms)] if chroms else []), '-r', ','.join(map(str, resolutions)), '-k', norm,
               '--ignore-sparsity', hic['path'], str(calls)]
    print(' '.join(command), flush=True)
    code = subprocess.run(command, stdout=sys.stdout, stderr=subprocess.STDOUT).returncode
    merged = calls / 'merged_loops.bedpe'
    if code or not merged.is_file():
        fail(f'juicer_tools hiccups exited with code {code}' + ('' if merged.is_file() else ' and wrote no merged_loops.bedpe'))
    lines = merged.read_text().splitlines()
    header = lines[0].split('\t')
    keep = [i for i, name in enumerate(header) if name not in DROP]
    where = 'result/hiccups_loops/' + str(facts['sample']) + '/'
    (out / where).mkdir(parents=True, exist_ok=True)
    rows = 0
    with (out / where / 'loops.tsv').open('w') as sink, (out / where / 'loops.bedpe').open('w') as bedpe:
        sink.write('\t'.join(RENAME.get(header[i], header[i]) for i in keep) + '\n')
        for line in lines[1:]:
            if line.startswith('#') or not line.strip():
                continue
            fields = line.split('\t')
            if fields[0] != fields[3]:
                continue   # HiCCUPS is intra-chromosomal; kept for safety
            sink.write('\t'.join(fields[i] for i in keep) + '\n')
            bedpe.write('\t'.join(fields[:6]) + '\n')
            rows += 1
    version = next((l.split('version', 1)[1].strip() for l in lines[1:3] if 'version' in l), '1.22.01')
    detector = 'HiCCUPS'
    loop_facts = {'sample': facts['sample'], 'condition': facts.get('condition'), 'detector': detector,
                  'resolution': resolutions, 'binning': {'bin_size': int(params['bin_size'])},
                  'called_on': [{'sample': facts['sample'], 'condition': facts.get('condition'), 'hic': hic['object_id'],
                                 'members': facts.get('members', [facts['sample']])}],
                  'derivation': {'method': 'juicer_tools hiccups', 'detector': detector, 'version': version,
                                 'resolutions': resolutions, 'bin_size': resolutions, 'normalization': norm, 'cpu': True,
                                 'coordinate_system': '0-based half-open'}}
    Path(job['result']).write_text(json.dumps({
        'files': {'loops': where + 'loops.tsv'}, 'facts': {'loops': loop_facts},
        'stats': {'n_loops': rows, 'command': ' '.join(command[:-2]) + ' <hic> <dir>', 'settings': {'java_heap': HEAP}}}))


if __name__ == '__main__':
    main(sys.argv[1])
