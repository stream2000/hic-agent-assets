#!/usr/bin/env python3
"""arrowhead_domains: a sample's contact domains called by Juicer Arrowhead on its .hic (juicer_tools 1.22.01).

A script entry (D72): it runs directly in the CustardPy image as `python3 arrowhead_domains.py <job.json>`. The call is
CustardPy's juicer_callTAD.sh (`juicertools.sh arrowhead -m 2000 -r <res> --threads <n> -k <norm> --ignore-sparsity
<hic> <dir>`, the lab pipeline's own) for one resolution. The domains are Juicer's <res>_blocks.bedpe as a TSV interval
table (chrom, start, end and Arrowhead's scores). Standard library only."""
import json
from pathlib import Path
import subprocess
import sys

JAR = '/opt/juicer/juicer_tools.1.22.01.jar'
HEAP = '-Xmx16g'


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(2)


def main(job_path):
    job = json.loads(Path(job_path).read_text())
    (hic,), params = job['inputs']['hic'], job['params']
    facts = hic['facts']
    resolution, norm, size = int(params['resolution']), params['normalization'], int(params['matrix_size'])
    if resolution not in [int(r) for r in facts['resolutions']]:
        fail(f"resolution {resolution} is not in the .hic of {facts['sample']} (it has {facts['resolutions']})")
    if norm not in facts['normalizations']:
        fail(f"the .hic of {facts['sample']} has no normalization {norm} (it has {facts['normalizations']})")
    sizes = {str(c): int(n) for c, n in facts['reference']['chroms']}
    chroms = [str(c) for c in params['chroms']]
    unknown = [c for c in chroms if c not in sizes]
    if unknown:
        fail(f"chromosomes {unknown} are not in the .hic of {facts['sample']} ({', '.join(sizes)})")
    tmp, out = Path(job['tmp']), Path(job['output_dir'])
    calls = tmp / 'arrowhead'
    calls.mkdir(parents=True, exist_ok=True)
    command = ['java', f'-Djava.io.tmpdir={tmp}', HEAP, '-jar', JAR, 'arrowhead', *(['-c', ','.join(chroms)] if chroms else []),
               '-m', str(size), '-r', str(resolution), '--threads', str(job['nproc']), '-k', norm, '--ignore-sparsity',
               hic['path'], str(calls)]
    print(' '.join(command), flush=True)
    code = subprocess.run(command, stdout=sys.stdout, stderr=subprocess.STDOUT).returncode
    blocks = calls / f'{resolution}_blocks.bedpe'
    if code or not blocks.is_file():
        fail(f'juicer_tools arrowhead exited with code {code}' + ('' if blocks.is_file() else f' and wrote no {blocks.name}'))
    lines = blocks.read_text().splitlines()
    # Juicer's header: #chr1 x1 x2 chr2 y1 y2 name score strand1 strand2 color score uVarScore lVarScore upSign loSign
    where = 'result/arrowhead_domains/' + str(facts['sample']) + '/'
    (out / where).mkdir(parents=True, exist_ok=True)
    rows = 0
    with (out / where / 'domains.tsv').open('w') as sink, (out / where / 'domains.bed').open('w') as bed:
        sink.write('chrom\tstart\tend\tcorner_score\tuvar\tlvar\tusign\tlsign\n')
        for line in lines[1:]:
            if line.startswith('#') or not line.strip():
                continue
            f = line.split('\t')
            sink.write('\t'.join([f[0], f[1], f[2], *f[11:16]]) + '\n')
            bed.write('\t'.join(f[:3]) + '\n')
            rows += 1
    domain_facts = {'sample': facts['sample'], 'condition': facts.get('condition'), 'caller': 'Arrowhead',
                    'binning': {'bin_size': resolution},
                    'called_on': [{'sample': facts['sample'], 'condition': facts.get('condition'), 'hic': hic['object_id'],
                                   'members': facts.get('members', [facts['sample']])}],
                    'derivation': {'method': 'juicer_tools arrowhead', 'caller': 'Arrowhead', 'version': '1.22.01',
                                   'resolution': resolution, 'normalization': norm, 'matrix_size': size,
                                   'coordinate_system': '0-based half-open'}}
    Path(job['result']).write_text(json.dumps({
        'files': {'domains': where + 'domains.tsv'}, 'facts': {'domains': domain_facts},
        'stats': {'n_domains': rows, 'command': ' '.join(command[:-2]) + ' <hic> <dir>', 'settings': {'java_heap': HEAP}}}))


if __name__ == '__main__':
    main(sys.argv[1])
