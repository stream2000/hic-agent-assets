#!/usr/bin/env python3
"""arrowhead_domains, method pooled: one fixed domain set from several .hic (D104).

A script entry (D72), run in the CustardPy image as `python3 arrowhead_pooled.py <job.json>`. Juicer Arrowhead is
called on each .hic exactly as method each calls it (arrowhead_domains.py: the lab pipeline's juicer_callTAD.sh call for
one resolution), then the calls are pooled: a domain called in several .hic with the same chrom, start and end is read
once (the scores of the first .hic in sample order are kept), and called_in names every sample that called it. The lab
pipeline and Rao et al. 2014 call Arrowhead once on the merged control map instead; this is the reading for a control
condition registered only as replicates. Standard library only."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arrowhead_domains import HEAP, JAR, empty_note, fail, run_arrowhead  # noqa: E402  (the same jar, heap, call and refusal as method each)

COLUMNS = ['chrom', 'start', 'end', 'corner_score', 'uvar', 'lvar', 'usign', 'lsign']


def call(hic, params, tmp, nproc):
    """Arrowhead on one .hic, as method each calls it: [(chrom, start, end, *scores)] and the command."""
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
    calls = tmp / 'arrowhead' / str(facts['sample'])
    calls.mkdir(parents=True, exist_ok=True)
    command = ['java', f'-Djava.io.tmpdir={tmp}', HEAP, '-jar', JAR, 'arrowhead', *(['-c', ','.join(chroms)] if chroms else []),
               '-m', str(size), '-r', str(resolution), '--threads', str(nproc), '-k', norm, '--ignore-sparsity',
               hic['path'], str(calls)]
    print(' '.join(command), flush=True)
    blocks = calls / f'{resolution}_blocks.bedpe'
    code, _, lines = run_arrowhead(command, blocks)
    if code or lines is None:
        fail(f"juicer_tools arrowhead exited with code {code} on {facts['sample']}"
             + ('' if blocks.is_file() else f' and wrote no {blocks.name}'))
    rows = []
    for line in lines[1:]:
        if line.startswith('#') or not line.strip():
            continue
        f = line.split('\t')
        rows.append((f[0], f[1], f[2], *f[11:16]))
    return rows, command


def main(job_path):
    job = json.loads(Path(job_path).read_text())
    hics, params = sorted(job['inputs']['hics'], key=lambda h: str(h['facts']['sample'])), job['params']
    conditions = sorted({str(h['facts'].get('condition')) for h in hics})
    if len(conditions) != 1:
        fail(f'method pooled pools the replicates of one condition; the .hic given are of {", ".join(conditions)}')
    tmp, out = Path(job['tmp']), Path(job['output_dir'])
    pooled, called_in, per_sample, command, empty = {}, {}, {}, None, []
    for hic in hics:
        sample = str(hic['facts']['sample'])
        rows, command = call(hic, params, tmp, job['nproc'])
        per_sample[sample] = len(rows)
        if not rows:
            empty.append(sample)
        for row in rows:
            key = row[:3]
            pooled.setdefault(key, row)
            called_in.setdefault(key, [])
            if sample not in called_in[key]:
                called_in[key].append(sample)
    resolution = int(params['resolution'])
    if len(empty) == len(hics):
        fail(f"Arrowhead gave 0 domains for every replicate at {resolution / 1000:g} kb, so there is no domain set: "
             + '; '.join(f"{sample}: 0 domains, Arrowhead exit 0" for sample in empty))
    notes = [f"{empty_note(sample, resolution)[:-1]} and the pool goes on without it." for sample in empty]
    if len(empty) * 2 > len(hics):
        notes.append(f"Arrowhead pooled domains rest on {len(hics) - len(empty)} of {len(hics)} replicates "
                     f"({', '.join(empty)} gave 0 domains): a thin basis for a fixed domain set.")
    condition = conditions[0]
    name = f'pooled_{condition}'
    where = f'result/arrowhead_domains/{name}/'
    (out / where).mkdir(parents=True, exist_ok=True)
    keys = sorted(pooled, key=lambda k: (k[0], int(k[1]), int(k[2])))
    with (out / where / 'domains.tsv').open('w') as sink, (out / where / 'domains.bed').open('w') as bed:
        sink.write('\t'.join(COLUMNS + ['called_in', 'n_called']) + '\n')
        for key in keys:
            sink.write('\t'.join([*pooled[key], ','.join(called_in[key]), str(len(called_in[key]))]) + '\n')
            bed.write('\t'.join(key) + '\n')
    samples = [str(h['facts']['sample']) for h in hics]
    domain_facts = {'sample': name, 'condition': condition, 'caller': 'Arrowhead', 'binning': {'bin_size': resolution},
                    'members': samples,
                    'called_on': [{'sample': str(h['facts']['sample']), 'condition': h['facts'].get('condition'),
                                   'hic': h['object_id'], 'members': h['facts'].get('members', [h['facts']['sample']])}
                                  for h in hics],
                    'pooled': {'replicates': samples, 'calls_per_replicate': per_sample, 'n_pooled': len(keys),
                               **({'empty_replicates': empty} if empty else {}),
                               'rule': 'union of the replicates\' Arrowhead calls; a domain with the same chrom, start and '
                                       'end in several replicates is read once (D104). The lab pipeline and Rao 2014 '
                                       'call Arrowhead once on the merged control map instead.'},
                    'derivation': {'method': 'juicer_tools arrowhead on each replicate, pooled', 'caller': 'Arrowhead',
                                   'version': '1.22.01', 'resolution': resolution, 'normalization': params['normalization'],
                                   'matrix_size': int(params['matrix_size']), 'coordinate_system': '0-based half-open'}}
    Path(job['result']).write_text(json.dumps({
        'files': {'domains': where + 'domains.tsv'}, 'facts': {'domains': domain_facts},
        'stats': {'n_domains': len(keys), 'calls_per_replicate': per_sample,
                  'command': ' '.join(command[:-2]) + ' <hic> <dir> (once per replicate)', 'settings': {'java_heap': HEAP},
                  **({'data_notes': notes} if notes else {})}}))


if __name__ == '__main__':
    main(sys.argv[1])
