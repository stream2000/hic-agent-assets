"""tadcompare_boundary_classes' Python wrapper around its two R programs, with R stubbed (the package runs in its own
image, check_tadcompare_real; its classes are TADCompare's): the scope name is resolved on every map's own chromosome names (all_nuclear on
'chr1'/'1' spellings keeps the autosomes and X and drops Y and the mitochondrion), a chromosome the scope selects on one
map and not on another is left out and named to R (scope_absent), a list is passed on as given (and named in the facts), a scope that selects
nothing stops before R runs; after R, parts.tsv gives the classes per chromosome part (the autosomes and X apart), each
part's shares over its own rows, and is listed among the result's tables; a chromosome absent from one map is in no part, so one part
left writes no parts.tsv."""
import csv
import json
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
RECIPE = Path(__file__).resolve().parents[2] / 'recipes' / 'tadcompare_boundary_classes.py'
sys.path.insert(0, str(RECIPE.parent))
import tadcompare_boundary_classes as T  # noqa: E402

# R's rows per chromosome: (Type, Enriched_In)
ROWS = {'chr1': [('Non-Differential', 'Matrix 1')] * 6 + [('Strength Change', 'Matrix 2')] * 2,
        'chr2': [('Non-Differential', 'Matrix 2')] * 4 + [('Shifted', 'Matrix 1')] * 2,
        'chrX': [('Non-Differential', 'Matrix 1')] + [('Strength Change', 'Matrix 1')] * 3}
TYPES = ['Non-Differential', 'Shifted', 'Merge', 'Split', 'Complex', 'Strength Change']


def run(case, names, chroms):
    """The recipe's main with R stubbed: (the scoped job R was given, the result) or the exit message."""
    folder = root / case
    (folder / 'tmp').mkdir(parents=True, exist_ok=True)
    job = {'inputs': {}, 'params': {'chroms': chroms}, 'tmp': str(folder / 'tmp'), 'out_dir': str(folder / 'out'),
           'result': str(folder / 'result.json')}
    (folder / 'job.json').write_text(json.dumps(job))
    given = {}

    def fake_r(argv, input=None, **kw):
        if input == T._NAMES:
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(names), stderr='')
        assert input == T._TADCOMPARE, argv
        scoped = json.loads(Path(argv[-1]).read_text())
        given.update(scoped)
        out = Path(scoped['out_dir'])
        out.mkdir(parents=True, exist_ok=True)
        rows = [dict(condition_a='a', condition_b='b', chrom=c, Boundary=i, Type=t, Enriched_In=e)
                for c in scoped['params']['chroms'] for i, (t, e) in enumerate(ROWS.get(c, []))]
        with open(out / 'boundaries.tsv', 'w', newline='') as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]), delimiter='\t')
            w.writeheader()
            w.writerows(rows)
        with open(out / 'type_counts.tsv', 'w', newline='') as h:
            w = csv.writer(h, delimiter='\t')
            w.writerow(['Type', 'Count'])
            w.writerows([t, sum(r['Type'] == t for r in rows)] for t in TYPES)
        Path(scoped['result']).write_text(json.dumps({'tables': {'boundaries': str(out / 'boundaries.tsv'),
                                                                  'counts': str(out / 'type_counts.tsv')},
                                                       'facts': {'chroms': scoped['scope_spec'],
                                                                 'chromosomes_scored': scoped['params']['chroms'],
                                                                 'chromosomes_skipped': {k: 'absent from at least one selected map'
                                                                                         for k in scoped['scope_absent']}}}))
        return subprocess.CompletedProcess(argv, 0)
    try:
        with patch.object(subprocess, 'run', fake_r), patch.object(sys, 'argv', [str(RECIPE), str(folder / 'job.json')]):
            runpy.run_path(str(RECIPE), run_name='__main__')
    except SystemExit as stop:
        return None, str(stop)
    return given, json.loads((folder / 'result.json').read_text())


ucsc = ['chr1', 'chr2', 'chrX', 'chrY', 'chrM', 'chrUn_x']
ensembl = ['1', '2', 'X', 'Y', 'MT']
given, result = run('nuclear', [ucsc, ensembl], 'all_nuclear')
assert given['params']['chroms'] == ['chr1', 'chr2', 'chrX'] and given['scope_spec'] == 'all_nuclear', given
assert given['scope_absent'] == [], given
with open(result['tables']['parts']) as h:
    parts = {(r['part'], r['Type']): r for r in csv.DictReader(h, delimiter='\t')}
auto, x = parts[('autosomes', 'Non-Differential')], parts[('chrX', 'Non-Differential')]
assert (auto['chroms'], auto['Count'], auto['n_boundaries'], auto['n_stronger_in_matrix1']) == ('chr1, chr2', '10', '14', '6'), auto
assert abs(float(auto['share']) - 10 / 14) < 1e-12, auto
assert (x['Count'], x['n_boundaries'], float(x['share'])) == ('1', '4', 0.25), x
assert parts[('chrX', 'Strength Change')]['n_stronger_in_matrix1'] == '3', parts
assert {p for p, _ in parts} == {'autosomes', 'chrX'} and len(parts) == 2 * len(TYPES), sorted(parts)

# X on one map only: left out, named to R
given, result = run('one-x', [ucsc, ['1', '2', 'Y', 'MT']], 'all_nuclear')
assert given['params']['chroms'] == ['chr1', 'chr2'] and given['scope_absent'] == ['X'], given
assert 'parts' not in result['tables'], result            # one part: no parts.tsv
given, _ = run('autosomes', [ucsc, ensembl], 'autosomes')
assert given['params']['chroms'] == ['chr1', 'chr2'], given
given, _ = run('list', [ucsc, ensembl], ['chr2', 'chrX'])
assert given['params']['chroms'] == ['chr2', 'chrX'] and given['scope_spec'] == ['chr2', 'chrX'], given
none, said = run('none', [['chrY', 'chrM'], ['Y', 'MT']], 'all_nuclear')
assert none is None and said.startswith("chroms 'all_nuclear' selects no chromosome every selected map has"), said
print('ok')
