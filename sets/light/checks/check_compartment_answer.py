"""compartment_comparison's result answer block (the top of REPORT.md and the query's run log entry): switching is read
as retention by starting class with the replicate-consistent switch beside it, segregation on classes no condition
chose, and a qualifier sits in the part it qualifies when readings disagree by sign (a fixed class set, a class-pair
block under the two class tracks). The readings are stubbed: this checks the block, the measures have their own checks."""
import csv
import importlib.util
import sys
from pathlib import Path

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cc', here.parent / 'queries' / 'compartment_comparison.py')
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

REF, COND = 'normal', 'tumour'


def write(path, rows):
    with path.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    return path


class Job:
    def __init__(self, tables):
        self.tables, self.notes, self.facts = tables, [], {}


class Result:
    def __init__(self, tables):
        self.jobs = {'group': Job(tables)}

    def table(self, name):
        return self.jobs['group'].tables[name]


class Compared:
    def __init__(self, effect, p=0.03):
        self.rows = [{'contrast': f'{COND} vs {REF}', 'primary': 'True', 'test': 'rank_sum', 'n_reference': 4,
                      'n_condition': 4, 'p_counts': 'registered units', 'effect': effect, 'p': p, 'p_floor': 0.0286}]


switches = write(root / 'switches.tsv', [
    {'condition': COND, 'n_start_A': 1000, 'A_retained': 0.8, 'A_to_B': 0.05, 'A_to_mixed': 0.15, 'n_start_B': 900,
     'B_retained': 0.7, 'B_to_A': 0.1, 'B_to_mixed': 0.2, 'consistent_bins': 1500, 'switched_consistent': 0.09,
     'mixed_share_reference': 0.1, 'mixed_share_condition': 0.2}])
blocks = write(root / 'blocks.tsv', [
    {'scope': 'genome', 'classes_from': REF, 'block': 'AA', 'mean_log2fc': -0.1},
    {'scope': 'genome', 'classes_from': REF, 'block': 'AB', 'mean_log2fc': 0.2},
    {'scope': 'genome', 'classes_from': COND, 'block': 'AA', 'mean_log2fc': 0.05},
    {'scope': 'genome', 'classes_from': COND, 'block': 'AB', 'mean_log2fc': 0.15},
    {'scope': 'chr1', 'classes_from': COND, 'block': 'AA', 'mean_log2fc': 9}])
pairs = write(root / 'pairs.tsv', [
    {'sample_a': 'normal0', 'sample_b': 'tumour0', 'condition_a': REF, 'condition_b': COND, 'same_unit': 'False',
     'median_chrom_pearson': 0.932},
    {'sample_a': 'normal0', 'sample_b': 'normal1', 'condition_a': REF, 'condition_b': REF, 'same_unit': 'False',
     'median_chrom_pearson': 0.97}])
results = {'concordance': Result({'consensus_switches': switches, 'pairs': pairs}),
           'contact_change': Result({'blocks': blocks})}
rows = [{'sample': f'{c}{i}', 'condition': c, 'unit': f'u{i}'} for c in (REF, COND) for i in range(4)]
comparisons = {'segregation_pooled': Compared(-0.2), 'strength_own': Compared(-0.5), 'strength_pooled': Compared(-0.4),
               'segregation': Compared(-0.3), 'chr_seg_cond_classes': Compared(0.1), 'r_to_ref_samples': Compared(-0.02)}
params = {'split_half': 'auto'}
gene_axis = {'has_genes': False, 'result': None}
block = '\n'.join(cc._answer(params, results, rows, comparisons, REF, COND, gene_axis, [], []))
print(block)

assert block.startswith('## For your answer')
assert 'Design: normal 4 and tumour 4 units (n counts registered units); rank_sum, smallest p 0.0286' in block
conc = block.split('**concordance**')[1].split('**strength**')[0]
# retention by starting class is the main reading; the consistent switch and the mixed shares beside it
assert 'Of the 1,000 bins A in normal: 80.0% stay A, 5.0% become B, 15.0% mixed' in conc, conc
assert conc.index('Main reading, retention by starting class') < conc.index('Beside it, switches every sample shows')
assert '9.0% switch (with many samples few bins pass' in conc and 'mixed share normal 10.0%, tumour 20.0%' in conc
# track similarity leads with the per-chromosome E1 correlation (the papers' statistic); the mean r beside it
assert 'Track similarity: E1 correlation per chromosome' in conc and 'tumour vs normal: normal0/tumour0 0.932' in conc
assert conc.index('0.932') < conc.index('Beside it, the mean r of E1 with the normal samples')
strength = block.split('**strength**')[1].split('**fixed_set**')[0]
assert strength.index('segregation_pooled') < strength.index('strength_own')        # pooled classes lead
assert 'not robust' not in strength                                                  # all three agree in sign
fixed = block.split('**fixed_set**')[1].split('**class_contacts**')[0]
assert 'The sign depends on the class set' in fixed and 'tumour classes (chr_seg_cond_classes) +0.1' in fixed
contacts = block.split('**class_contacts**')[1]
assert 'The direction of AA differs between the two class tracks' in contacts and '+9' not in contacts
assert 'Not run: switch counts with the vector that follows gene density best (genes=' in block
assert 'one map a side' not in conc                    # no split warning: no line beside the counts

# one map a side and a map's own sign noise as large as the switching: said beside the counts it qualifies
split_rows = [{'condition': COND, 'sample_condition': 'tumour0', 'sample_reference': 'normal0',
               'switched_both_halves': 0.01, 'disagreement_ref': 0.05, 'disagreement_cond': 0.3}]
warn = ['tumour0 vs normal0: tumour0\'s two halves disagree in sign on 30.0% of bins, as many as the two maps do']
block = '\n'.join(cc._answer(params, results, rows, comparisons, REF, COND, gene_axis, split_rows, warn))
conc = block.split('**concordance**')[1].split('**noise_floor**')[0]
assert 'These counts come from one map a side' in conc and '30.0% of bins' in conc, conc
assert conc.index('Main reading, retention by starting class') < conc.index('These counts come from one map a side')
print('ok')
