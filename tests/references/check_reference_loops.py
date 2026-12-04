"""reference_loops writes where each loop was selected (selected_on): with the union (the default set) the samples that
called it, by the labels they are given under, in that order, whatever a call table's own selected_on column says (an
older loop_calls table carries one from its cached call, possibly of another label); with set specific the condition's
callers and every reference sample selected low (the loop is in the set because no reference sample called it). Three
samples: WT1 and WT2 (the reference condition, plain BEDPE) and KO1 (a table with a stale selected_on column); one KO1
loop is 5 kb from a WT1 call (Juicer CompareLists:
the same loop within 10 kb), one is KO1's alone, one is called by all three."""
import sys
from pathlib import Path

import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
cols = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']
shared = ('chr1', 100_000, 110_000, 'chr1', 400_000, 410_000)
wt1 = pd.DataFrame([shared, ('chr1', 500_000, 510_000, 'chr1', 900_000, 910_000)], columns=cols)
wt2 = pd.DataFrame([shared, ('chr2', 200_000, 210_000, 'chr2', 600_000, 610_000)], columns=cols)
ko1 = pd.DataFrame([shared, ('chr1', 505_000, 515_000, 'chr1', 905_000, 915_000),       # WT1's second loop, 5 kb off
                    ('chr2', 300_000, 310_000, 'chr2', 800_000, 810_000)], columns=cols)  # KO1's alone
ko1['selected_on'] = 'OTHER'                                    # an older cached loop_calls table: not this label
wt1.to_csv(root / 'wt1.bedpe', sep='\t', index=False, header=False)
wt2.to_csv(root / 'wt2.bedpe', sep='\t', index=False, header=False)
ko1.to_csv(root / 'ko1.tsv', sep='\t', index=False)
calls = [{'label': 'WT1', 'path': str(root / 'wt1.bedpe'), 'group': 'WT'},
         {'label': 'WT2', 'path': str(root / 'wt2.bedpe'), 'group': 'WT'},
         {'label': 'KO1', 'path': str(root / 'ko1.tsv'), 'group': 'KO'}]


def loops_of(res):
    t = pd.read_csv(res['tables']['loops'], sep='\t', keep_default_na=False)
    return {tuple(r[c] for c in cols): (r['samples'], r['selected_on']) for r in t.to_dict('records')}


p = parameters('reference_loops')
assert p['set'] == 'union', p
got = loops_of(job(root / 'union', 'reference_loops.py', {'calls': calls}, p))
want = {shared: ('WT1,WT2,KO1', 'WT1;WT2;KO1'),
        ('chr1', 500_000, 510_000, 'chr1', 900_000, 910_000): ('WT1', 'WT1'),
        ('chr2', 200_000, 210_000, 'chr2', 600_000, 610_000): ('WT2', 'WT2'),
        ('chr1', 505_000, 515_000, 'chr1', 905_000, 915_000): ('KO1', 'KO1'),
        ('chr2', 300_000, 310_000, 'chr2', 800_000, 810_000): ('KO1', 'KO1')}
assert got == want, got

got = loops_of(job(root / 'specific', 'reference_loops.py', {'calls': calls}, dict(p, set='specific', reference='WT')))
assert got == {('chr2', 300_000, 310_000, 'chr2', 800_000, 810_000): ('KO1', 'KO1;WT1:low;WT2:low')}, got
print('reference_loops selected_on ok')
