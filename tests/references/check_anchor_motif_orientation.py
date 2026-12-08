"""anchor_motif_orientation on planted CTCF sites: a random genome (FASTA) with the CTCF consensus (JASPAR MA0139.1)
written at known positions on a known strand, peaks over the planted sites, loops between them. By hand: every planted
site is a FIMO hit at its position and strand (sites.tsv; FIMO also reports a few other hits in the peaks, one beside a
reverse-strand plant on the + strand), and each loop's anchor takes the strand of the hits in its peak (unanimous; hits
on both strands: both), so the class is convergent (+ then -), divergent (- then +) or tandem (+ + / - -) as the hits
are; an anchor with hits on both strands or without a peak is not oriented; a trans loop is left out. Per set the counts and shares of the classes and the one-sided binomial
p of the convergent count against 1/4 follow from those classes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from _fixture import job, parameters

root = Path(sys.argv[1])
rng = np.random.default_rng(23)
MOTIF = 'TGGCCACCAGGGGGCGCTA'                       # the CTCF consensus, + strand
comp = str.maketrans('ACGT', 'TGCA')
L, STEP, BIN = 60_000, 5_000, 1_000
CHROMS = ['chr1', 'chr2', 'chr3']
plan, seqs = {}, {}
for k, c in enumerate(CHROMS):
    s = list(rng.choice(list('ACGT'), L))
    plan[c] = []
    for n, b in enumerate(range(STEP, L - STEP, STEP)):         # a site every 5 kb, its strand by a fixed pattern
        strand = '+' if (n * 7 + k) % 3 else '-'
        m = MOTIF if strand == '+' else MOTIF.translate(comp)[::-1]
        at = b + 490
        s[at:at + len(m)] = list(m)
        plan[c].append((b, strand, at))
    seqs[c] = ''.join(s)
with open(root / 'genome.fa', 'w') as fh:
    for c, s in seqs.items():
        fh.write(f'>{c}\n' + '\n'.join(s[i:i + 60] for i in range(0, len(s), 60)) + '\n')
with open(root / 'genome.fa.fai', 'w') as fh:
    off = 0
    for c, s in seqs.items():
        off += len(c) + 2
        fh.write(f'{c}\t{len(s)}\t{off}\t60\t61\n')
        off += len(s) + (len(s) + 59) // 60
peaks = pd.DataFrame([(c, b + 400, b + 600) for c in CHROMS for b, _, _ in plan[c]], columns=['chrom', 'start', 'end'])
peaks.to_csv(root / 'CTCF.bed', sep='\t', header=False, index=False)
# loops: neighbours and next-but-one neighbours (1 kb anchors), one anchor in no peak, one trans loop
loops = []
for c in CHROMS:
    bins = [b for b, _, _ in plan[c]]
    loops += [(c, x, x + BIN, c, y, y + BIN) for x, y in zip(bins, bins[1:])]
    loops += [(c, x, x + BIN, c, y, y + BIN) for x, y in zip(bins, bins[2:])]
loops.append(('chr1', 2_000, 3_000, 'chr1', plan['chr1'][1][0], plan['chr1'][1][0] + BIN))     # left anchor: no peak
loops.append(('chr1', plan['chr1'][0][0], plan['chr1'][0][0] + BIN, 'chr2', plan['chr2'][0][0], plan['chr2'][0][0] + BIN))
loops = pd.DataFrame(loops, columns=['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2'])
loops.to_csv(root / 'loops.bedpe', sep='\t', index=False)

r = job(root / 'job', 'anchor_motif_orientation.py',
        {'loops': str(root / 'loops.bedpe'), 'peaks': {'CTCF': str(root / 'CTCF.bed')}, 'genome': str(root / 'genome.fa')},
        parameters('anchor_motif_orientation', random_draws=50), nproc=1)
sites = pd.read_csv(r['tables']['sites'], sep='\t')
want = {(c, at, at + len(MOTIF), strand) for c in CHROMS for _, strand, at in plan[c]}
got = set(zip(sites.chrom, sites.start, sites.end, sites.strand))
assert want <= got, sorted(want - got)[:5]
extra = got - want
print('planted sites found', len(want), 'other FIMO hits in the peaks', len(extra))

# an anchor's strand by hand: the strands of every FIMO hit overlapping its site's peak (its only peak: anchors are 1 kb,
# widened by one bin, sites 5 kb apart): one strand -> that strand, both -> 'both'
def strand_of(c, b):
    hits = sites[(sites.chrom == c) & (sites.start < b + 600) & (sites.end > b + 400)]
    kinds = set(hits.strand)
    return 'none' if not kinds else kinds.pop() if len(kinds) == 1 else 'both'


strand_at = {(c, b): strand_of(c, b) for c in CHROMS for b, _, _ in plan[c]}
assert sum(v == 'both' for v in strand_at.values()) >= 1, strand_at        # a peak with hits on both strands
CLASS = {('+', '-'): 'convergent', ('-', '+'): 'divergent', ('+', '+'): 'tandem_forward', ('-', '-'): 'tandem_reverse'}
out = pd.read_csv(r['tables']['loops'], sep='\t')
cis = loops[loops.chrom1 == loops.chrom2].reset_index(drop=True)
assert len(out) == len(cis), (len(out), len(cis))           # the trans loop is left out
hand = []
for x in cis.itertuples():
    a, b = strand_at.get((x.chrom1, x.start1), 'none'), strand_at.get((x.chrom2, x.start2), 'none')
    hand.append((a, b, CLASS.get((a, b), 'not_oriented')))
hand = pd.DataFrame(hand, columns=['left_orientation', 'right_orientation', 'motif_class'])
bad = (out[['left_orientation', 'right_orientation', 'motif_class']].astype(str).values != hand.values).any(axis=1)
assert not bad.any(), (pd.concat([out[['chrom1', 'start1', 'start2', 'left_orientation', 'right_orientation', 'motif_class']], hand], axis=1)[bad].to_string(), sorted(extra))
s = pd.read_csv(r['tables']['summary'], sep='\t').iloc[0]
counts = hand.motif_class.value_counts()
n_or = int(counts.drop('not_oriented', errors='ignore').sum())
for cls in ('convergent', 'divergent', 'tandem_forward', 'tandem_reverse'):
    assert s[f'n_{cls}'] == counts.get(cls, 0), (cls, s[f'n_{cls}'], counts.get(cls, 0))
assert s.n_oriented == n_or and s.n_loops == len(cis), s
assert np.isclose(s.frac_convergent, counts.get('convergent', 0) / n_or), s
assert np.isclose(s.frac_tandem, (counts.get('tandem_forward', 0) + counts.get('tandem_reverse', 0)) / n_or), s
assert np.isclose(s.p_convergent_binomial, binomtest(int(counts.get('convergent', 0)), n_or, 0.25, alternative='greater').pvalue), s
print('anchor_motif_orientation: classes', counts.to_dict(), 'match the planted strands')
