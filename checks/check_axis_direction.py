"""compartment_comparison's line on the switching direction under each axis: an axis has a direction only where
chromosome draws of its switched bins set A->B and B->A apart from equal (the share of A->B over the draws leaves out
one half: bins of one chromosome are not independent units, and the exact binomial of the two counts is a
description beside it). 1/0 against 0/1 is no flip (neither axis has a direction); an axis with a direction beside
one without is said as such; axes apart from equal on opposite sides are a flip; counts carried by one chromosome
have no direction however small the binomial p."""
import importlib.util
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cc', here.parent / 'queries' / 'compartment_comparison.py')
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)
cc._switching = lambda d, *a: d['concordance']         # the gene-axis rows stand for their concordance step

CHROMS = [f'chr{i}' for i in range(1, 9)]


def spread(ab, ba):
    """The bins dealt over eight chromosomes in turn: every chromosome switches alike."""
    out = {c: [0, 0] for c in CHROMS}
    for k in range(ab):
        out[CHROMS[k % 8]][0] += 1
    for k in range(ba):
        out[CHROMS[k % 8]][1] += 1
    return {c: v for c, v in out.items() if v != [0, 0]}


def row(ab, ba, blocks=None):
    return [{'condition': 'tnf', 'n_start_A': 1000, 'A_to_B': ab / 1000, 'n_start_B': 1000, 'B_to_A': ba / 1000,
             '_blocks': spread(ab, ba) if blocks is None else blocks}]


def line(main, gene, pc=None):
    axis = {'result': row(*gene), **({'pc': {'result': row(*pc)}} if pc else {})}
    return cc._axis_direction({}, axis, row(*main), 'ctrl')


side = lambda ab, ba, blocks=None: cc._side(ab, ba, spread(ab, ba) if blocks is None else blocks)
assert side(1, 0) is None and side(0, 0) is None                      # fewer than three chromosomes switch
assert side(60, 20) == 'A->B' and side(20, 60) == 'B->A' and side(41, 39) is None
# one chromosome carries every A->B: the binomial says p ~ 1e-11, the chromosomes give no direction
lumpy = {'chr1': [60, 2], **{c: [0, 3] for c in CHROMS[1:]}}
assert cc._side(60, 23, lumpy) is None and cc.hicresult.binomial_p(60, 23) < 1e-4
text = cc._counts(60, 23, lumpy)
assert 'no direction: share of A->B' in text and 'binomial p=' in text and 'bins taken as independent' in text, text
# a count in the tens of thousands renders at once (an exact sum takes minutes)
import time
t = time.perf_counter()
cc._counts(41130, 20920, spread(41130, 20920))
assert time.perf_counter() - t < 2.0

q12 = line((0, 0), (1, 0), (0, 1))                      # 0/0, 1/0, 0/1 is no flip
assert q12.startswith('- No axis gives a switching direction') and 'depends on the axis' not in q12, q12
assert line((0, 0), (0, 0)).startswith('- No bin switches on any axis'), line((0, 0), (0, 0))
flip = line((50, 20), (10, 30))
assert flip.startswith('- The larger switching direction depends on the axis') and 'share of A->B' in flip, flip
one = line((50, 20), (3, 2))
assert one.startswith('- A switching direction on one axis and none on another') and 'no direction' in one, one
same = line((50, 20), (40, 10))
assert same.startswith('- Agrees across axes'), same
noisy = line((5, 2), (1, 3))                            # opposite larger sides, neither apart from equal
assert noisy.startswith('- No axis gives a switching direction'), noisy
print('ok')
