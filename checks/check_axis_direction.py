"""The compartment queries' switch direction (_compartments.side, dir_text): a direction stands only where chromosome
draws of the switched bins set A->B and B->A apart from equal (the share of A->B over the draws leaves out one half:
bins of one chromosome are not independent units); the exact binomial of the two counts is a description beside it and
admits nothing. Counts carried by one chromosome have no direction however small the binomial p; fewer than three
chromosomes give none. A count in the tens of thousands renders at once."""
import importlib.util
import time
from pathlib import Path

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cc', here.parent / 'queries' / '_compartments.py')
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

CHROMS = [f'chr{i}' for i in range(1, 9)]


def spread(ab, ba):
    """The bins dealt over eight chromosomes in turn: every chromosome switches alike."""
    out = {c: [0, 0] for c in CHROMS}
    for k in range(ab):
        out[CHROMS[k % 8]][0] += 1
    for k in range(ba):
        out[CHROMS[k % 8]][1] += 1
    return {c: v for c, v in out.items() if v != [0, 0]}


side = lambda ab, ba, blocks=None: cc.side(ab, ba, spread(ab, ba) if blocks is None else blocks)
assert side(1, 0) == 'no direction' and side(0, 0) == 'no direction'   # fewer than three chromosomes switch
assert side(60, 20) == 'A->B more' and side(20, 60) == 'B->A more' and side(41, 39) == 'no direction'
# one chromosome carries every A->B: the binomial says p ~ 1e-11, the chromosomes give no direction
lumpy = {'chr1': [60, 2], **{c: [0, 3] for c in CHROMS[1:]}}
assert cc.side(60, 23, lumpy) == 'no direction' and cc.hicresult.binomial_p(60, 23) < 1e-4
text = cc.dir_text(60, 23, lumpy)
assert 'no direction (A->B share' in text and 'binomial p' in text and 'bins as independent' in text, text
# the binomial admits nothing: 5 / 2 dealt over five chromosomes leans A->B on every chromosome that is not a tie
assert side(5, 2) == 'A->B more' and cc.hicresult.binomial_p(5, 2) > 0.4
assert cc.dir_text(0, 0, {}) == '0 / 0 (no switch)'
t = time.perf_counter()
cc.dir_text(41130, 20920, spread(41130, 20920))
assert time.perf_counter() - t < 2.0
print('ok')
