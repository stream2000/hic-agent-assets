"""compartment_comparison's line on the switching direction under each axis: an axis has a direction only where a
two-sided exact binomial test of its A->B against B->A counts (equal odds) gives p < 0.05. 1/0 against 0/1 is no flip
(neither axis has a direction); an axis with a direction beside one without is said as such; axes apart from equal on
opposite sides are a flip."""
import importlib.util
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cc', here.parent / 'queries' / 'compartment_comparison.py')
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)
cc._switching = lambda d, *a: d['concordance']         # the gene-axis rows stand for their concordance step

row = lambda ab, ba: [{'condition': 'tnf', 'n_start_A': 1000, 'A_to_B': ab / 1000, 'n_start_B': 1000,
                       'B_to_A': ba / 1000}]


def line(main, gene, pc=None):
    axis = {'result': row(*gene), **({'pc': {'result': row(*pc)}} if pc else {})}
    return cc._axis_direction({}, axis, row(*main), 'ctrl')


# the binomial test itself: 1/0 has p 1; 6/0 has p 2/64; 10/2 p 0.039; 7/3 p 0.34
assert cc._binom_p(1, 0) == 1.0 and cc._binom_p(0, 0) == 1.0
assert abs(cc._binom_p(6, 0) - 0.03125) < 1e-12 and abs(cc._binom_p(2, 10) - 0.0386) < 1e-3
assert cc._side(1, 0) is None and cc._side(6, 0) == 'A->B' and cc._side(2, 10) == 'B->A' and cc._side(7, 3) is None

q12 = line((0, 0), (1, 0), (0, 1))                      # Q12 r13: 0/0, 1/0, 0/1 is no flip
assert q12.startswith('- No axis gives a switching direction') and 'depends on the axis' not in q12, q12
assert line((0, 0), (0, 0)).startswith('- No bin switches on any axis'), line((0, 0), (0, 0))
flip = line((50, 20), (10, 30))
assert flip.startswith('- The larger switching direction depends on the axis') and 'binomial p=' in flip, flip
one = line((50, 20), (3, 2))
assert one.startswith('- A switching direction on one axis and none on another') and 'no direction' in one, one
same = line((50, 20), (40, 10))
assert same.startswith('- Agrees across axes'), same
noisy = line((5, 2), (1, 3))                            # opposite larger sides, neither apart from equal
assert noisy.startswith('- No axis gives a switching direction'), noisy
print('ok')
