"""Source-ordered annotation decision on separately computed reference class coverage, in integer bases."""
from fractions import Fraction

import numpy as np
from ._common import one, outputs, read_table, write_table


def exact_threshold(threshold):
    """The threshold as the decimal the caller wrote (0.7 is 7/10, not the float 0.6999999999999999556)."""
    return Fraction(str(threshold))


def annotate(coverage, threshold=0.7):
    """The ordered strict rule of annotateTAD.py, decided on integer bases: a class (or the sum of two) qualifies when
    covered_bp / domain_bp > threshold, i.e. covered_bp * denominator > numerator * domain_bp. The float fractions
    of the source (StrongA + WeakA = 0.7000000000000001 for 1/12 + 37/60 of a domain) decide a domain at exactly the
    threshold wrongly; here exactly 70% never qualifies."""
    if not 0.5 <= threshold < 1:
        raise ValueError('support_fraction must be in [0.5,1)')
    need = ['domain_bp'] + [c + '_bp' for c in ('StrongA', 'WeakA', 'WeakB', 'StrongB')]
    if absent := [c for c in need if c not in coverage]:
        raise ValueError(f'the coverage table lacks the integer base columns {absent}; the annotation is decided on integer bases')
    frame = coverage.copy()
    t = exact_threshold(threshold)
    length = frame.domain_bp.astype('int64').to_numpy()
    a, wa, wb, b = (frame[c + '_bp'].astype('int64').to_numpy() for c in ('StrongA', 'WeakA', 'WeakB', 'StrongB'))
    over = lambda bp: bp * t.denominator > t.numerator * length
    frame['annotation'] = np.select([over(a), over(a + wa), over(b), over(b + wb), over(wa + wb)],
                                    ['StrongA', 'WeakA', 'StrongB', 'WeakB', 'Perturbated'], default='ambiguous')
    # domains of chromosomes the run's chroms leaves out (compartment_domain_coverage) are not classified: the label says
    # why, instead of the "ambiguous" a zero coverage would give
    if 'contact_status' in frame:
        frame.loc[frame.contact_status.eq('excluded_by_chroms'), 'annotation'] = 'excluded_by_chroms'
    return frame


def run(ctx, inputs, params):
    obj = one(inputs, 'coverage')
    frame = annotate(read_table(obj.path)[0], params['support_fraction'])
    meta = dict(obj.facts, parameters=params, coverage_source=obj.object_id)
    where = 'result/compartment_domain_annotation'
    (ctx.staging / where).mkdir(parents=True)
    return outputs({'annotations': write_table(ctx, where + '/annotations.parquet', frame, meta, tsv=True)},
                   {'annotations': meta})
