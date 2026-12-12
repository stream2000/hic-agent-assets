"""Compare registered library QC within and between the selected conditions without fitting new groups."""
import importlib.util
import itertools
import math

from hicrun import config, problem, result_values as rv


LIBRARY_NUMBERS = ('pairs_cis_fraction', 'valid_fraction', 'dup_fraction', 'valid_pairs')


def _pipeline_qc():
    """The asset set's reader of the pipeline QC beside a map (recipes/_pipeline_qc.py, standard library only: the one
    library_batches reads in its image), loaded by its path."""
    path = config.assets() / 'recipes' / '_pipeline_qc.py'
    spec = importlib.util.spec_from_file_location('hicrun_pipeline_qc', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(design, compared, parameters):
    """The registered pipeline QC of the compared samples (alignment_stats: pairtools stats, CustardPy's
    mapping_stats.txt or Juicer's statistics) that sets a condition apart from the reference beyond the spread within
    a condition: one problem with each side's numbers. The rule is library_batches' own cut, applied to the conditions
    as compared: the distance between two libraries is the largest difference of their cis, duplicate and valid shares,
    and the conditions stand apart when the smallest distance across them exceeds the largest within a condition by
    its gap_factor and the counting noise by its counting_z. Nothing when a sample has no pipeline QC, the formats
    differ, or fewer than three libraries are compared (library_batches needs three for groups)."""
    cond_of = (lambda s: s.stratum(design['level'])) if design.get('level') else (lambda s: s.condition)
    ref = design['reference']
    gap_factor = float(parameters['gap_factor']['default'])
    z = float(parameters['counting_z']['default'])
    if not any(s.alignment_stats() for s in compared):
        return []
    reader = _pipeline_qc()
    split, numbers = [], {}
    for cond in design['conditions']:
        samples = [s for s in compared if cond_of(s) in (ref, cond)]
        if len(samples) < 3:
            continue
        qc = {}
        for s in samples:
            path = s.alignment_stats()
            if not path:
                break
            try:
                kind, counts, _ = reader.pipeline_stats(path)
            except (OSError, ValueError, KeyError):
                break
            qc[s.name] = (kind, reader.qc_shares(kind, counts), reader.pipeline_qc(kind, counts), cond_of(s))
        if len(qc) < len(samples) or len({k for k, *_ in qc.values()}) > 1:
            continue
        within, across = [0.0], []
        for a, b in itertools.combinations(qc, 2):
            gaps = [(abs(qc[a][1][f][0] - qc[b][1][f][0]), f) for f in qc[a][1]]
            dist, feature = max(gaps)
            if qc[a][3] == qc[b][3]:
                within.append(dist)
            else:
                (pa, na), (pb, nb) = qc[a][1][feature], qc[b][1][feature]
                p = (pa + pb) / 2
                across.append((dist, math.sqrt(max(p * (1 - p), 0) * (1 / max(na, 1) + 1 / max(nb, 1)))))
        low, high = min(d for d, _ in across), max(within)
        if low > high and low >= gap_factor * high and low > z * max(n for _, n in across):
            split.append(cond)
            numbers[cond] = (low, high, qc)
    if not split:
        return []

    def side(qc, c, column):
        got = [v[2][column] for v in qc.values() if v[3] == c and v[2].get(column) == v[2].get(column)]
        if not got:
            return ''
        g = (lambda v: f'{v:,.0f}') if column == 'valid_pairs' else rv.g
        return f'{c} {g(sum(got) / len(got))}' + (f' ({g(min(got))}-{g(max(got))})' if len(got) > 1 else '')
    text = []
    for c in split:
        low, high, qc = numbers[c]
        text.append(f'{c} against {ref}: the closest libraries of the two differ by {rv.g(low)} in a share, the '
                    f'farthest of one condition by {rv.g(high)}; '
                    + '; '.join(f'{col} ' + ', '.join(t for t in (side(qc, ref, col), side(qc, c, col)) if t)
                                for col in LIBRARY_NUMBERS))
    return [problem(
        'design', 'library composition and condition',
        'The registered pipeline QC sets the conditions apart (library_batches\' rule: the largest difference of the cis, '
        'duplicate and valid shares between two libraries; across the conditions above gap_factor x the largest within '
        'a condition and above counting noise). ' + '. '.join(text) + '. Per condition, mean (smallest-largest).',
        'a difference between these conditions in a reading the library moves (the short-range contact decay, cis and '
        'trans shares, calls that depend on depth) can be the libraries as well as the condition; a treatment that '
        'changes the cis share (cohesin or condensin loss) moves it too',
        'set the change against these library numbers when you read it (library_batches gives every sample and the '
        'composition read from the maps), or say that the difference is the condition and the libraries together',
        n=len(split), of=len(design['conditions']) or None, unit='contrasts', items=split, measure='compare')]
