"""A matrix balanced "like" its source (a depth draw, a pool) records the source's filter and convergence settings
on the new weight column (merge_replicates.INHERITED). Exact equality per setting the like matrices record."""
from hicagent.asset_api import Verdict

INHERITED = ('mad_max', 'ignore_diags', 'min_nnz', 'min_count', 'tol')


def judge(facts, params):
    weight = params.get('weight', 'weight')
    recorded = {}
    for oid in facts.objects('like'):
        fact = facts.get('weights', oid)
        for key, value in ((fact.value or {}).get(weight, {}) if fact else {}).items():
            if key in INHERITED:
                recorded.setdefault(key, value)
    verdicts = []
    for oid in facts.objects('matrix'):
        fact = facts.get('weights', oid)
        used = (fact.value or {}).get(weight) if fact else None
        if used is None or not recorded:
            verdicts.append(Verdict(oid, 'unchecked', None, '', f'settings on {weight!r} unknown'))
            continue
        verdicts += [Verdict(f'{oid} × {key}', 'pass' if used.get(key) == value else 'mismatch', used.get(key),
                             f'{key} = {value} as recorded on the like matrix') for key, value in recorded.items()]
    return verdicts
