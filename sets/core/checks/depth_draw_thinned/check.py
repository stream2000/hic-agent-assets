"""A depth branch that thinned nothing equals the full-depth result (the old binding gave each matrix itself as
its reference). Exact: some job, some region, effective target below the source depth. Placed after all jobs."""
from hicagent.asset_api import Verdict


def judge(facts, params):
    sampled = {oid: facts.get('sampling', oid) for oid in facts.objects('matrix')}
    known = {oid: fact.value for oid, fact in sampled.items() if fact is not None}
    if not known:
        return []
    seeds = sorted({str(value.get('seed')) for value in known.values()})
    unit = f"seed {','.join(seeds)}: {len(known)} jobs"
    thinned = [(oid, region) for oid, value in known.items() for region, count in value['counts'].items()
               if count['effective_target'] < count['source']]
    if thinned:
        return [Verdict(unit, 'pass', f'{len(thinned)} regions thinned', 'some job thins some region')]
    regions = sum(len(value['counts']) for value in known.values())
    references = sorted({str(value.get('reference_matrix')) for value in known.values()})
    return [Verdict(unit, 'mismatch', f'0 of {regions} regions thinned; references {references[:3]}',
                    'some job thins some region (effective target < source)')]
