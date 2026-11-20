"""With a shared cutoff bound, the cutoff a sample's boundaries were called with (call_boundaries records it in
derivation.cutoff) is that value. Exact equality; placed after each call_boundaries job that has a cutoff input."""
from hicagent.asset_api import Verdict


def judge(facts, params):
    shared = [fact.value for oid in facts.objects('cutoff') if (fact := facts.get('cutoff', oid)) is not None]
    verdicts = []
    for oid in facts.objects('boundaries'):
        derivation = facts.get('derivation', oid)
        used = (derivation.value or {}).get('cutoff') if derivation else None
        if not shared or used is None:
            verdicts.append(Verdict(oid, 'unchecked', used, '', 'shared or used cutoff unknown'))
        else:
            verdicts.append(Verdict(oid, 'pass' if used == shared[0] else 'mismatch', used, f'shared cutoff {shared[0]}'))
    return verdicts
