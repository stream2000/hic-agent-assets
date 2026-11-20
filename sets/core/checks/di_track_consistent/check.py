"""Require one DI window and weight across all tracks read by a profile."""
from hicagent.asset_api import Verdict


def judge(facts, params):
    verdicts = []
    for field in ('window', 'weight'):
        known = {}
        for object_id, fact in facts.of(field, 'tracks').items():
            if fact is None or fact.value is None:
                verdicts.append(Verdict(object_id, 'unchecked', None, f'known DI {field}', f'{field} is unknown'))
            else:
                known[object_id] = fact.value
        if len(known) >= 2:
            result = 'pass' if len(set(known.values())) == 1 else 'mismatch'
            verdicts.append(Verdict(field, result, known, f'all DI tracks use the same {field}'))
    return verdicts
