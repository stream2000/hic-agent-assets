"""Same depth means one target for every sample: every job of the draw has the same reference matrices, and when
those are the drawn samples themselves (depth_reference left empty), each region's effective target is the
smallest source depth among them. Exact comparisons of the jobs' sampling facts; placed after all jobs.

The references count as the same when the jobs name the same matrix ids, or when every region got the same
reference-derived target in every job. The second case matters because a reused job keeps the object ids of the
run that computed it (ids follow the condition labels, the reuse key follows the content), so the same reference
files can carry different ids in different jobs of one draw."""
from hicagent.asset_api import Verdict


def references(value):
    ref = value.get('reference_matrix')
    return frozenset([ref] if isinstance(ref, str) else ref or [])


def judge(facts, params):
    known = {oid: fact.value for oid in facts.objects('matrix') if (fact := facts.get('sampling', oid)) is not None}
    verdicts = [Verdict(oid, 'unchecked', None, '', 'no sampling fact') for oid in facts.objects('matrix') if oid not in known]
    drawn = {oid: value for oid, value in known.items() if references(value)}
    verdicts += [Verdict(oid, 'unchecked', None, '', 'no reference matrices (target_contacts given)')
                 for oid in known if oid not in drawn]
    if not drawn:
        return verdicts
    sets = {oid: references(value) for oid, value in drawn.items()}
    if len(set(sets.values())) > 1:
        targets = {}
        for value in drawn.values():
            for region, count in value['counts'].items():
                targets.setdefault(region, set()).add(count['target'])
        if any(len(found) > 1 for found in targets.values()):
            return verdicts + [Verdict(oid, 'mismatch', sorted(refs)[:3], 'every job has the same reference matrices')
                               for oid, refs in sets.items()]
        common = frozenset().union(*sets.values())
    else:
        common = next(iter(sets.values()))
    sources = {value['source_matrix']: value['counts'] for value in drawn.values()}
    if common != set(sources):
        # Reference matrices other than the drawn ones: their depth is not in these facts.
        return verdicts + [Verdict(oid, 'pass', sorted(common)[:3], 'every job has the same reference matrices')
                           for oid in drawn]
    for oid, value in drawn.items():
        for region, count in value['counts'].items():
            shallowest = min(counts[region]['source'] for counts in sources.values() if region in counts)
            verdicts.append(Verdict(f'{oid} × {region}', 'pass' if count['effective_target'] == shallowest else 'mismatch',
                                    count['effective_target'], f'shallowest drawn source {shallowest}'))
    return verdicts
