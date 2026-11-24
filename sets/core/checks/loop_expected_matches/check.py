"""Dots consumes expected from this matrix, view and weight attributes."""
from hicagent.asset_api import Verdict


def judge(facts, params):
    out = []
    for matrix in facts.objects('matrix'):
        weights = facts.get('weights', matrix)
        ignore = weights.value.get(params.get('weight'), {}).get('ignore_diags') if weights else None
        wanted = {'source_matrix': matrix, 'weight_column': params.get('weight'),
                  'view': params.get('view'), 'ignore_diags': ignore}
        for table in facts.objects('expected'):
            source = facts.get('source_matrix', table)
            if source is None or source.value is None:
                out.append(Verdict(table, 'unchecked', None, 'known source_matrix', 'source_matrix is unknown'))
                continue
            for name, value in wanted.items():
                observed = facts.get(name, table)
                measured = observed.value if observed else None
                same = (facts.same_object(measured, value) if name == 'source_matrix' and measured and value
                        else measured == value)       # an object id: the same data under another id is the same matrix
                result = ('unchecked' if measured is None or value is None else
                          'pass' if same else 'mismatch')
                out.append(Verdict(f'{table} × {name}', result, measured, f'{name} = {value!r}',
                                   f'{name} or consuming setting is unknown' if result == 'unchecked' else ''))
    return out
