"""Declared aggregate lineage cannot count as a biological measurement member."""
def require_atomic_sample(facts):
    sample = facts['sample']
    lineage = [facts.get(k) or [] for k in ('members', 'source_samples')]
    if facts.get('pooled') or any(names and names != [sample] for names in lineage):
        raise ValueError(f'{sample} is a pooled or derived map, not a biological measurement member; '
                         f'exclude it with exclude_samples=["{sample}"]. Pools may still define the reference.')
