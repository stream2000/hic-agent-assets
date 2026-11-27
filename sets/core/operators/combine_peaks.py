"""Standard verb: combine the replicate peak sets of each condition into one peak set per definition.

Peak sets are grouped by their `condition` fact and ordered by `replicate`. rule: reproducible (peaks supported
in every other replicate by the ENCODE naive-overlap rule, merged; peak_consensus.reproducible), union (all
replicates' rows, exact duplicates dropped), each (every replicate on its own, definition replicate<N>) or
intersect (geometric intersection fragments of the replicates; interval_relations.consensus). One table: every
condition x definition, labelled by the `condition` and `definition` columns, rows in condition order."""
import pandas as pd

from ._common import COORDS, match_chromosomes, outputs, read_table, write_table
from .interval_relations import consensus, content_name
from .peak_consensus import reproducible


# From the core set's boundary_peak_overlap.py (the retired boundary_peak_overlap verb), unchanged.
def peak_definitions(objects, how, min_overlap_fraction):
    ordered = sorted(objects, key=lambda o: o.facts.get("replicate", 0))
    reps = [read_table(o.path)[0][COORDS] for o in ordered]
    if how == "reproducible":
        aligned = [match_chromosomes(reps[0], frame, ordered[0], obj) for frame, obj in zip(reps[1:], ordered[1:])]
        return {"reproducible": reproducible([reps[0], *aligned], min_overlap_fraction)}
    if how == "union":
        return {"union": pd.concat(reps, ignore_index=True).drop_duplicates()}
    return {f"replicate{o.facts.get('replicate', i + 1)}": r for i, (o, r) in enumerate(zip(ordered, reps))}


def definitions(objects, rule, fraction):
    if rule != 'intersect':
        return peak_definitions(objects, rule, fraction)
    ordered = sorted(objects, key=lambda o: o.facts.get('replicate', 0))
    frame = read_table(ordered[0].path)[0][COORDS]
    for other in ordered[1:]:
        aligned = match_chromosomes(frame, read_table(other.path)[0][COORDS], ordered[0], other)
        frame = consensus(frame, aligned)
    return {'intersect': frame}


def series_of(objects):
    """[(label, objects)] of one condition: the peak sets that are replicates of one another stay together; every other
    peak set is a series of its own, never combined with another one. Replicates of one another = the same condition, the
    same factor (undeclared counts as one value) and a declared `replicate` each, all different. A registered peak set
    that declares no replicate (a super-enhancer list beside a NIPBL list, both "external annotation") is a different
    annotation, not a replicate: a reproducible (both replicates) rule across them would keep only what the two lists
    share (Rao mini 2026-11-16: 4 of 370 loop anchors, every loop in the no-peak group)."""
    by_factor = {}
    for o in objects:
        if o.facts.get('replicate') is not None:
            by_factor.setdefault(o.facts.get('factor'), []).append(o)
    series = []
    for factor, group in by_factor.items():
        values = [o.facts['replicate'] for o in group]
        # library choice [A580]
        if len(group) > 1 and len(set(values)) == len(values):
            series.append(group)
        else:   # one set, or the same replicate number twice: not replicates of one another
            series.extend([o] for o in group)
    series.extend([o] for o in objects if o.facts.get('replicate') is None)
    return series


def label_of(objs, taken):
    """A name of one series: its factor, else its role, else its source (declared facts), else the hash of its first
    file (interval_relations.content_name); a name already taken gets that hash after it (and the series number when
    the content is the same too). Never an object id: the table holds content only."""
    first = objs[0]
    for key in ('factor', 'role', 'source'):
        if first.facts.get(key):
            name = str(first.facts[key])
            break
    else:
        name = content_name(first)
    if name in taken:
        name = f'{name} ({content_name(first)[:8]})'
    if name in taken:
        name = f'{name} {len(taken) + 1}'
    taken.add(name)
    return name


def run(ctx, inputs, params):
    references = [obj.facts['reference'] for obj in inputs['peaks'] if obj.facts.get('reference')]
    assemblies = dict.fromkeys(ref['assembly'] for ref in references if ref.get('assembly'))
    if len(assemblies) > 1:
        raise ValueError(f"combine_peaks: conflicting assemblies: {', '.join(assemblies)}")
    reference = None
    if assemblies:
        assembly = next(iter(assemblies))
        sizes = ctx.references.get(assembly, {}).get('chromsizes_lengths')
        if sizes:
            reference = {'assembly': assembly, 'chroms': sorted(sizes.items()),
                         'lengths': 'exact', 'lengths_source': 'registered assembly'}
        else:
            known = [ref for ref in references if ref.get('assembly') == assembly]
            reference = known[0] if all(ref == known[0] for ref in known) else {'assembly': assembly}
    by_condition = {}
    for obj in inputs['peaks']:
        by_condition.setdefault(obj.facts['condition'], []).append(obj)
    parts, groups, separate = [], [], {}
    for condition, objs in by_condition.items():
        series, taken = series_of(objs), set()
        if len(series) > 1:
            separate[condition] = len(series)
        for objects in series:
            own = definitions(objects, params['rule'], params['min_peak_overlap_fraction'])
            label = label_of(objects, taken) if len(series) > 1 else None
            for definition, table in own.items():
                # one series in the condition: the definition is the rule's name, as before; several: named by the series
                name = definition if label is None else (label if len(objects) == 1 else f'{label}: {definition}')
                parts.append(table[COORDS].reset_index(drop=True).assign(condition=condition, definition=name))
                groups.append({'condition': condition, 'definition': name, 'sets': [o.object_id for o in objects],
                               'n_input': int(sum(len(read_table(o.path)[0]) for o in objects)), 'n_peaks': int(len(table))})
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COORDS + ['condition', 'definition'])
    facts = {'rule': params['rule'], 'min_peak_overlap_fraction': params['min_peak_overlap_fraction'],
             'peak_sets': {c: [o.object_id for o in objs] for c, objs in by_condition.items()},
             'groups': groups,
             'consensus_method': 'ENCODE naive overlap (>= min_peak_overlap_fraction of either peak) in every other '
                                 'replicate; supported peaks merged (bioframe.merge)' if params['rule'] == 'reproducible' else None,
             'coordinate_system': '0-based half-open'}
    if reference:
        facts['reference'] = reference
    return outputs({'combined': write_table(ctx, 'peaks.parquet', frame, facts)}, facts={'combined': facts},
                   stats={'n_peaks': len(frame), 'n_definitions': len(parts),
                          **({'separate_peak_sets': {c: f'{n} peak sets that are not replicates of one another, each kept as its own set'
                                                     for c, n in separate.items()}} if separate else {}),
                          **({'unused_params': {'min_peak_overlap_fraction': f"rule={params['rule']}; only reproducible uses it"}}
                             if params['rule'] != 'reproducible' else {})})
