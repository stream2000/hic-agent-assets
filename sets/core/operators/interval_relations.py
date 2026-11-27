"""Auditable interval pairs; counts are summaries of distinct left features."""
import hashlib
from pathlib import Path

import bioframe
import numpy as np
import pandas as pd

from ._common import (COORDS, chrom_lengths, describe, identity, match_chromosomes, on_analysed, outputs, read_table, require_shared_chroms,
                      sorted_table, with_identity, write_table)
from ._custardpy import registered_features


def content_name(obj):
    """A name of an input set that carries no sample fact: the first 12 hex digits of the sha256 of its file, so the
    same content gets the same name in any run and no object id is written into the output."""
    return hashlib.sha256(Path(obj.path).read_bytes()).hexdigest()[:12]


# How many reference positions lie within tolerance of each query position's start, per chromosome (> 0: the
# position is matched; set_retention and replicate_retention read it so). From the core set's
# boundary_match_bins.py (the retired boundary_match_bins verb), unchanged; boundary_change.match was the same
# test as a bool and is gone.
def match_counts(query, reference, tolerance):
    counts = np.zeros(len(query), dtype=np.int64)
    reference_starts = {chrom: np.sort(rows.to_numpy())
                        for chrom, rows in reference.groupby('chrom', observed=True, sort=False).start}
    query_starts = query.start.to_numpy()
    for chrom, ids in query.groupby('chrom', observed=True, sort=False).indices.items():
        if chrom in reference_starts:
            starts = reference_starts[chrom]
            x = query_starts[ids]
            counts[ids] = (np.searchsorted(starts, x + tolerance, side="right")
                           - np.searchsorted(starts, x - tolerance, side="left"))
    return counts


COLUMNS = ['left_set_id', 'left_id', 'right_set_id', 'right_id', 'relation',
           'overlap_bp', 'distance_bp', 'support_count', 'annotation_value']
MATCH_COLUMNS = COORDS + ['boundary_index', 'side', 'n_matches', 'classification']
BEDPE = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']
LOOP_SETS = ('retained_loops', 'lost_loops', 'new_loops')
LENGTH_COLUMNS = ['left_sample', 'left_condition', 'sample', 'condition', 'length_class', 'length_low_bp',
                  'length_high_bp', 'n_reference', 'n_retained', 'frac_retained', 'n_query', 'n_new',
                  'frac_new', 'tolerance_bp']


def loop_table(obj, chroms=()):
    """A loop set's rows (intra-chromosomal loops on the analysed chromosomes only when chroms is given), or a
    matrix's registered loop calls through _custardpy.registered_features (always intra-chromosomal, on chroms or
    every chromosome of the matrix)."""
    if obj.type == 'matrix':
        return registered_features(obj, 'loop', chroms)[0]
    frame = read_table(obj.path)[0].reset_index(drop=True)
    if chroms:
        intra = frame.loc[frame.chrom1.eq(frame.chrom2)]
        frame = on_analysed(intra, chroms, describe(obj), ('chrom1', 'chrom2')).reset_index(drop=True)
    return frame


def loop_length(frame):
    """Anchor-midpoint distance, the loop length feature_summary reports."""
    return np.abs((frame.start2.to_numpy(float) + frame.end2.to_numpy(float)
                   - frame.start1.to_numpy(float) - frame.end1.to_numpy(float)) / 2)


def length_classes(reference, queried, pairs, n_classes):
    """Retention of the reference loops and novelty of the query loops by reference length class:
    equal-count classes at the reference length quantiles (the query loops use the same edges), plus 'all'."""
    r_len, q_len = loop_length(reference), loop_length(queried)
    r_hit = np.isin(np.arange(len(reference)), pairs.i)
    q_hit = np.isin(np.arange(len(queried)), pairs.j)
    edges = np.quantile(r_len, np.linspace(0, 1, n_classes + 1)) if len(r_len) and n_classes else np.array([])
    rows = [('all', 0., np.inf, np.ones(len(reference), bool), np.ones(len(queried), bool))]
    if len(edges):
        r_class = np.clip(np.searchsorted(edges[1:-1], r_len, side='right'), 0, n_classes - 1)
        q_class = np.clip(np.searchsorted(edges[1:-1], q_len, side='right'), 0, n_classes - 1)
        rows += [(f'q{k + 1}', float(edges[k]), float(edges[k + 1]), r_class == k, q_class == k)
                 for k in range(n_classes)]
    out = []
    for name, low, high, r_in, q_in in rows:
        n_ref, n_query = int(r_in.sum()), int(q_in.sum())
        out.append(dict(length_class=name, length_low_bp=low, length_high_bp=high, n_reference=n_ref,
                        n_retained=int((r_hit & r_in).sum()),
                        frac_retained=(r_hit & r_in).sum() / n_ref if n_ref else np.nan,
                        n_query=n_query, n_new=int((~q_hit & q_in).sum()),
                        frac_new=(~q_hit & q_in).sum() / n_query if n_query else np.nan))
    return out


def named(frame, obj):
    """Which sample (and condition) a row's set belongs to; set ids stay for provenance only."""
    return frame.assign(sample=obj.facts.get('sample'), condition=obj.facts.get('condition'))


def boundary_outputs(ctx, lefts, rights, operation, tolerance, facts, key, flank_bp=0, ident=None, *, query_frames=None):
    """Directional boundary sets and counts; coordinates always come from the input."""
    tables = {name: [] for name in ('retained', 'lost', 'new', 'matches')}
    identities = {name: facts for name in tables}
    stats = {}
    if operation == 'match':
        for ref in lefts:
            reference = read_table(ref.path)[0][COORDS].reset_index(drop=True)
            for i, query in enumerate(rights):
                queried = (query_frames[i] if query_frames is not None
                           else read_table(query.path)[0][COORDS].reset_index(drop=True))
                geometry = reference.copy()
                if flank_bp:
                    geometry = bioframe.expand(geometry, pad=flank_bp)
                    geometry.start = geometry.start.clip(lower=0)
                    geometry.end = np.minimum(geometry.end, chrom_lengths(ctx, ref, geometry))
                aligned = match_chromosomes(reference, queried, ref, query, require_shared=True)
                q_counts = match_counts(aligned, geometry, tolerance)
                r_counts = match_counts(geometry, aligned, tolerance)
                for name, frame, counts, source, selected in [
                    ('retained', queried, q_counts, query, q_counts > 0),
                    ('lost', reference, r_counts, ref, r_counts == 0),
                    ('new', queried, q_counts, query, q_counts == 0)]:
                    # Rows are named by the compared (query) sample: lost = reference rows it lacks.
                    tables[name].append(named(frame.loc[selected], query))
                    identities[name] = {**source.facts, **facts, 'source_set': source.object_id,
                                        'classification': name}
                for side, frame, counts in [('reference', reference, r_counts), ('query', queried, q_counts)]:
                    tables['matches'].append(named(frame, query).assign(boundary_index=np.arange(len(frame)),
                        # library choice [A373]
                        side=side, n_matches=counts, classification=np.where(counts > 0,
                            'retained', 'lost' if side == 'reference' else 'new')))
                for name, value in dict(n_reference=len(reference), n_query=len(queried),
                        n_retained=int((q_counts > 0).sum()), n_lost=int((r_counts == 0).sum()),
                        n_new=int((q_counts == 0).sum()), n_retained_reference=int((r_counts > 0).sum())).items():
                    stats[name] = stats.get(name, 0) + value
    files = {}
    for name, parts in tables.items():
        frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=(MATCH_COLUMNS if name == 'matches' else COORDS) + ['sample', 'condition'])
        # Retained/lost/new are answer tables too (where are the retained and new boundaries).
        files[name] = write_table(ctx, f'result/interval_relations/{key}/{name}.parquet',
                                  with_identity(frame, ident or {}), identities[name], tsv=True)
    return files, identities, stats


# Candidate pairs held in memory at once by loop_pairs (reference rows are taken in blocks of about this many pairs).
PAIR_BLOCK = 4_000_000


def loop_match_tolerance(params):
    """Return the inclusive distance used when comparing two lists of loops."""
    if params.get('tolerance_bp') is not None:
        return params['tolerance_bp']
    if params.get('match_tolerance_bins') is not None:
        return params['match_tolerance_bins'] * params['bin_size']
    return 10_000


def loop_match_options(params):
    """CompareLists 1.22.01 uses all four endpoints. Explicit tolerances retain start-distance matching."""
    return dict(tolerance_bp=loop_match_tolerance(params),
                match_ends=params.get('tolerance_bp') is None and params.get('match_tolerance_bins') is None)


def loop_anchor_widths(frames):
    return {int(width) for frame in frames for side in (1, 2)
            for width in (frame[f'end{side}'] - frame[f'start{side}']).unique() if width > 0}


def loop_matching_reading(widths, tolerance_bp, match_ends):
    """Say what the distance means on the anchor grids actually present in the compared lists."""
    widths = sorted(widths)

    def size(value):
        return f'{value // 1000} kb' if value % 1000 == 0 else f'{value} bp'

    radius = size(tolerance_bp)
    geometry = 'starts and ends' if match_ends else 'starts'
    clauses = [f'Loop matching allows {radius} at the {geometry} of both anchors.']
    if widths:
        clauses.append('Anchor widths in the compared lists are ' + ', '.join(map(size, widths)) + '.')
        for width in widths:
            bins = tolerance_bp // width
            reading = 'identical starts' if bins == 0 else f'up to {bins} bin{"s" if bins != 1 else ""} apart'
            clauses.append(f'{radius} = {reading} at {size(width)} on the same grid.')
    return ' '.join(clauses)


def loop_pairs(reference, query, tolerance_bp, *, match_ends=False):
    """Loop index pairs: same chrom1 and chrom2, both anchor starts within tolerance (inclusive), all matches.

    Rows (i, j, distance) sorted by (i, j). Distance is the largest compared endpoint difference. Per
    (chrom1, chrom2) the query loops are sorted by start1 and each reference loop is compared only with those whose
    start1 lies within the tolerance (a searchsorted window), then the start2 condition is applied: memory follows
    the pairs that are near on start1, not the square of the loops on a chromosome pair (the join on the chromosomes
    alone held 16-37k x 16-37k candidates per chromosome and was killed by the memory watchdog)."""
    codes = [pd.factorize(pd.concat([reference[column], query[column]], ignore_index=True), use_na_sentinel=False)[0]
             for column in ('chrom1', 'chrom2')]
    group = codes[0] * (codes[1].max() + 1 if len(codes[1]) else 1) + codes[1]
    r_group, q_group = group[:len(reference)], group[len(reference):]
    r_start1, r_start2, q_start1, q_start2 = (frame[column].to_numpy() for frame, column in
                                              [(reference, 'start1'), (reference, 'start2'),
                                               (query, 'start1'), (query, 'start2')])
    ends = [(reference[column].to_numpy(), query[column].to_numpy()) for column in ('end1', 'end2')] if match_ends else ()
    found = []
    for g in np.intersect1d(np.unique(r_group), np.unique(q_group)):
        r_ids, q_ids = np.flatnonzero(r_group == g), np.flatnonzero(q_group == g)
        q_ids = q_ids[np.argsort(q_start1[q_ids], kind='stable')]
        sorted_start1 = q_start1[q_ids]
        low = np.searchsorted(sorted_start1, r_start1[r_ids] - tolerance_bp, side='left')
        high = np.searchsorted(sorted_start1, r_start1[r_ids] + tolerance_bp, side='right')
        width = high - low
        edge = np.r_[0, np.cumsum(width)]
        cut = np.unique(np.r_[0, np.searchsorted(edge, np.arange(PAIR_BLOCK, edge[-1], PAIR_BLOCK), side='left'),
                              len(r_ids)])
        for a, b in zip(cut[:-1], cut[1:]):
            n = width[a:b]
            if not n.sum():
                continue
            i = np.repeat(r_ids[a:b], n)
            offset = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(low[a:b], n)
            j = q_ids[offset]
            distance = np.maximum(np.abs(r_start1[i] - q_start1[j]), np.abs(r_start2[i] - q_start2[j]))
            for ref_end, query_end in ends:
                distance = np.maximum(distance, np.abs(ref_end[i] - query_end[j]))
            near = distance <= tolerance_bp
            found.append((i[near], j[near], distance[near]))
    if not found:
        i = j = np.zeros(0, dtype=np.int64)
        distance = np.maximum(np.abs(r_start1[:0] - q_start1[:0]), np.abs(r_start2[:0] - q_start2[:0]))
    else:
        i, j, distance = (np.concatenate(part) for part in zip(*found))
    order = np.lexsort((j, i))
    return pd.DataFrame({'i': i[order].astype(np.int64), 'j': j[order].astype(np.int64), 'distance': distance[order]})


def loop_outputs(ctx, lefts, rights, tolerance, facts, key, chroms=(), n_classes=0, ident=None, *, match_ends=False):
    """Retained/new loops by query, lost by reference; rows and columns copied from the input loop sets.
    Also the retention of the reference loops by length class (length_classes)."""
    tables = {name: [] for name in LOOP_SETS}
    identities = {name: facts for name in LOOP_SETS}
    classes = []
    stats = {}
    for ref in lefts:
        for query in rights:
            reference, queried = (loop_table(obj, chroms) for obj in (ref, query))
            pairs = loop_pairs(reference, queried, tolerance, match_ends=match_ends)
            classes += [dict(left_sample=ref.facts.get('sample'), left_condition=ref.facts.get('condition'),
                             sample=query.facts.get('sample'), condition=query.facts.get('condition'),
                             tolerance_bp=tolerance, **row)
                        for row in length_classes(reference, queried, pairs, n_classes)]
            q_hit = np.isin(np.arange(len(queried)), pairs.j)
            r_hit = np.isin(np.arange(len(reference)), pairs.i)
            for name, frame, selected, source in [('retained_loops', queried, q_hit, query),
                                                  ('lost_loops', reference, ~r_hit, ref),
                                                  ('new_loops', queried, ~q_hit, query)]:
                tables[name].append(named(frame.loc[selected], query))
                identities[name] = {**source.facts, **facts, 'source_set': source.object_id,
                                    'classification': name.removesuffix('_loops'),
                                    'query_sample': query.facts.get('sample'),
                                    'query_condition': query.facts.get('condition')}
            for name, value in dict(n_reference_loops=len(reference), n_query_loops=len(queried),
                                    n_retained_loops=int(q_hit.sum()), n_lost_loops=int((~r_hit).sum()),
                                    n_new_loops=int((~q_hit).sum())).items():
                stats[name] = stats.get(name, 0) + value
    files = {}
    for name, parts in tables.items():
        frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=BEDPE + ['sample', 'condition'])
        files[name] = write_table(ctx, f'result/interval_relations/{key}/{name}.parquet',
                                  with_identity(frame, ident or {}), identities[name], tsv=True)
    files['length_classes'] = write_table(ctx, f'result/interval_relations/{key}/length_classes.parquet',
                                          with_identity(pd.DataFrame(classes, columns=LENGTH_COLUMNS), ident or {}),
                                          facts, tsv=True)
    identities['length_classes'] = facts
    return files, identities, stats


def features(obj, chroms=()):
    """Intervals and their ids; a loop set gives each loop's two anchors (ids '<loop>:1', '<loop>:2')."""
    table = read_table(obj.path)[0] if obj.type != 'matrix' else None
    if table is not None and 'chrom1' not in table.columns:
        frame = table[COORDS].reset_index(drop=True)
        return frame, np.arange(len(frame)).astype(str)
    table = loop_table(obj, chroms)
    loop = np.arange(len(table))
    anchors = [table[[f'chrom{a}', f'start{a}', f'end{a}']].set_axis(COORDS, axis=1).assign(
        feature_id=[f'{i}:{a}' for i in loop], order=loop * 2 + a - 1) for a in (1, 2)]
    frame = pd.concat(anchors).sort_values('order', kind='stable').reset_index(drop=True)
    return frame[COORDS], frame.feature_id.to_numpy()


def relation_pairs(left, right, operation, tolerance_bp=0, min_overlap_bp=1):
    """Return indices and geometric measurements, including unmatched left rows."""
    rows = []
    right_groups = right.groupby('chrom', observed=True, sort=False).indices if operation == 'match' else {}
    for chrom, group in left.groupby('chrom', sort=False):
        candidates = (right.iloc[right_groups.get(chrom, [])] if operation == 'match'
                      else right.loc[right.chrom.eq(chrom)])
        if candidates.empty:
            rows.extend((i, None, None, None) for i in group.index)
            continue
        if operation == 'match':
            ordered = candidates.sort_values('start', kind='stable')
            starts = ordered.start.to_numpy()
            ids = ordered.index.to_numpy()
            # Python scalars keep the distance bounds from wrapping at the coordinate dtype's limit.
            x = group.start.to_numpy(dtype=object)
            first = np.searchsorted(starts, x - tolerance_bp, side='left')
            last = np.searchsorted(starts, x + tolerance_bp, side='right')
            for i, start, lo, hi in zip(group.index, x, first, last):
                if lo < hi:
                    rows.extend((i, j, None, abs(int(start - other)))
                                for j, other in zip(ids[lo:hi], starts[lo:hi]))
                else:
                    rows.append((i, None, None, None))
        elif operation == 'overlap':
            pairs = bioframe.overlap(group, candidates, how='left', return_index=True,
                                     return_overlap=True)
            for hit in pairs.itertuples(index=False):
                overlap = hit.overlap_end - hit.overlap_start if pd.notna(hit.index_) else 0
                if overlap >= min_overlap_bp:
                    rows.append((hit.index, hit.index_, int(overlap), 0))
            matched = {r[0] for r in rows}
            rows.extend((i, None, None, None) for i in group.index if i not in matched)
        elif operation == 'nearest':
            pairs = bioframe.closest(group, candidates, return_index=True, return_distance=True)
            rows.extend((hit.index, hit.index_ if pd.notna(hit.index_) else None,
                         None, int(hit.distance) if pd.notna(hit.distance) else None)
                        for hit in pairs.itertuples(index=False))
        else:
            raise ValueError('operation must be match, overlap, nearest, intersect or union')
    return rows


def consensus(a, b, min_overlap_bp=1):
    """Geometric intersection (bedtools intersect): deduplicated pairwise overlap fragments."""
    if a.empty or b.empty:
        return a.iloc[:0][COORDS].copy()
    pairs = bioframe.overlap(a[COORDS], b[COORDS], how='inner', return_overlap=True)
    segments = pairs[['chrom', 'overlap_start', 'overlap_end']].rename(
        columns={'overlap_start': 'start', 'overlap_end': 'end'})
    return sorted_table(segments.loc[segments.end - segments.start >= min_overlap_bp].drop_duplicates())


TOLERANCE = ('tolerance_bp', 'match_tolerance_bins', 'bin_size')


def unused(operation, loop_match):
    """Parameters this operation does not read, with the reason (delivered parameter rows say so)."""
    names = {'match': ('min_overlap_bp',), 'overlap': TOLERANCE, 'nearest': (*TOLERANCE, 'min_overlap_bp'),
             'intersect': (*TOLERANCE, 'flank_bp'), 'union': (*TOLERANCE, 'flank_bp', 'min_overlap_bp')}[operation]
    if not loop_match:
        names = (*names, 'length_classes')
    return {name: f'not used with operation={operation}' + (' (used only by match on loop sets)' if name == 'length_classes' else '')
            for name in names}


def run(ctx, inputs, params):
    kinds = ('', '_peaks', '_domains', '_tads', '_loops', '_registered_loops')
    lefts = [obj for kind in kinds for obj in inputs.get('left' + kind, [])]
    rights = [obj for kind in kinds for obj in inputs.get('right' + kind, [])]
    chroms = params.get('chroms') or ()
    operation = params['operation']
    tolerance = params['tolerance_bp']
    if operation == 'match' and params.get('match_tolerance_bins') is not None:
        tolerance = params['match_tolerance_bins'] * params['bin_size']
    if operation in ('intersect', 'union'):
        objects = lefts + rights
        frames = [features(obj)[0] for obj in objects]
        frame = frames[0]
        if operation == 'intersect':
            for obj, other in zip(objects[1:], frames[1:]):
                require_shared_chroms(frames[0], other, describe(objects[0]), describe(obj))
                frame = consensus(frame, other, params['min_overlap_bp'])
        else:
            frame = bioframe.merge(pd.concat(frames, ignore_index=True))[COORDS]
        facts = {**objects[0].facts, 'source': [o.object_id for o in objects],
                 'operation': operation, 'min_overlap_bp': params['min_overlap_bp']}
        frame = frame.reset_index(drop=True)
        # the sets by their place among the inputs (left<i>, right<j>); the record maps them to the objects
        frame['set_id'] = operation + ':' + ':'.join([f'left{i}' for i in range(len(lefts))] + [f'right{j}' for j in range(len(rights))])
        frame['feature_id'] = np.arange(len(frame)).astype(str)
        frame['score'] = np.nan
        path = write_table(ctx, 'intervals.parquet', frame, facts)
        (ctx.staging / 'result' / 'interval_relations' / operation).mkdir(parents=True, exist_ok=True)
        relations = write_table(ctx, f'result/interval_relations/{operation}/relations.parquet',
                                pd.DataFrame(columns=COLUMNS), facts, tsv=True)
        files, identities, _ = boundary_outputs(ctx, [], [], operation, tolerance, facts, operation)
        loop_files, loop_identities, _ = loop_outputs(ctx, [], [], tolerance, facts, operation)
        return outputs(files={'intervals': path, 'relations': relations, **files, **loop_files},
                       facts={'intervals': facts, 'relations': facts, **identities, **loop_identities},
                       stats={'n_intervals': len(frame), 'unused_params': unused(operation, False)})
    loop_match = operation == 'match' and bool(inputs.get('left_loops') or inputs.get('right_loops')
                                               or inputs.get('right_registered_loops'))
    match_ends = params.get('match_ends', False)
    loop_widths = set()
    n_right_loops = len(inputs.get('right_loops', [])) + len(inputs.get('right_registered_loops', []))
    if loop_match and (len(inputs.get('left_loops', [])) != len(lefts) or n_right_loops != len(rights)):
        raise ValueError('match pairs loop sets only with loop sets (both anchors); '
                         'use overlap or nearest to relate loop anchors to other intervals')
    # Both sides by their place among the inputs (left<i>, right<j>), which the record (left_sets, right_sets, provenance)
    # maps to the objects: an object id in the tables would carry the upstream reuse key into this output's content.
    rows, left_intervals, right_intervals = [], [], []
    for n_left, left in enumerate(lefts):
        left_name = f'left{n_left}'
        original, left_ids = features(left, chroms)
        left_intervals.append(named(original.assign(set_id=left_name, feature_id=left_ids), left))
        frame = original.copy()
        if params['flank_bp']:
            frame = bioframe.expand(frame, pad=params['flank_bp'])
            frame.start = frame.start.clip(lower=0)
            frame.end = np.minimum(frame.end, chrom_lengths(ctx, left, frame))
        for n_right, right in enumerate(rights):
            right_name = f'right{n_right}'
            other, right_ids = features(right, chroms)
            right_intervals.append(named(other.assign(set_id=right_name, feature_id=right_ids), right))
            if loop_match:
                reference, queried = (loop_table(obj, chroms) for obj in (left, right))
                require_shared_chroms(reference.rename(columns={'chrom1': 'chrom'}),
                                      queried.rename(columns={'chrom1': 'chrom'}), describe(left), describe(right))
                if 'match_ends' in params:
                    loop_widths.update(loop_anchor_widths((reference, queried)))
                pairs = loop_pairs(reference, queried, tolerance, match_ends=match_ends)
                hits = pairs.groupby('i')
                for i in range(len(reference)):
                    found = hits.get_group(i) if i in hits.groups else pairs.iloc[:0]
                    rows.extend((left_name, str(i), right_name, str(j), 'match', None, int(d), 1, None)
                                for j, d in zip(found.j, found.distance))
                    if found.empty:
                        rows.append((left_name, str(i), right_name, None, 'unmatched', None, None, 0, None))
                rows.extend((left_name, None, right_name, str(j), 'new', None, None, 0, None)
                            for j in sorted(set(range(len(queried))) - set(pairs.j)))
                continue
            matched_right = set()
            aligned = match_chromosomes(frame, other, left, right, require_shared=True)
            for i, j, overlap, distance in relation_pairs(frame, aligned, operation,
                    tolerance, params['min_overlap_bp']):
                rows.append((left_name, left_ids[i], right_name,
                             right_ids[int(j)] if j is not None else None,
                             operation if j is not None else 'unmatched', overlap, distance,
                             1 if j is not None else 0, None))
                if j is not None:
                    matched_right.add(int(j))
            if operation == 'match':
                rows.extend((left_name, None, right_name, right_ids[j], 'new', None, None, 0, None)
                            for j in other.index if j not in matched_right)
    result = pd.DataFrame(rows, columns=COLUMNS)
    # Readable owners of both sides (the set ids are hashes, kept in the Parquet only): sample/condition of
    # the right (compared) set, left_sample/left_condition of the left (reference) set.
    owners = {**{f'left{i}': o.facts for i, o in enumerate(lefts)}, **{f'right{j}': o.facts for j, o in enumerate(rights)}}
    for position, (column, side, fact) in enumerate([('sample', 'right_set_id', 'sample'),
                                                      ('condition', 'right_set_id', 'condition'),
                                                      ('left_sample', 'left_set_id', 'sample'),
                                                      ('left_condition', 'left_set_id', 'condition')]):
        result.insert(position, column, result[side].map(lambda s: owners[s].get(fact)))
    ident = identity(params, window_bp=params.get('window'), tolerance_bp=tolerance if operation == 'match' else None,
                     flank_bp=params['flank_bp'] or None)
    facts = dict(left=[o.object_id for o in lefts], right=[o.object_id for o in rights],
                 left_sets={f'left{i}': {k: o.facts.get(k) for k in ('sample', 'condition')} for i, o in enumerate(lefts)},
                 right_sets={f'right{j}': {k: o.facts.get(k) for k in ('sample', 'condition')} for j, o in enumerate(rights)},
                 parameters=params, feature_ids="zero-based input row index; loop anchors '<loop row>:1|2'"
                 + ('; loop match ids are loop rows' if loop_match else ''),
                 tolerance_bp=tolerance,
                 retained_universe='query loops' if loop_match else 'query boundaries',
                 lost_universe='reference loops' if loop_match else 'reference boundaries',
                 matching=('same chrom1/chrom2; both anchor ' + ('starts and ends' if match_ends else 'starts') +
                           ' within inclusive tolerance; all matches; distance_bp is the largest endpoint distance') if loop_match else
                          'same chromosome; inclusive start-distance; all matches' if operation == 'match'
                          else 'BED0 half-open intervals; all overlaps / closest interval')
    key = params.get('result_key') or f"{operation}_d{tolerance}_f{params['flank_bp']}"
    if params.get('result_key'):
        key += '/' + ':'.join(content_name(obj) if obj.facts.get('sample') is None else obj.facts['sample'] for obj in rights)
    if params.get('window') is not None:
        key = f"w{params['window']}/" + key
    (ctx.staging / 'result' / 'interval_relations' / key).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, f'result/interval_relations/{key}/relations.parquet', with_identity(result, ident), facts, tsv=True)
    for side, tables in [('left', left_intervals), ('right', right_intervals)]:
        coordinates = pd.concat(tables, ignore_index=True).drop_duplicates() if tables else pd.DataFrame(columns=COORDS + ['set_id', 'feature_id', 'sample', 'condition'])
        write_table(ctx, f'result/interval_relations/{key}/{side}_intervals.parquet', with_identity(coordinates, ident), facts, tsv=True)
    intervals = write_table(ctx, 'intervals.parquet', pd.DataFrame(columns=COORDS + ['set_id', 'feature_id', 'score']), facts)
    files, identities, stats = boundary_outputs(ctx, inputs.get('left', []), inputs.get('right', []),
                                                operation, tolerance, facts, key, params['flank_bp'], ident)
    loop_files, loop_identities, loop_stats = loop_outputs(
        ctx, lefts if loop_match else [], rights if loop_match else [], tolerance, facts, key,
        chroms, params.get('length_classes', 0), ident, match_ends=match_ends)
    return outputs(files={'relations': path, 'intervals': intervals, **files, **loop_files},
                   facts={'relations': facts, 'intervals': facts, **identities, **loop_identities},
                   stats={'n_relations': len(result), **stats, **loop_stats,
                          # match_tolerance_bins replaces tolerance_bp: the delivered row gives the bp used.
                          **({'effective_params': {'tolerance_bp': tolerance}} if tolerance != params['tolerance_bp'] else {}),
                          'unused_params': unused(operation, loop_match),
                          **({'settings': {'Loop matching': loop_matching_reading(loop_widths, tolerance, match_ends)}}
                             if loop_match and 'match_ends' in params else {})})
