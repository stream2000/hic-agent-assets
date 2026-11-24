"""Standard verb: how each left interval relates to each right interval set.

Left sets: boundaries, domains, TADs, peaks, or loop sets (each loop's two anchors). Right sets: the same kinds;
a right table with `condition` and `definition` columns (combine_peaks) holds several sets, one per pair.
Each left interval, widened on both sides by flank_bins bins (bin = the left set's interval width) plus
flank_bp base pairs and clipped to the chromosome (bioframe expand + trim, i.e. bedtools slop), is related to the right intervals: overlap
(>= min_overlap_bp, half-open; bioframe.overlap) or nearest (bioframe.closest). relations: every pair, and each
unmatched left interval once (interval_relations.relation_pairs), with the padding used (flank_bp). flags: one row per left interval and right
set (has a relation; the smallest distance). summary: per left set and right set, how many left intervals and
how many have a relation. A left set with a `draw` column (random_positions) is summarised per draw.
evaluable_only keeps only the left intervals marked evaluable (call_boundaries)."""
import bioframe
import numpy as np
import pandas as pd

from ._common import (COORDS, chromsizes, describe, identity, match_chromosomes, outputs, read_table, require_shared_chroms,
                      with_identity, write_table)
from .interval_relations import COLUMNS as RELATION_COLUMNS, features, loop_table, relation_pairs

OWNER_COLUMNS = ['sample', 'condition', 'right_sample', 'right_condition', 'right_definition', 'right_set']
SIZE_COLUMNS = ['n_right', 'n_right_input']   # the right group's intervals, and the intervals it was made from (combine_peaks)
FLAG_COLUMNS = COORDS + OWNER_COLUMNS + ['flank_bp', 'feature_id', 'has_relation', 'distance_bp', 'n_related', 'left_bp',
                                         'density_per_mb'] + SIZE_COLUMNS
SUMMARY_COLUMNS = OWNER_COLUMNS + ['flank_bp', 'n_left', 'n_with_relation', 'frac_with_relation'] + SIZE_COLUMNS


def right_sets(obj):
    """(right_condition, right_definition, intervals, their ids, set name) of one right object. A set of no sample with a
    replicate (a registered peak set) is named replicate<n>, as combine_peaks names each replicate, so two peak sets
    of one condition stay apart. The set name is what the dataset declares the set to be (its role, e.g. the
    super-enhancer annotation), empty for the groups of a combine_peaks table: it tells two registered annotation sets
    of the same condition apart (right_set column)."""
    table = read_table(obj.path)[0] if obj.type != 'matrix' else None
    if table is not None and {'condition', 'definition'} <= set(table.columns):
        for (condition, definition), part in table.groupby(['condition', 'definition'], sort=False):
            part = part[COORDS].reset_index(drop=True)
            yield condition, definition, part, np.arange(len(part)).astype(str), ''
        return
    frame, ids = features(obj)
    own = obj.facts.get('sample') is None and obj.facts.get('replicate') is not None
    yield obj.facts.get('condition'), f"replicate{obj.facts['replicate']}" if own else '', frame, ids, obj.facts.get('role') or ''


def right_input(obj, condition, definition, default):
    """How many intervals the right group was made from: combine_peaks says it (facts.groups), a plain set is its own count."""
    for g in obj.facts.get('groups') or []:
        if isinstance(g, dict) and g.get('condition') == condition and g.get('definition') == definition:
            return int(g['n_input'])
    return default


def loop_spans(obj):
    """One interval per intra-chromosomal loop: from the midpoint of one anchor to the midpoint of the other, left
    included and right excluded (the way Rao et al. 2017 count the annotations inside a loop domain); ids
    '<loop row>:span'. Loops between chromosomes have no span and are left out."""
    table = loop_table(obj)
    mid = lambda a: ((table[f'start{a}'] + table[f'end{a}']) // 2).to_numpy()
    low, high = np.minimum(mid(1), mid(2)), np.maximum(mid(1), mid(2))
    intra = table.chrom1.eq(table.chrom2).to_numpy()
    frame = pd.DataFrame({'chrom': table.chrom1.to_numpy()[intra], 'start': low[intra], 'end': high[intra]})
    return frame.reset_index(drop=True), np.array([f'{i}:span' for i in np.flatnonzero(intra)])


def left_table(obj, evaluable_only, loop_unit='anchors'):
    """Left intervals, their ids and draws (None without a draw column)."""
    table = read_table(obj.path)[0] if obj.type != 'matrix' else None
    if table is not None and 'chrom1' in table and loop_unit == 'span':
        frame, ids = loop_spans(obj)
        return frame, ids, None
    if table is None or 'chrom1' in table:
        frame, ids = features(obj)
        return frame, ids, None
    if evaluable_only and 'evaluable' in table:
        table = table.loc[table.evaluable.astype(bool)]
    table = table.reset_index(drop=True)
    return table[COORDS], np.arange(len(table)).astype(str), (table['draw'].to_numpy() if 'draw' in table else None)


def run(ctx, inputs, params):
    # relations name the sets by their place among the inputs (left<i>, right<j>), which the record maps to the objects;
    # an object id in the table would carry the upstream reuse key into this output's content
    rights = [(f'right{n}', obj, *group) for n, obj in enumerate(inputs['right']) for group in right_sets(obj)]
    relations, flags, summary, windows = [], [], [], set()
    for n_left, left in enumerate(inputs['left']):
        span = params.get('loop_unit', 'anchors') == 'span' and left.type == 'loop_set'
        frame, left_ids, draw = left_table(left, params['evaluable_only'], params.get('loop_unit', 'anchors'))
        # each interval is extended by flank_bins of ITS OWN width (a set that mixes resolutions, loop calls of 5/10/25 kb,
        # was extended by the first row's width for every row); flank_bp is the one reported when all widths agree, else the median
        widths = np.zeros(len(frame), int) if span else (frame.end - frame.start).to_numpy(int)   # a span has no fixed width
        pads = params['flank_bins'] * widths + params['flank_bp']
        pad = int(np.median(pads)) if len(pads) else 0
        windows.add(left.facts.get('derivation', {}).get('window'))
        query = frame
        if pads.any():
            sizes = chromsizes(ctx, left, frame=frame)
            require_shared_chroms(frame, pd.DataFrame({'chrom': sizes.index}), describe(left),
                                  f"the {left.facts['reference']['assembly']} chromosome sizes table")
            view = pd.DataFrame([(c, 0, int(n), c) for c, n in sizes.items()], columns=COORDS + ['name'])
            query = frame[COORDS].copy()
            query['start'], query['end'] = query.start.to_numpy(int) - pads, query.end.to_numpy(int) + pads
            query = bioframe.trim(query, view_df=view)
        owner = dict(sample=left.facts.get('sample'), condition=left.facts.get('condition'))
        for right_name, right, condition, definition, other, right_ids, set_name in rights:
            label = dict(owner, right_sample=right.facts.get('sample'), right_condition=condition,
                         right_definition=definition, right_set=set_name)
            sizes_of = dict(n_right=len(other), n_right_input=right_input(right, condition, definition, len(other)))
            has, distance = np.zeros(len(frame), bool), np.full(len(frame), np.nan)
            count = np.zeros(len(frame), int)
            other = match_chromosomes(frame, other, left, right, require_shared=True)
            if params.get('right_midpoint', False):   # an annotation counts by its midpoint: the one base at (start + end) // 2
                middle = (other.start + other.end) // 2
                other = other.assign(start=middle, end=middle + 1)
            for i, j, overlap, d in relation_pairs(query, other, params['relation'], 0, params['min_overlap_bp']):
                relations.append((*label.values(), pad, f'left{n_left}', left_ids[i], right_name,
                                  right_ids[int(j)] if j is not None else None,
                                  params['relation'] if j is not None else 'unmatched', overlap, d,
                                  1 if j is not None else 0, None))
                if j is not None:
                    has[i] = True
                    count[i] += 1
                    distance[i] = np.nanmin([distance[i], d])
            length = (query.end - query.start).to_numpy(float)   # the interval compared, flanks included
            with np.errstate(divide='ignore', invalid='ignore'):
                density = np.where(length > 0, count / length * 1e6, np.nan)
            flag = frame.assign(**label, flank_bp=pad, feature_id=left_ids, has_relation=has, distance_bp=distance,
                                n_related=count, left_bp=length, density_per_mb=density, **sizes_of)[FLAG_COLUMNS]
            if draw is not None:
                flag['draw'] = draw
            flags.append(flag)
            for d, part in ([(None, has)] if draw is None else [(d, has[draw == d]) for d in np.unique(draw)]):
                summary.append(dict(label, flank_bp=pad, n_left=len(part), n_with_relation=int(part.sum()),
                                    frac_with_relation=float(part.mean()) if len(part) else np.nan, **sizes_of,
                                    **({} if d is None else {'draw': d})))
    drawn = ['draw'] if any('draw' in row for row in summary) else []
    tables = {'relations': pd.DataFrame(relations, columns=OWNER_COLUMNS + ['flank_bp'] + RELATION_COLUMNS),
              'flags': pd.concat(flags, ignore_index=True) if flags else pd.DataFrame(columns=FLAG_COLUMNS),
              'summary': pd.DataFrame(summary, columns=SUMMARY_COLUMNS + drawn)}
    window = next(iter(windows)) if len(windows) == 1 else None
    ident = identity(params, window_bp=int(window) if window is not None else None)
    facts = dict(left=[o.object_id for o in inputs['left']], right=[o.object_id for o in inputs['right']],
                 relation=params['relation'], loop_unit=params.get('loop_unit', 'anchors'), right_midpoint=params.get('right_midpoint', False),
                 flank_bins=params['flank_bins'], flank_bp=params['flank_bp'], min_overlap_bp=params['min_overlap_bp'],
                 evaluable_only=params['evaluable_only'], window=window,
                 positions_derivation=inputs['left'][0].facts.get('derivation'),
                 feature_ids="zero-based row of the (evaluable) left set or right set; loop anchors '<loop row>:1|2'; loop spans '<loop row>:span'",
                 geometry='BED0 half-open; left widened by flank_bins x its interval width + flank_bp, clipped to the chromosome')
    where = ('result/overlap_intervals/' + (f'w{window}/' if window is not None else '')
             + (params['result_key'] + '/' if params['result_key'] else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    files = {name: write_table(ctx, where + name + '.parquet', with_identity(frame, ident), facts, tsv=True)
             for name, frame in tables.items()}
    return outputs(files, facts={name: facts for name in files},
                   stats={'n_relations': len(tables['relations']), 'n_right_sets': len(rights),
                          **({'unused_params': {'min_overlap_bp': 'not used with relation=nearest'}}
                             if params['relation'] == 'nearest' else {})})
