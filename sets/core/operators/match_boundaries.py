"""Standard verb: pair a reference boundary set with each sample's boundaries by start distance.

A pair is two boundaries on one chromosome whose starts are at most the tolerance apart (inclusive; all matches
kept, many-to-one allowed; interval_relations.relation_pairs 'match'). Tolerance: tolerance_bp, or
match_tolerance_bins x the reference interval width. relations: every pair, each unmatched reference boundary
and each new sample boundary, named by the compared sample. retained / lost / new / matches: the sample's
matched boundaries, the reference boundaries it lacks, its unmatched boundaries, and every boundary of both
sides with its number of matches (interval_relations.boundary_outputs). summary: per sample, the reference
count, how many are retained (by any of its boundaries), lost and new. With `support` (measure_boundaries
values) the reference count is the boundaries evaluable in every measured sample and only evaluable calls
count as retaining, the same denominator and rule as set_retention. The summary also counts the query side: how
many of the sample's boundaries have a reference boundary within the tolerance (n_query_matched / n_query, e.g. the
share of a sample's boundaries at an A/B transition). A query set with a `draw` column (random_positions) is
summarised draw by draw, as set_retention does, so chance_baseline can set the observed share against random
positions scored by the same matching.

With `near`, a reference boundary is near when a boundary of the near set starts within near_tolerance_bp of it (null:
near_tolerance_bins x the near set's width); the distance used is delivered in the near_tolerance_bp column.

With `near` and `subset` (the members table of position_sets) and subset_name, the same near/far reading is made for one named
subset of the reference boundaries (subset_near.tsv): the share of the subset near a boundary of the near set, against the share
of the rest of the counted boundaries and of all of them (the background), as folds and a Fisher exact p. A subset is a set the
caller has named (for example the boundaries a treated condition keeps that carry no peak): which boundaries it holds is the
named-set rule's, not decided here."""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from ._common import COORDS, identity, match_chromosomes, one, outputs, read_table, with_identity, write_table
from .interval_relations import COLUMNS, boundary_outputs, content_name, features, match_counts, relation_pairs

SUMMARY_COLUMNS = ['sample', 'condition', 'n_reference', 'n_retained_any', 'frac_retained_any', 'n_lost', 'n_new',
                   'n_query', 'n_query_matched', 'frac_query_matched']
# With `near` (the cross of retained/lost with near/far), one 2 x 2 over the same reference boundaries, read in both
# directions: P(near | retained) and P(retained | near) are different numbers with different denominators. A table of
# its own (near.tsv, empty without `near`) because the deliveries of one step merge only tables with the same columns.
NEAR_COLUMNS = ['sample', 'condition', 'n_reference', 'near_set', 'near_tolerance_bp', 'n_near', 'n_retained_near', 'n_retained_far', 'n_lost_near', 'n_lost_far',
                'frac_near_given_retained', 'frac_near_given_lost', 'frac_retained_given_near',
                'frac_retained_given_far', 'odds_ratio', 'p_association']


def _name(obj):
    """An input's sample, else the first 12 hex digits of the sha256 of its file (never its object id): the same
    content gets the same name in any run (interval_relations.content_name)."""
    sample = obj.facts.get('sample')
    return sample if sample is not None else content_name(obj)


def near_table(retained, near_flag, joint, name, tolerance):
    """The 2 x 2 of retained/lost against near/far over the reference boundaries counted (joint), one dict of the
    NEAR_COLUMNS: counts, both directions of the conditional share, the odds ratio and the two-sided Fisher exact p."""
    counted = np.asarray(joint, bool)
    r, a = retained[counted], near_flag[counted]
    n11, n10, n01, n00 = int((r & a).sum()), int((r & ~a).sum()), int((~r & a).sum()), int((~r & ~a).sum())
    ratio = lambda k, n: k / n if n else np.nan
    odds, p = fisher_exact([[n11, n10], [n01, n00]]) if (n11 + n10 + n01 + n00) else (np.nan, np.nan)
    return dict(near_set=name, near_tolerance_bp=int(tolerance), n_near=n11 + n01, n_retained_near=n11, n_retained_far=n10, n_lost_near=n01,
                n_lost_far=n00, frac_near_given_retained=ratio(n11, n11 + n10), frac_near_given_lost=ratio(n01, n01 + n00),
                frac_retained_given_near=ratio(n11, n11 + n01), frac_retained_given_far=ratio(n10, n10 + n00),
                odds_ratio=float(odds), p_association=float(p))


SUBSET_COLUMNS = ['sample', 'condition', 'set', 'near_set', 'near_tolerance_bp', 'n_counted', 'n_set', 'n_set_near', 'frac_set_near', 'n_rest', 'n_rest_near',
                  'frac_rest_near', 'n_all_near', 'frac_all_near', 'fold_over_all', 'fold_over_rest', 'odds_ratio', 'p_association']


def subset_table(member, near_flag, joint, name, near_name, tolerance):
    """A named subset of the reference boundaries (member) against near/far, over the boundaries counted (joint): how many of the
    subset are near, how many of the rest of the counted boundaries and of all of them (the background), the fold of the subset's
    near share over each and the two-sided Fisher exact p of subset against rest."""
    counted = np.asarray(joint, bool)
    s, a = np.asarray(member, bool)[counted], near_flag[counted]
    n11, n10, n01, n00 = int((s & a).sum()), int((s & ~a).sum()), int((~s & a).sum()), int((~s & ~a).sum())
    ratio = lambda k, n: k / n if n else np.nan
    odds, p = fisher_exact([[n11, n10], [n01, n00]]) if (n11 + n10 + n01 + n00) else (np.nan, np.nan)
    over = lambda x, y: x / y if y and np.isfinite(x) and np.isfinite(y) else np.nan
    return dict(set=name, near_set=near_name, near_tolerance_bp=int(tolerance), n_counted=int(counted.sum()), n_set=n11 + n10, n_set_near=n11,
                frac_set_near=ratio(n11, n11 + n10), n_rest=n01 + n00, n_rest_near=n01, frac_rest_near=ratio(n01, n01 + n00),
                n_all_near=n11 + n01, frac_all_near=ratio(n11 + n01, counted.sum()),
                fold_over_all=over(ratio(n11, n11 + n10), ratio(n11 + n01, counted.sum())),
                fold_over_rest=over(ratio(n11, n11 + n10), ratio(n01, n01 + n00)), odds_ratio=float(odds), p_association=float(p))


def joint_evaluable(reference, ref_obj, support):
    """Reference row -> evaluable in every measured sample (set_retention's denominator)."""
    index = pd.MultiIndex.from_frame(reference[COORDS])
    values = pd.concat([match_chromosomes(reference, read_table(o.path)[0], ref_obj, o) for o in support], ignore_index=True)
    return np.logical_and.reduce([rows.set_index(COORDS).evaluable.reindex(index).fillna(False).to_numpy(bool)
                                  for _, rows in values.groupby('sample', sort=False)])


def run(ctx, inputs, params):
    ref, queries = one(inputs, 'reference'), inputs['query']
    reference, left_ids = features(ref)
    width = int((reference.end - reference.start).iloc[0]) if len(reference) else 0
    tolerance = params['tolerance_bp'] if params['tolerance_bp'] is not None else params['match_tolerance_bins'] * width
    near_obj = inputs['near'][0] if inputs.get('near') else None
    if near_obj is not None:
        near_frame = match_chromosomes(reference, features(near_obj)[0], ref, near_obj, require_shared=True)
        near_tolerance = (params['near_tolerance_bp'] if params['near_tolerance_bp'] is not None else
                          params['near_tolerance_bins'] * (int((near_frame.end - near_frame.start).iloc[0]) if len(near_frame) else 0))
    rows, summary, crosstabs, subsets = [], [], [], []
    query_universe = universe_obj = None
    if inputs.get('query_universe'):
        universe_obj = one(inputs, 'query_universe')
        query_universe = read_table(universe_obj.path)[0][COORDS]
    query_frames = []
    member = None
    if inputs.get('subset') and params.get('subset_name'):
        members = pd.concat([match_chromosomes(reference, read_table(o.path)[0], ref, o)
                             for o in inputs['subset']], ignore_index=True)
        have = sorted(set(members['set']))
        members = members.loc[members['set'].eq(params['subset_name'])]
        if members.empty:
            raise ValueError(f"match_boundaries: the subset {params['subset_name']!r} is not among the sets given (it has {have})")
        member = reference[COORDS].merge(members[COORDS + ['member']].drop_duplicates(COORDS), on=COORDS, how='left').member.fillna(False).to_numpy(bool)
    joint = joint_evaluable(reference, ref, inputs['support']) if inputs['support'] else np.ones(len(reference), bool)
    # relations name the two sides by their place among the inputs (left0 = the reference, right<k> = the k-th query),
    # which the record maps to the objects; an object id here would carry the upstream reuse key into the content
    for k, query in enumerate(queries):
        table = read_table(query.path)[0]
        if query_universe is not None:
            # the candidate bins come from random_positions in the track's spelling: respell them to the query's
            universe = match_chromosomes(table, query_universe, query, universe_obj)
            keys = pd.MultiIndex.from_frame(universe[COORDS])
            table = table.loc[pd.MultiIndex.from_frame(table[COORDS]).isin(keys)].reset_index(drop=True)
            other = table[COORDS]
            right_ids = np.arange(len(other)).astype(str)
        else:
            other, right_ids = features(query)
        query_frames.append(other)
        aligned = match_chromosomes(reference, other, ref, query, require_shared=True)
        own, matched_right = [], set()
        for i, j, overlap, distance in relation_pairs(reference, aligned, 'match', tolerance, 1):
            own.append(('left0', left_ids[i], f'right{k}', right_ids[int(j)] if j is not None else None,
                        'match' if j is not None else 'unmatched', overlap, distance, 1 if j is not None else 0, None))
            if j is not None:
                matched_right.add(int(j))
        new = [('left0', None, f'right{k}', right_ids[j], 'new', None, None, 0, None)
               for j in other.index if j not in matched_right]
        rows += own + new
        # Retained only through an evaluable call, among the reference boundaries evaluable in every sample.
        pairs = pd.DataFrame(own, columns=COLUMNS)
        pairs = pairs.loc[joint[pairs.left_id.astype(int).to_numpy()]]
        hits = pairs.loc[pairs.right_id.notna()]
        if inputs['support']:
            # Only calls carry evaluable (call_boundaries); a derived set (retained, new) is matched as given.
            evaluable = table.evaluable.to_numpy(bool)
            hits = hits.loc[evaluable[hits.right_id.astype(int).to_numpy()]]
        # Query side: a sample boundary is matched when a reference boundary lies within the tolerance (all of
        # them, as `new` is the rest). Random positions (a draw column) are summarised per draw.
        n = pairs.left_id.nunique()
        hit = np.zeros(len(other), bool)
        hit[list(matched_right)] = True
        draw = table['draw'].to_numpy() if 'draw' in table else None
        right = hits.right_id.astype(int).to_numpy()
        # every draw of random positions gets a row, an empty one too (no positions on the evaluable bins)
        n_draws = (query.facts.get('derivation') or {}).get('n_draws')
        if draw is None:
            counts = [(None, hits.left_id.nunique(), len(other), int(hit.sum()))]
        else:
            draw_counts = pd.Series(draw).value_counts()
            query_hits = pd.Series(draw[hit]).value_counts()
            # A reference boundary contributes once per draw even if several query boundaries match it.
            retained = pd.DataFrame({'draw': draw[right], 'left_id': hits.left_id.to_numpy()}).drop_duplicates()
            retained_counts = retained.draw.value_counts()
            draw_ids = range(int(n_draws)) if n_draws else np.unique(draw)
            counts = [(d, int(retained_counts.get(d, 0)), int(draw_counts.get(d, 0)), int(query_hits.get(d, 0)))
                      for d in draw_ids]
        for d, matched, n_query, n_hit in counts:
            if near_obj is not None and d is None:
                retained_ref = np.zeros(len(reference), bool)
                retained_ref[hits.left_id.astype(int).to_numpy()] = True
                crosstabs.append(dict(sample=query.facts.get('sample'), condition=query.facts.get('condition'), n_reference=n,
                                      **near_table(retained_ref, match_counts(reference, near_frame, near_tolerance) > 0, joint,
                                                   _name(near_obj), near_tolerance)))
                if member is not None:
                    subsets.append(dict(sample=query.facts.get('sample'), condition=query.facts.get('condition'),
                                        **subset_table(member, match_counts(reference, near_frame, near_tolerance) > 0, joint,
                                                       params['subset_name'], _name(near_obj), near_tolerance)))
            summary.append(dict(sample=query.facts.get('sample'), condition=query.facts.get('condition'), n_reference=n,
                                n_retained_any=matched, frac_retained_any=matched / n if n else np.nan,
                                n_lost=n - matched, n_new=n_query - n_hit, n_query=n_query, n_query_matched=n_hit,
                                frac_query_matched=n_hit / n_query if n_query else np.nan,
                                **({} if d is None else {'draw': int(d)})))
    relations = pd.DataFrame(rows, columns=COLUMNS)
    owners = {'left0': ref.facts, **{f'right{k}': o.facts for k, o in enumerate(queries)}}
    for position, (column, side, fact) in enumerate([('sample', 'right_set_id', 'sample'),
                                                     ('condition', 'right_set_id', 'condition'),
                                                     ('left_sample', 'left_set_id', 'sample'),
                                                     ('left_condition', 'left_set_id', 'condition')]):
        labels = {name: facts.get(fact) for name, facts in owners.items()}
        relations.insert(position, column, relations[side].map(labels))
    # The window label: the reference's (boundaries called in one window), else the caller's `window` (a reference
    # without one, e.g. A/B transitions, matched against one window's boundaries)
    window = ref.facts.get('derivation', {}).get('window')
    window = int(params['window']) if window is None and params.get('window') is not None else window
    ident = identity(params, window_bp=window, tolerance_bp=tolerance)
    facts = dict(left=[ref.object_id], right=[o.object_id for o in queries], tolerance_bp=tolerance,
                 matching='same chromosome; inclusive start-distance; all matches',
                 near=(dict(set=near_obj.object_id, tolerance_bp=near_tolerance,
                            rule='a reference boundary is near when a boundary of this set starts within tolerance_bp of its start (inclusive)')
                       if near_obj is not None else None),
                 denominator=('reference boundaries evaluable in every measured sample; evaluable calls only'
                              if inputs['support'] else 'all reference boundaries'),
                 # where random query positions were drawn from (chance_baseline's universe column)
                 positions_derivation=queries[0].facts.get('derivation'))
    if query_universe is not None:
        facts['query_universe'] = one(inputs, 'query_universe').object_id
    key = (f'w{window}/' if window is not None else '') + f'd{tolerance}'
    if params['result_key']:
        # A labelled match runs once per sample in a template (for_each): the compared samples name the folder, so
        # the jobs' tables do not overwrite one another at delivery (interval_relations' rule).
        key += f"/{params['result_key']}/" + ':'.join(_name(o) for o in queries)
    (ctx.staging / 'result/interval_relations' / key).mkdir(parents=True, exist_ok=True)
    files, identities, stats = boundary_outputs(ctx, [ref], queries, 'match', tolerance, facts, key, 0, ident, query_frames=query_frames)
    old, where = ctx.staging / 'result/interval_relations', ctx.staging / 'result/match_boundaries'
    old.rename(where)
    files = {name: where / path.relative_to(old) for name, path in files.items()}
    files['relations'] = write_table(ctx, f'result/match_boundaries/{key}/relations.parquet',
                                     with_identity(relations, ident), facts, tsv=True)
    files['summary'] = write_table(ctx, f'result/match_boundaries/{key}/summary.parquet',
                                   with_identity(pd.DataFrame(summary, columns=SUMMARY_COLUMNS + (['draw'] if any('draw' in r for r in summary) else [])), ident), facts, tsv=True)
    files['near'] = write_table(ctx, f'result/match_boundaries/{key}/near.parquet',
                                with_identity(pd.DataFrame(crosstabs, columns=NEAR_COLUMNS), ident), facts, tsv=True)
    files['subset_near'] = write_table(ctx, f'result/match_boundaries/{key}/subset_near.parquet',
                                       with_identity(pd.DataFrame(subsets, columns=SUBSET_COLUMNS), ident), facts, tsv=True)
    return outputs(files, facts={**identities, 'relations': facts, 'summary': facts, 'near': facts, 'subset_near': facts},
                   stats={'n_relations': len(relations), **stats})
