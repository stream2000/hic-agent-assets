"""Standard verb: split a set of positions into groups by a per-position flag, and measure a quantity per group.

positions: a loop set (each loop's two anchors) or an interval set (boundaries, domains, peaks). flags: the
overlap_intervals flags of these positions against right sets (e.g. a factor's peaks); right_condition picks the
right set (the flags rows whose right_condition is it; the right_definition named, by default the first, when there are several). The
flags are joined to the positions by the ids overlap_intervals gives: row '<i>' of the position set, a loop's
anchors '<i>:1' and '<i>:2' -- so the flags must come from the same position set, read in the same order, without
evaluable_only. Groups: a loop by how many of its anchors have the flag (both, one, none); an interval by whether
it has it (with, without).

values (feature_values, one metric) give the quantity per position and sample; a position counts when its value is
finite (and positive with log2) in every sample (the joint support every per-group number uses). summary: per sample
and group, the equal-weight mean of the group's values (a loop set's group mean of measure_loops' per-loop centre
O/E is the same number measure_loops' center_oe gives the whole set), with the group in the `analysis` column
(<result_key>_<group>) so sample_pair_difference and pair_contrast judge each group on its own.

contrast: per pair of samples (a in the reference condition), the log2 ratio b / a of the first group's mean minus
that of the last group (both minus none; with minus without), against the same difference with the group labels
shuffled among the counted positions (group sizes kept, n_draws times): the central 95% and two one-sided p.
reading per condition: every across pair below its shuffled range -> first_group_lower (e.g. loops with the factor
at both anchors lose more), every one above -> first_group_higher, else not_separable."""
import numpy as np
import pandas as pd

from ._common import COORDS, identity, one, outputs, read_table, with_identity, write_table
from .interval_relations import loop_length, loop_table
from .right_choice import choose
from .measure_features import feature_ids
from .overview_science import BEDPE

GROUP_COLUMNS = ['feature_id', 'n_flagged', 'group']
SUMMARY_COLUMNS = ['analysis', 'sample', 'condition', 'metric', 'group', 'value', 'n_positions', 'n_evaluable']
CONTRAST_COLUMNS = ['pair', 'sample_a', 'condition_a', 'sample_b', 'condition_b', 'metric', 'group_first', 'group_last',
                    'n_first', 'n_last', 'log2_ratio_first', 'log2_ratio_last', 'difference', 'shuffled_low',
                    'shuffled_high', 'n_shuffles', 'p_floor', 'p_lower', 'p_higher']
SUPPORT_COLUMNS = ['analysis', 'right_condition', 'right_condition_note', 'right_definition', 'definitions_not_used', 'n_right_input', 'n_right',
                   'flank_bp', 'n_anchors', 'n_anchors_with_peak', 'group', 'n_positions', 'fraction']
DENSITY_SUPPORT_COLUMNS = ['analysis', 'annotation', 'right_condition', 'right_definition', 'n_right_input', 'n_right',
                           'flank_bp', 'group', 'n_positions', 'fraction']
READING_COLUMNS = ['reference_condition', 'condition', 'group_first', 'group_last', 'n_across', 'difference_max',
                   'difference_min', 'reading']


def grouped(positions, flags):
    """Per position: its id, how many of its parts carry the flag, and its group."""
    loops = 'chrom1' in positions
    has = flags.groupby(flags.feature_id.astype(str))['has_relation'].any()
    if loops:
        parts = [has.reindex([f'{i}:{a}' for i in range(len(positions))]).fillna(False).to_numpy(bool) for a in (1, 2)]
        n = parts[0].astype(int) + parts[1].astype(int)
        names = np.array(['none', 'one', 'both'])
        ids = positions['feature_id'] if 'feature_id' in positions else feature_ids(positions[BEDPE])
        order = ['both', 'one', 'none']
    else:
        n = has.reindex([str(i) for i in range(len(positions))]).fillna(False).to_numpy(bool).astype(int)
        names = np.array(['without', 'with'])
        ids = positions['feature_id'] if 'feature_id' in positions else feature_ids(
            positions[COORDS].set_axis(['chrom1', 'start1', 'end1'], axis=1).assign(
                chrom2=positions.chrom, start2=positions.start, end2=positions.end)[BEDPE])
        order = ['with', 'without']
    return pd.DataFrame({'feature_id': list(ids), 'n_flagged': n, 'group': names[n]}), order


DENSITY_GROUPS = ['high', 'low', 'none']
DENSITY_COLUMNS = ['n_related', 'left_bp', 'density_per_mb', 'length_bp', 'length_class']


def density_grouped(positions, flags, n_classes):
    """Groups by the annotation density inside each loop or interval (overlap_intervals flags with loop_unit span,
    or of an interval set): none = no annotation, then the others split at the median density of those with some,
    high at or above it, low below it. With n_classes > 0 the split is made inside each class of length (equal-count
    classes at the length quantiles), so a long interval is not 'high' only because it is long, and the shuffled labels
    (run) stay inside the classes too: the length-stratified permutation. The groups still differ in length (none is
    mostly short intervals); the contrast is judged against shuffles that keep each class's labels. Positions without a flag row
    (a trans loop has no span) have no group and are not counted."""
    loops = 'chrom1' in positions
    tag = ':span' if loops else ''
    rows = flags.drop_duplicates('feature_id').set_index(flags.drop_duplicates('feature_id').feature_id.astype(str))
    ids = [f'{i}{tag}' for i in range(len(positions))]   # the ids overlap_intervals gives, to find each flag row
    density = rows.density_per_mb.reindex(ids).to_numpy(float)
    length = loop_length(positions) if loops else (positions.end - positions.start).to_numpy(float)
    eligible = np.isfinite(density)
    if not eligible.any():
        raise ValueError('group_by density: the flags carry no annotation density for these positions; give overlap_intervals '
                         'flags with loop_unit span (loops, rows <loop>:span) or of the interval set itself (rows <row>)')
    klass = np.full(len(positions), -1)
    if n_classes > 0 and eligible.sum():
        edges = np.quantile(length[eligible], np.linspace(0, 1, n_classes + 1))
        klass[eligible] = np.clip(np.searchsorted(edges[1:-1], length[eligible], side='right'), 0, n_classes - 1)
    else:
        klass[eligible] = 0
    label = np.full(len(positions), '', dtype=object)
    for k in np.unique(klass[eligible]):
        member = eligible & (klass == k)
        positive = member & (density > 0)
        label[member] = 'none'
        if positive.any():
            cut = np.median(density[positive])
            label[positive] = np.where(density[positive] >= cut, 'high', 'low')
    own = (positions['feature_id'] if 'feature_id' in positions else feature_ids(positions[BEDPE])) if loops else (
        positions['feature_id'] if 'feature_id' in positions else feature_ids(
            positions[COORDS].set_axis(['chrom1', 'start1', 'end1'], axis=1).assign(
                chrom2=positions.chrom, start2=positions.start, end2=positions.end)[BEDPE]))
    table = pd.DataFrame({'feature_id': list(own), 'n_flagged': rows.n_related.reindex(ids).to_numpy(float),
                          'group': label})
    for name, values in (('n_related', rows.n_related.reindex(ids).to_numpy(float)), ('left_bp', rows.left_bp.reindex(ids).to_numpy(float)),
                         ('density_per_mb', density), ('length_bp', length), ('length_class', klass)):
        table[name] = values
    return table, DENSITY_GROUPS, np.where(eligible, klass, -1)


def permute(labels, strata, rng):
    """The labels shuffled among the counted positions, inside each stratum when there are strata."""
    if strata is None:
        return rng.permutation(labels)
    out = labels.copy()
    for k in np.unique(strata):
        at = np.flatnonzero(strata == k)
        out[at] = labels[rng.permutation(at)]
    return out


def analyse(positions, flags, wide, samples, condition, params, key, annotation):
    """Groups, per-group means, the contrast against shuffled labels and its reading for one right set's flags.
    annotation: the name of the right set when several are analysed in one call (group_by density), else None."""
    strata = None
    if params.get('group_by', 'anchors') == 'density':
        groups, order, klass = density_grouped(positions, flags, params.get('length_classes', 5))
        strata = klass if params.get('length_classes', 5) > 0 else None
    else:
        groups, order = grouped(positions, flags)
    x = wide.reindex(groups.feature_id)[samples].to_numpy(float)
    ok = np.isfinite(x) & (x > 0) if params['log2'] else np.isfinite(x)
    joint = ok.all(axis=1)
    label = groups.group.to_numpy()
    joint &= label != ''   # no group (a loop with no span): not counted
    summary = []
    for i, s in enumerate(samples):
        for g in order:
            mask = joint & (label == g)
            summary.append(dict(analysis=f'{key}_{g}', sample=s, condition=condition[s], metric=params['metric'], group=g,
                                value=float(x[mask, i].mean()) if mask.any() else np.nan,
                                n_positions=int((label == g).sum()), n_evaluable=int(mask.sum())))
    first, last = order[0], order[-1]
    kept, lab = x[joint], label[joint]
    kept_strata = strata[joint] if strata is not None else None
    length = groups.length_bp.to_numpy()[joint] if params.get('group_by', 'anchors') == 'density' else None
    rng_seed, n_draws = params['seed'], params['n_draws']
    reference = params['reference_condition']

    def diff(a, b, labels):
        r = lambda g: np.log2(kept[labels == g, b].mean() / kept[labels == g, a].mean())
        return r(first), r(last)

    contrast = []
    col = {s: i for i, s in enumerate(samples)}
    refs = [s for s in samples if condition[s] == reference]
    pairs = [('within_reference', a, b) for j, a in enumerate(refs) for b in refs[j + 1:]]
    for c in dict.fromkeys(condition[s] for s in samples):
        if c == reference:
            continue
        members = [s for s in samples if condition[s] == c]
        pairs += [('across', a, b) for a in refs for b in members]
        pairs += [('within_condition', a, b) for j, a in enumerate(members) for b in members[j + 1:]]
    n_first, n_last = int((lab == first).sum()), int((lab == last).sum())
    for kind, a, b in pairs:
        row = dict(pair=kind, sample_a=a, condition_a=condition[a], sample_b=b, condition_b=condition[b],
                   metric=params['metric'], group_first=first, group_last=last, n_first=n_first, n_last=n_last)
        if length is not None:
            row.update(median_length_first=float(np.median(length[lab == first])) if n_first else np.nan,
                       median_length_last=float(np.median(length[lab == last])) if n_last else np.nan)
        if n_first and n_last:
            with np.errstate(divide='ignore', invalid='ignore'):
                lf, ll = diff(col[a], col[b], lab)
                rng = np.random.default_rng(rng_seed)
                null = np.array([np.subtract(*diff(col[a], col[b], permute(lab, kept_strata, rng))) for _ in range(n_draws)])
            observed = lf - ll
            row.update(log2_ratio_first=lf, log2_ratio_last=ll, difference=observed,
                       shuffled_low=float(np.quantile(null, 0.025)), shuffled_high=float(np.quantile(null, 0.975)),
                       n_shuffles=n_draws, p_floor=1 / (1 + n_draws), p_lower=float((1 + (null <= observed).sum()) / (1 + n_draws)),
                       p_higher=float((1 + (null >= observed).sum()) / (1 + n_draws)))
        contrast.append(row)
    contrast = pd.DataFrame(contrast, columns=CONTRAST_COLUMNS + (['median_length_first', 'median_length_last']
                                                                 if length is not None else []))
    readings = []
    for c, part in contrast.loc[contrast.pair.eq('across')].groupby('condition_b', sort=False):
        if part.difference.isna().any():
            reading = 'not_evaluable'
        elif (part.difference < part.shuffled_low).all():
            reading = 'first_group_lower'
        elif (part.difference > part.shuffled_high).all():
            reading = 'first_group_higher'
        else:
            reading = 'not_separable'
        readings.append(dict(reference_condition=reference, condition=c, group_first=first, group_last=last,
                             n_across=len(part), difference_max=part.difference.max(),
                             difference_min=part.difference.min(), reading=reading))
    frames = {'groups': groups.assign(analysis=key), 'summary': pd.DataFrame(summary, columns=SUMMARY_COLUMNS),
              'contrast': contrast.assign(analysis=key), 'reading': pd.DataFrame(readings, columns=READING_COLUMNS).assign(analysis=key)}
    if annotation is not None:
        frames = {name: frame.assign(annotation=annotation) for name, frame in frames.items()}
    return frames, order, {f'n_{g}': int((label == g).sum()) for g in order} | {'n_evaluable': int(joint.sum())}


def run(ctx, inputs, params):
    obj = one(inputs, 'positions')
    positions = loop_table(obj) if obj.type == 'loop_set' else read_table(obj.path)[0].reset_index(drop=True)
    flags = read_table(one(inputs, 'flags').path)[0]
    values = pd.concat([read_table(o.path)[0] for o in inputs['values']], ignore_index=True)
    density = params.get('group_by', 'anchors') == 'density'
    read_condition, condition_note, used, others = params['right_condition'], '', '', []
    if density:
        # every right set of the flags is one analysis (annotation sets); right_condition '' reads them all
        if params['right_condition'] != '':
            flags = flags.loc[flags.right_condition.astype(str).eq(str(params['right_condition']))]
    else:
        flags, read_condition, condition_note = choose(flags, params['right_condition'], values['condition'].dropna().unique())
        if 'right_definition' in flags and len(flags):
            defs = list(dict.fromkeys(flags.right_definition.fillna('').astype(str)))
            used = str(params['right_definition']) if params['right_definition'] else defs[0]
            if used not in defs:
                raise ValueError(f"right_definition {used!r} is not one of the right sets of {params['right_condition']!r}: {defs}")
            flags = flags.loc[flags.right_definition.fillna('').astype(str).eq(used)]
            others = [d for d in defs if d != used]
    values = values.loc[values.metric.eq(params['metric'])]
    wide = values.groupby(['feature_id', 'sample'], sort=False)['value'].first().unstack('sample')
    samples = list(values['sample'].drop_duplicates())
    condition = values.drop_duplicates('sample').set_index('sample').condition.to_dict()
    key = params['result_key'] or 'split'
    if density:
        # one analysis per right set of the flags (each annotation set of overlap_intervals), named in `annotation`
        sets = [c for c in ('right_condition', 'right_definition', 'right_set') if c in flags]
        parts = [(' / '.join(str(v) for v in (name if isinstance(name, tuple) else (name,)) if str(v) not in ('', 'nan', 'None')), rows)
                 for name, rows in flags.groupby(sets, sort=False)]
        if not parts:
            raise ValueError('group_by density: the flags have no rows for right_condition ' + repr(params['right_condition']))
        done = [(name, *analyse(positions, rows, wide, samples, condition, params, key, name or key)) for name, rows in parts]
    else:
        done = [(None, *analyse(positions, flags, wide, samples, condition, params, key, None))]
        # what the split rests on, so an empty or one-sided group can be read for its reason on the card: the right set the
        # flags were read against (and the other right sets of the condition that were not), how many intervals it holds
        # and was made from, the extension of each position, how many positions (anchors) carry it, and each group's size
        grouping = done[0][1]['groups']
        first_row = flags.iloc[0] if len(flags) else None

        def size(column):
            return int(first_row[column]) if first_row is not None and column in flags and pd.notna(first_row[column]) else None
        done[0][1]['support'] = pd.DataFrame([dict(
            analysis=key, right_condition=read_condition, right_condition_note=condition_note, right_definition=used,
            definitions_not_used='; '.join(others), n_right_input=size('n_right_input'), n_right=size('n_right'),
            flank_bp=size('flank_bp'), n_anchors=int(flags.feature_id.nunique()) if len(flags) else 0,
            n_anchors_with_peak=int(flags.loc[flags.has_relation.astype(bool), 'feature_id'].nunique()) if len(flags) else 0,
            group=g, n_positions=int((grouping.group == g).sum()),
            fraction=float((grouping.group == g).mean()) if len(grouping) else np.nan) for g in done[0][2]], columns=SUPPORT_COLUMNS)
    if density:
        # what each analysis rests on: the right set read, its size, and the size of each group (anchors mode: the table above)
        rows = []
        for (name, own, _, _), (_, part) in zip(done, parts):
            head = part.iloc[0] if len(part) else None
            grouping = own['groups']
            for g in done[0][2]:
                rows.append(dict(analysis=key, annotation=name, right_condition=head.right_condition if head is not None else '',
                                 right_definition=head.right_definition if head is not None else '',
                                 n_right_input=int(head.n_right_input) if head is not None and 'n_right_input' in part and pd.notna(head.n_right_input) else None,
                                 n_right=int(head.n_right) if head is not None and 'n_right' in part and pd.notna(head.n_right) else None,
                                 flank_bp=int(head.flank_bp) if head is not None else None, group=g,
                                 n_positions=int((grouping.group == g).sum()),
                                 fraction=float((grouping.group == g).mean()) if len(grouping) else np.nan))
            own['support'] = pd.DataFrame(rows[-len(done[0][2]):], columns=DENSITY_SUPPORT_COLUMNS)
    order = done[0][2]
    frames = {name: pd.concat([d[1][name] for d in done], ignore_index=True) for name in done[0][1]}
    stats = done[0][3] if len(done) == 1 else {f'n_evaluable[{d[0]}]': d[3]['n_evaluable'] for d in done}
    ident = {k: v for k, v in identity(params).items() if k != 'analysis'}
    facts = {'right_condition': read_condition, 'right_condition_asked': params['right_condition'], 'right_definition': used,
             'right_definitions_not_used': others, 'group_by': params.get('group_by', 'anchors'),
             'length_classes': params.get('length_classes', 5) if density else None,
             'annotations': [d[0] for d in done] if density else None,
             'metric': params['metric'], 'groups': order,
             'reference_condition': params['reference_condition'], 'n_draws': params['n_draws'], 'seed': params['seed'],
             'positions': obj.object_id, 'flags': inputs['flags'][0].object_id}
    where = ('result/split_by_flags/' + key + '/'
             + (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    # group_by density has columns of its own (annotation, length): its tables are density_<name>, so that they are not
    # merged with the anchor-split tables of the same step directory (the delivery merges only tables with equal columns)
    prefix = 'density_' if density else ''
    files = {name: write_table(ctx, where + prefix + name + '.parquet', with_identity(frame, ident), facts, tsv=True)
             for name, frame in frames.items()}
    return outputs(files, facts={name: facts for name in files}, stats=stats)
