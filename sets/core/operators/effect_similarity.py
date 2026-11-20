"""How alike are the effects of different conditions against the control?

Reads one table of per-object values per sample (a loop, a boundary, a bin: the object is named by the key columns),
makes each condition's effect vector (its mean over the samples of the condition against the control's, object by
object), and for every two conditions gives the correlation of the two vectors and how large one effect is against the
other, beside how well the replicates of each condition agree with each other on the same readout."""
import itertools

import numpy as np
import pandas as pd

from ._common import output, read_table, write_table


def filtered(frame, filters):
    for column, wanted in (filters or {}).items():
        if column in frame:
            frame = frame[frame[column].isin(wanted if isinstance(wanted, list) else [wanted])]
    return frame


def effect_of(values, reference, effect):
    """Effect of a (mean) value vector against the reference vector: difference, or log2 ratio (both positive only)."""
    if effect == 'log2_ratio':
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.log2(values / reference)
        return out.where(np.isfinite(out))
    return values - reference


def corr(a, b, method='pearson'):
    pair = pd.concat([a, b], axis=1).dropna()
    if len(pair) < 3 or pair.iloc[:, 0].std() == 0 or pair.iloc[:, 1].std() == 0:
        return np.nan, len(pair)
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method=method)), len(pair)


def replicate_agreement(wide, members, reference_mean, effect):
    """Correlations of the effect vectors of single samples of one condition (each against the control mean): the
    expected agreement of one effect measured twice. (min, max, number of pairs); NaN with fewer than two samples."""
    vectors = {s: effect_of(wide[s], reference_mean, effect) for s in members}
    rs = [corr(vectors[a], vectors[b])[0] for a, b in itertools.combinations(members, 2)]
    rs = [r for r in rs if np.isfinite(r)]
    return (min(rs), max(rs), len(rs)) if rs else (np.nan, np.nan, 0)


def run(ctx, inputs, params):
    frame = pd.concat([read_table(o.path)[0] for o in inputs['values']], ignore_index=True)
    frame = filtered(frame, params.get('filter'))
    keys, value = list(params['key']), params['value']
    missing = [c for c in keys + [value, 'sample', 'condition'] if c not in frame]
    if missing:
        raise ValueError(f"effect_similarity: the table has no column {missing}; it has {list(frame.columns)}")
    reference = params['reference_condition']
    frame = frame.assign(_object=frame[keys].astype(str).agg('|'.join, axis=1))
    wide = frame.pivot_table(index='_object', columns='sample', values=value, aggfunc='mean')
    condition_of = frame.drop_duplicates('sample').set_index('sample')['condition'].astype(str).to_dict()
    members = {}
    for sample in wide.columns:
        members.setdefault(condition_of[sample], []).append(sample)
    if reference not in members:
        raise ValueError(f"effect_similarity: the control condition {reference} has no sample in the table (conditions: {sorted(members)})")
    compared = [c for c in (params.get('conditions') or sorted(members)) if c != reference and c in members]
    reference_mean = wide[members[reference]].mean(axis=1)
    effects = {c: effect_of(wide[members[c]].mean(axis=1), reference_mean, params['effect']) for c in compared}
    rows = []
    for a, b in itertools.combinations(compared, 2):
        pearson, n = corr(effects[a], effects[b])
        spearman, _ = corr(effects[a], effects[b], 'spearman')
        pair = pd.concat([effects[a], effects[b]], axis=1).dropna()
        ea, eb = pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy()
        norm_a, norm_b = float(np.sqrt(np.mean(ea ** 2))) if n else np.nan, float(np.sqrt(np.mean(eb ** 2))) if n else np.nan
        slope = float((ea * eb).sum() / (ea ** 2).sum()) if n and (ea ** 2).sum() > 0 else np.nan
        ra = replicate_agreement(wide, members[a], reference_mean, params['effect'])
        rb = replicate_agreement(wide, members[b], reference_mean, params['effect'])
        floor = np.nanmin([ra[0], rb[0]]) if np.isfinite([ra[0], rb[0]]).any() else np.nan
        reading = ('no_replicate_ruler' if not np.isfinite(floor) else
                   'as_alike_as_replicates' if np.isfinite(pearson) and pearson >= floor else 'less_alike_than_replicates')
        def agree(who, r):
            return (f"replicates of {who} agree at r {r[0]:.2f}" + (f" to {r[1]:.2f}" if r[2] > 1 else '') + f" ({r[2]} pair{'s' if r[2] > 1 else ''})"
                    if r[2] else f"{who} has no replicate pair")
        evidence = (f"r {pearson:.2f} (rho {spearman:.2f}) over {n} objects; the effect of {b} is {norm_b / norm_a:.2f} times the size of the effect "
                    f"of {a} (slope {slope:.2f}); {agree(a, ra)}, {agree(b, rb)}") if n and norm_a else f"fewer than 3 objects in common ({n})"
        rows.append(dict(condition_a=a, condition_b=b, n_objects=n, r=pearson, rho=spearman, slope_b_on_a=slope,
                         magnitude_a=norm_a, magnitude_b=norm_b, magnitude_ratio=norm_b / norm_a if norm_a else np.nan,
                         r_replicates_a_min=ra[0], r_replicates_a_max=ra[1], n_replicate_pairs_a=ra[2],
                         r_replicates_b_min=rb[0], r_replicates_b_max=rb[1], n_replicate_pairs_b=rb[2],
                         reading=reading, evidence=evidence, reference_condition=reference, effect=params['effect'], value=value))
    table = pd.DataFrame(rows, columns=['condition_a', 'condition_b', 'n_objects', 'r', 'rho', 'slope_b_on_a', 'magnitude_a',
                                        'magnitude_b', 'magnitude_ratio', 'r_replicates_a_min', 'r_replicates_a_max',
                                        'n_replicate_pairs_a', 'r_replicates_b_min', 'r_replicates_b_max', 'n_replicate_pairs_b',
                                        'reading', 'evidence', 'reference_condition', 'effect', 'value'])
    (ctx.staging / 'result/effect_similarity').mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, 'result/effect_similarity/effect_similarity.parquet', table, tsv=True)
    (ctx.staging / 'result/effect_similarity/README.md').write_text(
        f"effect_similarity.tsv: for every two conditions compared with {reference}, the correlation (r Pearson, rho Spearman) "
        f"over the n_objects objects both effects are defined on, between the two effect vectors (the {params['effect']} of the "
        f"condition's mean {value} against the control's mean, object by object); slope_b_on_a is the slope of b's effect on a's "
        "through the origin (b's effect is that many times a's) and magnitude_ratio the ratio of the root-mean-square effects. "
        "r_replicates_*: the correlation between the effect vectors of single samples of one condition, each against the control "
        "mean (the agreement to expect from one effect measured twice, min and max over the sample pairs); reading says whether "
        "r is at least the lower of the two conditions' replicate agreements (as_alike_as_replicates), below it "
        "(less_alike_than_replicates), or cannot be read because no condition has two samples (no_replicate_ruler). "
        "Descriptive: a high r says the two conditions change the same objects in the same direction, not that they act "
        "by the same mechanism.\n")
    return output('similarity', path, facts={'reference_condition': reference})
