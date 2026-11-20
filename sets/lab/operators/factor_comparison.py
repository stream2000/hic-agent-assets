"""Decision verb: several treatment conditions against one control, over several quantities.

endpoints: the `endpoints` tables of trajectory_steps, one per quantity (every condition against the control mean, on
two scales, with the control's replicate pairs as ruler: effect, effect_pairs, ruler_max, effect_vs_ruler). Each
condition is a treatment factor here, not a point of a time course; trajectory_steps is run with the conditions in any
order and only its endpoints table is read.

One quantity's effect is read in its own ruler: effect_over_ruler = effect_pairs / ruler_max, signed by the effect (the
mean pair distance between the control and the condition, in units of the largest distance between two control
replicates, on one scale: log2 where the quantity is positive, else linear; `scale` can force one). That puts a loop
count, a strength and a slope on one footing without a unit, and a condition whose effect is within one ruler reads
below 1. Per (branch, depth seed):

- effects: one row per quantity, condition and scale: the effect in the quantity's unit (signed; effect_pairs is the same
  distance without the sign), the ruler, effect_over_ruler,
  whether it is beyond the ruler, the scale used (`used`), the evidence (a single-sample condition is weak).
- similarity: every two conditions over the quantities all conditions have: cosine and Pearson r of their effect_over_ruler
  vectors, the number of quantities, and on the dendrogram (average linkage on 1 - cosine) the height at which the
  two first join. A cosine of such vectors is dominated by the quantities with the largest effects in rulers, and
  conditions that all move the large ones the same way read close whatever the small ones do; so each pair also says,
  quantity by quantity, whether the two change in the same direction (both beyond the control ruler, same sign), in
  opposite directions, or only one of them changes (n_same, n_opposite, n_one_moves, n_neither; `differs_in` names the
  quantities of the last two kinds), and `cosine_pattern` is the cosine of the change patterns (each quantity counts once:
  +1 / -1 where the effect is beyond the control ruler, 0 where it is not), with its own join height.
  similarity_by_quantity: those quantities one by one (both effects in rulers, the agreement, the product and its share of
  the dot product the cosine is made of). dendrogram: the merges of both clusterings (`weighting` = ruler or pattern).
  Only quantities every condition has are read, the others are listed (`left_out`).
- ranking: per quantity and for the composite (the mean of |effect_over_ruler| over the quantities read) the
  conditions from the largest effect down, each gap to the next in rulers (|difference| of effect_over_ruler), and
  `tied_with_next` when the gap is under one ruler: not separable (the neighbours differ by less than two control
  replicates do).
- ratios (when ratio_denominator names a condition): for every other condition, the effect of the condition divided by
  the denominator's, per quantity and on both scales (linear and log2), and for the composite; `status` is
  `unreliable` when the denominator's effect is within the control replicates' ruler (the number is given, not to be
  read), `weak` for a single-sample side.

Reads metric tables only: it works the same whether the maps behind them were cooler or Juicer .hic."""
import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table

LINEAR, LOG2 = 'linear', 'log2'
KEYS = ('window_bp', 'tolerance_bp', 'flank_bp', 'low_bp', 'high_bp')
EFFECT_COLUMNS = ['quantity', 'condition', 'scale', 'used', 'n_samples', 'effect', 'effect_pairs', 'ruler_max', 'n_ruler_pairs',
                  'effect_over_ruler', 'effect_vs_ruler', 'unit', 'evidence']
SIMILARITY_COLUMNS = ['condition_a', 'condition_b', 'n_quantities', 'cosine', 'pearson', 'join_height', 'n_same', 'n_opposite',
                      'n_one_moves', 'n_neither', 'differs_in', 'cosine_pattern', 'join_height_pattern', 'left_out']
BY_QUANTITY_COLUMNS = ['condition_a', 'condition_b', 'quantity', 'effect_a', 'effect_b', 'agreement', 'product', 'share_of_dot']
DENDROGRAM_COLUMNS = ['merge', 'left', 'right', 'height', 'size', 'weighting']
SAME, OPPOSITE, ONE_MOVES, NEITHER = 'same direction', 'opposite direction', 'one moves', 'neither beyond the ruler'
RANKING_COLUMNS = ['quantity', 'rank', 'condition', 'size_in_rulers', 'gap_to_next', 'tied_with_next', 'n_quantities', 'evidence']
RATIO_COLUMNS = ['quantity', 'condition', 'denominator', 'scale', 'effect', 'denominator_effect', 'ratio', 'status', 'evidence']
COMPOSITE = 'composite'


def signed_unit(unit):
    """The unit text of the effect column: trajectory_steps names the pair distance (absolute), the effect itself is signed."""
    text = str(unit)
    if text.startswith('absolute log2 ratio'):
        return 'log2 ratio (signed)'
    if text.startswith('absolute difference'):
        inner = text.removeprefix('absolute difference (|b - a|').removesuffix(')').lstrip(', ')
        return f'difference (signed, {inner})' if inner else 'difference (signed)'
    return text


def quantity_label(row):
    parts = [str(row['analysis'])]
    for k in KEYS:
        v = row.get(k)
        if v is not None and not pd.isna(v) and v != '':
            parts.append(f"{k.removesuffix('_bp')} {int(float(v)) if float(v).is_integer() else v}")
    return ' '.join(parts)


def gather(tables):
    """One long frame of the endpoint rows of every quantity, with the quantity's label."""
    frame = pd.concat(tables, ignore_index=True)
    for k in ('branch', 'depth_seed'):
        if k not in frame:
            frame[k] = 'main' if k == 'branch' else np.nan
    frame['branch'] = frame['branch'].fillna('main').replace('', 'main')
    frame['quantity'] = frame.apply(quantity_label, axis=1)
    return frame


def with_ruler(frame, scale):
    """effect_over_ruler of every row (signed by the effect; nan without a ruler) and the scale each quantity reads."""
    out = frame.copy()
    ruler = pd.to_numeric(out['ruler_max'], errors='coerce')
    pairs = pd.to_numeric(out['effect_pairs'], errors='coerce')
    effect = pd.to_numeric(out['effect'], errors='coerce')
    out['effect_over_ruler'] = np.where(ruler > 0, np.sign(effect) * pairs / ruler, np.nan)
    have = out.groupby('quantity')['scale'].agg(lambda s: set(s))
    pick = {q: (LOG2 if LOG2 in s else LINEAR) if scale == 'auto' else scale for q, s in have.items()}
    out['used'] = out['quantity'].map(pick)
    return out


def agreement(x, y, bx, by):
    """How two conditions' effects on one quantity relate: both beyond the control ruler (bx, by) and the same sign, opposite
    signs, only one beyond it, or neither (the direction of an effect within the control fluctuation is not read)."""
    if bx and by:
        return SAME if np.sign(x) == np.sign(y) else OPPOSITE
    return ONE_MOVES if bx or by else NEITHER


def tree(dist, names):
    """Merges of the average-linkage clustering of a distance table {(a, b): d} over names."""
    from scipy.cluster.hierarchy import linkage
    merges = []
    if len(names) < 2:
        return merges
    flat = np.array([dist[(a, b)] for i, a in enumerate(names) for b in names[i + 1:]]).clip(min=0)
    members = {i: [n] for i, n in enumerate(names)}
    for k, (l, r, h, size) in enumerate(linkage(flat, method='average')):
        l, r = int(l), int(r)
        members[len(names) + k] = members[l] + members[r]
        merges.append(dict(merge=k + 1, left=', '.join(members[l]), right=', '.join(members[r]), height=float(h), size=int(size),
                           _left=members[l], _right=members[r]))
    return merges


def similarity(vectors, left_out, beyond=None):
    """(pair rows, per-quantity rows, dendrogram rows) of the conditions' effect_over_ruler vectors (rows: conditions,
    columns: quantities); beyond: the same table of booleans, whether the effect is beyond the control ruler (without it
    every effect counts as beyond)."""
    names = list(vectors.index)
    if beyond is None:
        beyond = pd.DataFrame(True, index=vectors.index, columns=vectors.columns)
    pattern = np.sign(vectors).where(beyond, 0.0)
    cos, cos_pattern = {}, {}
    rows, by_quantity = [], []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = vectors.loc[a].to_numpy(float), vectors.loc[b].to_numpy(float)
            norm = np.linalg.norm(x) * np.linalg.norm(y)
            c = float(x @ y / norm) if norm > 0 else np.nan
            r = float(np.corrcoef(x, y)[0, 1]) if len(x) >= 3 and x.std() > 0 and y.std() > 0 else np.nan
            px, py = pattern.loc[a].to_numpy(float), pattern.loc[b].to_numpy(float)
            pnorm = np.linalg.norm(px) * np.linalg.norm(py)
            cos[(a, b)] = c
            cos_pattern[(a, b)] = float(px @ py / pnorm) if pnorm > 0 else np.nan
            dot = float(x @ y)
            kinds = []
            for q, xq, yq in zip(vectors.columns, x, y):
                kind = agreement(xq, yq, bool(beyond.loc[a, q]), bool(beyond.loc[b, q]))
                kinds.append(kind)
                by_quantity.append(dict(condition_a=a, condition_b=b, quantity=q, effect_a=float(xq), effect_b=float(yq), agreement=kind,
                                        product=float(xq * yq), share_of_dot=float(xq * yq / dot) if dot > 0 else np.nan))
            differs = [q for q, k in zip(vectors.columns, kinds) if k in (OPPOSITE, ONE_MOVES)]
            rows.append(dict(condition_a=a, condition_b=b, n_quantities=len(x), cosine=c, pearson=r, join_height=np.nan,
                             n_same=kinds.count(SAME), n_opposite=kinds.count(OPPOSITE), n_one_moves=kinds.count(ONE_MOVES),
                             n_neither=kinds.count(NEITHER), differs_in='; '.join(differs), cosine_pattern=cos_pattern[(a, b)],
                             join_height_pattern=np.nan, left_out='; '.join(left_out)))
    merges = []
    for weighting, measure, column in (('ruler', cos, 'join_height'), ('pattern', cos_pattern, 'join_height_pattern')):
        # a pair with nothing to compare (a condition with no effect beyond the ruler has no pattern) is as far apart as it can be
        if len(names) < 2 or (weighting == 'ruler' and not all(np.isfinite(v) for v in measure.values())):
            continue
        dist = {k: (1 - v) if np.isfinite(v) else 1.0 for k, v in measure.items()}
        for m in tree(dist, names):
            left, right = m.pop('_left'), m.pop('_right')
            merges.append(dict(m, weighting=weighting))
            for row in rows:
                if (row['condition_a'] in left and row['condition_b'] in right) or (row['condition_a'] in right and row['condition_b'] in left):
                    row[column] = m['height']
    return rows, by_quantity, merges


def rank(sizes, evidence, label, n):
    """Ranking rows of one quantity (or the composite): conditions from the largest size down, the gap to the next one in
    rulers, and not separable (tied) when that gap is under one ruler."""
    order = sizes.sort_values(ascending=False)
    names = list(order.index)
    rows = []
    for k, c in enumerate(names):
        gap = float(order.iloc[k] - order.iloc[k + 1]) if k + 1 < len(names) else np.nan
        rows.append(dict(quantity=label, rank=k + 1, condition=c, size_in_rulers=float(order.iloc[k]), gap_to_next=gap,
                         tied_with_next=bool(gap < 1) if np.isfinite(gap) else False, n_quantities=n, evidence=evidence.get(c, '')))
    return rows


def ratio_rows(part, denominator, composite):
    """Effect of every other condition over the denominator's, per quantity and scale, and the composite."""
    rows = []
    for (quantity, scale), sub in part.groupby(['quantity', 'scale'], sort=False):
        sub = sub.set_index('condition')
        if denominator not in sub.index:
            continue
        d = sub.loc[denominator]
        for c, r in sub.iterrows():
            if c == denominator:
                continue
            de, ce = float(d['effect']), float(r['effect'])
            unreliable = str(d['effect_vs_ruler']) != 'beyond_ruler_pairs'
            weak = [str(x) for x in (d['evidence'], r['evidence']) if str(x).startswith('weak')]
            rows.append(dict(quantity=quantity, condition=c, denominator=denominator, scale=scale, effect=ce, denominator_effect=de,
                             ratio=ce / de if de != 0 and np.isfinite(de) and np.isfinite(ce) else np.nan,
                             status='unreliable: the denominator\'s effect is within the control replicates\' ruler' if unreliable
                             else 'weak' if weak else 'ok', evidence='; '.join(dict.fromkeys(weak))))
    for c, size in composite.items():
        if c != denominator and denominator in composite and composite[denominator] > 0:
            rows.append(dict(quantity=COMPOSITE, condition=c, denominator=denominator, scale='in rulers',
                             effect=float(size), denominator_effect=float(composite[denominator]),
                             ratio=float(size / composite[denominator]),
                             status='unreliable: the denominator\'s composite effect is within one ruler' if composite[denominator] < 1 else 'ok',
                             evidence=''))
    return rows


def decide(frame, params):
    """The five tables of one (branch, depth seed) group of endpoint rows."""
    scale = params.get('scale') or 'auto'
    denominator = params.get('ratio_denominator')
    frame = with_ruler(frame, scale)
    used = frame[frame['scale'] == frame['used']]
    effects = used.assign(unit=used['scale_unit'].map(signed_unit), condition=used['time_point'])
    effects = effects[['quantity', 'condition', 'scale', 'used', 'n_samples', 'effect', 'effect_pairs', 'ruler_max', 'n_ruler_pairs',
                       'effect_over_ruler', 'effect_vs_ruler', 'unit', 'evidence']]
    grid = effects.pivot_table(index='condition', columns='quantity', values='effect_over_ruler', aggfunc='first')
    conditions = list(dict.fromkeys(effects['condition']))
    grid = grid.reindex(conditions)
    full = [q for q in grid.columns if grid[q].notna().all()]
    left_out = [q for q in grid.columns if q not in full]
    vectors = grid[full]
    moved = effects.pivot_table(index='condition', columns='quantity', values='effect_vs_ruler', aggfunc='first').reindex(conditions)
    beyond = (moved[full] == 'beyond_ruler_pairs') if full else None
    evidence = effects.groupby('condition')['evidence'].agg(lambda s: '; '.join(dict.fromkeys(str(x) for x in s if str(x).startswith('weak'))))
    sims, by_quantity, merges = similarity(vectors, left_out, beyond) if len(full) >= 1 and len(conditions) >= 2 else ([], [], [])
    ranks = []
    for q in full:
        ranks += rank(grid[q].abs(), evidence, q, 1)
    composite = vectors.abs().mean(axis=1) if full else pd.Series(dtype=float)
    if len(full):
        ranks += rank(composite, evidence, COMPOSITE, len(full))
    ratios = ratio_rows(frame.assign(condition=frame['time_point']), denominator, composite) if denominator else []
    return (effects, pd.DataFrame(sims, columns=SIMILARITY_COLUMNS), pd.DataFrame(by_quantity, columns=BY_QUANTITY_COLUMNS),
            pd.DataFrame(merges, columns=DENDROGRAM_COLUMNS),
            pd.DataFrame(ranks, columns=RANKING_COLUMNS), pd.DataFrame(ratios, columns=RATIO_COLUMNS))


def run(ctx, inputs, params):
    tables = [read_table(o.path)[0] for o in inputs['endpoints']]
    frame = gather(tables)
    denominator = params.get('ratio_denominator') or None
    parts = {name: [] for name in ('effects', 'similarity', 'similarity_by_quantity', 'dendrogram', 'ranking', 'ratios')}
    for (branch, seed), part in frame.groupby(['branch', 'depth_seed'], sort=False, dropna=False):
        ident = dict(branch=branch, **({} if pd.isna(seed) else {'depth_seed': int(seed)}))
        for name, table in zip(parts, decide(part, params)):
            parts[name].append(with_identity(table, ident))
    facts = {'ratio_denominator': denominator, 'scale': params.get('scale') or 'auto',
             'quantities': sorted(set(frame['quantity']))}
    where = 'result/factor_comparison/'
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    columns = {'effects': EFFECT_COLUMNS, 'similarity': SIMILARITY_COLUMNS, 'similarity_by_quantity': BY_QUANTITY_COLUMNS,
               'dendrogram': DENDROGRAM_COLUMNS,
               'ranking': RANKING_COLUMNS, 'ratios': RATIO_COLUMNS}
    files = {}
    for name, got in parts.items():
        table = pd.concat(got, ignore_index=True) if got else pd.DataFrame(columns=['branch'] + columns[name])
        files[name] = write_table(ctx, where + f'{name}.parquet', table, facts, tsv=True)
    return outputs(files, facts={name: facts for name in files}, stats={'n_quantities': len(facts['quantities'])})
