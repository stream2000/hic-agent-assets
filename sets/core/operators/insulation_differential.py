"""Per-position differential insulation: where along the genome did insulation change between conditions.

For every bin of the insulation tracks (one window, all analysed chromosomes), each compared condition is tested against
the control condition on the replicates' own scores: one t-test per bin, then the Benjamini-Hochberg correction over all
tested bins of the comparison (genome-wide, not per chromosome). The value is the insulation depth, -log2 insulation
score (the scale of boundary_classes: positive = a stronger boundary), so delta = condition - control is positive where
insulation grew. The form of the test is written in the `test` column:

  welch_t   unpaired Welch t-test (unequal variances, Welch-Satterthwaite df): the default when the samples are not paired.
  paired_t  paired t-test on each treated sample against its declared control(s): used when every sample of the condition
            has a declared control among the control samples and no control is shared (`pairs`, the registry's
            paired_control or a shared biological unit, or the caller's).

A bin is tested when it is evaluable (the call_boundaries rule at support_fraction) in at least two samples of each side
(two pairs, when paired). A bin that is not tested keeps its row with the reason in `not_evaluable`. Below two replicates
on a side the operator writes one summary row with `n`, `min_n` and `not_evaluable` (short_of) and no position rows.
The join with the control boundaries (the positions of boundary_classes / per_boundary) is `in_control_boundary` and
`control_boundary_id` (chrom:start-end, the feature_id of boundary_classes)."""
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from ._common import COORDS, evaluable_bins, identity, outputs, read_table, short_of, with_identity, write_table

# source: Welch 1947 t-test (scipy.stats.ttest_ind equal_var=False) needs two values per side for a variance; a forced minimum, the summary row prints n and min_n [A253]
MIN_REPLICATES = 2
POSITION_COLUMNS = ['chrom', 'start', 'end', 'reference_condition', 'condition', 'test', 'n_ref', 'n_cond', 'mean_ref',
                    'mean_cond', 'delta', 't', 'df', 'p', 'q', 'direction', 'in_control_boundary', 'control_boundary_id',
                    'not_evaluable']
SUMMARY_COLUMNS = ['reference_condition', 'condition', 'test', 'pair_by', 'q_threshold', 'bh_scope', 'n_samples_ref',
                   'n_samples_cond', 'n_positions', 'n_tested', 'n_not_tested', 'n_significant', 'n_stronger',
                   'n_weaker', 'n_tested_in_control_boundary', 'n_significant_in_control_boundary', 'n', 'min_n',
                   'not_evaluable', 'note']


def benjamini_hochberg(p):
    """BH q-values of the finite entries of p (NaN stays NaN): q_(i) = min over j >= i of p_(j) * m / j, at most 1."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if not m:
        return q
    order = np.argsort(p[ok], kind='stable')
    scaled = p[ok][order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    q[ok] = out
    return q


def welch(x, y):
    """Welch t-test of every row: x (m, n_ref) and y (m, n_cond) with NaN for a missing score. Returns arrays
    (n_x, n_y, mean_x, mean_y, t, df, p, reason) with NaN where fewer than two scores are on a side or neither side varies."""
    nx, ny = np.isfinite(x).sum(1), np.isfinite(y).sum(1)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)   # a row with fewer than two scores has no variance: NaN, and a reason
        mx, my = np.nanmean(x, 1), np.nanmean(y, 1)
        vx, vy = np.nanvar(x, 1, ddof=1), np.nanvar(y, 1, ddof=1)
        ax, ay = vx / nx, vy / ny
        se2 = ax + ay
        t = (my - mx) / np.sqrt(se2)
        df = se2 ** 2 / (ax ** 2 / (nx - 1) + ay ** 2 / (ny - 1))
    enough = (nx >= MIN_REPLICATES) & (ny >= MIN_REPLICATES)
    varies = se2 > 0
    good = enough & varies & np.isfinite(t) & np.isfinite(df)
    p = np.full(len(t), np.nan)
    p[good] = 2 * stats.t.sf(np.abs(t[good]), df[good])
    reason = np.where(~enough, 'fewer than 2 evaluable samples on a side', np.where(~varies, 'no variation in either condition', ''))
    t, df = np.where(good, t, np.nan), np.where(good, df, np.nan)
    return nx, ny, mx, my, t, df, p, reason


def paired(y, controls):
    """Paired t-test of every row: y (m, n_pairs) the treated scores, controls (m, n_pairs) the mean of each pair's control(s)
    (NaN when any of them is missing). Returns the same tuple as welch; n is the number of complete pairs."""
    d = y - controls
    n = np.isfinite(d).sum(1)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean_d, sd = np.nanmean(d, 1), np.nanstd(d, 1, ddof=1)
        t = mean_d / (sd / np.sqrt(n))
        df = (n - 1).astype(float)
        both = np.isfinite(d)
        mx = np.where(n > 0, np.nanmean(np.where(both, controls, np.nan), 1), np.nan)
        my = np.where(n > 0, np.nanmean(np.where(both, y, np.nan), 1), np.nan)
    enough = n >= MIN_REPLICATES
    varies = sd > 0
    good = enough & varies & np.isfinite(t)
    p = np.full(len(t), np.nan)
    p[good] = 2 * stats.t.sf(np.abs(t[good]), df[good])
    reason = np.where(~enough, 'fewer than 2 evaluable pairs', np.where(~varies, 'no variation in the pair differences', ''))
    return n, n, mx, my, np.where(good, t, np.nan), np.where(good, df, np.nan), p, reason


def one_to_one_pairs(pairs, condition_samples, reference_samples):
    """{treated sample: [its control samples among the reference samples]} when every sample of the condition has at least
    one and no control is shared by two treated samples; else None."""
    found = {}
    for sample in condition_samples:
        given = (pairs or {}).get(sample)
        given = [given] if isinstance(given, str) else list(given or [])
        found[sample] = [c for c in given if c in reference_samples]
        if not found[sample]:
            return None
    used = [c for controls in found.values() for c in controls]
    return found if len(used) == len(set(used)) else None


def run(ctx, inputs, params):
    window = int(params['window'])
    reference = params['reference_condition']
    threshold = float(params['fdr'])
    support = params.get('support_fraction')
    pairs = params.get('pairs') or {}
    pair_by = params.get('pair_by') or 'registry'
    column = f'log2_insulation_score_{window}'

    series, condition_of = {}, {}
    for obj in inputs['tracks']:
        frame = read_table(obj.path)[0]
        if column not in frame:
            raise ValueError(f"the insulation track of {obj.facts['sample']} has no window {window}")
        frame = frame.assign(chrom=frame.chrom.astype(str))
        ok = (evaluable_bins(ctx, obj, frame, window, support) if support is not None
              else np.isfinite(frame[column].to_numpy(float)))
        depth = np.where(ok, -frame[column].to_numpy(float), np.nan)
        sample = obj.facts['sample']
        series[sample] = pd.Series(depth, index=pd.MultiIndex.from_frame(frame[COORDS]))
        condition_of[sample] = obj.facts.get('condition')
    grid = pd.concat(series, axis=1).sort_index()
    ref_samples = [s for s in series if condition_of[s] == reference]
    others = list(dict.fromkeys(c for s, c in condition_of.items() if c != reference and c is not None))

    boundaries = set()
    for obj in inputs.get('values') or []:
        table = read_table(obj.path)[0]
        boundaries |= set(zip(table.chrom.astype(str), table.start.astype('int64'), table.end.astype('int64')))
    index = grid.index
    in_boundary = np.fromiter(((c, int(s), int(e)) in boundaries for c, s, e in index), bool, len(index))

    rows, summary = [], []
    for condition in others:
        cond_samples = [s for s in series if condition_of[s] == condition]
        design = one_to_one_pairs(pairs, cond_samples, ref_samples)
        form = 'paired_t' if design else 'welch_t'
        note = ''
        if pairs and not design:
            note = ('pairs were declared but not for every sample of this condition, or a control is shared by two samples: '
                    'the unpaired form is used')
        n_least = len(cond_samples) if design else min(len(ref_samples), len(cond_samples))
        base = dict(reference_condition=reference, condition=condition, test=form,
                    pair_by=pair_by if design else '', q_threshold=threshold, bh_scope='genome_wide',
                    n_samples_ref=len(ref_samples), n_samples_cond=len(cond_samples), note=note)
        short = short_of(n_least, MIN_REPLICATES, 'replicates per condition' if not design else 'pairs',
                         f'a per-position test of insulation between {reference} and {condition}')
        if short:
            summary.append({**base, **short, 'n_positions': 0})
            continue
        y = grid[cond_samples].to_numpy(float)
        if design:
            controls = np.column_stack([np.nanmean(grid[design[s]].to_numpy(float), 1)
                                        if len(design[s]) > 1 else grid[design[s][0]].to_numpy(float)
                                        for s in cond_samples])
            # a pair with a missing control score is not complete
            for k, s in enumerate(cond_samples):
                if len(design[s]) > 1:
                    controls[np.isnan(grid[design[s]].to_numpy(float)).any(1), k] = np.nan
            nx, ny, mx, my, t, df, p, reason = paired(y, controls)
        else:
            nx, ny, mx, my, t, df, p, reason = welch(grid[ref_samples].to_numpy(float), y)
        q = benjamini_hochberg(p)
        delta = my - mx
        # source: Benjamini & Hochberg 1995 (doi:10.1111/j.2517-6161.1995.tb02031.x) at the declared q_threshold, printed in the summary row [A271]
        significant = np.isfinite(q) & (q < threshold)
        direction = np.where(significant, np.where(delta > 0, 'stronger', 'weaker'), '')
        table = pd.DataFrame({
            'chrom': index.get_level_values(0), 'start': index.get_level_values(1), 'end': index.get_level_values(2),
            'reference_condition': reference, 'condition': condition, 'test': form, 'n_ref': nx, 'n_cond': ny,
            'mean_ref': mx, 'mean_cond': my, 'delta': delta, 't': t, 'df': df, 'p': p, 'q': q, 'direction': direction,
            'in_control_boundary': in_boundary,
            'control_boundary_id': [f'{c}:{int(s)}-{int(e)}' if b else '' for (c, s, e), b in zip(index, in_boundary)],
            'not_evaluable': reason})
        # a position with no score in any sample is not a position of this track at all
        table = table[(nx > 0) | (ny > 0)].reset_index(drop=True)
        rows.append(table[POSITION_COLUMNS])
        tested = np.isfinite(table.q.to_numpy(float))
        sig = tested & (table.q.to_numpy(float) < threshold)
        boundary = table.in_control_boundary.to_numpy(bool)
        summary.append({**base, 'n_positions': len(table), 'n_tested': int(tested.sum()),
                        'n_not_tested': int((~tested).sum()), 'n_significant': int(sig.sum()),
                        'n_stronger': int((sig & (table.delta.to_numpy(float) > 0)).sum()),
                        'n_weaker': int((sig & (table.delta.to_numpy(float) < 0)).sum()),
                        'n_tested_in_control_boundary': int((tested & boundary).sum()),
                        'n_significant_in_control_boundary': int((sig & boundary).sum())})

    seed = params.get('depth_seed')
    where = f'result/insulation_differential/window{window}/' + (f'depth_seed{seed}/' if seed is not None else '')
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    ident = identity({'depth_seed': seed}, window_bp=window)
    positions = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=POSITION_COLUMNS)
    summary = pd.DataFrame(summary).reindex(columns=SUMMARY_COLUMNS)
    meta = dict(window=window, reference_condition=reference, q_threshold=threshold, bh_scope='genome_wide',
                readings='insulation depth (-log2 insulation score), positive = a stronger boundary; one t-test per bin, '
                         'Benjamini-Hochberg over all tested bins of the comparison')
    files = {'positions': write_table(ctx, where + 'positions.parquet', with_identity(positions, ident), meta, tsv=True),
             'summary': write_table(ctx, where + 'summary.parquet', with_identity(summary, ident), meta, tsv=True)}
    return outputs(files, facts={'positions': meta, 'summary': meta},
                   stats=dict(n_conditions=len(others), n_tested=int(summary.n_tested.fillna(0).sum())))
