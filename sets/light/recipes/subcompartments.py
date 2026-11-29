"""subcompartment_states: Gaussian HMM classes of balanced trans contact profiles (Rao et al. 2014 Extended
Experimental Procedures V.a.2-4), carried over from the core set's trans_gaussian_hmm and subcompartment_mapping
operators at tag compile-final-20261126 (engine dependencies removed, the numerics unchanged). Runs in the
hmmlearn-0.2.2 image (hmmlearn 0.2.2, numpy 2.2.6, scipy 1.15.2, scikit-learn 1.7.2, cooler 0.10.4).

Inputs: map (cooler URI); e1 (optional: the sample's compartment_eigenvector table, for the A/B side and the label
order); reference (optional: a BED of a labelled partition, name in column 4, to name the classes by overlap).

Fits (row_scope):
- odd_even (default, Rao V.a.2): rows = odd autosomes with even-autosome columns, and the reverse; each fit is one HMM.
  The odd and even classes are paired one to one by their preferred trans contacts (mean odd-row z-scored log contact
  between an odd class and the even-class columns, scipy linear_sum_assignment maximizing the sum); row_max /
  column_max say whether each assigned pair is also each side's best.
- single_chromosome (Rao V.a.4): rows = focal_chromosome, columns = the other chosen autosomes; one fit.
Transform (as the gap-fill reference build_matrix.py): both missing-fraction masks on the original rectangle (a row or
column with more than missing_cutoff of its entries zero or undefined is dropped), remaining zeros floored at
floor_fraction x the smallest retained positive value, natural log, population z-score of each row, constant rows
dropped. One HMM sequence per chromosome in genomic order (adjacent retained bins are consecutive observations).
Model: hmmlearn GaussianHMM, diagonal covariance, n_iter 1000, tol 0.01, one fit per seed; the greatest final log
likelihood wins (lowest seed on ties). sweep: one fit (lowest seed) at each other k of sweep_states, for AIC and BIC.
Labels: C1..Ck (odd_even, one label per matched pair) or S1..Sk (single fit), ordered by decreasing mean E1 when an E1
table is given, else by hmmlearn index.
Side: a class is A when its mean E1 and the Spearman rho of E1 with its membership are both positive, B when both are
negative, blank otherwise (library rule; Rao 2014's main text groups the classes by their correlation with A and B).
Name (only with a reference partition): the reference name with the greatest Jaccard overlap of bases, with the
runner-up; no threshold."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import numpy as np
import pandas as pd

from _hic import Timer, _bare, read_job, require_genome_balance, select_chroms, write_result

MATCH_STATISTIC = 'mean_zscored_log_contact'
MATCH_COLUMNS = ['odd_state', 'even_state', MATCH_STATISTIC, 'assigned', 'joint_class', 'row_max', 'column_max',
                 'row_margin', 'column_margin', 'status']
CRITERIA = ('bic', 'aic')


def _reached_tolerance(monitor):
    """The last log-likelihood gain fell below tol (hmmlearn ConvergenceMonitor without its iteration-cap clause)."""
    history = list(monitor.history)
    return len(history) == 2 and history[1] - history[0] < monitor.tol


def _num(chrom):
    return int(_bare(chrom))


def fit_axes(p, clr):
    """[(fit name, row chromosomes, column chromosomes)] in feature order."""
    chroms = select_chroms(clr, p['chroms'])
    if any(not _bare(c).isdigit() for c in chroms):
        raise ValueError(f'subcompartment fits use numbered autosomes (the Rao row scopes); got {chroms}')
    chroms = sorted(chroms, key=_num)
    if p['row_scope'] == 'single_chromosome':
        focal = p.get('focal_chromosome')
        if not focal:
            raise ValueError('row_scope single_chromosome needs a focal_chromosome')
        match = [c for c in chroms if _bare(c) == _bare(focal)]
        if not match:
            raise ValueError(f'focal_chromosome {focal} is not among the chosen autosomes {chroms}')
        columns = [c for c in chroms if c != match[0]]
        if not columns:
            raise ValueError('single_chromosome needs at least one other autosome for trans contacts')
        return [('focal', match, columns)]
    if p['row_scope'] != 'odd_even':
        raise ValueError(f"row_scope is odd_even or single_chromosome, got {p['row_scope']!r}")
    odd = [c for c in chroms if _num(c) % 2 == 1]
    even = [c for c in chroms if _num(c) % 2 == 0]
    if not odd or not even:
        raise ValueError(f'odd_even needs odd and even autosomes; chosen {chroms}')
    return [('odd', odd, even), ('even', even, odd)]


def contact_matrix(clr, rows, columns, weight):
    """One float32 rectangle (rows x columns chromosomes) of balanced contacts, and the row bins."""
    bins = clr.bins()
    row_bins = {c: bins.fetch(c)[['chrom', 'start', 'end']] for c in rows}
    row_offsets = np.cumsum([0, *(len(t) for t in row_bins.values())])
    col_offsets = np.cumsum([0, *(clr.extent(c)[1] - clr.extent(c)[0] for c in columns)])
    raw = np.empty((row_offsets[-1], col_offsets[-1]), dtype=np.float32)
    selector = clr.matrix(balance=weight, divisive_weights=False)
    for i, r in enumerate(rows):
        for j, c in enumerate(columns):
            raw[row_offsets[i]:row_offsets[i + 1], col_offsets[j]:col_offsets[j + 1]] = selector.fetch(r, c)
    return raw, pd.concat(row_bins.values(), ignore_index=True)


def preprocess(raw, missing_cutoff, floor_fraction, ddof):
    """Mask both axes on the original rectangle, then log and z-score rows (gap-fill build_matrix.py)."""
    positive = np.isfinite(raw) & (raw > 0)
    rows = positive.mean(axis=1) >= 1 - missing_cutoff
    columns = positive.mean(axis=0) >= 1 - missing_cutoff
    if not rows.any() or not columns.any():
        raise ValueError(f'the missing-contact cutoff ({missing_cutoff}) left {int(rows.sum())} of {len(rows)} rows and '
                         f'{int(columns.sum())} of {len(columns)} columns: nothing to fit (a sparser map needs a larger '
                         'bin size or a looser missing_cutoff)')
    values = raw[np.ix_(rows, columns)]
    positive = positive[np.ix_(rows, columns)]
    floor = np.min(values, where=positive, initial=np.inf) * floor_fraction
    if not np.isfinite(floor):
        raise ValueError('the retained contacts contain no finite positive value: nothing to fit')
    values[~positive] = floor
    np.log(values, out=values)
    del positive
    nonconstant = np.empty(len(values), dtype=bool)
    for start in range(0, len(values), 256):
        span = slice(start, start + 256)
        nonconstant[span] = np.ptp(values[span], axis=1) > 0
    scaled = np.empty((nonconstant.sum(), values.shape[1]), dtype=np.float64)
    offset = 0
    for start in range(0, len(values), 256):
        span = slice(start, start + 256)
        batch = values[span][nonconstant[span]].astype(np.float64)
        centered = batch - batch.mean(axis=1, keepdims=True)
        scaled[offset:offset + len(batch)] = centered / batch.std(axis=1, keepdims=True, ddof=ddof)
        offset += len(batch)
    n_missing = len(rows) - int(rows.sum())
    n_other = len(nonconstant) - int(nonconstant.sum())
    rows[np.flatnonzero(rows)] = nonconstant
    return scaled, rows, columns, {'n_bins_chosen': len(rows), 'n_bins_missing': n_missing,
                                   'n_bins_other_mask': n_other, 'n_bins_retained': len(scaled),
                                   'fraction_retained': len(scaled) / len(rows)}


def _fit_model(task, *, observations, lengths, settings, gaussian_hmm, primary):
    k, seed = task
    model = gaussian_hmm(n_components=k, random_state=seed, **settings)
    model.fit(observations, lengths)
    score = float(model.score(observations, lengths))
    if not np.isfinite(score):
        raise ValueError(f'HMM k={k}, seed={seed} gave a non-finite log likelihood')
    n_rows, n_features = observations.shape
    count = (k - 1) + k * (k - 1) + 2 * k * n_features
    monitor = model.monitor_
    converged = _reached_tolerance(monitor)      # hmmlearn 0.2.2's monitor_.converged also counts the iteration cap
    fit = {'k': k, 'seed': seed, 'log_likelihood': score, 'aic': 2 * count - 2 * score,
           'bic': np.log(n_rows) * count - 2 * score, 'converged': converged, 'iterations': monitor.iter,
           'hit_iteration_cap': not converged and monitor.iter >= monitor.n_iter}
    return fit, model.predict(observations, lengths) if k == primary else None


def _init_fit_worker(fit):
    global _worker_fit     # fork shares the observations copy-on-write; only (k, seed) travels through the queue
    _worker_fit = fit


def _fit_in_worker(task):
    return _worker_fit(task)


def fit_models(observations, lengths, p, nproc=1):
    primary = int(p['n_states'])
    seeds = sorted(set(int(s) for s in p['seeds']))
    if not seeds:
        raise ValueError('give at least one HMM seed')
    settings = {'covariance_type': p['covariance_type'], 'n_iter': int(p['n_iter']), 'tol': float(p['tol'])}
    sweep = [int(k) for k in p['sweep_states'] if int(k) != primary] if p['sweep'] else []
    n_rows = len(observations)
    if n_rows < primary:
        raise ValueError(f'{primary} bins needed for a {primary}-state HMM, {n_rows} left after the missing-contact cutoff')
    sweep = [k for k in sweep if k <= n_rows]
    from hmmlearn.hmm import GaussianHMM
    from threadpoolctl import threadpool_limits
    tasks = [(primary, s) for s in seeds] + [(k, seeds[0]) for k in sweep]
    fit_one = partial(_fit_model, observations=observations, lengths=lengths, settings=settings,
                      gaussian_hmm=GaussianHMM, primary=primary)
    workers = min(nproc, len(tasks))
    with threadpool_limits(limits=1):
        if workers <= 1:
            results = [fit_one(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('fork'),
                                     initializer=_init_fit_worker, initargs=(fit_one,)) as pool:
                order = sorted(range(len(tasks)), key=lambda i: tasks[i][0], reverse=True)   # larger models first
                pending = {i: pool.submit(_fit_in_worker, tasks[i]) for i in order}
                results = [pending[i].result() for i in range(len(tasks))]
    best, predictions = max(results[:len(seeds)], key=lambda r: r[0]['log_likelihood'])
    fits = [f for f, _ in results]
    for f in fits:
        f['selected'] = f is best
        f['reported'] = f['selected'] or f['k'] != primary     # the one fit standing for its k when k are compared
    table = pd.DataFrame(fits)
    restarts = table.groupby('k', sort=False)['converged']
    table['n_seeds'] = restarts.transform('size')
    table['n_seeds_converged'] = restarts.transform('sum')
    return predictions, table


def model_choice(fits, k_imposed):
    """Per fit and criterion: the k with the lowest value over the reported fits, and whether that is an edge of the
    range tried (still falling there: not a choice of k)."""
    rows = []
    for fit, part in fits.groupby('fit', sort=False):
        part = part.loc[part['reported']].sort_values('k')
        k_lo, k_hi = int(part['k'].min()), int(part['k'].max())
        for criterion in CRITERIA:
            k_min = int(part.loc[part[criterion].idxmin(), 'k'])
            if k_lo == k_hi:
                status, edge = 'no_sweep', False
            else:
                edge = k_min in (k_lo, k_hi)
                status = ('still_falling_at_k_hi' if k_min == k_hi else
                          'still_falling_at_k_lo' if k_min == k_lo else 'interior_minimum')
            rows.append({'fit': fit, 'criterion': criterion, 'k_min': k_min, 'k_lo': k_lo, 'k_hi': k_hi,
                         'k_imposed': k_imposed, 'at_range_edge': edge, 'status': status})
    return pd.DataFrame(rows)


def read_e1(path):
    if not path:
        return None
    t = pd.read_csv(path, sep='\t')
    if 'E1' not in t:
        raise ValueError(f'the e1 table {path} has no E1 column (give compartment_eigenvector output)')
    t['key'] = t.chrom.astype(str).map(_bare)
    return t.set_index(['key', 'start', 'end'])['E1']


def aligned_e1(bins, e1):
    if e1 is None:
        return np.full(len(bins), np.nan)
    index = pd.MultiIndex.from_arrays([bins.chrom.astype(str).map(_bare), bins.start, bins.end])
    if len(index) and not index.isin(e1.index).any():
        raise ValueError(f'no E1 bin matched the map bins (map {sorted(set(bins.chrom.astype(str)))[:5]}, E1 '
                         f'{sorted(set(i[0] for i in e1.index))[:5]}): check assembly and bin size')
    return e1[~e1.index.duplicated()].reindex(index).to_numpy(float)


def state_means(predicted, values, k):
    return pd.Series(values).groupby(predicted).mean().reindex(range(k))


def label_order(means):
    return means.sort_values(ascending=False, kind='stable', na_position='last').index


def label_states(bins, predicted, k, e1=None, labels=None, order_basis=None):
    assignments = pd.Series(predicted, index=bins.index)
    counts = assignments.value_counts().reindex(range(k), fill_value=0)
    means = state_means(predicted, aligned_e1(bins, e1), k)
    if labels is None:
        order = label_order(means)
        labels = {i: f'S{r}' for r, i in enumerate(order, start=1)}
        order_basis = 'mean E1' if means.notna().any() else 'hmmlearn index'
    else:
        order = sorted(labels, key=lambda i: int(labels[i][1:]))
    summary = pd.DataFrame({'class': [labels[i] for i in order], 'hmm_index': list(order),
                            'n_bins': counts.loc[order].to_numpy(), 'mean_e1': means.loc[order].to_numpy(),
                            'label_order': order_basis})
    return bins.assign(**{'class': assignments.map(labels), 'hmm_index': predicted}), summary


def contact_preferences(observations, odd_states, even_features, k):
    """Mean odd-fit z-score between classes, one observation row at a time."""
    groups = [np.flatnonzero(even_features == s) for s in range(k)]
    sums = np.zeros((k, k))
    for row, odd in zip(observations, odd_states):
        for even, cols in enumerate(groups):
            sums[odd, even] += row[cols].sum()
    counts = np.outer(np.bincount(odd_states, minlength=k), [len(g) for g in groups])
    return np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)


def match_preferences(scores):
    from scipy.optimize import linear_sum_assignment
    finite = np.isfinite(scores)
    # empty classes give no estimate: prefer the most measured pairs before the greatest summed mean contact
    missing_cost = -(2 * len(scores) + 1) * max(1, np.abs(scores[finite]).max(initial=0))
    odd, even = linear_sum_assignment(np.where(finite, scores, missing_cost), maximize=True)
    pairs = dict(zip(odd, even))
    rows = []
    for i, j in np.ndindex(scores.shape):
        value = scores[i, j]
        assigned = pairs[i] == j
        row, column = scores[i, :], scores[:, j]
        row_max = bool(finite[i, j] and value == np.nanmax(row))
        column_max = bool(finite[i, j] and value == np.nanmax(column))
        status, row_margin, column_margin = '', np.nan, np.nan
        if assigned:
            if finite[i, j]:
                ra, ca = np.delete(row, j), np.delete(column, i)
                if np.isfinite(ra).any():
                    row_margin = value - np.nanmax(ra)
                if np.isfinite(ca).any():
                    column_margin = value - np.nanmax(ca)
                status = 'agree' if row_max and column_max else 'disagree'
            else:
                status = 'unavailable'
        rows.append((i, j, value, assigned, '', row_max, column_max, row_margin, column_margin, status))
    return pairs, pd.DataFrame(rows, columns=MATCH_COLUMNS)


def joint_labels(bins, predictions, pairs, e1, k):
    odd, even = predictions
    even_to_odd = np.empty(k, dtype=int)
    for o, e in pairs.items():
        even_to_odd[e] = o
    means = state_means(np.concatenate([odd, even_to_odd[even]]),
                        np.concatenate([aligned_e1(t, e1) for t in bins]), k)
    odd_labels = {s: f'C{r}' for r, s in enumerate(label_order(means), start=1)}
    even_labels = {s: odd_labels[even_to_odd[s]] for s in range(k)}
    basis = 'joint mean E1' if means.notna().any() else 'odd hmmlearn index'
    return (odd_labels, even_labels), basis


def merge_segments(bins):
    """Adjacent bins of one class on one chromosome (and fit) merged into intervals."""
    keys = ['chrom', 'class', 'fit']
    starts = bins[keys].ne(bins[keys].shift()).any(axis=1) | bins['start'].ne(bins['end'].shift())
    g = bins.groupby(starts.cumsum(), sort=False, observed=True)
    return g.agg(chrom=('chrom', 'first'), start=('start', 'first'), end=('end', 'last'), **{'class': ('class', 'first')},
                 fit=('fit', 'first'), n_bins=('start', 'size')).reset_index(drop=True)


def chromosome_retention(fit, bins, kept):
    chosen = bins.groupby('chrom', sort=False, observed=True).size()
    kept_n = bins.loc[kept].groupby('chrom', sort=False, observed=True).size()
    return [{'fit': fit, 'chrom': str(c), 'n_bins_chosen': int(n), 'n_bins_retained': int(kept_n.get(c, 0)),
             'fraction_retained': int(kept_n.get(c, 0)) / int(n)} for c, n in chosen.items() if n]


# ---- side and name of each class (subcompartment_mapping) ----

def sides(bins, values, has_e1):
    from scipy import stats
    finite = np.isfinite(values)
    rows = []
    for label, part in bins.groupby('class', sort=True):
        member = (bins['class'] == label).to_numpy()
        n_e1 = int((member & finite).sum())
        mean = float(values[member & finite].mean()) if n_e1 else np.nan
        rho = np.nan
        if n_e1 >= 2 and finite.sum() > n_e1:
            rho = float(stats.spearmanr(member[finite].astype(float), values[finite])[0])
        if not has_e1:
            side, status = '', 'no_e1'
        elif not n_e1:
            side, status = '', 'class_has_no_e1'
        elif not np.isfinite(rho):
            side, status = '', 'correlation_undefined'
        elif mean > 0 and rho > 0:
            side, status = 'A', 'agree'
        elif mean < 0 and rho < 0:
            side, status = 'B', 'agree'
        else:
            side, status = '', 'disagree'
        rows.append({'class': label, 'n_bins': int(member.sum()), 'n_bases': int((part.end - part.start).sum()),
                     'mean_e1': mean, 'e1_correlation': rho, 'n_bins_with_e1': n_e1, 'side': side,
                     'side_status': status})
    return pd.DataFrame(rows)


def _union(starts, ends):
    order = np.argsort(starts, kind='stable')
    starts, ends = np.asarray(starts)[order], np.asarray(ends)[order]
    ms, me = [], []
    for s, e in zip(starts, ends):
        if me and s <= me[-1]:
            me[-1] = max(me[-1], e)
        else:
            ms.append(s)
            me.append(e)
    ms, me = np.array(ms, dtype=np.int64), np.array(me, dtype=np.int64)
    before = np.concatenate([[0], np.cumsum(me - ms)])[:-1] if len(ms) else np.array([], dtype=np.int64)
    return ms, me, before


def _covered_below(cover, x):
    starts, ends, before = cover
    if not len(starts):
        return np.zeros(len(x), dtype=np.int64)
    j = np.searchsorted(starts, x, side='right') - 1
    inside = np.clip(np.asarray(x) - starts[np.maximum(j, 0)], 0, (ends - starts)[np.maximum(j, 0)])
    return np.where(j >= 0, before[np.maximum(j, 0)] + inside, 0)


def read_reference(path):
    t = pd.read_csv(path, sep='\t', header=None, comment='#')
    if t.shape[1] < 4:
        raise ValueError(f'the reference partition {path} needs a name in column 4 (BED4+)')
    t = t.iloc[:, :4]
    t.columns = ['chrom', 'start', 'end', 'name']
    if not str(t.start.iloc[0]).lstrip('-').isdigit():      # a header line
        t = t.iloc[1:]
    t = t.dropna(subset=['name']).astype({'start': np.int64, 'end': np.int64})
    t['name'] = t['name'].astype(str)
    return t[t['name'].ne('NA')]


def names(bins, reference):
    classes = sorted(bins['class'].unique())
    if reference is None:
        return pd.DataFrame({'class': classes, 'name': '', 'jaccard': np.nan, 'overlap_bp': np.nan, 'runner_up': '',
                             'runner_up_jaccard': np.nan, 'name_status': 'no_reference'})
    keys = bins.chrom.astype(str).map(_bare).to_numpy()
    ref_keys = reference.chrom.astype(str).map(_bare)
    if not set(ref_keys) & set(keys):
        raise ValueError('the reference partition shares no chromosome with the classes: check the assembly')
    covers = {n: {c: _union(g.start.to_numpy(), g.end.to_numpy()) for c, g in part.assign(key=ref_keys).groupby('key')}
              for n, part in reference.groupby('name', sort=True)}
    shared = pd.DataFrame(0, index=bins.index, columns=list(covers))
    for n, per_chrom in covers.items():
        for c, cover in per_chrom.items():
            rows = np.flatnonzero(keys == c)
            if rows.size:
                s, e = bins.start.to_numpy()[rows], bins.end.to_numpy()[rows]
                shared.iloc[rows, shared.columns.get_loc(n)] = _covered_below(cover, e) - _covered_below(cover, s)
    width = (bins.end - bins.start).to_numpy()
    in_universe = shared.sum(axis=0)
    rows = []
    for label in classes:
        member = (bins['class'] == label).to_numpy()
        size = int(width[member].sum())
        overlap = shared[member].sum(axis=0)
        score = (overlap / (size + in_universe - overlap).where(lambda u: u > 0)).fillna(0.0)
        order = sorted(score.index, key=lambda n: (-score[n], n))
        best = order[0] if order else ''
        second = order[1] if len(order) > 1 else ''
        named = bool(order) and score[best] > 0
        rows.append({'class': label, 'name': best if named else '', 'jaccard': float(score[best]) if order else np.nan,
                     'overlap_bp': int(overlap[best]) if order else np.nan,
                     'runner_up': second if second and score[second] > 0 else '',
                     'runner_up_jaccard': float(score[second]) if second else np.nan,
                     'name_status': 'named' if named else 'no_overlap'})
    table = pd.DataFrame(rows)
    taken = table.loc[table.name_status.eq('named')].groupby('name')['class'].transform('size')
    table.loc[taken[taken > 1].index, 'name_status'] = 'shared_name'
    return table


def main():
    import cooler
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    weight = p['weight']
    if weight not in clr.bins().columns:
        raise ValueError(f'balance column {weight!r} is not in the map (bin columns {list(clr.bins().columns)}); a map '
                         'converted from .hic carries juicer_gw_kr_mult (Rao 2014 GW_KR)')
    require_genome_balance(clr, weight, 'the subcompartment fit (trans contact profiles)')
    axes = fit_axes(p, clr)
    e1 = read_e1(job['inputs'].get('e1'))
    k = int(p['n_states'])
    paired = len(axes) == 2
    nproc = max(1, int(job.get('nproc', 1)))
    fit_bins, predictions, fit_tables, retention = [], [], [], []
    for fit, rows, columns in axes:
        raw, bins = contact_matrix(clr, rows, columns, weight)
        obs, kept, features, denominators = preprocess(raw, float(p['missing_cutoff']), float(p['floor_fraction']),
                                                       int(p['zscore_ddof']))
        del raw
        retention += chromosome_retention(fit, bins, kept)
        bins = bins.loc[kept].reset_index(drop=True)
        lengths = bins.groupby('chrom', sort=False, observed=True).size().tolist()
        states, fits = fit_models(obs, lengths, p, nproc)
        fit_bins.append(bins)
        predictions.append(states)
        fit_tables.append(fits.assign(fit=fit, **denominators))
        if fit == 'odd':
            odd_obs, odd_features = obs, features
        del obs
    labels, basis = (None,) * len(axes), None
    if paired:
        # the even rows share the odd fit's feature coordinates; constant even rows (not retained) are left out
        even_features = np.full(kept.size, -1, dtype=int)
        even_features[kept] = predictions[1]
        scores = contact_preferences(odd_obs, predictions[0], even_features[odd_features], k)
        del odd_obs
        pairs, matching = match_preferences(scores)
        labels, basis = joint_labels(fit_bins, predictions, pairs, e1, k)
        sel = matching['assigned']
        matching.loc[sel, 'joint_class'] = matching.loc[sel, 'odd_state'].map(labels[0])
    else:
        matching = pd.DataFrame([{'assigned': False, 'status': 'not_applicable'}], columns=MATCH_COLUMNS)
    all_bins, all_states = [], []
    for (fit, _, _), bins, states, fit_labels in zip(axes, fit_bins, predictions, labels):
        b, s = label_states(bins, states, k, e1, fit_labels, basis)
        all_bins.append(b.assign(fit=fit))
        all_states.append(s.assign(fit=fit, k=k))
    bins = pd.concat(all_bins, ignore_index=True)
    states = pd.concat(all_states, ignore_index=True)
    fits = pd.concat(fit_tables, ignore_index=True)
    choice = model_choice(fits, k)
    e1_values = aligned_e1(bins, e1)
    bins['E1'] = e1_values
    reference = read_reference(job['inputs']['reference']) if job['inputs'].get('reference') else None
    classes = sides(bins, e1_values, e1 is not None).merge(names(bins, reference), on='class', how='left')
    segments = merge_segments(bins)
    if reference is not None:
        named = classes.set_index('class')['name']
        segments['reference_name'] = segments['class'].map(named)
    for name, table in [('bins', bins[['chrom', 'start', 'end', 'class', 'fit', 'hmm_index', 'E1']]), ('states', states),
                        ('fits', fits), ('matching', matching), ('model_choice', choice), ('classes', classes),
                        ('segments', segments), ('retention', pd.DataFrame(retention))]:
        table.to_csv(out / f'{name}.tsv', sep='\t', index=False, float_format='%.10g')
    selected = fits[fits.selected]
    bic = choice[choice.criterion == 'bic']
    summary = {'n_states': k, 'bins_classified': len(bins),
               'classes_on_A': int(classes.side.eq('A').sum()), 'classes_on_B': int(classes.side.eq('B').sum()),
               'mutual_best_pairs': int(matching.status.eq('agree').sum()) if paired else None,
               'classes_without_mutual_best': int(k - matching.status.eq('agree').sum()) if paired else None,
               'fraction_retained': float(selected.n_bins_retained.sum() / selected.n_bins_chosen.sum()),
               'all_selected_converged': bool(selected.converged.all()),
               'bic_k_min': ','.join(f'{r.fit}:{r.k_min}' for r in bic.itertuples()),
               'bic_status': ','.join(f'{r.fit}:{r.status}' for r in bic.itertuples())}
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.10g')
    low = [r for r in retention if r['fraction_retained'] < 0.5]
    left_out = sorted(set(int(x) for x in p['sweep_states']) - set(fits.k.astype(int))) if p['sweep'] else []
    facts = {'weight': weight, 'fits': [a[0] for a in axes], 'rows': {a[0]: a[1] for a in axes},
             'label_order': basis or (states.label_order.iloc[0] if len(states) else None),
             'selected': selected[['fit', 'seed', 'log_likelihood', 'converged', 'iterations', 'n_bins_retained',
                                   'fraction_retained']].to_dict('records'),
             'chromosomes_below_half_retained': [f"{r['fit']}:{r['chrom']} {r['fraction_retained']:.2f}" for r in low],
             'sweep_state_counts_left_out': left_out, 'e1_given': e1 is not None, 'reference_given': reference is not None,
             'seconds': timer.seconds(),
             'tool': 'hmmlearn 0.2.2 GaussianHMM (diag), scipy linear_sum_assignment, cooler '
                     f'{cooler.__version__}; transform as the gap-fill reference build_matrix.py'}
    notes = []
    if not selected.converged.all():
        notes.append('the selected fit did not reach tol within n_iter for: '
                     + ', '.join(selected.loc[~selected.converged, 'fit']))
    if paired and summary['mutual_best_pairs'] < k:
        notes.append(f'{k - summary["mutual_best_pairs"]} of {k} odd-even class pairs are assigned without being each '
                     "side's best partner (matching.tsv row_max / column_max); those joint classes are less certain")
    if low:
        notes.append(f'{len(low)} chromosomes keep under half their bins after the missing-contact cutoff (sparse trans '
                     'rows; their bins have no class): ' + ', '.join(facts['chromosomes_below_half_retained']))
    for r in bic.itertuples():
        if r.status != 'interior_minimum' and r.status != 'no_sweep':
            notes.append(f'BIC of the {r.fit} fit is lowest at the edge of the k tried ({r.status}, k={r.k_min}): the '
                         f'criterion picks no k inside {r.k_lo}-{r.k_hi}; k={k} is the requested count')
    if e1 is None:
        notes.append('no E1 table given: classes are labelled in hmmlearn order and have no A/B side (give '
                     'e1=<compartment_eigenvector result>)')
    write_result(job, tables={n: out / f'{n}.tsv' for n in ('summary', 'bins', 'classes', 'segments', 'states', 'fits',
                                                             'matching', 'model_choice', 'retention')},
                 facts=facts, notes=notes)


if __name__ == '__main__':
    main()
