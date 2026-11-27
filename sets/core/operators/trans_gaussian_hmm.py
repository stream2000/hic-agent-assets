"""Cluster trans contact profiles with the gap-fill reference's GaussianHMM recipe."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
import sys
from urllib.parse import quote

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _chromnames  # noqa: E402  (the set's one spelling rule)
from _limits import DataUnavailable  # noqa: E402  (a limit of the data, said apart from an error)


MATCH_STATISTIC = "mean_zscored_log_contact"
MATCH_COLUMNS = [
    "odd_state", "even_state", MATCH_STATISTIC, "assigned", "joint_class",
    "row_max", "column_max", "row_margin", "column_margin", "status",
]



def _reached_tolerance(monitor):
    """The last log-likelihood gain fell below tol (hmmlearn ConvergenceMonitor, without its iteration-cap clause)."""
    history = list(monitor.history)
    return len(history) == 2 and history[1] - history[0] < monitor.tol

chrom_key = _chromnames.key


def resolve_chroms(names, available):
    lookup = {chrom_key(chrom): chrom for chrom in available}
    missing = [name for name in names if chrom_key(name) not in lookup]
    if missing:
        raise ValueError(f"Chromosomes absent from the matrix: {', '.join(missing)}")
    return list(dict.fromkeys(lookup[chrom_key(name)] for name in names))


def fit_axes(params, available):
    """Return (fit name, row chromosomes, column chromosomes) in feature order."""
    rows = params.get("row_chroms")
    columns = params.get("column_chroms")
    if rows or columns:
        if not rows or not columns:
            raise ValueError("Give both row_chroms and column_chroms for a custom fit")
        return [("custom", resolve_chroms(rows, available), resolve_chroms(columns, available))]
    chroms = params["chroms"] or [chrom for chrom in available if chrom_key(chrom).isdigit()]
    chroms = resolve_chroms(chroms, available)
    if any(not chrom_key(chrom).isdigit() for chrom in chroms):
        raise ValueError("Choose numbered autosomes for the Rao row scopes")
    chroms.sort(key=lambda chrom: int(chrom_key(chrom)))
    if params["row_scope"] == "single_chromosome":
        focal = params["focal_chromosome"]
        if not focal:
            raise ValueError("Give focal_chromosome for row_scope=single_chromosome")
        focal = resolve_chroms([focal], available)[0]
        if focal not in chroms:
            raise ValueError(f"focal_chromosome {focal} must be in the selected autosomes")
        return [("focal", [focal], [chrom for chrom in chroms if chrom != focal])]
    if params["row_scope"] != "odd_even":
        raise ValueError(f"Unknown row_scope {params['row_scope']}")
    odd = [chrom for chrom in chroms if int(chrom_key(chrom)) % 2 == 1]
    even = [chrom for chrom in chroms if int(chrom_key(chrom)) % 2 == 0]
    return [("odd", odd, even), ("even", even, odd)]


def contact_matrix(cooler, rows, columns, weight):
    """Read one float32 rectangle in chromosome and bin order."""
    if not rows or not columns or set(rows) & set(columns):
        raise ValueError("A trans fit needs nonempty, disjoint row and column chromosome sets")
    bins = cooler.bins()
    row_bins = {chrom: bins.fetch(chrom)[["chrom", "start", "end"]] for chrom in rows}
    row_offsets = np.cumsum([0, *(len(table) for table in row_bins.values())])
    col_offsets = np.cumsum([0, *(cooler.extent(chrom)[1] - cooler.extent(chrom)[0] for chrom in columns)])
    raw = np.empty((row_offsets[-1], col_offsets[-1]), dtype=np.float32)
    selector = cooler.matrix(balance=weight, divisive_weights=False)
    for i, row in enumerate(rows):
        for j, col in enumerate(columns):
            raw[row_offsets[i]:row_offsets[i + 1], col_offsets[j]:col_offsets[j + 1]] = selector.fetch(row, col)
    return raw, pd.concat(row_bins.values(), ignore_index=True)


def preprocess(raw, missing_cutoff, floor_fraction, ddof):
    """Mask both axes on the original rectangle, then log and standardize rows."""
    positive = np.isfinite(raw) & (raw > 0)
    rows = positive.mean(axis=1) >= 1 - missing_cutoff
    columns = positive.mean(axis=0) >= 1 - missing_cutoff
    if not rows.any() or not columns.any():
        raise DataUnavailable(f"The missing-contact cutoff ({missing_cutoff}) left {int(rows.sum())} of {len(rows)} rows and "
                              f"{int(columns.sum())} of {len(columns)} columns: nothing to fit")
    values = raw[np.ix_(rows, columns)]
    positive = positive[np.ix_(rows, columns)]
    floor = np.min(values, where=positive, initial=np.inf) * floor_fraction
    if not np.isfinite(floor):
        raise DataUnavailable("The retained contacts contain no finite positive value: nothing to fit")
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
    n_bins_missing = len(rows) - int(rows.sum())
    n_bins_other_mask = len(nonconstant) - int(nonconstant.sum())
    rows[np.flatnonzero(rows)] = nonconstant
    return scaled, rows, columns, {
        "n_bins_chosen": len(rows),
        "n_bins_missing": n_bins_missing,
        "n_bins_other_mask": n_bins_other_mask,
        "n_bins_retained": len(scaled),
        "fraction_retained": len(scaled) / len(rows),
    }


def _fit_model(task, *, observations, lengths, settings, gaussian_hmm, primary):
    k, seed = task
    model = gaussian_hmm(n_components=k, random_state=seed, **settings)
    model.fit(observations, lengths)
    score = float(model.score(observations, lengths))
    if not np.isfinite(score):
        raise ValueError(f"HMM k={k}, seed={seed} gave a non-finite log likelihood")
    n_rows, n_features = observations.shape
    count = (k - 1) + k * (k - 1) + 2 * k * n_features
    monitor = model.monitor_
    # hmmlearn 0.2.2's monitor_.converged also counts reaching the iteration cap.
    converged = _reached_tolerance(monitor)
    fit = {
        "k": k, "seed": seed, "log_likelihood": score,
        "aic": 2 * count - 2 * score, "bic": np.log(n_rows) * count - 2 * score,
        "converged": converged, "iterations": monitor.iter,
        "hit_iteration_cap": not converged and monitor.iter >= monitor.n_iter,
    }
    return fit, model.predict(observations, lengths) if k == primary else None


def _init_fit_worker(fit):
    # Fork shares the dense observations via copy-on-write. Only (k, seed) travels through the queue.
    global _worker_fit
    _worker_fit = fit


def _fit_in_worker(task):
    return _worker_fit(task)


def fit_models(observations, lengths, params, nproc=1):
    primary = params["n_states"]
    seeds = sorted(set(params["seeds"]))
    if not seeds:
        raise ValueError("Give at least one HMM seed")
    settings = {
        "covariance_type": params["covariance_type"],
        "n_iter": params["n_iter"],
        "tol": params["tol"],
    }
    sweep = [k for k in params["sweep_states"] if k != primary] if params["sweep"] else []
    n_rows = len(observations)
    # a k-state fit starts from k distinct observations: fewer rows than states has no fit (said in words, as a limit of the data).
    # The requested k is the result, so too few rows for it is the limit. A sweep count above the rows is an optional extra: it is
    # left out (run() says which), it does not take the requested fit down with it.
    if n_rows < primary:
        raise DataUnavailable(f"{primary} bins needed for a {primary}-state HMM, {n_rows} given (after the missing-contact cutoff)")
    sweep = [k for k in sweep if k <= n_rows]
    from hmmlearn.hmm import GaussianHMM
    from threadpoolctl import threadpool_limits

    tasks = [(primary, seed) for seed in seeds] + [(k, seeds[0]) for k in sweep]
    fit_one = partial(_fit_model, observations=observations, lengths=lengths, settings=settings,
                      gaussian_hmm=GaussianHMM, primary=primary)
    workers = min(nproc, len(tasks))
    # The image runner also sets these limits before imports. Apply them to direct calls as well.
    with threadpool_limits(limits=1):
        if workers <= 1:
            results = [fit_one(task) for task in tasks]
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork"),
                                     initializer=_init_fit_worker, initargs=(fit_one,)) as pool:
                # Start larger models first and consume results in the original order.
                order = sorted(range(len(tasks)), key=lambda index: tasks[index][0], reverse=True)
                pending = {index: pool.submit(_fit_in_worker, tasks[index]) for index in order}
                results = [pending[index].result() for index in range(len(tasks))]

    best, predictions = max(results[:len(seeds)], key=lambda result: result[0]["log_likelihood"])
    fits = [fit for fit, _ in results]
    for fit in fits:
        fit["selected"] = fit is best
        # the one fit that stands for its k when the k are compared: the selected restart at the requested k, the only fit at the others
        fit["reported"] = fit["selected"] or fit["k"] != primary
    table = pd.DataFrame(fits)
    restarts = table.groupby("k", sort=False)["converged"]
    table["n_seeds"] = restarts.transform("size")
    table["n_seeds_converged"] = restarts.transform("sum")
    return predictions, table


MODEL_CHOICE_COLUMNS = ["sample", "condition", "fit", "criterion", "k_min", "k_lo", "k_hi", "k_imposed",
                        "at_range_edge", "status"]
CRITERIA = ("bic", "aic")


def model_choice(fits, k_imposed):
    """Where each criterion is lowest over the k the sweep tried, for each fit: one row per fit and criterion.

    The rows compared are the reported ones (the selected restart at the requested k, the one fit at each other k). The lowest
    value at either end of the range is not a choice of k: `status` says the criterion was still falling there. With no sweep
    (one k) the only k is the imposed one: `no_sweep`, and the range has no edge."""
    rows = []
    for (sample, condition, fit), part in fits.groupby(["sample", "condition", "fit"], sort=False):
        part = part.loc[part["reported"]].sort_values("k")
        k_lo, k_hi = int(part["k"].min()), int(part["k"].max())
        for criterion in CRITERIA:
            k_min = int(part.loc[part[criterion].idxmin(), "k"])
            if k_lo == k_hi:
                status, edge = "no_sweep", False
            else:
                edge = k_min in (k_lo, k_hi)
                status = ("still_falling_at_k_hi" if k_min == k_hi
                          else "still_falling_at_k_lo" if k_min == k_lo else "interior_minimum")
            rows.append((sample, condition, fit, criterion, k_min, k_lo, k_hi, k_imposed, edge, status))
    return pd.DataFrame(rows, columns=MODEL_CHOICE_COLUMNS)


def read_e1(tracks):
    if not tracks:
        return None
    track = pd.read_parquet(tracks[0]["path"], columns=["chrom", "start", "end", "E1"])
    return track.astype({"chrom": str}).set_index(["chrom", "start", "end"])["E1"]


def aligned_e1(bins, e1):
    """E1 in the bins' order, matching chromosome spellings by chrom_key; no shared bin is an error."""
    if e1 is None:
        return np.full(len(bins), np.nan)
    grid_names = bins["chrom"].astype(str)
    track_names = e1.index.get_level_values(0).astype(str)
    keys = pd.MultiIndex.from_frame(bins[["chrom", "start", "end"]].assign(chrom=grid_names.map(chrom_key)))
    track_keys = pd.MultiIndex.from_arrays([track_names.map(chrom_key), *[e1.index.get_level_values(i) for i in (1, 2)]])
    if len(keys) and len(track_keys) and not keys.isin(track_keys).any():
        raise ValueError(f"No E1 bin coordinates matched. Grid chromosomes: {list(grid_names.unique())}. "
                         f"E1 chromosomes: {list(track_names.unique())}. Check assembly and bin size.")
    return pd.Series(e1.to_numpy(), index=track_keys).reindex(keys).to_numpy()


def state_means(predicted, values, k):
    return pd.Series(values).groupby(predicted).mean().reindex(range(k))


def label_order(means):
    return means.sort_values(ascending=False, kind="stable", na_position="last").index


def label_states(bins, predicted, k, e1=None, labels=None, order_basis=None):
    """Summarize each fit's counts and E1 while respecting a shared label order."""
    assignments = pd.Series(predicted, index=bins.index)
    counts = assignments.value_counts().reindex(range(k), fill_value=0)
    means = state_means(predicted, aligned_e1(bins, e1), k)
    if labels is None:
        order = label_order(means)
        labels = {index: f"S{rank}" for rank, index in enumerate(order, start=1)}
        order_basis = "mean oriented E1" if means.notna().any() else "hmmlearn index"
    else:
        order = sorted(labels, key=lambda index: int(labels[index][1:]))
    summary = pd.DataFrame({
        "state": [labels[index] for index in order],
        "n_bins": counts.loc[order].to_numpy(),
        "mean_e1": means.loc[order].to_numpy(),
        "side": ["A" if x > 0 else "B" if x < 0 else "" for x in means.loc[order]],
        "label_order": order_basis,
    })
    return bins.assign(state=assignments.map(labels)), summary


def contact_preferences(observations, odd_states, even_features, k):
    """Mean odd-fit z-scores between classes, streaming one observation row at a time."""
    feature_groups = [np.flatnonzero(even_features == state) for state in range(k)]
    sums = np.zeros((k, k))
    for row, odd in zip(observations, odd_states):
        for even, columns in enumerate(feature_groups):
            sums[odd, even] += row[columns].sum()
    counts = np.outer(np.bincount(odd_states, minlength=k), [len(group) for group in feature_groups])
    return np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)


def match_preferences(scores):
    """Use the preferred contacts to assign classes, then check both directions."""
    from scipy.optimize import linear_sum_assignment

    finite = np.isfinite(scores)
    # Empty classes contribute no estimate. Prefer the maximum number of
    # measured pairs before maximizing their summed mean contact.
    missing_cost = -(2 * len(scores) + 1) * max(1, np.abs(scores[finite]).max(initial=0))
    odd, even = linear_sum_assignment(np.where(finite, scores, missing_cost), maximize=True)
    pairs = dict(zip(odd, even))
    rows = []
    for i, j in np.ndindex(scores.shape):
        value = scores[i, j]
        assigned = pairs[i] == j
        row = scores[i, :]
        column = scores[:, j]
        row_max = bool(finite[i, j] and value == np.nanmax(row))
        column_max = bool(finite[i, j] and value == np.nanmax(column))
        status, row_margin, column_margin = "", np.nan, np.nan
        if assigned:
            if finite[i, j]:
                row_alternative = np.delete(row, j)
                column_alternative = np.delete(column, i)
                if np.isfinite(row_alternative).any():
                    row_margin = value - np.nanmax(row_alternative)
                if np.isfinite(column_alternative).any():
                    column_margin = value - np.nanmax(column_alternative)
                status = "agree" if row_max and column_max else "disagree"
            else:
                status = "unavailable"
        rows.append((i, j, value, assigned, "", row_max, column_max, row_margin, column_margin, status))
    return pairs, pd.DataFrame(rows, columns=MATCH_COLUMNS)


def joint_labels(bins, predictions, pairs, e1, k):
    odd, even = predictions
    even_to_odd = np.empty(k, dtype=int)
    for odd_state, even_state in pairs.items():
        even_to_odd[even_state] = odd_state
    means = state_means(
        np.concatenate([odd, even_to_odd[even]]),
        np.concatenate([aligned_e1(table, e1) for table in bins]),
        k,
    )
    odd_labels = {state: f"C{rank}" for rank, state in enumerate(label_order(means), start=1)}
    even_labels = {state: odd_labels[even_to_odd[state]] for state in range(k)}
    basis = "joint mean oriented E1" if means.notna().any() else "odd hmmlearn index"
    return (odd_labels, even_labels), basis


def merge_segments(bins):
    """Merge adjacent equal-class bins within a sample, fit and chromosome."""
    keys = ["chrom", "state", "fit", "sample"]
    starts = bins[keys].ne(bins[keys].shift()).any(axis=1) | bins["start"].ne(bins["end"].shift())
    grouped = bins.groupby(starts.cumsum(), sort=False, observed=True)
    segments = grouped.agg(chrom=("chrom", "first"), start=("start", "first"), end=("end", "last"),
                           name=("state", "first"), fit=("fit", "first"), sample=("sample", "first"))
    return segments.reset_index(drop=True)


def chromosome_retention(sample, fit, bins, kept):
    """[{sample, fit, chrom, n_bins_chosen, n_bins_retained, fraction_retained}] of one fit: for each chromosome of its rows, the
    bins the fit was asked about and the bins it kept after the missing-contact cutoff and the constant-row mask. The fit-level
    fraction_retained of fits.tsv averages over chromosomes; a chromosome that keeps few of its bins hides in it."""
    chosen = bins.groupby("chrom", sort=False, observed=True).size()
    kept_n = bins.loc[kept].groupby("chrom", sort=False, observed=True).size()
    return [{"sample": sample, "fit": fit, "chrom": str(chrom), "n_bins_chosen": int(n),
             "n_bins_retained": int(kept_n.get(chrom, 0)), "fraction_retained": int(kept_n.get(chrom, 0)) / int(n)}
            for chrom, n in chosen.items() if n]


def run(job):
    import cooler

    matrix = job["inputs"]["matrix"][0]
    facts = matrix["facts"]
    uri = f'{matrix["path"]}::{matrix["internal"]}' if matrix["internal"] else matrix["path"]
    clr = cooler.Cooler(uri)
    params = job["params"]
    weight = params["weight"]
    if weight == "by_input":
        weight = "juicer_gw_kr_mult" if facts.get("converted_from") else "weight"
    if weight not in clr.bins().columns:
        raise ValueError(f"Balance column {weight!r} is missing from the map. Available bin columns: {list(clr.bins().columns)}")
    axes = fit_axes(params, clr.chromnames)
    e1 = read_e1(job["inputs"].get("e1"))
    paired = len(axes) == 2
    statistic = params.get("matching_statistic", MATCH_STATISTIC)
    if paired and statistic != MATCH_STATISTIC:
        raise ValueError(f"Unknown matching_statistic {statistic!r}. Use {MATCH_STATISTIC}.")
    fit_bins, predictions, fit_tables, retention = [], [], [], []
    for fit, rows, columns in axes:
        raw, bins = contact_matrix(clr, rows, columns, weight)
        observations, kept, features, denominators = preprocess(
            raw, params["missing_cutoff"], params["floor_fraction"], params["zscore_ddof"])
        del raw
        retention += chromosome_retention(facts["sample"], fit, bins, kept)
        bins = bins.loc[kept].reset_index(drop=True)
        lengths = bins.groupby("chrom", sort=False, observed=True).size().tolist()
        states, fits = fit_models(observations, lengths, params, job.get("nproc", 1))
        fit_bins.append(bins)
        predictions.append(states)
        fit_tables.append(fits.assign(**denominators, cross_fit_matching="assigned" if paired else "not_applicable"))
        if fit == "odd":
            odd_observations, odd_features = observations, features
        del observations

    labels, basis = (None,) * len(axes), None
    if paired:
        # The even row mask shares the odd feature coordinates, but additionally
        # drops constant even rows. Exclude those features from matching.
        even_features = np.full(kept.size, -1, dtype=int)
        even_features[kept] = predictions[1]
        scores = contact_preferences(odd_observations, predictions[0], even_features[odd_features], params["n_states"])
        del odd_observations
        pairs, matching = match_preferences(scores)
        labels, basis = joint_labels(fit_bins, predictions, pairs, e1, params["n_states"])
        assigned = matching["assigned"]
        matching.loc[assigned, "joint_class"] = matching.loc[assigned, "odd_state"].map(labels[0])
    else:
        matching = pd.DataFrame([{"assigned": False, "status": "not_applicable"}], columns=MATCH_COLUMNS)

    sample_facts = {"sample": facts["sample"], "condition": facts["condition"]}
    results = {"bins": [], "states": [], "fits": []}
    for (fit, _, _), bins, states, fits, fit_labels in zip(axes, fit_bins, predictions, fit_tables, labels):
        bins, summary = label_states(bins, states, params["n_states"], e1, fit_labels, basis)
        for slot, table in zip(results, [bins, summary.assign(k=params["n_states"]), fits]):
            results[slot].append(table.assign(**sample_facts, fit=fit, normalization=weight))
    results = {slot: pd.concat(tables, ignore_index=True) for slot, tables in results.items()}
    fit_columns = ["sample", "fit", "seed", "log_likelihood", "converged", "hit_iteration_cap",
                   "n_bins_chosen", "n_bins_missing", "n_bins_other_mask", "n_bins_retained", "fraction_retained"]
    fits = results["fits"]
    fit_diagnostics = fits.loc[fits["selected"], fit_columns].to_dict("records")
    output_facts = {slot: dict(sample_facts) for slot in (*results, "segments", "matching")}
    output_facts["fits"]["fit_diagnostics"] = fit_diagnostics
    # per chromosome of each fit: the share of its bins the fit kept (the quality fact fraction_retained reads it)
    for slot in ("fits", "segments"):
        output_facts[slot]["chrom_retention"] = retention
    results["retention"] = pd.DataFrame(retention)
    output_facts["retention"] = dict(sample_facts)
    results["segments"] = merge_segments(results["bins"])
    results["matching"] = matching.assign(**sample_facts)
    results["model_choice"] = model_choice(fits, params["n_states"])
    # a sweep state count with more states than bins (fit_models) is not in the fits: said here, not dropped silently
    left_out = ([] if not params["sweep"] else
                sorted(int(k) for k in set(params["sweep_states"]) - set(fits["k"].astype(int))))
    output_facts["model_choice"] = dict(sample_facts)
    output = Path(job["output_dir"])
    directory = Path("result", "subcompartments", "sample-" + quote(str(facts["sample"]), safe=""))
    files = {}
    for slot, table in results.items():
        path = directory / f"{slot}.tsv"
        (output / path).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output / path, sep="\t", index=False)
        if slot == "segments":
            path = path.with_suffix(".parquet")
            table.to_parquet(output / path, index=False)
        files[slot] = str(path)
    Path(job["result"]).write_text(json.dumps({
        "files": files,
        "facts": output_facts,
        "stats": {"effective_params": {"weight": weight}, "n_bins": len(results["bins"]),
                  "fit_diagnostics": fit_diagnostics, "sweep_state_counts_left_out": left_out},
    }))


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text())
    try:
        run(job)
    except DataUnavailable as limit:      # script-entry protocol: a limit of the data is {"unavailable": reason}, not a crash
        Path(job["result"]).write_text(json.dumps({"unavailable": str(limit)}))
