"""Dixon DI-HMM domains using the gap-fill hmmlearn reference fit."""
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    # The fit's parallelism is one process per candidate fit (see call_track): each process does its linear algebra on one
    # thread, as the serial operator did when the engine gave it one core.
    os.environ.update({name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                              "NUMEXPR_NUM_THREADS")})

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.cluster import KMeans


class InvalidCandidate(ValueError):
    """A mixture fit returned unusable numerical parameters or predictions."""


def initialize_mixture(observations, components, rng, max_iter):
    """Fit the univariate MAP initializer using PMTK3's default priors."""
    variance = np.var(observations, ddof=1)
    centers = rng.choice(observations, size=components, replace=False)
    centers += rng.normal(0, np.sqrt(0.01 * variance), size=components)
    clustering = KMeans(n_clusters=components, init=centers[:, None],
                        n_init=1, max_iter=100, tol=1e-3)
    labels = clustering.fit_predict(observations[:, None])
    means = clustering.cluster_centers_[:, 0]
    counts = np.bincount(labels, minlength=components)
    variances = np.empty(components)
    # In one dimension PMTK's shrinkcov reduces to sample variance.
    # Use PMTK's positive MAP prior variance for singleton or constant clusters.
    for component, count in enumerate(counts):
        sample = observations[labels == component]
        # library choice [A217]
        spread = np.var(sample, ddof=1) if count > 1 else 0.0
        # library choice [A218]
        variances[component] = spread if spread > 0 else 0.1
    weights = (counts + 1) / (len(observations) + components)

    previous = -np.inf
    for _ in range(max_iter + 1):
        residual = observations[:, None] - means
        log_terms = (np.log(weights) - 0.5 *
                     (np.log(2 * np.pi * variances) + residual**2 / variances))
        log_norm = logsumexp(log_terms, axis=1)
        posterior = np.exp(log_terms - log_norm[:, None])
        objective = (log_norm.sum() + np.log(weights).sum()
                     - (2.5 * np.log(variances) +
                        (0.1 + 0.01 * means**2) / (2 * variances)).sum())
        mass = posterior.sum(axis=0)
        weighted = observations @ posterior
        center = np.divide(weighted, mass, out=np.zeros_like(weighted), where=mass > 0)
        scatter = (posterior * (observations[:, None] - center)**2).sum(axis=0)
        means = weighted / (mass + 0.01)
        variances = (0.1 + scatter + 0.01 * mass / (0.01 + mass) * center**2) / (mass + 5)
        weights = (mass + 1) / (len(observations) + components)
        if np.isfinite(previous) and abs(objective - previous) < 1e-4 * (
            abs(objective) + abs(previous) + np.finfo(float).eps
        ) / 2:
            break
        previous = objective
    return means, variances, weights


def _model_class():
    """Dixon's GMM-HMM on hmmlearn 0.2.2, with HMMall's convergence rule and covariance update."""
    from hmmlearn.base import ConvergenceMonitor, _BaseHMM
    from hmmlearn.hmm import GMMHMM

    class MurphyConvergence(ConvergenceMonitor):
        @property
        def converged(self):
            if self.iter >= self.n_iter:
                return True
            if len(self.history) != 2:
                return False
            previous, current = self.history
            difference = current - previous
            average = (abs(current) + abs(previous) + np.finfo(float).eps) / 2
            # library choice [A215]
            return difference >= -1e-3 and abs(difference) < self.tol * average

    class DixonGMMHMM(GMMHMM):
        def _init(self, X, lengths=None):
            # The domaincall-style initializer supplies all parameters. Avoid
            # hmmlearn 0.2.2's unconditional nested k-means.
            _BaseHMM._init(self, X, lengths)
            self.n_features = X.shape[1]
            self._init_covar_priors()
            self._fix_priors_shape()

        def _do_mstep(self, stats):
            old_means = self.means_.copy()
            super()._do_mstep(stats)
            # hmmlearn 0.2.2 centers this update at the old mean. Translate to
            # the fitted mean, then apply HMMall's additive 0.01 variance ridge.
            shift_squared = (old_means - self.means_)**2
            self.covars_ = np.maximum(self.covars_ - shift_squared[..., None], 0.0) + 0.01
            for field in ("startprob_", "transmat_", "weights_", "means_", "covars_"):
                if not np.isfinite(getattr(self, field)).all():
                    raise InvalidCandidate(f"non-finite {field.rstrip('_')} after the EM update")

    return DixonGMMHMM, MurphyConvergence


def candidate_failure(error):
    """The recorded reason when `error` makes one mixture candidate unusable; None when it is a real error to raise."""
    if isinstance(error, (InvalidCandidate, np.linalg.LinAlgError, FloatingPointError)):
        return str(error)
    message = str(error)
    if isinstance(error, ValueError) and any(problem in message for problem in (
        "infs or NaNs", "contains NaN", "contains infinity", "must sum to 1",
        "positive-definite", "positive definite",
    )):
        return message
    return None


def fit_candidate(di, mixtures, start, params):
    """(AIC, posterior) of one mixture count fitted from its initial mixture `start`, or the reason it is unusable.
    No random draw happens here, so candidates can be fitted in any order or process with the same result."""
    try:
        means, variances, weights = start
        states, max_iter = params["n_states"], params["hmm_iterations"]
        observations = di[:, None]
        # hmmlearn 0.2.2 uses this legacy NumPy alias in sufficient statistics.
        np.float = float
        DixonGMMHMM, MurphyConvergence = _model_class()
        model = DixonGMMHMM(n_components=states, n_mix=mixtures, covariance_type="full",
                             n_iter=max_iter, tol=params['hmm_tolerance'], init_params="")
        model.monitor_ = MurphyConvergence(model.tol, model.n_iter, False)
        # hmmlearn checks for exactly normalized probabilities. MATLAB starts at 0.33.
        model.startprob_ = np.full(states, 1 / states)
        model.transmat_ = np.full((states, states), 1 / states)
        model.means_ = means.reshape((states, mixtures, 1), order="F")
        model.covars_ = (variances + 1).reshape((states, mixtures, 1, 1), order="F")
        weights = weights.reshape((states, mixtures), order="F")
        model.weights_ = weights / weights.sum(axis=1, keepdims=True)
        model.fit(observations)
        log_likelihood, posterior = model.score_samples(observations)
        if not np.isfinite(log_likelihood) or not np.isfinite(posterior).all():
            raise InvalidCandidate("the fitted likelihood or posteriors are non-finite")
    except Exception as error:   # noqa: BLE001 - candidate_failure re-raises what is not a candidate failure
        reason = candidate_failure(error)
        if reason is None:
            raise
        return reason
    # MATLAB counts every entry in the five parameter arrays.
    num_params = states + states**2 + 3 * states * mixtures
    return -2 * log_likelihood + 2 * num_params, posterior


def submit_fit(di, params, pool=None):
    """Start the chromosome fit of Dixon's reference; returns a function giving (posterior, mixtures chosen, failures).

    The initial mixtures are drawn here, in the reference's order from one generator per chromosome. The EM fits of the
    candidates run in `pool` when one is given (they draw nothing), else here and now; either way the result is the same."""
    states = params["n_states"]
    max_iter = params["hmm_iterations"]
    rng = np.random.RandomState(params["hmm_seed"])
    # Initialization samples distinct bin indices without replacement.
    max_mixtures = min(params["max_mixtures"], len(di) // states)
    outcomes = {}
    for mixtures in range(1, max_mixtures + 1):
        try:
            start = initialize_mixture(di, states * mixtures, rng, max_iter)
            if not all(np.isfinite(x).all() for x in start):
                raise InvalidCandidate("the Gaussian mixture initializer returned non-finite parameters")
        except Exception as error:   # noqa: BLE001 - candidate_failure re-raises what is not a candidate failure
            reason = candidate_failure(error)
            if reason is None:
                raise
            outcomes[mixtures] = reason
            continue
        outcomes[mixtures] = (pool.submit(fit_candidate, di, mixtures, start, params) if pool is not None
                              else fit_candidate(di, mixtures, start, params))

    def collect():
        fits, failures = {}, {}
        for mixtures, outcome in outcomes.items():
            outcome = outcome.result() if hasattr(outcome, "result") else outcome
            if isinstance(outcome, str):
                failures[mixtures] = outcome
            else:
                fits[mixtures] = outcome
        if not fits:
            return None, None, failures
        aics = np.array([aic for aic, _ in fits.values()])
        minimum = aics.min()
        scale = 10 ** (np.floor(np.log10(abs(minimum))) - 1) if minimum else 1.0
        relative_likelihood = np.exp((minimum - aics) / (2 * scale))
        chosen = np.flatnonzero(relative_likelihood >= params["relative_aic"])[0]
        mixtures = list(fits)[chosen]
        return fits[mixtures][1], mixtures, failures
    return collect


def fit_states(di, params):
    """Fit the Dixon reference's chromosome HMM and select a mixture count by relative AIC."""
    return submit_fit(di, params)()


UPSTREAM, NEUTRAL, DOWNSTREAM = 1, 2, 3
COORDS = ["chrom", "start", "end"]


def correct_states(di, posterior, widths, bin_size, params):
    """Rank posterior winners by observed DI, then correct short runs."""
    native = posterior.argmax(axis=1)
    occupied = np.unique(native)
    # source: Dixon 2012 (PMID 22495300) 3-state HMM (upstream / neutral / downstream bias, ordered by mean DI); with fewer occupied states the states cannot be named, so no domains are called and call_track records why (chroms_not_called) [A644]
    if len(occupied) < 3:
        return np.full(len(di), NEUTRAL)
    order = sorted(occupied, key=lambda state: di[native == state].mean())
    original = np.empty(len(di), dtype=int)
    for label, state in enumerate(order, start=UPSTREAM):
        original[native == state] = label
    if di[native == order[0]].mean() == di[native == order[-1]].mean():
        return np.full(len(di), NEUTRAL)
    cuts = np.r_[0, np.flatnonzero(original[1:] != original[:-1]) + 1, len(di)]
    run_states = original[cuts[:-1]]
    confidence = posterior[np.arange(len(di)), native]
    corrected = original.copy()
    for run, (left, right) in enumerate(zip(cuts[:-1], cuts[1:])):
        count = (widths[left:right].sum() + 1) // bin_size
        if run == 0 or run == len(run_states) - 1:
            if count <= params["terminal_run_bins"]:
                corrected[left:right] = run_states[1 if run == 0 else run - 1]
        # library choice [A216]
        elif count < params["min_run_bins"]:
            # The Perl script reads posteriors serialized in the reference's ASCII format.
            probability = np.median([float(f"{value:.8e}") for value in confidence[left:right]])
            if probability < params["min_run_posterior"]:
                before, after = run_states[run - 1], run_states[run + 1]
                corrected[left:right] = before if before == after else NEUTRAL
    return corrected


def call_domains(bins, states):
    """Close each downstream start at the last upstream end on its chromosome."""
    domains = []
    for chrom, rows in bins.assign(state=states).groupby("chrom", sort=False, observed=True):
        domain_start = upstream_end = None
        for row in rows.itertuples(index=False):
            if row.state == DOWNSTREAM and (domain_start is None or upstream_end is not None):
                if upstream_end is not None:
                    domains.append((chrom, domain_start, upstream_end))
                domain_start, upstream_end = row.start, None
            elif row.state == UPSTREAM and domain_start is not None:
                upstream_end = row.end
        if upstream_end is not None:
            domains.append((chrom, domain_start, upstream_end))
    return pd.DataFrame(domains, columns=COORDS).astype({"chrom": str, "start": "int64", "end": "int64"})


def gap_boundaries(domains, max_gap_bp):
    """One boundary per gap between consecutive domains of a chromosome (Dixon 2012: the regions between the topological domains
    are topological boundaries when they are not longer than max_gap_bp, unorganized chromatin when they are). A boundary is
    placed at the midpoint of its gap (Dixon's boundary analyses take the mid-point of each boundary region); adjacent domains
    (a gap of 0) give a boundary at the shared position. A chromosome end is not a boundary."""
    rows = []
    for chrom, group in domains.sort_values(["chrom", "start"], kind="stable").groupby("chrom", sort=False, observed=True):
        starts, ends = group.start.to_numpy(), group.end.to_numpy()
        for before, after in zip(ends[:-1], starts[1:]):
            gap = int(after) - int(before)
            if 0 <= gap <= max_gap_bp:
                rows.append((chrom, int(before) + gap // 2))
    return pd.DataFrame(rows, columns=["chrom", "start"]).astype({"chrom": str, "start": "int64"})


def call_track(track, bin_size, params, not_called=None, failed_fits=None, pool=None):
    """(domains, mixtures chosen by chromosome). A chromosome with too few bins for the fit, or with no varying
    directionality index, is not called; `not_called`, when given, gets {chromosome: the reason in words} for each.
    With a `pool`, the candidate fits of all chromosomes run in it side by side (largest chromosomes first)."""
    domains, mixtures, prepared = [], {}, []
    for chrom, bins in track.groupby("chrom", sort=False, observed=True):
        values = bins.di.to_numpy(dtype=float)
        defined = np.flatnonzero(np.isfinite(values))
        if len(defined) == 0:
            if not_called is not None:
                not_called[str(chrom)] = "no finite directionality index on the chromosome"
            continue
        first = defined[0]
        bins = bins.iloc[first:]
        # Preserve the reference gap-fill convention, including for infinite values. Do not turn infinity into
        # the largest representable float (np.nan_to_num's default), which overflows the initial variance.
        di = np.where(np.isfinite(values[first:]), values[first:], 0.0)
        if len(defined) < params["n_states"] or np.ptp(di) == 0:
            if not_called is not None:
                not_called[str(chrom)] = (
                    f"{params['n_states']} bins needed for a {params['n_states']}-state fit, {len(defined)} given"
                    if len(defined) < params["n_states"] else "the directionality index is constant")
            continue
        prepared.append([chrom, bins, di, None])
    for entry in sorted(prepared, key=lambda entry: -len(entry[2])):
        entry[3] = submit_fit(entry[2], params, pool)
    for chrom, bins, di, collect in prepared:
        posterior, chosen, failures = collect()
        if failures and failed_fits is not None:
            failed_fits[str(chrom)] = failures
        if chosen is None:
            if not_called is not None:
                not_called[str(chrom)] = "no Gaussian-mixture candidate yielded a valid HMM fit"
            continue
        mixtures[str(chrom)] = chosen
        occupied = len(np.unique(posterior.argmax(axis=1)))
        if not_called is not None and occupied < 3:
            # correct_states makes such a chromosome all neutral: say so instead of returning no domains silently
            not_called[str(chrom)] = (f"the fitted HMM occupies {occupied} of its states; upstream, neutral and downstream "
                                      "bias cannot be named by mean DI, so no domains are called")
        widths = (bins.end - bins.start).to_numpy()
        domains.append(call_domains(bins[COORDS], correct_states(di, posterior, widths, bin_size, params)))
    frame = pd.concat(domains, ignore_index=True) if domains else call_domains(track[COORDS].iloc[:0], [])
    return frame, mixtures


def run(job):
    obj = job["inputs"]["track"][0]
    facts = obj["facts"]
    track = pd.read_parquet(obj["path"])
    not_called, failed_fits = {}, {}
    workers = int(job.get("nproc") or 1)
    if workers > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        _model_class()   # import hmmlearn once, before the workers fork
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
            domains, mixtures = call_track(track, int(facts["bin_size"]), job["params"], not_called, failed_fits, pool)
    else:
        domains, mixtures = call_track(track, int(facts["bin_size"]), job["params"], not_called, failed_fits)
    domains = domains.assign(set_id="dihmm", feature_id=[f"dihmm_{i}" for i in range(len(domains))],
                             score=np.nan, parent_id=None, level=0, method_id="dihmm", region=domains.chrom)
    if job["params"].get("boundaries_as", "domain_edges") == "gap_regions":
        ends = gap_boundaries(domains, int(job["params"]["max_gap_bp"])).drop_duplicates()
    else:
        ends = pd.concat([domains[["chrom", "start"]], domains[["chrom", "end"]].rename(columns={"end": "start"})])
    ends = ends.drop_duplicates().sort_values(["chrom", "start"], ignore_index=True)
    chrom_end = track.groupby("chrom", observed=True).end.max()
    boundaries = ends.assign(end=np.minimum(ends.start + 1, ends.chrom.map(chrom_end)),
                             strength=np.nan, evaluable=True)
    output = Path(job["output_dir"])
    result = output / "result" / "dihmm_domains" / obj["object_id"]
    result.mkdir(parents=True, exist_ok=True)
    files = {}
    for slot, frame, columns in (
        ("domains", domains, COORDS),
        ("boundaries", boundaries, ["chrom", "position"]),
    ):
        file = result / f"{slot}.parquet"
        frame.to_parquet(file, index=False)
        delivered = frame.rename(columns={"start": "position"}) if slot == "boundaries" else frame
        delivered[columns].assign(sample=facts["sample"], condition=facts["condition"]).to_csv(
            result / f"{slot}.tsv", sep="\t", index=False
        )
        files[slot] = str(file.relative_to(output))
    identity = {key: facts[key] for key in ("sample", "condition") if key in facts}
    identity.update(called_on=facts.get("matrix", obj["object_id"]), derivation="Dixon 2012 DI-HMM",
                    failed_fits_by_chrom=failed_fits)
    Path(job["result"]).write_text(json.dumps({
        "files": files,
        "facts": {slot: identity for slot in files},
        "stats": {"n_domains": len(domains), "n_boundaries": len(boundaries), "mixtures_by_chrom": mixtures,
                  "chroms_not_called": not_called, "failed_fits_by_chrom": failed_fits},
    }))


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()))
