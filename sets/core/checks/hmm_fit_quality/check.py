"""Report the HMM filter and convergence without withholding a fit."""
from hicagent.asset_api import Verdict


# source: HMMall em_converged.m relative log-likelihood tolerance and HMM_calls.m 500 iterations (Dixon 2012, PMID 22495300); the check reports, it does not withhold a fit [A430]
REQUIRES = "The selected restart reaches the HMM log-likelihood tolerance"


def judge(facts, params):
    verdicts = []
    for object_id, fact in facts.of("fit_diagnostics", "fits").items():
        if not fact or not fact.value:
            verdicts.append(Verdict(object_id, "unchecked", None, REQUIRES, "Fit diagnostics unavailable"))
            continue
        for row in fact.value:
            unit = f'{row["sample"]} × {row["fit"]}'
            reason = ""
            if row["hit_iteration_cap"]:
                reason = "The selected restart reached the iteration cap"
            elif not row["converged"]:
                reason = "The selected restart did not reach the log-likelihood tolerance"
            verdicts.append(Verdict(unit, "unchecked" if reason else "pass", row, REQUIRES, reason))
    return verdicts


def summary(verdicts):
    lines = []
    for verdict in verdicts:
        if verdict.measured is None:
            continue
        row = verdict.measured
        status = "yes" if row["converged"] else "no"
        if row["hit_iteration_cap"]:
            status += ", stopped at the iteration cap"
        lines.append(
            f'{row["sample"]} {row["fit"]}: kept {row["n_bins_retained"]:,}/{row["n_bins_chosen"]:,} bins '
            f'({row["fraction_retained"]:.1%}). The missing-contact cutoff removed {row["n_bins_missing"]:,}, '
            f'and {row["n_bins_other_mask"]:,} bins had constant profiles. '
            f'Selected seed {row["seed"]} reached tolerance: {status}.'
        )
    return "\n".join(lines)
