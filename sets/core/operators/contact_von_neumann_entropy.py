"""Per-chromosome entropy of the Pearson matrix of log2 balanced O/E contacts."""
import cooler
import numpy as np
import pandas as pd

from . import _chromnames
from ._common import output, write_table


def entropy(contacts, min_diagonal, min_fraction, eigenvalue_floor):
    """Apply the 4DNvestigator expanded example to a cooler-balanced contact block."""
    n_bins = len(contacts)
    observed = np.zeros(n_bins, dtype=int)
    for distance in range(n_bins):
        i = np.arange(n_bins - distance)
        diagonal = contacts[i, i + distance]
        finite = np.isfinite(diagonal)
        expected = diagonal[finite].mean() if finite.any() else 0
        oe = np.divide(diagonal, expected, out=np.zeros_like(diagonal), where=finite & (expected > 0))
        contacts[i, i + distance] = contacts[i + distance, i] = oe
        if distance >= min_diagonal:
            positive = oe > 0
            observed[i[positive]] += 1
            observed[(i + distance)[positive]] += 1

    keep = (observed > 0) & (observed >= min_fraction * n_bins)
    log_oe = contacts[np.ix_(keep, keep)]
    positive = log_oe > 0
    n_trimmed = len(log_oe)
    if not positive.any():
        return n_trimmed, 0, np.nan
    np.log2(log_oe, out=log_oe, where=positive)
    log_oe[~positive] = log_oe[positive].min()
    log_oe -= log_oe.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(log_oe, axis=1, keepdims=True)
    np.divide(log_oe, norms, out=log_oe, where=norms > 0)
    correlation = log_oe @ log_oe.T
    trace = np.trace(correlation)
    if trace == 0:
        return n_trimmed, 0, np.nan
    probabilities = np.linalg.eigvalsh(correlation) / trace
    probabilities = probabilities[probabilities > eigenvalue_floor]
    value = -np.dot(probabilities, np.log(probabilities))
    return n_trimmed, len(probabilities), float(value)


def run(ctx, inputs, params):
    obj = inputs["matrix"][0]
    clr = cooler.Cooler(obj.uri)
    chroms = params["chroms"] or clr.chromnames
    renamed = _chromnames.rename(chroms, clr.chromnames, clr.chromsizes.to_dict())
    matrix = clr.matrix(balance=params["weight"])
    rows = []
    for requested in chroms:
        chrom = renamed.get(requested, requested)
        contacts = matrix.fetch(chrom)
        kept, eigenvalues, value = entropy(
            contacts, params["trim_min_diagonal"], params["trim_min_fraction"], params["eigenvalue_floor"]
        )
        rows.append((obj.facts["sample"], obj.facts["condition"], chrom, clr.binsize,
                     len(contacts), kept, eigenvalues, value))
    frame = pd.DataFrame(rows, columns=[
        "sample", "condition", "chrom", "bin_size", "n_bins", "n_trimmed_bins", "n_eigenvalues", "entropy"
    ])
    sample = obj.facts["sample"]
    path = write_table(ctx, f"result/contact_von_neumann_entropy/{sample}/entropy.parquet", frame, tsv=True)
    return output("entropy", path, {}, stats={"n_chromosomes": len(frame), "n_defined": int(frame.entropy.notna().sum())})
