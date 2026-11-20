"""Single-input adapter for existing raw merge and cooler balancing conventions.

With a `like` matrix bound, the filter and convergence settings recorded on that matrix's
weight column replace the explicit ones, so a derived matrix (e.g. a depth draw) is
balanced the same way as the matrix it came from. cis_only/trans_only stay explicit:
they follow what the caller kept (a chromosome-cis draw has no trans contacts) - except with
inherit_contacts (a pool of the `like` replicates, merged without balancing), where they are inherited too,
by the rule merge_replicates uses for a pool (POOL_INHERITED).

A matrix drawn per chromosome (sampling scope chromosome_cis) has no trans contacts: it is block diagonal, and a
genome-wide balance of a block-diagonal matrix has no unique solution and does not converge (Knight & Ruiz 2013;
measured on small test data, 20 kb draws: genome-wide never converges in 2000 iterations, the variance grows; cis_only
converges in a few). Such a matrix is balanced per chromosome whatever cis_only says, and the stats say so.

Only the chromosomes analysed (chroms; empty = every chromosome of the matrix) decide whether the matrix can be
used: a chromosome outside them (chrM or chrY of a whole-genome file, never read by the analysis) keeps NaN weights
whether or not it converged, and is marked analysed=false in the status table. Before 11-15 a whole-genome mcool lost
its whole same-depth branch because chrM at 25 kb has every bin filtered.

Balancing that does not converge, or leaves an analysed chromosome without weights (every bin filtered), is a limit of the
data (too few contacts at this depth and bin size; measured on small test data at 20 kb: about 22 500 cis contacts do not
converge, 34 000 do), not an error. The step raises DataUnavailable with the reason: the engine marks the steps that
need this matrix unavailable and goes on with the rest (the full-depth branch, the other measures); the cards say
which branch is unavailable and why. The lab's balancing stores NaN weights instead (CustardPy cooler zoomify
--balance-args '--convergence-policy store_nan'); here nothing downstream is computed on a matrix without weights."""
import cooler
import numpy as np
import pandas as pd
from ._common import one, write_json, write_table
from ._limits import DataUnavailable
from .merge_replicates import BALANCE, INHERITED, POOL_INHERITED, balance_in_memory, balance_like, run as merge_and_balance


def run(ctx, inputs, params):
    obj = one(inputs, 'matrix')
    like = inputs.get('like') or []
    params, inherited = balance_like(params, like, POOL_INHERITED if params.get('inherit_contacts', False) else INHERITED)
    forced = obj.facts.get('sampling', {}).get('scope') == 'chromosome_cis' and not params['cis_only']
    if forced:
        params = dict(params, cis_only=True)
    result = merge_and_balance(ctx, {'matrices': [obj]},
                              dict(params, sample=obj.facts['sample'],
                                   condition=obj.facts['condition'], rebalance=False))
    facts = result.facts['matrix']
    clr = cooler.Cooler(str(result.files['matrix']))
    weights, stats = balance_in_memory(clr, params, ctx.nproc)
    regions = list(clr.chromnames) if params['cis_only'] else ['ALL']
    converged = np.atleast_1d(stats['converged']).astype(bool)
    chroms = [c for c in clr.chromnames if c in set(params.get('chroms') or clr.chromnames)]
    outside = [c for c in clr.chromnames if c not in chroms]
    if outside:
        # not analysed: NaN weights, so no half-converged values stand in the file for them
        for c in outside:
            weights[slice(*clr.extent(c))] = np.nan
        with clr.open('r+') as group:
            group['bins'][params['weight']][...] = weights
    analysed = [r in chroms or r == 'ALL' for r in regions]
    failed = [r for r, ok, a in zip(regions, converged, analysed) if a and not ok]
    empty = [c for c in chroms if c not in failed and not np.isfinite(weights[slice(*clr.extent(c))]).any()]
    if failed or empty:
        raise DataUnavailable(
            f"{facts['sample']} ({int(clr.info['sum'])} contacts, {int(clr.binsize)} bp bins) cannot be balanced: "
            + '; '.join(filter(None, [
                f"{', '.join(failed)} did not converge in {params['max_iters']} iterations" if failed else '',
                f"every bin of {', '.join(empty)} was filtered out (fewer than {params['min_nnz']} nonzero pixels, "
                f"or the MAD filter)" if empty else ''])))
    facts['weights'] = {params['weight']: dict(facts['balance_parameters'], converged=True)}
    if like:
        facts['balance_like'] = {'matrices': [o.object_id for o in like], 'inherited': inherited}
    for name in ('sampling', 'replicate'):
        if name in obj.facts:
            facts[name] = obj.facts[name]
    write_json(ctx, 'balance.json', facts)
    status = pd.DataFrame(dict(sample=facts['sample'], condition=facts['condition'],
        weight=params['weight'], chrom=regions,
        converged=converged, variance=np.atleast_1d(stats['var']), analysed=analysed,
        n_iterations=None))
    dest = ctx.staging / 'result/rebalance_matrix' / facts['sample']
    dest.mkdir(parents=True)
    write_table(ctx, str(dest.relative_to(ctx.staging) / 'balance_status.parquet'), status, tsv=True)
    # The merge above only copied the counts; this step balances, with the inherited settings.
    result.stats.pop('unused_params')
    if inherited:
        result.stats['settings']['cooler.balance_cooler parameters inherited'] = inherited
        result.stats['effective_params'] = inherited
    result.stats['settings']['cooler.balance_cooler parameters used'] = {key: params[key] for key in BALANCE}
    if forced:
        result.stats['settings']['cis_only set to true'] = 'the matrix is sampled cis per chromosome and has no trans contacts; genome-wide balancing has no unique solution and does not converge'
        result.stats.setdefault('effective_params', {})['cis_only'] = True
    return result
