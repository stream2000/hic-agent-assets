"""Single-input adapter for existing raw merge and cooler balancing conventions.

With a `like` matrix bound, the filter and convergence settings recorded on that matrix's
weight column take the place of the explicit ones, so a derived matrix (e.g. a depth draw) is
balanced the same way as the matrix it came from. cis_only/trans_only stay explicit:
they follow what the caller kept (a chromosome-cis draw has no trans contacts) - except with
inherit_contacts (a pool of the `like` replicates, merged without balancing), where they are inherited too,
by the rule merge_replicates uses for a pool (POOL_INHERITED).

A matrix drawn per chromosome (sampling scope chromosome_cis) has no trans contacts: it is block diagonal, and a
genome-wide balance of a block-diagonal matrix has no unique solution and does not converge (Knight & Ruiz 2013;
measured on small test data, 20 kb draws: genome-wide never converges in 2000 iterations, the variance grows; cis_only
converges in a few). Such a matrix is balanced per chromosome whatever cis_only says, and the stats say so.

Chromosomes outside a chroms list keep NaN weights and are outside the analysis. Inside the scope, whether the caller
named it (chroms_given) or a default filled it (the assembly's autosomes), a chromosome with every bin filtered keeps
NaN weights and is skipped with a Data line and a skipped-chromosome note on the cards; the note says when the caller
named it. A pooled balance of 33 chromosomes, five with no balanceable bin at 100 kb, used to lose its whole step
(first with a default scope, then again in a pilot with all nuclear chromosomes named: the agent asked for coverage,
and the refusal took the whole compartment part away).
A fully filtered chromosome keeps NaN weights and is reported in a Data line. The balance status marks skipped
chromosomes as analysed=false where it reports on them individually.

Balancing that does not converge keeps the final weights, as cooler's default --convergence-policy store_final does
and cooltools reads them (D114): the weight column records converged false (per chromosome under cis_only) and the
run's Data: lines name the draw or half, the chromosomes and "balance did not converge after N iterations"
(stats data_notes, which the executor adds to the run's dataset_notes). Too few contacts at this depth and bin size
is the usual cause (measured on small test data at 20 kb: about 22 500 cis contacts do not converge, 34 000 do).
The step raises DataUnavailable when no chromosome in scope has usable weights. The engine marks steps that need this matrix unavailable and runs
the rest."""
import time

import cooler
import numpy as np
import pandas as pd
from ._common import one, write_json, write_table
from ._limits import DataUnavailable
from ._balance import (BALANCE, INHERITED, POOL_INHERITED, balance_chromosomes, balance_in_memory, balance_like,
                       balance_records)
from .merge_replicates import run as merge_matrix


def _cis_chunks(clr, chroms, chunksize):
    """Copy the raw cis blocks selected by a chromosome-cis draw."""
    with clr.open('r') as group:
        offsets = group['indexes/bin1_offset'][:]
    pixels = clr.pixels()
    for chrom in balance_chromosomes(clr, chroms):
        lo, hi = clr.extent(chrom)
        for start in range(offsets[lo], offsets[hi], chunksize):
            chunk = pixels[start:min(start + chunksize, offsets[hi])]
            yield chunk[chunk['bin2_id'] < hi]


def _which(obj, facts):
    """The matrix a note is about: the sample, and the draw (seed) or half it is."""
    sampling, parts = obj.facts.get('sampling') or {}, []
    if 'seed' in sampling:
        parts.append(f"equal-depth draw seed {sampling['seed']}")
    if obj.facts.get('half') is not None:
        parts.append(f"half {obj.facts['half']}")
    return facts['sample'] + (f" ({', '.join(parts)})" if parts else '')


def run(ctx, inputs, params):
    obj = one(inputs, 'matrix')
    like = inputs.get('like') or []
    params, inherited = balance_like(params, like, POOL_INHERITED if params.get('inherit_contacts', False) else INHERITED)
    sampled_scope = obj.facts.get('sampling', {}).get('scope')
    cis_draw = params.get('depth_scope') == 'chromosome_cis'
    forced = (sampled_scope == 'chromosome_cis' or cis_draw) and not params['cis_only']
    if forced:
        params = dict(params, cis_only=True)
    merge_params = dict(sample=obj.facts['sample'], condition=obj.facts['condition'], chunksize=params['chunksize'])
    pixels = None
    if cis_draw and sampled_scope != 'chromosome_cis':
        source = cooler.Cooler(obj.uri)
        pixels = _cis_chunks(source, params['chroms'], params['chunksize'])
    result = merge_matrix(ctx, {'matrices': [obj]}, merge_params, pixels=pixels)
    facts = result.facts['matrix']
    facts['balance_parameters'] = {key: params[key] for key in BALANCE}
    clr = cooler.Cooler(str(result.files['matrix']))
    scope = params.get('chroms')
    started = time.monotonic()
    weights, stats = balance_in_memory(clr, params, ctx.nproc, chroms=scope)
    balance_seconds = time.monotonic() - started
    regions = list(clr.chromnames) if params['cis_only'] else ['ALL']
    converged = np.atleast_1d(stats['converged']).astype(bool)
    chroms = balance_chromosomes(clr, scope)
    analysed = [r in chroms or r == 'ALL' for r in regions]
    failed = [r for r, ok, a in zip(regions, converged, analysed) if a and not ok]
    empty = [c for c in chroms if (not scope or c not in failed)
             and not np.isfinite(weights[slice(*clr.extent(c))]).any()]
    sample_depth = f"{facts['sample']} ({int(clr.info['sum'])} contacts, {int(clr.binsize)} bp bins)"
    filters = f"fewer than {params['min_nnz']} nonzero pixels, or the MAD filter"
    # chroms_given: the engine says whether the caller named the scope (planner/steps.py caller_gave). Either way a
    # chromosome with no balanceable bin is skipped and said; only a scope with no usable chromosome is refused. The
    # wording says when the caller named the skipped chromosome. Absent (a direct call): a non-empty scope is a named one.
    named = params.get('chroms_given')
    named = bool(scope) if named is None else bool(named)
    if empty and len(empty) == len(chroms):
        limit = DataUnavailable(
            f"{sample_depth} cannot be balanced: every bin of {', '.join(empty)} was filtered out ({filters})")
        limit.skipped_chroms = {'chroms': list(empty), 'why': 'no balanceable bins'}      # for the cards (F1 item 7)
        raise limit
    if empty:
        analysed = [a and r not in empty for a, r in zip(analysed, regions)]
        failed = [r for r in failed if r not in empty]
    # converged: true when every analysed region converged (as before); otherwise as cooler stores it, one flag per
    # chromosome under cis_only (read by dataset.unconverged_notes) and one for the genome otherwise
    flags = [bool(ok) or not a for ok, a in zip(converged, analysed)]
    facts['weights'] = {params['weight']: dict(facts['balance_parameters'], converged=True if all(flags) else
                                               flags if params['cis_only'] else False)}
    records = balance_records(regions, converged, stats, analysed)
    facts['balance_status'] = {params['weight']: records}
    variance = dict(zip(regions, np.atleast_1d(stats['var'])))
    result.stats['balance_status'] = dict(weight=params['weight'], max_iters=params['max_iters'],
        wall_seconds=balance_seconds, regions=[
            dict(row, residual_variance=float(variance[row['chrom']]) if np.isfinite(variance[row['chrom']]) else None,
                 cap_reached=row['n_iterations'] >= params['max_iters']) for row in records])
    if failed:
        affected = [chrom for chrom in chroms if chrom not in empty] if failed == ['ALL'] else failed
        result.stats['data_notes'] = [
            f"balance did not converge after {params['max_iters']} iterations for {_which(obj, facts)} on "
            f"{', '.join(affected)} ({int(clr.info['sum'])} contacts, {int(clr.binsize)} bp bins); "
            "the run uses the final weights, as "
            "cooler (--convergence-policy store_final) and cooltools do, so read its results with that in mind"]
    if empty:
        # structured, for the cards: the chromosomes this step left out and the reason, said on every card that reads it
        result.stats['skipped_chroms'] = {'chroms': list(empty), 'why': 'no balanceable bins'}
    for chrom in empty:
        result.stats.setdefault('data_notes', []).append(
            f"{sample_depth}: every bin of {chrom} was filtered out ({filters}); "
            f"{chrom} has no weights and was skipped" + (" (the call named it)" if named else ""))
    if like:
        facts['balance_like'] = {'matrices': [o.object_id for o in like], 'inherited': inherited}
    for name in ('sampling', 'replicate'):
        if name in obj.facts:
            facts[name] = obj.facts[name]
    write_json(ctx, 'balance.json', facts)
    # A genome-wide balance has one convergence result. Skipped chromosomes still get their own status rows.
    skipped = empty if not params['cis_only'] else []
    status = pd.DataFrame(dict(sample=facts['sample'], condition=facts['condition'],
        weight=params['weight'], chrom=regions + skipped,
        converged=pd.array([*converged, *([None] * len(skipped))], dtype='boolean'),
        variance=[*variance.values(), *([np.nan] * len(skipped))],
        analysed=analysed + [False] * len(skipped),
        n_iterations=pd.array([*stats['n_iterations'], *([None] * len(skipped))], dtype='Int64')))
    dest = ctx.staging / 'result/rebalance_matrix' / facts['sample']
    dest.mkdir(parents=True)
    write_table(ctx, str(dest.relative_to(ctx.staging) / 'balance_status.parquet'), status, tsv=True)
    # The merge above only copied the counts; this step balances, with the inherited settings.
    if inherited:
        result.stats['settings']['cooler.balance_cooler parameters inherited'] = inherited
        result.stats['effective_params'] = inherited
    result.stats['settings']['cooler.balance_cooler parameters used'] = {key: params[key] for key in BALANCE}
    if forced:
        result.stats['settings']['cis_only set to true'] = 'the matrix is sampled cis per chromosome and has no trans contacts; genome-wide balancing has no unique solution and does not converge'
        result.stats.setdefault('effective_params', {})['cis_only'] = True
    return result
