"""Sample raw contacts with cooltools; never carry source balancing weights."""
from pathlib import Path
from tempfile import TemporaryDirectory

import cooler
import h5py
import numpy as np
import pandas as pd
from cooltools.api.sample import sample

from ._common import contact_sum, one, outputs, write_json, write_table
from . import _chromnames


def blank_creation_date(path):
    """cooler stamps every file it writes with the wall-clock time (creation-date); blank it in
    place so the same content gives the same bytes, and so the same object id. Deleting the
    attribute instead leaves the old timestamp bytes in the file."""
    with h5py.File(path, 'r+') as f:
        f.attrs.modify('creation-date', '')


def _cis_pixels(clr, chrom):
    return clr.matrix(balance=False, as_pixels=True, join=False).fetch(chrom).copy()


def _require_same_bins(bins, analysed, item, ref, names, whole):
    """A reference only gives each drawn chromosome its depth, so it is matched by chromosome name, not by position:
    another chromosome order or extra contigs (chrN_random of a UCSC mm9 build) do not matter. Each drawn chromosome
    must be in the reference with the same bins; with whole (scope=genome, whose target is the reference's total) the
    two maps must also hold the same chromosomes. Otherwise refuse with a sentence that names the difference."""
    who = f"reference matrix {item.facts.get('sample') or item.object_id}"
    other = ref.bins()[:][['chrom', 'start', 'end']]
    present = {str(c) for c in ref.chromnames}
    missing = [c for c in analysed if names.get(c, c) not in present]
    if missing:
        raise ValueError(f"{who} lacks chromosomes {_chromnames.show(missing)} that the matrix draws, so it gives "
                         "them no depth" + ('' if whole else '; restrict chroms to chromosomes both maps hold'))
    if whole:
        drawn = {names.get(c, c) for c in analysed}
        extra = [c for c in ref.chromnames if str(c) not in drawn]
        if extra:
            raise ValueError(f"{who} holds chromosomes {_chromnames.show(extra)} the matrix lacks, so its total is "
                             "not a depth of the same genome (scope=genome); draw per chromosome (chromosome_cis) "
                             "or use maps of one chromosome set")
    own = {c: g for c, g in bins.groupby(bins.chrom.astype(str), sort=False)}
    theirs = {c: g for c, g in other.groupby(other.chrom.astype(str), sort=False)}
    for chrom in analysed:
        a, b = own[chrom], theirs[names.get(chrom, chrom)]
        sa, sb = a[['start', 'end']].to_numpy(), b[['start', 'end']].to_numpy()
        if sa.shape == sb.shape and (sa == sb).all():
            continue
        n = min(len(sa), len(sb))
        i = next((k for k in range(n) if (sa[k] != sb[k]).any()), n)
        here_bin = f"{chrom}:{sa[i][0]}-{sa[i][1]}" if i < len(sa) else 'none'
        there_bin = f"{names.get(chrom, chrom)}:{sb[i][0]}-{sb[i][1]}" if i < len(sb) else 'none'
        raise ValueError(f"{who} bins {chrom} differently: {len(sa)} bins in the matrix, {len(sb)} in the reference; "
                         f"bin {i} is {here_bin} in the matrix and {there_bin} in the reference "
                         "(draw maps of one binning)")


def run(ctx, inputs, params):
    obj = one(inputs, 'matrix')
    reference = inputs['reference']
    targets = params['target_contacts']
    scope = params['scope']
    if bool(reference) == (targets is not None):
        raise ValueError('supply exactly one of target_contacts or reference matrix')
    if scope not in ('chromosome_cis', 'genome'):
        raise ValueError('scope must be chromosome_cis or genome')
    clr = cooler.Cooler(obj.uri)
    # Several reference matrices: the target is the smallest of their depths (equal-depth comparison).
    refs = [cooler.Cooler(r.uri) for r in reference]
    bins = clr.bins()[:][['chrom', 'start', 'end']]
    # A reference may spell the chromosomes differently (1 / chr1, one chromosome when the lengths agree: _chromnames):
    # each matrix is read under its own names; chroms and target_contacts are taken in this matrix's spelling.
    own_sizes = {str(c): int(n) for c, n in clr.chromsizes.items()}
    here = lambda c: _chromnames.rename([str(c)], own_sizes).get(str(c), str(c))
    ref_names = [{c: _chromnames.rename([c], {str(k): int(v) for k, v in ref.chromsizes.items()}, own_sizes).get(c, c)
                  for c in own_sizes} for ref in refs]
    # Only the chromosomes drawn need a reference depth (chroms; empty = all; scope=genome draws the whole map).
    asked = {here(c) for c in params.get('chroms') or clr.chromnames}
    analysed = [str(c) for c in clr.chromnames if scope == 'genome' or str(c) in asked]
    for item, ref, names in zip(reference, refs, ref_names):
        _require_same_bins(bins, analysed, item, ref, names, whole=scope == 'genome')
    if isinstance(targets, dict):
        targets = {here(c): v for c, v in targets.items()}
    if scope == 'chromosome_cis' and targets is not None and not isinstance(targets, dict):
        raise ValueError('chromosome_cis target_contacts must map every chromosome to its cis count')
    if scope == 'genome' and targets is not None and type(targets) is not int:
        raise ValueError('genome target_contacts must be an integer total')
    ctx.staging.mkdir(parents=True, exist_ok=True)
    ctx.tmp.mkdir(parents=True, exist_ok=True)
    path = ctx.staging / 'sampled.cool'
    counts, sources = {}, {}
    state = np.random.get_state()
    try:
        np.random.seed(params['seed'])
        if scope == 'genome':
            totals = [contact_sum(ref) for ref in refs]
            sources.update(('reference_' + str(i), how) for i, (_, how) in enumerate(totals))
            target = min(total for total, _ in totals) if refs else targets
            if target < 0:
                raise ValueError('target depth must be nonnegative')
            source, sources['matrix'] = contact_sum(clr)
            sample(clr, str(path), frac=min(target / source, 1) if source else 0,
                   exact=False, chunksize=params['chunksize'], nproc=1)
            counts['genome'] = dict(source=source, target=target, effective_target=min(target, source),
                                    realized=int(cooler.Cooler(str(path)).info['sum']))
        else:
            # sample() has no per-chromosome quotas. Isolate each cis block,
            # use its public sampler, then concatenate with the original axis.
            with TemporaryDirectory(prefix='downsample-', dir=ctx.tmp) as temporary:
                temporary = Path(temporary)
                sampled = []
                # only the chromosomes analysed are drawn (chroms; empty = all): the others stay empty blocks, so a
                # chromosome no step reads (chrM, chrY of a whole-genome file) neither costs a draw nor fails balancing
                analysed = set(analysed)
                for index, chrom in enumerate(clr.chromnames):
                    if chrom not in analysed:
                        continue
                    lo, hi = clr.extent(chrom)
                    pixels = _cis_pixels(clr, chrom)
                    source = int(pixels['count'].sum())
                    target = (min(int(_cis_pixels(ref, names[chrom])['count'].sum()) for ref, names in zip(refs, ref_names)) if refs
                              else targets[chrom])
                    if type(target) is not int or target < 0:
                        raise ValueError('chromosome target depths must be nonnegative integers')
                    counts[chrom] = dict(source=source, target=target, effective_target=min(target, source))
                    block = temporary / f'block-{index}.cool'
                    draw = temporary / f'draw-{index}.cool'
                    pixels[['bin1_id', 'bin2_id']] -= lo
                    cooler.create_cooler(str(block), bins.iloc[lo:hi].reset_index(drop=True), pixels, ordered=True)
                    sample(cooler.Cooler(str(block)), str(draw),
                           frac=min(target / source, 1) if source else 0,
                           exact=False, chunksize=params['chunksize'], nproc=1)
                    counts[chrom]['realized'] = int(cooler.Cooler(str(draw)).info['sum'])
                    sampled.append((draw, lo))

                def chunks():
                    for draw, offset in sampled:
                        sampled_clr = cooler.Cooler(str(draw))
                        for lo in range(0, sampled_clr.info['nnz'], params['chunksize']):
                            pixels = sampled_clr.pixels()[lo:lo + params['chunksize']]
                            pixels[['bin1_id', 'bin2_id']] += offset
                            yield pixels

                cooler.create_cooler(str(path), bins, chunks(), ordered=True)
    finally:
        np.random.set_state(state)
    blank_creation_date(path)
    sampling = dict(scope=scope, seed=params['seed'], source_matrix=obj.object_id,
                    reference_matrix=(reference[0].object_id if len(reference) == 1 else
                                      [r.object_id for r in reference] or None),
                    counts=counts, method='cooltools.api.sample.sample', exact=False,
                    random_state='numpy legacy RandomState; one stream in source chromosome order; nproc=1',
                    chunksize=params['chunksize'],
                    trans='discarded' if scope == 'chromosome_cis' else 'sampled',
                    target_policy='cap each requested depth at source depth; binomial expectation, not exact count')
    facts = {key: obj.facts[key] for key in ('sample', 'condition', 'replicate', 'reference', 'binning', 'members')
             if key in obj.facts}
    facts.update(source_matrices=[obj.object_id], weights={}, sampling=sampling)
    write_json(ctx, 'sampling.json', sampling)
    # both matrix ids are the record's (provenance; the output's is not known before its content is)
    draws = pd.DataFrame([dict(source_matrix_id=None, output_matrix_id=None,
        sample=obj.facts['sample'], region_id=region, source_contacts=count['source'],
        requested_contacts=count['target'], effective_target_contacts=count['effective_target'],
        realized_contacts=count['realized'],
        sampling_scope=scope, depth_seed=params['seed'], exact=False) for region, count in counts.items()])
    # One folder per sample: the draws of several samples are delivered side by side, not over one another.
    where = f"result/downsample_matrix/seed{params['seed']}/{obj.facts['sample']}"
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    draws_path = write_table(ctx, f"{where}/draws.parquet", draws, sampling, tsv=True)
    stats = {'sum': int(cooler.Cooler(str(path)).info['sum'])}
    if sources:
        stats['settings'] = {'total contacts source': sources}
    if refs:
        # The depth comes from the reference matrices: the target that took effect, per region.
        stats['effective_params'] = {'target_contacts': counts['genome']['target'] if scope == 'genome'
                                     else {chrom: count['target'] for chrom, count in counts.items()}}
    return outputs({'matrix': path, 'draws': draws_path},
                   {'matrix': facts, 'draws': dict(sample=obj.facts['sample'], depth_seed=params['seed'])}, stats)
