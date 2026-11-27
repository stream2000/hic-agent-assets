"""Prepare one scoped .hic reference for the DRF and cosine readers."""
from concurrent.futures import ThreadPoolExecutor
from shutil import move

from . import _juicer
from ._common import output, write_json
from .reference_drf import chromosome_pairs
from .reference_drf_custardpy import script_scope


def reference_scope(sizes, inputs, chroms):
    """Native reference reads and possible cosine reads from the segment script's scope."""
    matrices = inputs.get('matrices', [])
    cosine_matrices = inputs.get('cosine_matrices', [])
    scope = set()
    for matrix in matrices:
        axis = _juicer.chrom_sizes(matrix)
        scope.update(c for c, own in chromosome_pairs(sizes, axis, chroms)
                     if c in sizes and own in axis and sizes[c] == axis[own])
    if cosine_matrices:
        # The segment rows are produced downstream, so prepare from their eligible axes.
        _, called = script_scope(chroms, sizes)
        candidates = set(called) & sizes.keys()
        for matrix in cosine_matrices:
            axis = _juicer.chrom_sizes(matrix)
            candidates.intersection_update(c for c, own in chromosome_pairs(sizes, axis, called, from_reference=True)
                                           if own in axis and sizes.get(c) == axis[own])
        scope.update(candidates)
    if not matrices and not cosine_matrices:
        scope.update(c for c, _ in chromosome_pairs(sizes, {}, chroms) if c in sizes)
    return [c for c in sizes if c in scope]


def run(ctx, inputs, params):
    (reference,) = inputs['reference_matrix']
    norm = params['normalization']
    files = {}
    commands = {}
    if _juicer.format_of(reference) == _juicer.HIC and not params['weight']:
        sizes = _juicer.chrom_sizes(reference)
        scope = reference_scope(sizes, inputs, params['chroms'])
        if scope:
            norm = _juicer.normalization_of(reference, norm)

            def prepare(item):
                index, chrom = item
                path, used = _juicer.make_dense(ctx, reference, chrom, norm, ctx.tmp / 'reference' / str(index),
                                                allow_empty=True)
                if path is None:
                    # A possible cosine chromosome may have no segments. A reader that
                    # does request it will use the normal on-demand dump and error path.
                    return chrom, None, used
                # The converter stamps its temporary gzip with the current time. Fix just the
                # header timestamp so reruns publish the same content with the original compression.
                with path.open('r+b') as stream:
                    stream.seek(4)
                    stream.write(bytes(4))
                dest = ctx.staging / f'reference-{index}.matrix.gz'
                move(path, dest)
                return chrom, dest.name, used

            workers = min(4, ctx.nproc, ctx.job_cores or ctx.nproc, len(scope))
            with ThreadPoolExecutor(workers) as pool:
                for chrom, filename, used in pool.map(prepare, enumerate(scope)):
                    if filename is not None:
                        files[chrom] = filename
                        commands[chrom] = used

    path = write_json(ctx, 'prepared-reference.json', files)
    facts = {'source_hash': reference.facts['content_hash'], 'normalization': norm, 'prepared_chromosomes': files}
    return output('reference', path, facts, stats={'n_chromosomes': len(files), 'container_commands': commands})
