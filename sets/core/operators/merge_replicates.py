"""Merge the selected raw matrix layers: the counts of the replicates are added pixel by pixel into one cooler. It does not
balance; the rebalancing step that follows does (rebalance_matrix)."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import cooler
import h5py
from . import _chromnames
from ._common import content_facts, output, write_json


def blank_creation_date(path):
    """cooler stamps every file it writes with the wall-clock time (creation-date); blank it in
    place so the same content gives the same bytes, and so the same object id. Deleting the
    attribute instead leaves the old timestamp bytes in the file."""
    with h5py.File(path, 'r+') as f:
        f.attrs.modify('creation-date', '')


def _chromosome_renames(matrices):
    """Plan spelling changes only when they preserve the ordered chromosomes and lengths."""
    chromsizes = [cooler.Cooler(obj.uri).chromsizes.to_dict() for obj in matrices]
    target = chromsizes[0]
    renames = [_chromnames.rename(sizes, target, lengths=sizes) for sizes in chromsizes]
    for sizes, mapping in zip(chromsizes, renames):
        spelled = [(mapping.get(name, name), length) for name, length in sizes.items()]
        if spelled == list(target.items()):
            continue
        groups = {}
        for obj, chroms in zip(matrices, chromsizes):
            groups.setdefault(tuple(chroms), []).append(obj.facts.get('sample') or obj.object_id)
        if len(groups) == 1:
            raise ValueError('merge_replicates: the maps have different chromosome lengths, and '
                             'cooler.merge_coolers adds the maps on one bin table, names included')
        shown = '; '.join(f"{', '.join(samples)}: {_chromnames.show(names)}" for names, samples in groups.items())
        raise ValueError(f'merge_replicates: the maps spell their chromosomes differently ({shown}), and '
                         'cooler.merge_coolers adds the maps on one bin table, names included. Register '
                         'the maps with one spelling, or compare them through an operator that reads each map under its '
                         'own names')
    return renames


def run(ctx, inputs, params, *, pixels=None):
    matrices = inputs['matrices']
    renames = _chromosome_renames(matrices)
    path = ctx.staging / 'merged.cool'
    ctx.staging.mkdir(parents=True, exist_ok=True)
    members = [s for obj in matrices for s in obj.facts.get('members', [obj.facts['sample']])]
    condition = params.get('condition') or matrices[0].facts['condition']
    facts = {'sample': params.get('sample') or f'merged_{condition}', 'condition': condition, 'members': members,
             'source_matrices': [obj.object_id for obj in matrices]}
    uris = [obj.uri for obj in matrices]
    renamed = {}
    with ExitStack() as stack:
        if any(renames):
            ctx.tmp.mkdir(parents=True, exist_ok=True)
            copies = Path(stack.enter_context(TemporaryDirectory(prefix='merge-replicates-', dir=ctx.tmp)))
            for i, (obj, mapping) in enumerate(zip(matrices, renames)):
                if not mapping:
                    continue
                uri = str(copies / f'{i}.cool')
                cooler.fileops.cp(obj.uri, uri)
                cooler.rename_chroms(cooler.Cooler(uri), mapping)
                uris[i] = uri
                renamed.setdefault(obj.facts['sample'], {}).update(mapping)
        if pixels is not None:
            bins = cooler.Cooler(uris[0]).bins()[:][['chrom', 'start', 'end']]
            cooler.create_cooler(str(path), bins, pixels, ordered=True, dtypes={'count': 'int64'},
                                 metadata=content_facts(facts))
        else:
            cooler.merge_coolers(str(path), uris, params['chunksize'],
                                 columns=['count'], dtypes={'count': 'int64'}, metadata=content_facts(facts))
    blank_creation_date(path)
    clr = cooler.Cooler(str(path))
    facts['binning'] = {'bin_size': int(clr.binsize)}
    facts['reference'] = matrices[0].facts['reference']
    if renamed:
        facts['renamed_chroms'] = renamed
    write_json(ctx, 'merge.json', dict(facts, sum=int(clr.info['sum'])))
    settings = {'cooler.merge_coolers dtypes': {'count': 'int64'}}
    stats = {'n_members': len(members), 'sum': int(clr.info['sum']), 'settings': settings}
    if renamed:
        stats['renamed_chroms'] = renamed
        settings['Chromosomes renamed before pooling'] = renamed
    # sample/condition left null take the merged label and the first matrix's condition.
    effective = {key: facts[key] for key in ('sample', 'condition') if not params.get(key)}
    if effective:
        stats['effective_params'] = effective
    return output('matrix', path, facts=facts, stats=stats)
