"""Domain-rescaled local pileup of intra-domain O/E per sample and annotation class: coolpuppy in the CustardPy image.

The pileup itself is the core operator's (domain_pileup.pile_up); this entry reads the annotation table, makes one group
of fixed domains per class and converts a Juicer .hic to a cooler first."""
import cooler

from ._common import COORDS, one, read_table
from .domain_pileup import DUMP, pile_up


def cooler_for(ctx, obj, params, read):
    """(uri for coolpup.py, how it was made). A cooler/mcool is read as it is; a Juicer .hic is converted by hictk (in
    the image) to a cooler at the resolution, with the .hic's normalization vector as the weight column."""
    from pathlib import Path
    if obj.type == 'hic_file':
        out = ctx.tmp / 'hic2cool' / (str(obj.facts['sample']) + '.cool')
        out.parent.mkdir(parents=True, exist_ok=True)
        read.append(obj.path)
        ctx.container.run('hic_to_cool', dict(hic=obj.path, cool=out, resolution=params['resolution'],
                                              normalization=params['hic_normalization'], nproc=max(2, ctx.nproc)),
                          read=[obj.path], log_name='hictk')
        have = list(cooler.Cooler(str(out)).bins().columns[3:])
        if params['hic_normalization'] not in have:
            raise ValueError(f"the .hic has no {params['hic_normalization']} normalization vector at {params['resolution']} "
                             f"(hictk convert kept {have}); choose hic_normalization among the vectors the .hic has "
                             f"(`hictk dump -t normalizations --resolution R file.hic`)")
        return str(out), 'hictk convert of the .hic', params['hic_normalization']
    read.append(Path(obj.uri.split('::')[0]))
    return obj.uri, 'cooler as registered', params['weight']


def run(ctx, inputs, params):
    obj, annotations = one(inputs, 'matrix'), read_table(one(inputs, 'annotations').path)[0]
    if params['resolution'] is None and obj.type == 'hic_file':
        raise ValueError('a .hic needs the resolution to convert at (resolution)')
    read = [DUMP.parent]
    cool, how, weight = cooler_for(ctx, obj, params, read)
    groups = {}
    for label in params['classes']:
        part = (annotations.loc[~annotations.annotation.eq('excluded_by_chroms')] if label == 'all'
                else annotations.loc[annotations.annotation.eq(label)])
        if params['chroms']:
            part = part.loc[part.chrom.isin(params['chroms'])]
        groups[label] = part[COORDS].drop_duplicates().sort_values(COORDS, kind='stable')
    return pile_up(ctx, cool, weight, obj, groups, params, how, 'compartment_domain_pileup', read, scope='of each class')
