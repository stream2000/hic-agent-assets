"""An externally computed PC1 (a registered signal track, e.g. HiC1Dmetrics `h1d one PC1`) as the reference compartment
track. Consumer side only: compartment_call is not involved. The PC1 is read as given (never recomputed, never
re-signed); its Pearson correlation with the assembly's GC track is recorded per region in the same facts
compartment_call writes, so the pc1_orientation check and the class step see it like a computed E1."""
import numpy as np
import pandas as pd

from ._common import COORDS, chromsizes, one, output, read_table, write_table
from .eigs_cis import gc_correlations, withhold_e1
from .overview_science import gc


def signal_values(obj):
    """(frame chrom/start/end/value) of a registered signal track: the value sits in the side table."""
    frame = read_table(obj.path)[0]
    if 'value' not in frame:
        frame['value'] = read_table(obj.path.parent / 'annotations.parquet')[0]['value'].to_numpy()
    return frame[COORDS + ['value']]


def bin_size(frame):
    widths = (frame.end - frame.start)
    size = int(widths.mode().iloc[0])
    return size


def run(ctx, inputs, params):
    obj = one(inputs, 'signal')
    if params['view'] != 'chrom':
        raise ValueError('an external PC1 track gives one value per bin, no arm table is read: view must be chrom '
                         f"(got {params['view']!r})")
    if obj.facts.get('coordinate_system') != '0-based-half-open':
        raise ValueError('an external PC1 track must declare coordinate_system=0-based-half-open')
    frame = signal_values(obj).astype({'chrom': str, 'start': 'int64', 'end': 'int64'})
    values = pd.to_numeric(frame.value, errors='raise')
    if np.isinf(values).any():
        raise ValueError('an external PC1 track must be finite or missing (nan), never infinite')
    frame = frame.assign(E1=values.astype(float)).drop(columns='value')
    if frame.duplicated(COORDS).any():
        raise ValueError('an external PC1 track has duplicate bins')
    size = bin_size(frame)
    lengths = chromsizes(ctx, obj, names=pd.unique(frame.chrom)).to_dict()
    chroms = [c for c in (params['chroms'] or list(pd.unique(frame.chrom))) if c in set(frame.chrom)]
    if not chroms:
        raise ValueError('the external PC1 track has none of the requested chromosomes')
    frame = frame.loc[frame.chrom.isin(chroms)].copy()
    # A bin grid that runs past a chromosome end (HiC1Dmetrics writes whole bins) is cut at the end, as a cooler's
    # last bin is; the number of bins cut is recorded.
    past = frame.end.gt(frame.chrom.map(lengths))
    frame['end'] = np.minimum(frame.end, frame.chrom.map(lengths)).astype('int64')
    if (frame.end <= frame.start).any():
        raise ValueError('an external PC1 bin starts at or past its chromosome end: not this assembly')
    frame = frame.sort_values(COORDS, kind='stable').reset_index(drop=True)
    view = pd.DataFrame([(c, 0, int(lengths[c]), c) for c in chroms], columns=COORDS + ['name'])
    phase = gc(ctx, obj, size)[COORDS + ['GC']]
    correlations = gc_correlations(frame, phase, view)
    frame, withheld = withhold_e1(frame, view, correlations, params.get('e1_on_mismatch', 'withhold'))
    declared = {k: obj.facts.get(k) for k in ('signal_name', 'signal_unit', 'signal_normalization', 'source', 'cell')}
    facts = dict(sample=obj.facts.get('sample'), condition=obj.facts.get('condition'), source_matrix=None,
                 members=[obj.facts.get('sample')], orientation_basis='GC', correlation_metric='spearman', axis_candidates=1,
                 orientation=dict(rule='the external PC1 is used as given; its sign is not changed. The Spearman ρ of '
                                       'the PC1 with GC is recorded per region and the PC1 counts as oriented in a '
                                       'region where ρ > 0',
                                  reason='A compartments are GC- and gene-rich',
                                  aligned='as supplied; checked against the same GC track as computed tracks',
                                  oriented_regions={n: (v['E1'] is not None and v['E1'] > 0)
                                                    for n, v in correlations.items()}),
                 regions={'view': 'chrom', 'regions': view.values.tolist()},
                 eigvec_index={str(n): 1 for n in view.name}, random_seed=None, gc_correlation=correlations,
                 axis='external', pc1_source=dict(kind='external signal track', object=obj.object_id, **declared),
                 reference={'assembly': obj.facts['reference']['assembly'],
                            'chroms': [[c, int(n)] for c, n in lengths.items()], 'lengths': 'exact'},
                 binning={'bin_size': size})
    if withheld:
        facts['e1_withheld'] = withheld
    return output('track', write_table(ctx, 'pc1.parquet', frame, facts), facts=facts,
                  stats={'n_bins': len(frame), 'n_missing_bins': int(frame.E1.isna().sum()),
                         'n_bins_cut_at_chromosome_end': int(past.sum()),
                         'n_e2_stronger_regions': 0, 'n_axis_switched_regions': 0, 'n_e1_withheld_regions': len(withheld)})
