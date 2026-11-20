"""Shared geometry and table operations for the cold-record science primitives."""
import numpy as np
import pandas as pd

from ._common import COORDS, chrom_view, in_data_spelling, output, read_table, reference, write_table

BEDPE = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def gc(ctx, obj, size):
    """The assembly's GC table at size, its chromosomes spelled as obj's matrix spells them (raises when none meet:
    E1 would otherwise be oriented against no GC values)."""
    paths = reference(ctx, obj)['gc']
    table = read_table(paths[size] if size in paths else paths[str(size)])[0]
    return in_data_spelling(ctx, obj, table, f'{size} bp GC table')


def view_for(clr, ctx, obj, params, *, exclude_all_n_arms=True):
    if params['view'] == 'chrom':
        view = chrom_view(clr)
    elif params['view'] == 'arms':
        assembly = obj.facts['reference']['assembly']
        arms = ctx.references.get(assembly, {}).get('arms')
        if not arms:
            raise ValueError(f"view=arms requires a registered arm table for assembly {assembly}")
        view = pd.read_csv(arms, sep='\t', header=None,
                           names=COORDS + ['name'], dtype={'chrom': str})
        view = in_data_spelling(ctx, obj, view, 'arm table', names=dict(clr.chromsizes.astype('int64')))
        view = view.loc[view.chrom.isin(clr.chromnames)].copy()
        view[['start', 'end']] = view[['start', 'end']].astype('int64')
    else:
        raise ValueError(f"unknown view: {params['view']}")
    if params['chroms']:
        view = view.loc[view.chrom.isin(params['chroms'])].reset_index(drop=True)
    if params['view'] == 'arms' and exclude_all_n_arms:
        # Cold record omits all-N acrocentric arms using the 100 kb GC track.
        track = gc(ctx, obj, 100000)
        keep = [np.isfinite(track.loc[track.chrom.eq(r.chrom) & track.start.ge(r.start)
                                      & track.start.lt(r.end), 'GC']).any()
                for r in view.itertuples(index=False)]
        view = view.loc[keep].reset_index(drop=True)
    return view


def diagonal_mask(clr, weight, explicit=None):
    """Analysis mask and its source, following cooltools 0.7.0 eigs_cis when weight metadata is absent.
    The fallback is an analysis convention, not an assertion about how external weights were balanced."""
    if explicit is not None:
        return int(explicit), f'caller min_diag={int(explicit)}'
    with clr.open() as handle:
        if 'bins/' + weight not in handle:
            raise ValueError(f'weight column {weight!r} is missing; set weight to a column present in the matrix')
        value = handle['bins/' + weight].attrs.get('ignore_diags')
    if value is None:
        return 2, (f'ignore_diags missing on bins/{weight}; analysis default 2 from cooltools 0.7.0 '
                   'eigs_cis (eigdecomp.py: weight attrs.get("ignore_diags", 2)); external balancing mask unknown. '
                   'To use the known balancing mask, record ignore_diags on the weight column in a copy before importing it')
    try:
        mask = int(value)
        if mask < 0 or mask != value:
            raise ValueError('not a non-negative integer')
    except (TypeError, ValueError) as error:
        raise ValueError(f'ignore_diags on bins/{weight} must be a non-negative integer; '
                         'record the known mask on the weight column in a copy before importing it') from error
    return mask, f'weight metadata bins/{weight}.ignore_diags={mask}'


def ignored(clr, weight):
    return diagonal_mask(clr, weight)[0]


def metrics(ctx, obj, values, details):
    facts = {'sample': obj.facts['sample'], **details}
    frame = pd.DataFrame([(obj.facts['sample'], key, value) for key, value in values.items()],
                         columns=['sample', 'metric', 'value'])
    return output('metrics', write_table(ctx, 'metrics.parquet', frame, safe(facts), tsv=True),
                  facts=safe(facts), stats={'n_metrics': len(frame)})


def switch(a, b):
    frame = a.merge(b, on=COORDS, suffixes=('_a', '_b'))
    valid = np.isfinite(frame.E1_a) & np.isfinite(frame.E1_b) & frame.E1_a.ne(0) & frame.E1_b.ne(0)
    return {'fraction': float((frame.E1_a[valid].gt(0) != frame.E1_b[valid].gt(0)).mean()),
            'valid_bins': int(valid.sum())}
