"""Reference PC1 classes: the quartile rule is run by the lab's classifyCompartment.py in the CustardPy image; the
sign-separated alternative is computed here."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from ._common import COORDS, one, outputs, read_table, write_table

CLASSES = ('StrongA', 'WeakA', 'WeakB', 'StrongB')
PROGRAM_NAMES = {'Strong A': 'StrongA', 'Weak A': 'WeakA', 'Weak B': 'WeakB', 'Strong B': 'StrongB'}
MISSING = ('StrongB', 'unclassified')


def classify(frame, regions, method='quartile', quantile=0.5, missing='StrongB'):
    """In-process classification. missing: the class of a bin without a finite PC1: StrongB (what classifyCompartment.py
    does: NaN fails every `>` test and falls to the default) or unclassified (the earlier 2023 version, and the
    authors' saved class files)."""
    if method not in ('quartile', 'signed') or not 0 < quantile < 1:
        raise ValueError('class_method must be quartile or signed; sign_quantile must be in (0,1)')
    if missing not in MISSING:
        raise ValueError(f'missing_class must be one of {MISSING}')
    out = frame[COORDS + ['E1']].copy()
    if out.duplicated(COORDS).any():
        raise ValueError('reference PC1 has duplicate coordinates')
    out['class'] = 'unclassified'
    out['region'] = ''
    out['classification_status'] = 'outside_view'
    cuts = []
    for chrom, start, end, name in regions:
        mask = out.chrom.eq(chrom) & out.start.ge(start) & out.end.le(end)
        if (mask & out.region.ne('')).any():
            raise ValueError('reference PC1 regions overlap')
        out.loc[mask, 'region'] = name
        e = pd.to_numeric(out.loc[mask, 'E1'], errors='raise')
        finite = np.isfinite(e)
        values = e[finite]
        q25, q50, q75 = values.quantile([0.25, 0.5, 0.75]).tolist()
        pos = values[values > 0].quantile(quantile)
        neg = values[values < 0].quantile(1 - quantile)
        classes = pd.Series('unclassified', index=e.index)
        if method == 'quartile':
            classes.loc[finite] = np.select([values > q75, values > q50, values > q25],
                                            CLASSES[:3], default=CLASSES[3])
            if missing == 'StrongB':
                classes.loc[~finite] = 'StrongB'
        else:
            classes.loc[finite & e.gt(0)] = np.where(e[finite & e.gt(0)] > pos, 'StrongA', 'WeakA')
            classes.loc[finite & e.lt(0)] = np.where(e[finite & e.lt(0)] < neg, 'StrongB', 'WeakB')
        out.loc[mask, 'class'] = classes
        out.loc[mask, 'classification_status'] = np.where(~finite, 'missing_pc1',
            np.where(classes.eq('unclassified'), 'zero_pc1', 'classified'))
        cuts.append(dict(region=name, n_finite=len(values), q25=q25, q50=q50, q75=q75,
                         positive_cutoff=pos, negative_cutoff=neg, class_method=method))
    return out, pd.DataFrame(cuts)


def program_classes(ctx, track, regions, size):
    """classifyCompartment.py (the image's) on each region's PC1, one value per line in bin order; its All.bed gives
    the class of each line. Returns {region name: [class per row of the region]}."""
    def one_region(region):
        chrom, start, end, name = region
        rows = track.loc[track.chrom.eq(chrom) & track.start.ge(start) & track.end.le(end)]
        values = pd.to_numeric(rows.E1, errors='raise').where(lambda v: np.isfinite(v))
        work = ctx.tmp / 'classify' / str(name)
        work.mkdir(parents=True)
        eigen = work / 'eigen.txt'
        eigen.write_text(''.join('nan\n' if pd.isna(v) else repr(float(v)) + '\n' for v in values))
        ctx.container.run('classify', dict(eigen=eigen, prefix=work / 'out', chrom=chrom, resolution=size),
                          read=[], log_name=f'classify-{name}')
        table = pd.read_csv(work / 'out.All.bed', sep='\t', header=None, names=['chrom', 'start', 'end', 'class'])
        if len(table) != len(rows):
            raise ValueError(f'classifyCompartment.py returned {len(table)} classes for {len(rows)} bins of {name}')
        return name, table['class'].map(PROGRAM_NAMES).tolist(), rows.index
    with ThreadPoolExecutor(max_workers=max(1, min(8, ctx.nproc))) as pool:
        return list(pool.map(one_region, regions))


def run(ctx, inputs, params):
    obj = one(inputs, 'track')
    oriented = obj.facts.get('orientation', {}).get('oriented_regions', {})
    if not oriented or not all(oriented.values()):
        raise ValueError('Reference PC1 must have a supported GC orientation in every requested region')
    regions = obj.facts['regions']['regions']
    track = read_table(obj.path)[0]
    missing = params['missing_class']
    bins, cuts = classify(track, regions, params['class_method'], params['sign_quantile'], missing)
    stats = {}
    if params['class_method'] == 'quartile':
        size = int((track.end - track.start).mode().iloc[0])
        checked = 0
        for name, from_program, index in program_classes(ctx, track, regions, size):
            frame_rows = bins.loc[index]
            program = pd.Series(from_program, index=index)
            if missing == 'unclassified':
                program = program.where(np.isfinite(pd.to_numeric(frame_rows.E1)), 'unclassified')
            if not program.equals(frame_rows['class']):
                raise ValueError(f'classifyCompartment.py and the in-process quartile rule disagree in {name} '
                                 f'at {int((program != frame_rows["class"]).sum())} bins')
            checked += len(program)
        bins['class_source'] = 'classifyCompartment.py'
        stats['container_checked_bins'] = checked
    else:
        bins['class_source'] = 'in-process signed rule'
        stats['unused_params'] = {'missing_class': 'the signed rule leaves a bin without a finite PC1 unclassified'}
    where = 'result/compartment_reference_classes'
    (ctx.staging / where).mkdir(parents=True)
    meta = dict(obj.facts, reference_pc1=obj.object_id, parameters=params,
                quantile_scope=('all finite PC1 in each eigenvector view region' if params['class_method']=='quartile' else 'positive and negative finite PC1 separately within each eigenvector view region'), zero_policy=(
                    'lower quartile class at ties' if params['class_method'] == 'quartile' else 'unclassified'),
                missing_policy=('bins without a finite PC1 are ' + ('StrongB (as classifyCompartment.py)' if missing == 'StrongB' and params['class_method'] == 'quartile' else 'unclassified')))
    return outputs({'bins': write_table(ctx, where + '/bins.parquet', bins, meta, tsv=True),
                    'cutoffs': write_table(ctx, where + '/cutoffs.parquet', cuts, meta, tsv=True)},
                   {'bins': meta, 'cutoffs': meta}, stats=stats | (
                       {'unused_params': {'sign_quantile': 'quartile method uses source q25/q50/q75'}}
                       if params['class_method'] == 'quartile' else {}))
