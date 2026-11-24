"""Rescaled local pileup of a set of domains, per sample: coolpuppy (coolpup.py --local --rescale) in the CustardPy image.

Every domain is rescaled with its flanks to one square (rescale_size bins, rescale_flank domain sizes on each side) and
the windows are averaged; the expected is coolpup.py's own default (randomly shifted control windows, nshifts per
domain) or, with expected_model cis_expected, the cooltools cis expected (balanced.avg) passed to the same coolpuppy pileup API used by the CLI.
The domains are a domain/TAD set, or the intervals between adjacent boundaries of a boundary set within the expected
table's view regions (as measure_domains forms them). `pile_up` is the shared part; the lab operator
compartment_domain_pileup calls it with the domains of a table, one group per annotation class."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from . import _chromnames
from ._condition_rows import own_rows
from ._common import COORDS, identity, one, outputs, read_table, with_identity, write_table
from .tad_strength import reference_domains

DUMP = Path(__file__).with_name('coolpup_dump.py')
PILEUP_EXPECTED = Path(__file__).with_name('coolpup_expected.py')
METRICS = ('domain_oe', 'center_oe')
MODELS = ('shifted_controls', 'cis_expected')
COOLPUP_KEYS = ('rescale_size', 'rescale_flank', 'minshift', 'maxshift', 'ignore_diags')


def cooler_chrom(chrom, names):
    """The spelling of a chromosome in the cooler: as given, else without or with the `chr` prefix (a Juicer .hic names
    its chromosomes 1..22, X, the registered domains chr1..; coolpup.py needs the cooler's own names)."""
    return _chromnames.rename([chrom], list(names)).get(chrom, chrom)


def block(size, flank):
    """Start and stop of the domain block in the rescaled matrix: the window is the domain plus flank (a multiple of the
    domain size) on each side, size bins in all."""
    unit = size / (1 + 2 * flank)
    return int(round(flank * unit)), int(round((flank + 1) * unit))


def metrics(matrix, flank):
    n = matrix.shape[0]
    lo, hi = block(n, flank)
    mid = n // 2
    return {'domain_oe': float(np.nanmean(matrix[lo:hi, lo:hi])),
            'center_oe': float(np.nanmean(matrix[mid - 1:mid + 2, mid - 1:mid + 2]))}


def pile_up(ctx, cool, weight, obj, groups, params, how, directory, read, expected=None, scope='of the set'):
    """One sample: `groups` maps a label to its domains (chrom, start, end, sorted, unique); each label is its own
    coolpup.py process (-p 1), side by side. `expected`: (table, view) of the cis expected for expected_model
    cis_expected, else None. Writes result/<directory>/<sample>/{summary,pileups}.parquet (+ tsv)."""
    names = set(cooler.Cooler(cool).chromnames)
    rows, matrices, counts = [], [], {}
    extra = []
    if expected is not None:
        table, view = expected
        exp_path = ctx.tmp / 'pileup' / 'expected.tsv'
        exp_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(exp_path, sep='\t', index=False)
        view_path = ctx.tmp / 'pileup' / 'view.bed'
        pd.DataFrame(view, columns=COORDS + ['name']).assign(
            chrom=lambda f: f.chrom.map(lambda c: cooler_chrom(c, names))).to_csv(view_path, sep='\t', index=False, header=False)
        extra = [exp_path, view_path]

    def pile(label):
        """One class: its own coolpup.py process (-p 1) and its own dump. A pileup is a sum over domains of windows whose
        control shifts are random draws; with coolpup.py -p 2 or more the pool workers inherit the seeded generator and
        each domain's draws depend on which worker takes it (a scheduling order), so the same inputs and seed gave
        different pileups on every run (nproc 2: five runs, five different pileups.tsv; nproc 1: five runs, one
        pileups.tsv; readouts differ by up to 0.01). The cores go to the groups instead, side by side."""
        part = groups[label]
        if not len(part):
            return label, part, None, None
        work = ctx.tmp / 'pileup' / label
        work.mkdir(parents=True, exist_ok=True)
        bed = work / 'domains.bed'
        # coolpuppy sniffs the header: a single data row is otherwise mistaken for
        # column names and the only domain disappears before pileup.
        part.assign(chrom=part.chrom.map(lambda c: cooler_chrom(c, names))).to_csv(bed, sep='\t', index=False)
        fields = dict(cool=cool, bed=bed, weight=weight, out=work / 'pileup.clpy',
                      **{k: params[k] for k in COOLPUP_KEYS})
        if expected is None:
            ctx.container.run('pileup', dict(fields, nshifts=params['nshifts'], seed=params['seed']), read=read,
                              log_name=f'pileup-{label}')
        else:
            ctx.container.run('pileup_expected', dict(fields, script=PILEUP_EXPECTED, expected=extra[0], view=extra[1]), read=read,
                              log_name=f'pileup-{label}')
        ctx.container.run('dump', dict(script=DUMP, clpy=work / 'pileup.clpy', matrix=work / 'matrix.txt', info=work / 'info.json'),
                          read=read, log_name=f'dump-{label}')
        return label, part, np.loadtxt(work / 'matrix.txt'), json.loads((work / 'info.json').read_text())

    labels = list(groups)
    with ThreadPoolExecutor(max_workers=max(1, min(int(ctx.nproc), len(labels)))) as pool:
        done = list(pool.map(pile, labels))
    for label, part, matrix, info in done:
        if matrix is None:
            continue
        counts[label] = info['n']
        for name, value in metrics(matrix, params['rescale_flank']).items():
            rows.append(dict(sample=obj.facts['sample'], condition=obj.facts['condition'], annotation=label,
                             metric=json.dumps([name, label], separators=(',', ':')), value=value,
                             n_features=len(part), n_eligible=info['n'], n_common=info['n']))
        long = pd.DataFrame(matrix).stack(dropna=False).rename('value').reset_index().rename(columns={'level_0': 'row', 'level_1': 'col'})
        matrices.append(long.assign(sample=obj.facts['sample'], condition=obj.facts['condition'], annotation=label))
    summary = pd.DataFrame(rows)
    pileups = pd.concat(matrices, ignore_index=True)[['sample', 'condition', 'annotation', 'row', 'col', 'value']]
    control = 'random shifted controls' if expected is None else 'the cooltools cis expected (balanced.avg), coolpuppy with a typed view'
    meta = dict(sample=obj.facts['sample'], condition=obj.facts['condition'], parameters=params,
                matrix_source=how, weight=weight, windows_piled=counts,
                rule=f'coolpup.py (coolpuppy 1.1.0, CustardPy image) --local --rescale on the fixed domains {scope}; O/E by {control}; '
                     'domain_oe = mean of the domain block of the rescaled matrix, center_oe = mean of the '
                     'central 3 x 3 pixels; pixels in the masked near-diagonal band (0 in coolpuppy\'s output) are left out as NaN')
    window = params.get('window')
    ident = identity(params, window_bp=None if window is None else int(window))
    summary, pileups = with_identity(summary, ident), with_identity(pileups, ident)
    # several windows (domains cut at the boundaries of each) are written to their own subdirectory, as measure_domains does
    where = f'result/{directory}/' + ('' if window is None else f'w{int(window)}/')
    name = str(obj.facts['sample'])
    (ctx.staging / where / name).mkdir(parents=True, exist_ok=True)
    return outputs({'summary': write_table(ctx, where + f'{name}/summary.parquet', summary, meta, tsv=True),
                    'pileups': write_table(ctx, where + f'{name}/pileups.parquet', pileups, meta, tsv=True)},
                   {'summary': meta, 'pileups': meta},
                   stats={'windows_piled': counts,
                          **({'unused_params': {k: 'expected_model cis_expected: coolpup.py draws no shifted controls'
                                                for k in ('nshifts', 'minshift', 'maxshift', 'seed')}} if expected is not None else {})})


def domains_of(obj, view, chroms):
    """The domains of a domain/TAD set as given, or the intervals between adjacent boundary starts within each view
    region of a boundary set (no terminal domains), as measure_domains forms them; (chrom, start, end) sorted, unique."""
    frame = read_table(obj.path)[0]
    if obj.type == 'boundary_set':
        frame = reference_domains(frame, view)
    frame = frame[COORDS].copy()
    frame['chrom'] = frame.chrom.astype(str)
    if chroms:
        frame = frame.loc[frame.chrom.isin(chroms)]
    return frame.drop_duplicates().sort_values(COORDS, kind='stable')


def run(ctx, inputs, params):
    # a per-condition domain set (condition_boundaries): this sample's condition and window only
    inputs = own_rows(ctx, inputs, params)
    obj, domains = one(inputs, 'matrix'), one(inputs, 'domains')
    if params['expected_model'] not in MODELS:
        raise ValueError(f"expected_model is {' or '.join(MODELS)}; got {params['expected_model']!r}")
    given = inputs.get('expected') or []
    clr = cooler.Cooler(obj.uri)
    table = view = settings = None
    if given:
        table, settings = read_table(given[0].path)
        view = pd.DataFrame(settings['view_regions'], columns=COORDS + ['name'])
    else:
        view = pd.DataFrame({'chrom': clr.chromnames, 'start': 0, 'end': clr.chromsizes.astype('int64').to_numpy(),
                             'name': clr.chromnames})
    if params['expected_model'] == 'cis_expected' and not given:
        raise ValueError('expected_model cis_expected needs the sample\'s cis expected table (input expected)')
    if params['expected_model'] == 'cis_expected' and settings['weight_column'] != params['weight']:
        raise ValueError(f"the expected table was balanced with {settings['weight_column']!r}, the pileup with {params['weight']!r}")
    frame = domains_of(domains, view, params['chroms'])
    read = [DUMP.parent, Path(obj.uri.split('::')[0])]
    pile_args = (table, view.values.tolist()) if params['expected_model'] == 'cis_expected' else None
    return pile_up(ctx, obj.uri, params['weight'], obj, {'all': frame}, params, 'cooler as registered', 'domain_pileup', read,
                   expected=pile_args)
