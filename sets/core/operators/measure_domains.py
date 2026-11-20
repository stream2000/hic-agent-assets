"""Measure fixed domains: per-sample mean O/E inside each domain (measure_features' domain mode).

domains is a domain set, a TAD set (Arrowhead domains or an imported TAD list: its intervals as given, each inside one
view region; intra and domain_score only), or a boundary set whose adjacent starts within each view region make the domains
(the original behaviour; no terminal domains). readout=adjacent instead reads the block between two adjacent
domains of one view region (rows in the first, columns in the second): the mean of its finite O/E pixels, the
same ObsExpSnipper, expected and diagonal mask as the intra-domain mean. readout=domain_score reads the
domain score of Krijger 2016: the balanced contacts with both ends in the domain over all balanced cis contacts
with at least one end in it (the whole chromosome), each pixel once, diagonals below ignore_diags left out."""
from pathlib import Path
from types import SimpleNamespace

import cooler
import numpy as np
import pandas as pd
from cooltools.api.snipping import ObsExpSnipper

from . import measure_features
from ._common import COORDS, identity, one, outputs, read_table, with_identity, write_table
from ._relocate import drop, relocate
from .overview_science import BEDPE, safe
from .tad_strength import reference_domains

READOUTS = ('intra', 'adjacent', 'domain_score')


def run(ctx, inputs, params):
    readout = params.get('readout', 'intra')
    if readout not in READOUTS:
        raise ValueError(f"readout is one of {', '.join(READOUTS)}; got {readout!r}")
    if readout != 'intra':
        result = (block_readout if readout == 'adjacent' else score_readout)(ctx, inputs, params)
        if params.get('window') is not None:
            _label_window(ctx, result, int(params['window']))
        return result
    domains = inputs['domains'][0]
    if domains.type == 'tad_set':
        domains = staged_intervals(ctx, inputs, domains)
    slots = {'domains': [domains], 'boundaries': []} if domains.type == 'domain_set' else {'domains': [], 'boundaries': [domains]}
    result = measure_features.run(ctx, {'matrices': inputs['matrix'], 'expecteds': inputs['expected'], **slots},
                                  dict({k: v for k, v in params.items() if k != 'readout'}, feature_kind='domain',
                                       window=None, support_fraction=None))
    drop(ctx, result.files['support'], result.files['cells'])
    result.files = {name: result.files[name] for name in ('values', 'summary')}
    result.facts = {name: result.facts[name] for name in ('values', 'summary')}
    relocate(ctx, result, 'measure_features', 'measure_domains')
    if params.get('window') is not None:
        _label_window(ctx, result, int(params['window']))
    # The domain mode's unused list names the loop- and boundary-mode parameters, which this action does not have.
    result.stats.pop('unused_params', None)
    return result


def _label_window(ctx, result, window):
    """Move result/measure_domains/<key>_<sample>/ under w<window>/ and add the window_bp column after the
    identity columns (branch, depth_seed, analysis), as the boundary and pair tables carry it."""
    root = ctx.staging / 'result' / 'measure_domains'
    target = root / f'w{window}'
    target.mkdir()
    for folder in [p for p in root.iterdir() if p != target]:
        folder.rename(target / folder.name)
    for path in target.rglob('*.parquet'):
        frame, meta = read_table(path)
        ident = [c for c in ('branch', 'depth_seed', 'analysis') if c in frame]
        frame.insert(len(ident), 'window_bp', window)
        write_table(ctx, str(path.relative_to(ctx.staging)), frame, meta, tsv=path.with_suffix('.tsv').exists())
    result.files = {slot: target / Path(path).relative_to(root) for slot, path in result.files.items()}


def masked_pixels(rows, cols, gap, min_diag):
    """Pixels of a rows x cols block whose first row starts `gap` bins before its first column that lie on a
    diagonal >= min_diag (the pixels the snipper can return)."""
    r, c = np.indices((rows, cols))
    return int(((c + gap - r) >= min_diag).sum())


def block_readout(ctx, inputs, params):
    """readout=adjacent: mean finite O/E of the block between each two adjacent fixed domains (domain i rows x
    domain i+1 columns) within one view region; a sample's reading is the equal-weight mean over the pairs."""
    obj, expected = one(inputs, 'matrix'), one(inputs, 'expected')
    table, settings = read_table(expected.path)
    view = pd.DataFrame(settings['view_regions'], columns=COORDS + ['name'])
    reference, domains = fixed_domains(inputs, view)
    if reference.type == 'tad_set':
        raise ValueError('readout=adjacent reads the block between two neighbouring domains of a tiling; a TAD set '
                         '(Arrowhead domains, an imported TAD list) can nest and leave gaps, so its intervals have no '
                         'defined neighbours: give a domain set or a boundary set, or use readout intra or domain_score')
    snipper = ObsExpSnipper(cooler.Cooler(obj.uri), table, view_df=view,
                            cooler_opts={'balance': settings['weight_column']},
                            min_diag=settings['ignore_diags'], expected_value_col='balanced.avg')
    size = int(settings['bin_size'])
    rows = []
    for region, group in domains.groupby('region', sort=False):
        group = list(group.sort_values('start').itertuples())
        selected = snipper.select(region, region)
        for left, right in zip(group, group[1:]):
            snippet = snipper.snip(selected, region, region, (left.start, left.end, right.start, right.end))
            finite = snippet[np.isfinite(snippet)]
            total = masked_pixels(snippet.shape[0], snippet.shape[1], (right.start - left.start) // size,
                                  settings['ignore_diags'])
            rows.append((left.chrom, left.start, left.end, right.chrom, right.start, right.end, region,
                         float(finite.mean()) if len(finite) else np.nan, len(finite), total))
    pairs = pd.DataFrame(rows, columns=BEDPE + ['region', 'value', 'n_valid', 'n_total'])
    definition = dict(expected=expected.object_id, bin_size=size, view=settings['view'],
                      weight=settings['weight_column'], ignore_diags=settings['ignore_diags'],
                      expected_value_col='balanced.avg', smooth=settings['smoothed'],
                      domains=('provided domain intervals within expected view regions' if reference.type in ('domain_set', 'tad_set')
                               else 'adjacent reference boundary starts within each expected view region; no terminal domains'),
                      block='rows in domain i, columns in domain i+1, adjacent within one view region',
                      aggregation='mean of finite per-block pixel O/E means; equal block weight')
    return write_readout(ctx, obj, reference, params, pairs[BEDPE], pairs.region.to_numpy(), 'adjacent_domain_oe',
                         pairs.value.to_numpy(), pairs.n_valid.to_numpy(), pairs.n_total.to_numpy(), definition,
                         {'ObsExpSnipper min_diag': settings['ignore_diags'],
                          'diagonal mask source': settings.get('diagonal_mask_source', 'expected table ignore_diags')})

def interval_domains(frame, view):
    """A TAD set's intervals (Arrowhead domains, an imported TAD list) as fixed domains, as given: each interval that lies
    inside one view region takes that region's name; an interval crossing a region edge (a centromere with arms) cannot
    be read with one region's expected and is left out. Exact duplicates are read once."""
    frame = frame[COORDS].astype({'chrom': str}).drop_duplicates().reset_index(drop=True)
    region = np.full(len(frame), None, dtype=object)
    for r in view.itertuples(index=False):
        inside = frame.chrom.eq(str(r.chrom)) & frame.start.ge(r.start) & frame.end.le(r.end)
        region[(inside & pd.isna(pd.Series(region))).to_numpy()] = r.name
    out = frame.assign(region=region)
    return out.loc[out.region.notna()].sort_values(['chrom', 'start', 'end'], kind='stable').reset_index(drop=True)


def staged_intervals(ctx, inputs, reference):
    """The intra readout reads a domain set from a file: the TAD set's intervals written as one, with its object id."""
    _, settings = read_table(one(inputs, 'expected').path)
    view = pd.DataFrame(settings['view_regions'], columns=COORDS + ['name'])
    path = Path(ctx.tmp) / 'tad_intervals.parquet'
    interval_domains(read_table(reference.path)[0], view).to_parquet(path, index=False)
    return SimpleNamespace(type='domain_set', path=path, object_id=reference.object_id, facts=reference.facts)


def fixed_domains(inputs, view):
    reference = one(inputs, 'domains')
    if reference.type == 'tad_set':
        return reference, interval_domains(read_table(reference.path)[0], view)
    if reference.type == 'domain_set':
        return reference, read_table(reference.path)[0][COORDS + ['region']].copy()
    return reference, reference_domains(read_table(reference.path)[0], view)


def score_readout(ctx, inputs, params):
    """readout=domain_score (Krijger 2016): per domain, sum of balanced pixels with both bins in the domain / sum of
    balanced cis pixels with at least one bin in it (upper triangle of the whole chromosome, each pixel once, the
    diagonals below the expected's ignore_diags left out, NaN pixels at masked bins skipped)."""
    obj, expected = one(inputs, 'matrix'), one(inputs, 'expected')
    _, settings = read_table(expected.path)
    view = pd.DataFrame(settings['view_regions'], columns=COORDS + ['name'])
    reference, domains = fixed_domains(inputs, view)
    domains = domains.reset_index(drop=True)
    clr = cooler.Cooler(obj.uri)
    weight, min_diag = settings['weight_column'], int(settings['ignore_diags'])
    intra = np.zeros(len(domains))
    total = np.zeros(len(domains))
    valid = np.zeros(len(domains), dtype='int64')
    for chrom, group in domains.groupby('chrom', sort=False):
        offset = clr.offset(chrom)
        pixels = clr.matrix(balance=weight, as_pixels=True).fetch(chrom)
        pixels = pixels.loc[(pixels.bin2_id - pixels.bin1_id >= min_diag) & np.isfinite(pixels.balanced)]
        n = clr.extent(chrom)[1] - offset
        label = np.full(n, -1)
        for index, d in group.iterrows():
            label[(d.start // clr.binsize):-(-d.end // clr.binsize)] = index
        a = label[pixels.bin1_id.to_numpy() - offset]
        b = label[pixels.bin2_id.to_numpy() - offset]
        v = pixels.balanced.to_numpy()
        same = (a == b) & (a >= 0)
        intra += np.bincount(a[same], weights=v[same], minlength=len(domains))
        valid += np.bincount(a[same], minlength=len(domains))
        total += np.bincount(a[a >= 0], weights=v[a >= 0], minlength=len(domains))
        other = (b >= 0) & ~same
        total += np.bincount(b[other], weights=v[other], minlength=len(domains))
    with np.errstate(invalid='ignore', divide='ignore'):
        score = np.where(total > 0, intra / total, np.nan)
    size = clr.binsize
    lengths = ((domains.end.to_numpy() + size - 1) // size - domains.start.to_numpy() // size)
    unmasked = np.maximum(0, lengths - min_diag)
    potential = unmasked * (unmasked + 1) // 2
    anchors = pd.DataFrame({f'{c}{side}': domains[c].to_numpy() for side in (1, 2) for c in COORDS})[BEDPE]
    definition = dict(bin_size=int(size), weight=weight, ignore_diags=min_diag, expected=expected.object_id,
                      view=settings['view'],
                      domains=('provided domain intervals within expected view regions' if reference.type in ('domain_set', 'tad_set')
                               else 'adjacent reference boundary starts within each expected view region; no terminal domains'),
                      score='balanced contacts with both bins in the domain / balanced cis contacts with at least one bin in it, whole chromosome, upper triangle, each pixel once',
                      aggregation='mean of finite per-domain scores; equal domain weight')
    return write_readout(ctx, obj, reference, params, anchors, domains.region.to_numpy(), 'domain_score',
                         score, valid, potential, definition, {'domain score diagonal mask': min_diag})


def write_readout(ctx, obj, reference, params, anchors, regions, metric, measured, valid, totals, definition, settings):
    anchors = anchors.copy()
    anchors['feature_id'] = measure_features.feature_ids(anchors)
    sample = obj.facts['sample']
    base = dict(set_id=reference.object_id, feature_id=anchors.feature_id, sample=sample,
                condition=obj.facts.get('condition'), replicate=obj.facts.get('replicate'),
                region_id=regions, common_support_id='')
    measured = np.asarray(measured, dtype=float)
    values = pd.DataFrame(dict(**base, metric=metric, value=measured, n_valid=valid, n_total=totals))
    summary = pd.DataFrame([dict(sample=sample, condition=obj.facts.get('condition'),
                                 replicate=obj.facts.get('replicate'), metric=metric,
                                 value=float(np.nanmean(measured)) if np.isfinite(measured).any() else np.nan,
                                 set_id=reference.object_id, n_features=len(anchors),
                                 n_eligible=int(np.isfinite(measured).sum()), n_valid=int(np.sum(valid)),
                                 n_total=int(np.sum(totals)), common_support_id='')])
    facts = safe(dict(sample=sample, reference_set=reference.object_id, parameters=params,
                      feature_kind='domain', readout=params.get('readout'), definition=definition))
    where = f"result/measure_domains/{params['result_key']}_{sample}/"
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    ident = identity(params)
    files = {name: write_table(ctx, where + name + '.parquet', with_identity(frame, ident), facts, tsv=True)
             for name, frame in (('values', values[measure_features.VALUE_COLUMNS]),
                                 ('summary', summary.reindex(columns=measure_features.SUMMARY_COLUMNS)))}
    write_table(ctx, where + 'anchors.parquet', with_identity(anchors, ident), facts, tsv=True)
    return outputs(files, facts={name: facts for name in files},
                   stats={'n_features': len(anchors), 'n_samples': 1, 'settings': safe(settings)})
