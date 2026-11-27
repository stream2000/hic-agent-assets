"""condition_region_maps: one contact map per condition of a region (pair), as a map display reads it, and the log2
ratio of each condition's map over the control's (core group C01).

cooler/mcool maps. Per condition, two or more replicates have their raw counts added and the sum rebalanced as the
replicates' weight column records (raw merge, then rebalance_matrix for the requested regions' chromosomes
with like bound and max_iters 2000, the pooled-map rule of
condition_merged_loops and pooled-reference); a condition with one sample is its own map. Maps of different
conditions are compared at equal depth: with two or more conditions, every map is drawn per chromosome (cis) to the
lowest cis contacts among the maps on the region's chromosomes (downsample_matrix, scope chromosome_cis, one seed) and
rebalanced like the map it came from (rebalance_matrix, cis per chromosome, max_iters 2000), as condition_merged_loops
draws its maps. The region's pixels of every map are cooler_region_matrix's (the same pixel table as
hic_region_matrix gives for a .hic): raw counts, balanced values, or O/E over the map's own cis expected.

values=pearson gives the correlation map of each map (cooler_region_matrix: Pearson correlation between the rows of the
map's O/E over its whole chromosome, Lieberman-Aiden et al. 2009; the expected is the map's own with view=chrom), on the
same merged and equal-depth maps as the other values; no ratio is made of it.

The ratio uses the selected depth. With values=observed, each map is scaled to contacts per 10 million on the first region's chromosome
(CustardPy JuicerMatrix "RPM": x 1e7 / the chromosome matrix sum), then log2((a + p) / (b + p)) pixel by pixel with
the pseudocount p in those units (CustardPy drawSquareRatioPair: log1p of each RPM map, i.e. p = 1), a = the
condition's map, b = the control's. The dense region matrices are cooler's own fetch (0 where no contact, NaN at a
masked bin), so an empty pixel of one map is a 0. With values=oe, each map is divided by its own cis expected
before the ratio, and the pseudocount is in O/E units.

.hic maps (Juicer). A .hic cannot be summed and rebalanced in place, so a condition with two or more .hic replicates
has no merged map (a maps row says so); each sample's own map is the hic_region_matrix table bound to hic_pixels. No
equal-depth draw and no ratio either (both need the counts of a cooler): said in the maps rows.

Converted .hic maps carry the file's stored vector as a multiplicative column (juicer_kr_mult, juicer_scale_mult) and no
ICE weight, and the plan hands that column to normalization. A condition with one sample is read under it. A merged map
and a depth draw hold counts rebalanced with ICE into `weight`: the stored vector does not survive merging or drawing, so
they are read as `weight`, and the maps row says so ("read with the ICE weight"). The ratio compares each map as it was read.

The merged maps and the draws are made under the step's staging area and deleted once read; only the tables are kept."""
import shutil
from dataclasses import replace

import cooler
import numpy as np
import pandas as pd
from scipy import ndimage

from hicagent.asset_api import StepInput

from . import cooler_region_matrix, downsample_matrix, expected, rebalance_matrix
from ._common import outputs, write_table
from . import _chromnames
from ._limits import DataUnavailable
from .condition_merged_loops import _defaults, _merged, equal_depth_params

ID = ['branch', 'depth_seed', 'sample', 'condition', 'n_replicates', 'members', 'map', 'cis_contacts']
MAPS = ID + ['n_pixels', 'not_evaluable']
RATIO_ID = ['branch', 'depth_seed', 'condition', 'sample', 'reference_condition', 'reference_sample']
RATIO = RATIO_ID + cooler_region_matrix.COLUMNS + ['value_a', 'value_b']
PER = 1e7   # CustardPy JuicerMatrix("RPM"): the chromosome matrix scaled to 10 million contacts
HIC_MERGE = ('no merged map: a .hic cannot be summed and rebalanced in place (Juicer keeps its normalization vectors '
             "per file); each replicate's own map is given, or use the cooler/mcool of the same samples")
HIC_COMPARE = ('no equal-depth draw and no ratio for .hic maps: both need the counts of a cooler (downsample_matrix, '
               'rebalance_matrix); use the cooler/mcool of the same samples')


def _own(clr, chrom):
    """The map's own name of a chromosome named as the first map spells it (1 / chr1: _chromnames)."""
    return _chromnames.rename([chrom], {str(c): int(n) for c, n in clr.chromsizes.items()}).get(chrom, chrom)


def _cis(obj, chroms):
    clr = cooler.Cooler(obj.uri)
    return {c: int(downsample_matrix._cis_pixels(clr, _own(clr, c))['count'].sum()) for c in chroms}


def _chrom_total(clr, chrom, balance):
    """The chromosome matrix sum as CustardPy's np.nansum of the dense matrix takes it (an off-diagonal pixel twice)."""
    pixels = clr.matrix(balance=balance, as_pixels=True, join=False)
    lo, hi = clr.extent(chrom)
    column = 'balanced' if balance else 'count'
    total = 0.0
    for i in range(lo, hi, 2000):   # rows of bins per chunk; only memory
        part = pixels[i:min(i + 2000, hi), lo:hi]
        values = part[column].to_numpy(dtype=float)
        diagonal = (part['bin1_id'] == part['bin2_id']).to_numpy()
        total += 2 * np.nansum(values) - np.nansum(values[diagonal])
    return total


def _dense(obj, params, sizes, expected_input):
    """Read dense observed RPM or O/E, keeping implicit zero contacts and masked bins."""
    clr = cooler.Cooler(obj.uri)
    first = cooler_region_matrix.region(params['region'], sizes)
    second = cooler_region_matrix.region(params.get('region2') or params['region'], sizes)
    balance = False if params['normalization'] == 'NONE' else params['normalization']
    # each map is read under its own chromosome names; the table keeps the first map's (sizes)
    c1, c2 = _own(clr, first[0]), _own(clr, second[0])
    region1, region2 = (c1, *first[1:]), (c2, *second[1:])
    mat = np.asarray(clr.matrix(balance=balance).fetch(region1, region2), dtype='float64')
    if expected_input is None:
        mat *= PER / _chrom_total(clr, c1, balance)
    else:
        _, table, _ = cooler_region_matrix.expected_of(
            {'expected': [expected_input]}, obj, params['normalization'], region1, region2)
        lo1, hi1 = clr.extent(region1)
        lo2, hi2 = clr.extent(region2)
        dist = np.abs(np.arange(lo1, hi1)[:, None] - np.arange(lo2, hi2))
        means = table.loc[c1].reindex(np.arange(dist.max() + 1)).to_numpy(dtype='float64')
        denominator = means[dist]
        mat = np.divide(mat, denominator, out=np.full_like(mat, np.nan),
                        where=np.isfinite(denominator) & (denominator > 0))
    return mat, first, second, int(clr.binsize)


def ratio_table(a, b, first, second, binsize, sizes, pseudocount, median_filter=1):
    """log2((a + p) / (b + p)) of two dense region matrices (rows: first region's bins, columns: second's), as the
    stored upper triangle's pixels (an intra-region map keeps i <= j), NaN where either map is NaN. median_filter > 1
    smooths the ratio with a square median filter of that side (CustardPy drawSquareRatioPair: 3)."""
    ratio = np.log2((a + pseudocount) / (b + pseudocount))
    if int(median_filter) > 1:
        bad = ~np.isfinite(ratio)
        ratio = ndimage.median_filter(np.where(bad, 0.0, ratio), int(median_filter))
        ratio[bad] = np.nan
    i, j = np.indices(ratio.shape)
    s1 = first[1] // binsize * binsize + i * binsize
    s2 = second[1] // binsize * binsize + j * binsize
    keep = (s1 <= s2) if first[0] == second[0] else np.ones_like(ratio, dtype=bool)
    keep &= np.isfinite(a) | np.isfinite(b)
    return pd.DataFrame({'chrom1': first[0], 'start1': s1[keep], 'end1': np.minimum(s1[keep] + binsize, sizes[first[0]]),
                         'chrom2': second[0], 'start2': s2[keep], 'end2': np.minimum(s2[keep] + binsize, sizes[second[0]]),
                         'value': ratio[keep], 'value_a': a[keep], 'value_b': b[keep]})


def _pixels(ctx, obj, params, tag, chroms):
    """The region's pixel table of one map (cooler_region_matrix; with values=oe or pearson, over the map's own cis expected)."""
    inputs = {'matrix': [obj], 'expected': []}
    expected_input = None
    if params['values'] in ('oe', 'pearson'):   # pearson correlates the rows of the same O/E (view=chrom: the chromosome)
        clr = cooler.Cooler(obj.uri)
        exp_params = dict(_defaults('expected.yaml', 'expected'), view='chrom', chroms=[_own(clr, c) for c in chroms],
                          weight=None if params['normalization'] == 'NONE' else params['normalization'])
        e = expected.run(replace(ctx, staging=ctx.staging / f'expected-{tag}'), {'matrix': [obj]}, exp_params)
        expected_input = StepInput(f'expected:{tag}', 'expected_table', e.files['expected'], None, e.facts['expected'])
        inputs['expected'] = [expected_input]
    keys = ('region', 'region2', 'resolution', 'normalization', 'values', 'max_pearson_bins')
    r = cooler_region_matrix.run(replace(ctx, staging=ctx.staging / f'pixels-{tag}'), inputs,
                                 {k: params.get(k) for k in keys})
    table = pd.read_csv(r.files['pixels'], sep='\t', float_precision='round_trip', dtype={'chrom1': str, 'chrom2': str})
    # the rows as the first map spells the chromosomes (params['_spelling'], set in run), whatever this map calls them
    names = params.get('_spelling')
    if names:
        for column in ('chrom1', 'chrom2'):
            table[column] = table[column].replace(_chromnames.rename(list(table[column].unique()), names))
    return table, expected_input


def _hic(inputs, params):
    """The .hic route: each sample's hic_region_matrix table as its map; merging, equal depth and ratio said unavailable."""
    rows, tables, by_condition = [], [], {}
    for obj in inputs['hic_pixels']:
        by_condition.setdefault(obj.facts.get('condition'), []).append(obj)
    for condition, members in by_condition.items():
        if len(members) > 1:
            rows.append(dict(branch='main', depth_seed=np.nan, sample=f'merged_{condition}', condition=condition,
                             n_replicates=len(members), members=', '.join(sorted(m.facts['sample'] for m in members)),
                             map='not made', cis_contacts=np.nan, n_pixels=0, not_evaluable=HIC_MERGE))
        for obj in members:
            pixels = pd.read_csv(obj.path, sep='\t', float_precision='round_trip', dtype={'chrom1': str, 'chrom2': str})
            base = dict(branch='main', depth_seed=np.nan, sample=obj.facts['sample'], condition=condition, n_replicates=1,
                        members=obj.facts['sample'], map='the sample itself (.hic)', cis_contacts=np.nan)
            note = HIC_COMPARE if len(by_condition) > 1 else ''
            rows.append(dict(base, n_pixels=len(pixels), not_evaluable=note))
            tables.append(pixels.assign(**base))
    return rows, tables, {}, len(by_condition), sum(len(v) > 1 for v in by_condition.values())


def run(ctx, inputs, params):
    if params['values'] == 'pearson' and params.get('map_kind', 'contact') != 'correlation':
        raise ValueError('a correlation map is not a contact map: values=pearson is only for the correlation-map measures (contact_correlation_map for cooler/mcool, contact_correlation_map_juicer for .hic); a contact map takes values observed or oe')
    stats = {}
    notes = []
    if inputs.get('hic_pixels') and not inputs.get('matrices'):
        rows, tables, ratios_of, n_conditions, n_merged = _hic(inputs, params)
        target, source = None, 'hic'
        if params['equal_depth']:
            stats['effective_params'] = {'equal_depth': []}
            stats['data_notes'] = ['Equal depth not applied: the native Juicer pixel tables lack cooler counts.']
    else:
        rows, tables, ratios_of, target, n_conditions, n_merged, notes = _cooler(ctx, inputs, params)
        source = 'cooler'
        if notes:
            stats['data_notes'] = notes
    columns = ID + cooler_region_matrix.COLUMNS
    pixels = pd.concat(tables, ignore_index=True)[columns] if tables else pd.DataFrame(columns=columns)
    ratios = pd.concat(ratios_of, ignore_index=True)[RATIO] if ratios_of else pd.DataFrame(columns=RATIO)
    norm = params['normalization']
    if source == 'hic':   # the Juicer normalization the dumps were made with
        norm = next((o.facts.get('normalization') for o in inputs['hic_pixels'] if (o.facts or {}).get('normalization')), norm)
    facts = {'region': params['region'], 'region2': params.get('region2') or params['region'],
             'bin_size': int(params['resolution']), 'normalization': norm, 'values': params['values'],
             'equal_depth': bool(target), 'source_format': source, 'pseudocount': float(params['pseudocount']),
             'ratio_per': PER if params['values'] == 'observed' else None, 'median_filter': int(params['median_filter'])}
    where = 'result/condition_region_maps'
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    p = write_table(ctx, f'{where}/pixels.parquet', pixels, facts, tsv=True)
    m = write_table(ctx, f'{where}/maps.parquet', pd.DataFrame(rows, columns=MAPS), facts, tsv=True)
    r = write_table(ctx, f'{where}/ratios.parquet', ratios, facts, tsv=True)
    return outputs({'pixels': p, 'maps': m, 'ratios': r}, facts={'pixels': facts, 'maps': facts, 'ratios': facts},
                   stats={**stats, 'conditions': n_conditions, 'merged': n_merged, 'ratio_pixels': int(len(ratios)),
                          'equal_depth_cis_contacts': {c: int(n) for c, n in target.items()} if target else None})


def _cooler(ctx, inputs, params):
    by_condition = {}
    for obj in inputs['matrices']:
        by_condition.setdefault(obj.facts['condition'], []).append(obj)
    clr = cooler.Cooler(inputs['matrices'][0].uri)
    sizes = {str(c): int(n) for c, n in clr.chromsizes.items()}
    params = dict(params, _spelling=sizes)
    chroms = sorted({cooler_region_matrix.region(params['region'], sizes)[0],
                     cooler_region_matrix.region(params.get('region2') or params['region'], sizes)[0]})
    work = replace(ctx, staging=ctx.staging / '_work')
    rows, tables, made, maps, notes = [], [], [], {}, []
    for k, (condition, members) in enumerate(by_condition.items()):
        names = ', '.join(sorted(m.facts['sample'] for m in members))
        sample = members[0].facts['sample'] if len(members) == 1 else f'merged_{condition}'
        base = dict(branch='main', depth_seed=np.nan, sample=sample, condition=condition, n_replicates=len(members),
                    members=names, cis_contacts=np.nan)
        here = replace(work, staging=work.staging / str(k))
        try:
            obj, how = _merged(here, members, condition, chroms)
        except (ValueError, DataUnavailable) as exc:   # the merged map did not balance: said, the others go on
            rows.append(dict(base, map='not made', n_pixels=0, not_evaluable=str(exc)))
            continue
        cis = _cis(obj, chroms)
        base.update(map=how, cis_contacts=float(sum(cis.values())))
        map_params = params
        # library choice [A586]
        if len(members) > 1 and params['normalization'] not in ('NONE', 'weight'):
            map_params = dict(params, normalization='weight')   # the sum was rebalanced into `weight`: no stored vector survives a merge
            base['map'] += f"; read with the ICE weight (the stored vector {params['normalization']} does not survive merging)"
        pixels, expected_input = _pixels(here, obj, map_params, 'main', chroms)
        rows.append(dict(base, n_pixels=len(pixels), not_evaluable=''))
        tables.append(pixels.assign(**base))
        made.append((here, obj, cis, base, condition))
        maps[('main', condition)] = (obj, base, map_params, expected_input)
    target = None
    if len(made) > 1 and params['equal_depth']:   # a switch list: [enabled] on, [] off
        # comparisons at equal depth: every map drawn per chromosome to the lowest cis contacts among the maps there
        target = {c: min(cis[c] for _, _, cis, _, _ in made) for c in chroms}
        seed = int(params.get('depth_seed') or 0)
        # a draw keeps counts only and is rebalanced with ICE into `weight`: it is read there, never under the stored vector's name
        stored = params['normalization'] not in ('NONE', 'weight')
        depth_params = dict(params, normalization='weight') if stored else params
        draw_params, bal_params = equal_depth_params(chroms, target, seed, weight='weight')
        for here, obj, cis, base, condition in made:
            base = dict(base, branch='depth', depth_seed=seed,
                        map=base['map'] + '; drawn per chromosome to the lowest cis contacts among the maps, rebalanced cis'
                        + (f"; read with the ICE weight (the stored vector {params['normalization']} does not survive drawing)"
                           if stored and len(by_condition[condition]) == 1 else ''))
            depth = replace(here, staging=here.staging / 'depth')
            try:
                d = downsample_matrix.run(replace(depth, staging=depth.staging / 'draw'), {'matrix': [obj], 'reference': []}, draw_params)
                drawn = StepInput(f'drawn:{condition}', 'matrix', d.files['matrix'], None, d.facts['matrix'])
                b = rebalance_matrix.run(replace(depth, staging=depth.staging / 'balance'), {'matrix': [drawn], 'like': [obj]}, bal_params)
            except (ValueError, DataUnavailable) as exc:
                rows.append(dict(base, n_pixels=0, not_evaluable=f'equal depth: {exc}'))
                continue
            balanced = StepInput(f'equal:{condition}', 'matrix', b.files['matrix'], None, b.facts['matrix'])
            base['cis_contacts'] = float(sum(_cis(balanced, chroms).values()))
            pixels, expected_input = _pixels(depth, balanced, depth_params, 'depth', chroms)
            rows.append(dict(base, n_pixels=len(pixels), not_evaluable=''))
            tables.append(pixels.assign(**base))
            maps[('depth', condition)] = (balanced, base, depth_params, expected_input)
    ratios = _ratios(maps, params, sizes, 'depth' if target else 'main')
    read_as = {m[2]['normalization'] for key, m in maps.items() if key[0] == ('depth' if target else 'main')}
    # fact note (no rule): the normalizations the maps were read under are printed [A587]
    if len(read_as) > 1:   # a ratio between maps read under different columns mixes normalizations: said, not passed silently
        notes.append('The maps of this comparison were read under different normalizations (' + ', '.join(sorted(read_as))
                     + '): a condition made of one sample under the stored vector, a merged or drawn map under ICE; '
                       'a ratio between them mixes two normalizations')
    shutil.rmtree(work.staging, ignore_errors=True)   # the merged maps, the draws and the intermediates
    return rows, tables, ratios, target, len(by_condition), sum(len(v) > 1 for v in by_condition.values()), notes


def _ratios(maps, params, sizes, branch):
    """Each condition's map over the control's on the selected branch."""
    control = params.get('reference_condition')
    if params['values'] not in ('observed', 'oe') or control is None or (branch, control) not in maps:
        return []
    b, ref, b_params, b_expected = maps[(branch, control)]
    dense_b, first, second, binsize = _dense(b, b_params, sizes, b_expected)
    out = []
    for (br, condition), (obj, base, a_params, a_expected) in maps.items():
        if br != branch or condition == control:
            continue
        dense_a = _dense(obj, a_params, sizes, a_expected)[0]
        table = ratio_table(dense_a, dense_b, first, second, binsize, sizes, float(params['pseudocount']),
                            params.get('median_filter', 1))
        out.append(table.assign(branch=branch, depth_seed=base['depth_seed'], condition=condition, sample=base['sample'],
                                reference_condition=control, reference_sample=ref['sample']))
    return out
