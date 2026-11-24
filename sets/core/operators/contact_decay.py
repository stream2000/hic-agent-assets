"""Standard expected and distance curve, reusing the registered expected/P(s) code."""
from dataclasses import replace
import numpy as np
import pandas as pd
from cooltools.api.expected import combine_binned_expected, logbin_expected
from hicagent.asset_api import StepInput
from . import contact_decay_ps
from .expected import run as expected_table
from ._common import one, read_table, with_identity, write_table, outputs


SLOPE_COLUMNS = ['sample', 'condition', 'region', 'kind', 'low_bp', 'high_bp', 'slope', 'n_points']
DECAY_SAMPLE_COLUMNS = ['sample', 'logbin', 'low_bp', 'high_bp', 'probability']


def decay_logbins(frame, settings, density):
    """P(s) per sample in log-distance bins: within each chromosome (view regions of one chromosome
    together), raw contacts at the distances of a bin over the chromosome's raw cis total and over the
    bin's pixel count; then the equal-weight mean over chromosomes. Bin index floor(density * log10(distance));
    distance 0 is not binned (it is in the total). The raw sums leave out bins without a weight, so a chromosome
    whose every bin is masked (a one-bin chromosome, chrM, a small one the balancing dropped) has no P(s): 0 / 0. It
    is left out of the mean, as the slopes leave it out, and returned by name: (curve, {sample: [chromosomes]})."""
    chroms = {r[3]:r[0] for r in settings['view_regions']}
    frame = frame.assign(chrom=frame.region.map(chroms))
    curves, without = [], {}
    for (sample, chrom), part in frame.groupby(['sample','chrom'], sort=False):
        total = float(part.raw_sum.sum())
        if total == 0:
            without.setdefault(sample, []).append(chrom)
            continue
        part = part.loc[part.distance_bp.gt(0)].copy()
        part['logbin'] = np.floor(density*np.log10(part.distance_bp.to_numpy())).astype(int)
        for index, bins in part.groupby('logbin'):
            curves.append(dict(sample=sample, logbin=int(index), low_bp=10**(index/density),
                high_bp=10**((index+1)/density), probability=float(bins.raw_sum.sum())/total/float(bins.n_total.sum())))
    curve = pd.DataFrame(curves, columns=DECAY_SAMPLE_COLUMNS)
    if len(curve):
        curve = curve.groupby(['sample','logbin','low_bp','high_bp'], as_index=False).probability.mean()
    return curve, without


def slopes(table, meta, sample, condition, chroms, bins_per_decade, slope_ranges):
    """P(s) slopes on the cooltools log-binned balanced curve (retired ps_slope.fit, cdf3425^).

    local: cooltools logbin_expected / combine_binned_expected derivative between adjacent
    log-bins (per region and the n_valid-weighted 'combined' curve); low/high are the two
    bins' weighted mean distances. range: least-squares fit of log10 P on log10 s over the
    log-bins whose weighted mean distance lies in [lo, hi] (inclusive), at least 3 bins.
    cooltools smooths log P and log s (robust_gauss_filter, sigma 2) before the local derivative.
    cooltools min_nvalid=200 / min_count=50 apply; when no log-bin passes (tiny or unbalanced
    matrices) logbin_expected raises 'No objects to concatenate' and the table is empty."""
    table = table.loc[table.region1.eq(table.region2) & table.dist.ge(meta['ignore_diags'])]
    if chroms:
        regions = pd.DataFrame(meta['view_regions'], columns=['chrom', 'start', 'end', 'name'])
        table = table.loc[table.region1.isin(regions.loc[regions.chrom.isin(chroms), 'name'])]
    try:
        binned, der, _ = logbin_expected(table, summary_name='balanced.sum',
                                         bins_per_order_magnitude=bins_per_decade)
    except ValueError as error:
        if str(error) != 'No objects to concatenate':
            raise
        return pd.DataFrame(columns=SLOPE_COLUMNS)
    combined, combined_der = combine_binned_expected(binned)
    bp = meta['bin_size']
    curves = [('combined', combined.sort_values('dist_bin_id'))] + [
        (r, f.sort_values('dist_bin_id')) for r, f in binned.groupby('region1', sort=False)]
    derivative = dict([('combined', combined_der)] + list(der.groupby('region1', sort=False)))
    rows = []
    for region, curve in curves:
        if region not in derivative:  # one log-bin only (e.g. a short arm): no local slope
            continue
        s = curve['dist.avg'].to_numpy() * bp
        slope = derivative[region].sort_values('dist_bin_id').slope.to_numpy()
        rows += [dict(region=region, kind='local', low_bp=float(a), high_bp=float(b), slope=float(v), n_points=2)
                 for a, b, v in zip(s[:-1], s[1:], slope)]
    for lo, hi in slope_ranges:
        for region, curve in curves:
            s = curve['dist.avg'].to_numpy() * bp
            keep = (s >= lo) & (s <= hi)
            slope = (float(np.polyfit(np.log10(s[keep]), np.log10(curve['balanced.avg'].to_numpy()[keep]), 1)[0])
                     if keep.sum() >= 3 else np.nan)
            rows.append(dict(region=region, kind='range', low_bp=float(lo), high_bp=float(hi),
                             slope=slope, n_points=int(keep.sum())))
    frame = pd.DataFrame(rows, columns=SLOPE_COLUMNS[2:])
    frame.insert(0, 'sample', sample)
    frame.insert(1, 'condition', condition)
    return frame[SLOPE_COLUMNS]


def run(ctx, inputs, params):
    obj = one(inputs, 'matrix')
    result = expected_table(ctx, inputs, {'contact_type': 'cis', **{k: params[k] for k in (
        'view', 'chroms', 'weight', 'ignore_diags', 'smooth', 'aggregate_smoothed',
        'smooth_sigma', 'intra_only', 'chunksize')}})
    path = result.files['expected']
    expected = StepInput('same_step:expected', 'expected_table', path, None,
                         result.facts['expected'])
    metric_ctx = replace(ctx, staging=ctx.staging / 'result/contact_decay' / obj.facts['sample'])
    measured = contact_decay_ps.run(metric_ctx, {'matrix': [obj], 'expected': [expected]},
                                   {k: params[k] for k in ('chroms', 'distances', 'bins_per_decade')})
    table, meta = read_table(path)
    curve = table[['region1', 'region2', 'dist', 'n_total', 'n_valid',
                   'count.sum', 'balanced.sum', 'count.avg', 'balanced.avg']].copy()
    curve = curve.rename(columns={'region1': 'region', 'count.sum': 'raw_sum',
        'balanced.sum': 'balanced_sum', 'count.avg': 'raw_mean', 'balanced.avg': 'balanced_mean'})
    curve = curve.loc[curve.region.eq(curve.region2)].drop(columns='region2')
    curve.insert(0, 'sample', obj.facts['sample'])
    curve.insert(1, 'condition', obj.facts['condition'])
    curve['distance_bp'] = curve.pop('dist') * meta['bin_size']
    curve['cis_total'] = curve.groupby('region').raw_sum.transform('sum')
    curve['probability'] = curve.raw_sum / curve.cis_total / curve.n_total
    curve = curve[['sample', 'condition', 'region', 'distance_bp', 'n_total', 'n_valid',
                   'raw_sum', 'balanced_sum', 'raw_mean', 'balanced_mean', 'cis_total', 'probability']]
    curve_path = write_table(metric_ctx, 'curve.parquet', curve, meta, tsv=True)
    facts = {k: v for k, v in measured.facts['metrics'].items() if k != 'expected'}
    facts['expected_output'] = 'expected'
    if 'sampling' in obj.facts:  # a thinned matrix: its seed pairs the readouts with the same draw's other readouts
        facts['depth_seed'] = obj.facts['sampling']['seed']
    # a readout of a thinned matrix (an equal-depth draw) says so in its rows: branch=depth and its seed. The delivery
    # merges the tables of every contact_decay step of a run into one file per name, and the full-depth readouts of
    # the same samples and metrics (decay_slope, contact_decay_curve) must not pass for equal-depth ones.
    branch = {'branch': 'depth', 'depth_seed': int(obj.facts['sampling']['seed'])} if 'sampling' in obj.facts else {}
    readouts = read_table(measured.files['metrics'])[0]
    write_table(metric_ctx, 'metrics.parquet', with_identity(readouts, branch) if branch else readouts, facts, tsv=True)
    logbins, without = decay_logbins(curve, meta, params['bins_per_decade'])
    without = without.get(obj.facts['sample'], [])
    logbin_facts = dict(sample=obj.facts['sample'], bins_per_decade=params['bins_per_decade'],
                        quantity='per chromosome raw count.sum / raw cis total / n_total summed over each log bin; '
                                 'equal-weight mean over chromosomes; distance 0 not binned',
                        chroms_without_valid_contacts=without)
    if without:
        logbin_facts['left_out'] = (f"{', '.join(without)}: no cis contact between bins with a weight (every bin "
                                    'masked by the balancing), so no P(s); left out of the mean over chromosomes')
    logbin_path = write_table(metric_ctx, 'logbins.parquet', logbins, logbin_facts, tsv=True)
    slope_table = slopes(table, meta, obj.facts['sample'], obj.facts['condition'], params['chroms'],
                         params['bins_per_decade'], params['slope_ranges'])
    slope_facts = dict(sample=obj.facts['sample'], expected_output='expected',
                       slope_ranges=params['slope_ranges'],
                       quantity='cooltools logbin_expected + combine_binned_expected (balanced, n_valid-weighted); '
                                'local = adjacent log-bin derivative; range = log10 least-squares fit')
    slope_path = write_table(metric_ctx, 'slopes.parquet', with_identity(slope_table, branch) if branch else slope_table,
                             slope_facts, tsv=True)
    return outputs({'expected': path, 'curve': curve_path, 'metrics': measured.files['metrics'],
                    'slopes': slope_path, 'logbins': logbin_path},
        {'expected': result.facts['expected'], 'curve': {'sample': obj.facts['sample']},
         'metrics': facts, 'slopes': slope_facts, 'logbins': logbin_facts},
        {'n_distances': len(curve), 'settings': result.stats['settings'], 'chroms_without_valid_contacts': without,
         # the reply's Data: lines (one line for the samples that lack the same chromosomes)
         'data_notes': [f"P(s) (contact_decay) leaves {', '.join(without)} out of its mean over chromosomes where no "
                        'bin of them has a weight (no weighted cis contact, so no P(s)); which samples: the step\'s '
                        'chroms_without_valid_contacts'] if without else [],
         **{k: result.stats[k] for k in ('unused_params', 'effective_params') if k in result.stats}})
