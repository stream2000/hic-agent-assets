"""Mean directionality-index profile around a set of positions, per sample (the 1D track profile, not a pileup).

For every sample's DI track (Dixon et al. 2012, directionality_index) and every position of the set, the position's bin
is the track bin that holds the interval midpoint, and the DI is read at offsets -n..+n bins from it (n = profile_flank /
bin size) on the same chromosome. The profile is the mean over the positions, one row per sample and offset: the
signed DI (mean_di), the absolute DI (mean_abs_di: high on either side of a border and lowest at the border bin, where
the DI changes sign) and the standard score of the DI (mean_z: the sample's DI minus its own mean over every finite bin of
the track, over its standard deviation; this removes the depth of the track and also any genome-wide change of the
DI's amplitude, so it does not make samples comparable when a treatment weakens the directionality everywhere).

border_abs_di is the one number per sample that reads the DI at the positions: the mean of mean_abs_di over the offsets
1 <= |offset| <= border_range (the border bin itself, where the DI crosses zero, is left out). It is repeated on every row
of the sample.

A position counts at an offset only where the DI is finite in EVERY compared sample, so the samples are averaged over
the same positions (the common-support rule of insulation_profile); mean_own / n_own use each sample's own finite DI.
The control level is the mean, over the samples of reference_condition, of that common-support mean (of mean_di, and
of mean_z); difference is the sample's mean minus it (a control sample is compared with a mean that contains itself)."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ._common import COORDS, identity, one, outputs, read_table, reference_spelling, with_identity, write_table
from .insulation_profile import position_rows, window_values

COLUMNS = ['positions', 'sample', 'condition', 'replicate', 'offset_bins', 'offset_bp', 'n_positions', 'mean_di',
           'mean_abs_di', 'border_abs_di', 'mean_z', 'n_own', 'mean_own', 'control_mean', 'difference', 'control_mean_z', 'difference_z']
PAIR_COLUMNS = ['sample_a', 'sample_b', 'condition_a', 'condition_b']
CORRELATION_COLUMNS = [*COORDS, *PAIR_COLUMNS, 'spearman', 'empirical_p', 'n_null']
NULL_COLUMNS = [*PAIR_COLUMNS, 'draw', 'spearman']


def rank_correlation(a, b):
    """Spearman correlation for paired rows, including average ranks for tied bins."""
    rank_a, rank_b = rankdata(a, axis=-1), rankdata(b, axis=-1)
    rank_a -= rank_a.mean(axis=-1, keepdims=True)
    rank_b -= rank_b.mean(axis=-1, keepdims=True)
    squared = (rank_a * rank_a).sum(axis=-1) * (rank_b * rank_b).sum(axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return (rank_a * rank_b).sum(axis=-1) / np.sqrt(squared)


def boundary_correlations(tracks, positions, mid, condition, draws, seed):
    """Observed DI profiles and independent random-bin Spearman null for each pair."""
    if draws < 1:
        raise ValueError('di_boundary_null_draws must be positive')
    samples = sorted(tracks)
    profiles = {s: window_values(tracks[s], position_rows(tracks[s], mid), 'di', 10) for s in samples}
    values = {s: tracks[s].di.to_numpy(float) for s in samples}
    pools = {s: v[np.isfinite(v)] for s, v in values.items()}
    boundaries, nulls = [], []
    for a, b in combinations(samples, 2):
        rng = np.random.default_rng(seed)
        # library choice: no field source found for the random-bin null; 20 bins are drawn per draw, so a pool under 20 finite bins gives no null and the p is NaN (printed) [A676]
        if min(len(pools[a]), len(pools[b])) >= 20:
            random_a = np.empty((draws, 20))
            random_b = np.empty_like(random_a)
            for i in range(draws):
                random_a[i] = rng.choice(pools[a], 20, replace=False)
                random_b[i] = rng.choice(pools[b], 20, replace=False)
            null = rank_correlation(random_a, random_b)
        else:
            null = np.full(draws, np.nan)
        ordered_null = np.sort(null[np.isfinite(null)])
        rho = rank_correlation(profiles[a], profiles[b])
        p = np.full(len(rho), np.nan)
        finite = np.isfinite(rho)
        if len(ordered_null):
            # Evaluate the fraction directly to preserve the exact Monte Carlo estimate.
            p[finite] = (len(ordered_null) - np.searchsorted(ordered_null, rho[finite], side='left')) / len(ordered_null)
        pair = dict(sample_a=a, sample_b=b, condition_a=condition[a], condition_b=condition[b])
        nulls.append(pd.DataFrame(dict(pair, draw=np.arange(1, draws + 1), spearman=null)))
        boundaries.append(positions.assign(**pair, spearman=rho, empirical_p=p, n_null=len(ordered_null)))
    return (
        pd.concat(boundaries, ignore_index=True) if boundaries else
        pd.DataFrame(columns=CORRELATION_COLUMNS),
        pd.concat(nulls, ignore_index=True) if nulls else
        pd.DataFrame(columns=NULL_COLUMNS),
    )


def run(ctx, inputs, params):
    flank = int(params['profile_flank'])
    border_range = int(params['border_range'])
    positions_obj = one(inputs, 'positions')
    positions = read_table(positions_obj.path)[0][COORDS].astype({'chrom': str}).drop_duplicates().reset_index(drop=True)
    objs = inputs['tracks']
    tracks = {}
    for obj in objs:
        frame = read_table(obj.path)[0].reset_index(drop=True)
        frame['chrom'] = frame.chrom.astype(str)
        tracks[obj.facts['sample']] = frame
    first = next(iter(tracks.values()))
    bin_size = int(np.median((first.end - first.start).to_numpy()))
    window = int(objs[0].facts.get('window') or 0)
    if flank % bin_size:
        raise ValueError(f'profile_flank {flank} is not a multiple of the bin size {bin_size}')
    n = flank // bin_size
    if border_range % bin_size or not bin_size <= border_range <= flank:
        raise ValueError(f'border_range {border_range} must be a multiple of the bin size {bin_size} and lie between one bin and '
                         f'profile_flank {flank}')
    # library choice [A678]
    in_range = (np.abs(np.arange(-n, n + 1)) >= 1) & (np.abs(np.arange(-n, n + 1)) <= border_range // bin_size)
    names = {str(c): None for c in pd.unique(first.chrom)}
    mapping = reference_spelling(ctx, objs[0], positions.chrom.unique(), 'position set', names=names)
    positions['chrom'] = positions.chrom.map(lambda c: mapping.get(c, c))
    n_input = len(positions)
    positions = positions.loc[positions.chrom.isin(names)].reset_index(drop=True)
    if n_input and not len(positions):
        raise ValueError(f'the position set has {n_input} positions and none on the chromosomes of the DI tracks: '
                         'check how the set spells its chromosomes and which chromosomes it covers')
    mid = positions.assign(mid=(positions.start + positions.end) // 2)[['chrom', 'mid']]
    matrices, kept, standard = {}, None, {}
    for sample, track in tracks.items():
        rows = position_rows(track, mid)
        kept = rows >= 0 if kept is None else kept & (rows >= 0)
        matrices[sample] = window_values(track, rows, 'di', n)
        v = track['di'].to_numpy(float)
        v = v[np.isfinite(v)]
        standard[sample] = (v.mean(), v.std()) if len(v) else (np.nan, np.nan)
    joint = np.logical_and.reduce([np.isfinite(m) for m in matrices.values()])
    condition = {o.facts['sample']: o.facts.get('condition') for o in objs}
    replicate = {o.facts['sample']: o.facts.get('replicate') for o in objs}
    offsets = np.arange(-n, n + 1)
    count = joint.sum(axis=0)

    def mean_of(values, mask):
        return np.where(count > 0, np.where(mask, values, 0.0).sum(axis=0) / np.maximum(count, 1), np.nan)

    means, means_z, frames = {}, {}, []
    for sample, m in matrices.items():
        mu, sd = standard[sample]
        mean = mean_of(m, joint)
        mean_z = mean_of((m - mu) / sd, joint)
        own = np.isfinite(m)
        n_own = own.sum(axis=0)
        mean_own = np.where(n_own > 0, np.where(own, m, 0.0).sum(axis=0) / np.maximum(n_own, 1), np.nan)
        means[sample], means_z[sample] = mean, mean_z
        abs_mean = mean_of(np.abs(m), joint)
        border = abs_mean[in_range]
        border = float(border[np.isfinite(border)].mean()) if np.isfinite(border).any() else np.nan
        frames.append(pd.DataFrame({'sample': sample, 'condition': condition[sample], 'replicate': replicate[sample],
                                    'offset_bins': offsets, 'offset_bp': offsets * bin_size, 'n_positions': count,
                                    'mean_di': mean, 'mean_abs_di': abs_mean, 'border_abs_di': border, 'mean_z': mean_z,
                                    'n_own': n_own, 'mean_own': mean_own}))
    controls = [s for s in means if condition[s] == params['reference_condition']]
    control_mean = np.mean([means[s] for s in controls], axis=0) if controls else np.full(len(offsets), np.nan)
    control_z = np.mean([means_z[s] for s in controls], axis=0) if controls else np.full(len(offsets), np.nan)
    table = pd.concat(frames, ignore_index=True)
    table.insert(0, 'positions', params['positions_name'])
    table['control_mean'] = np.tile(control_mean, len(frames))
    table['difference'] = table.mean_di - table.control_mean
    table['control_mean_z'] = np.tile(control_z, len(frames))
    table['difference_z'] = table.mean_z - table.control_mean_z
    table = with_identity(table[COLUMNS], identity(params, window_bp=window or None))
    facts = dict(positions=positions_obj.object_id, positions_derivation=positions_obj.facts.get('derivation'),
                 window=window, bin_size=bin_size, profile_flank=flank, border_range=border_range, n_positions_input=n_input,
                 n_positions_on_tracks=int(kept.sum()) if kept is not None else 0,
                 reference_condition=params['reference_condition'], samples=list(tracks),
                 bin_rule='the track bin holding the interval midpoint',
                 border_abs_di='mean of mean_abs_di over the offsets 1 <= |offset| <= border_range (the border bin is left out)',
                 average='positions with a finite DI in every compared sample, per offset',
                 standard_score='(DI - mean) / sd over the sample\'s finite DI bins, population sd (ddof 0)')
    (ctx.staging / 'result/directionality_index_profile').mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, f"result/directionality_index_profile/{params['positions_name']}.parquet", table, facts, tsv=True)
    files, output_facts = {'profile': path}, {'profile': facts}
    enabled = bool(params.get('di_boundary_profile_correlation'))
    correlation_facts = dict(positions=positions_obj.object_id, tracks=[o.object_id for o in objs],
                             window=window, bin_size=bin_size, computed=enabled)
    if enabled:
        draws, seed = params['di_boundary_null_draws'], params['di_boundary_null_seed']
        boundaries, null = boundary_correlations(tracks, positions, mid, condition, draws, seed)
        correlation_facts.update(flank_bins=10, null_draws=draws, null_seed=seed, null_bins_per_sample=20,
                                 tail='fraction of finite null coefficients greater than or equal to the observed Spearman rho')
    else:
        boundaries = pd.DataFrame(columns=CORRELATION_COLUMNS)
        null = pd.DataFrame(columns=NULL_COLUMNS)
    for name, frame in [('boundary_correlation', boundaries), ('boundary_null', null)]:
        directory = 'result/directionality_index_profile' if enabled else name
        files[name] = write_table(ctx, f'{directory}/{name}.parquet', frame, correlation_facts, tsv=enabled)
        output_facts[name] = correlation_facts
    return outputs(files, facts=output_facts,
                   stats={'n_positions': n_input, 'n_positions_on_tracks': facts['n_positions_on_tracks'],
                          'n_samples': len(tracks)})
