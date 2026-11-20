"""Mean insulation-score profile around a set of positions, per sample (the 1D track profile, not a pileup).

For every sample's insulation track (cooltools log2 insulation score of one window) and every position of the set,
the position's bin is the track bin that holds the interval midpoint, and the score is read at offsets -n..+n bins
from it (n = profile_flank / bin size) on the same chromosome. The profile is the mean over the positions, one row
per sample and offset.

A position counts at an offset only where the score is finite in EVERY compared sample (cooltools leaves a bad bin
NaN), so the samples are averaged over the same positions and differ only in their scores (the common-support rule
of crossed_insulation_pairs and the site pileups); mean_own / n_own beside it use each sample's own finite scores.
The control level is the mean, over the samples of reference_condition, of that common-support mean; difference is
the sample's mean minus it (a control sample is therefore compared with a mean that contains itself)."""
import numpy as np
import pandas as pd

from ._common import COORDS, identity, one, outputs, read_table, reference_spelling, with_identity, write_table

COLUMNS = ['positions', 'sample', 'condition', 'replicate', 'offset_bins', 'offset_bp', 'n_positions', 'mean_log2_insulation',
           'n_own', 'mean_own', 'control_mean', 'difference']


def position_rows(track, mid):
    """For each position midpoint (chrom, mid) the row of the track bin holding it, or -1."""
    chrom = track.chrom.to_numpy(str)
    start = track.start.to_numpy('int64')
    end = track.end.to_numpy('int64')
    rows = np.full(len(mid), -1, dtype='int64')
    for name in pd.unique(mid.chrom):
        where = np.flatnonzero(chrom == name)
        if not len(where):
            continue
        take = np.flatnonzero(mid.chrom.to_numpy(str) == name)
        i = np.searchsorted(start[where], mid.mid.to_numpy()[take], side='right') - 1
        ok = (i >= 0)
        ok[ok] = mid.mid.to_numpy()[take][ok] < end[where][i[ok]]
        rows[take[ok]] = where[i[ok]]
    return rows


def window_values(track, rows, column, n):
    """(positions x (2n+1)) scores at offsets -n..n bins; NaN off the chromosome or where the position has no bin."""
    chrom = track.chrom.to_numpy(str)
    score = track[column].to_numpy(float)
    out = np.full((len(rows), 2 * n + 1), np.nan)
    for k, offset in enumerate(range(-n, n + 1)):
        j = rows + offset
        ok = (rows >= 0) & (j >= 0) & (j < len(track))
        ok[ok] = chrom[j[ok]] == chrom[rows[ok]]
        out[ok, k] = score[j[ok]]
    return out


def run(ctx, inputs, params):
    window, flank = int(params['window']), int(params['profile_flank'])
    positions_obj = one(inputs, 'positions')
    positions = read_table(positions_obj.path)[0][COORDS].astype({'chrom': str}).drop_duplicates().reset_index(drop=True)
    objs = inputs['tracks']
    column = f'log2_insulation_score_{window}'
    tracks = {}
    for obj in objs:
        frame = read_table(obj.path)[0].reset_index(drop=True)
        frame['chrom'] = frame.chrom.astype(str)
        if column not in frame:
            raise ValueError(f"the insulation track of {obj.facts['sample']} has no window {window} "
                             f"(it holds {[c[len('log2_insulation_score_'):] for c in frame if c.startswith('log2_insulation_score_')]})")
        tracks[obj.facts['sample']] = frame
    first = next(iter(tracks.values()))
    bin_size = int(np.median((first.end - first.start).to_numpy()))
    if flank % bin_size:
        raise ValueError(f'profile_flank {flank} is not a multiple of the bin size {bin_size}')
    n = flank // bin_size
    names = {str(c): None for c in pd.unique(first.chrom)}
    mapping = reference_spelling(ctx, objs[0], positions.chrom.unique(), 'position set', names=names)
    positions['chrom'] = positions.chrom.map(lambda c: mapping.get(c, c))
    n_input = len(positions)
    positions = positions.loc[positions.chrom.isin(names)].reset_index(drop=True)
    if n_input and not len(positions):
        raise ValueError(f'the position set has {n_input} positions and none on the chromosomes of the insulation '
                         'tracks: check how the set spells its chromosomes and which chromosomes it covers')
    mid = positions.assign(mid=(positions.start + positions.end) // 2)[['chrom', 'mid']]
    matrices, kept = {}, None
    for sample, track in tracks.items():
        rows = position_rows(track, mid)
        kept = rows >= 0 if kept is None else kept & (rows >= 0)   # same bins in every track (same matrices' grid)
        matrices[sample] = window_values(track, rows, column, n)
    joint = np.logical_and.reduce([np.isfinite(m) for m in matrices.values()])
    condition = {o.facts['sample']: o.facts.get('condition') for o in objs}
    replicate = {o.facts['sample']: o.facts.get('replicate') for o in objs}
    offsets = np.arange(-n, n + 1)
    means = {}
    frames = []
    for sample, m in matrices.items():
        count = joint.sum(axis=0)
        mean = np.where(count > 0, np.nansum(np.where(joint, m, 0.0), axis=0) / np.maximum(count, 1), np.nan)
        own = np.isfinite(m)
        n_own = own.sum(axis=0)
        mean_own = np.where(n_own > 0, np.nansum(np.where(own, m, 0.0), axis=0) / np.maximum(n_own, 1), np.nan)
        means[sample] = mean
        frames.append(pd.DataFrame({'sample': sample, 'condition': condition[sample], 'replicate': replicate[sample],
                                    'offset_bins': offsets, 'offset_bp': offsets * bin_size, 'n_positions': count,
                                    'mean_log2_insulation': mean, 'n_own': n_own, 'mean_own': mean_own}))
    control = [means[s] for s in means if condition[s] == params['reference_condition']]
    control_mean = np.mean(control, axis=0) if control else np.full(len(offsets), np.nan)
    table = pd.concat(frames, ignore_index=True)
    table.insert(0, 'positions', params['positions_name'])
    table['control_mean'] = np.tile(control_mean, len(frames))
    table['difference'] = table.mean_log2_insulation - table.control_mean
    table = with_identity(table[COLUMNS], identity(params, window_bp=window))
    facts = dict(positions=positions_obj.object_id, positions_derivation=positions_obj.facts.get('derivation'),
                 window=window, bin_size=bin_size, profile_flank=flank, n_positions_input=n_input,
                 n_positions_on_tracks=int(kept.sum()) if kept is not None else 0,
                 reference_condition=params['reference_condition'],
                 samples=list(tracks), bin_rule='the track bin holding the interval midpoint',
                 average='positions with a finite score in every compared sample, per offset')
    (ctx.staging / 'result/insulation_profile').mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, f"result/insulation_profile/{params['positions_name']}.parquet", table, facts, tsv=True)
    return outputs({'profile': path}, facts={'profile': facts},
                   stats={'n_positions': n_input, 'n_positions_on_tracks': facts['n_positions_on_tracks'],
                          'n_samples': len(tracks)})
