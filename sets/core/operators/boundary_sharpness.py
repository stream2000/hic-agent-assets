"""Compartment-boundary sharpness at boundaries that loops span (Rao et al. 2017, Cell; STAR Methods "Evaluation of
genome compartmentalization", Fig. 3E and S3D): the boundaries one condition's maps call (compartment_transition_tracks),
classed against a reference loop set (inside a loop and more than 100 kb from both its anchors = spanned by a loop;
within 25 kb of an anchor = at a loop anchor), and every sample's sliding derivative correlation (SDC) averaged over
the 1 Mb interval centred on each boundary of a class. The dip = the averaged profile's mean over the outer quarter of
each half of the interval minus its value at the centre: how far the contact pattern changes across the boundaries.

Every condition's boundaries are read in every sample: a condition other than the control gives the primary reading
(boundaries of the compared condition, read in the control and in it, as the source reads the treated map's boundaries
in untreated and treated cells); the control's own boundaries give the reverse reading. A boundary is a condition's when
every sample of the condition calls it (within boundary_merge_bins)."""
from dataclasses import replace

import numpy as np
import pandas as pd

from hicagent.asset_api import StepOutput
from ._common import identity, one, read_table, with_identity, write_table

BIN = 25_000
WINDOW = 500_000           # the 1 Mb interval centred on a boundary
ANCHOR_NEAR = 25_000       # at a loop anchor: within 25 kb
ANCHOR_FAR = 100_000       # spanned by a loop: > 100 kb from either anchor
CLASSES = ('spanned_by_loop', 'at_loop_anchor', 'all')


def loop_table(obj):
    loops = read_table(obj.path)[0]
    loops = loops.loc[loops.chrom1.astype(str).eq(loops.chrom2.astype(str))]
    a = loops[['start1', 'end1']].to_numpy(np.int64)
    b = loops[['start2', 'end2']].to_numpy(np.int64)
    swap = a[:, 0] > b[:, 0]
    a[swap], b[swap] = b[swap].copy(), a[swap].copy()
    return {c: np.hstack([a[idx], b[idx]]) for c, idx in
            pd.Series(np.arange(len(loops)), index=loops.chrom1.astype(str).to_numpy()).groupby(level=0).apply(list).items()}


def classes(chrom, start, end, loops):
    """(spanned by a loop, at a loop anchor) of the boundary bin [start, end)."""
    own = loops.get(str(chrom))
    if own is None or not len(own):
        return False, False
    s1, e1, s2, e2 = own.T
    gap1 = np.maximum(0, np.maximum(s1 - end, start - e1))
    gap2 = np.maximum(0, np.maximum(s2 - end, start - e2))
    inside = (start >= e1) & (end <= s2)
    return (bool(np.any(inside & (gap1 > ANCHOR_FAR) & (gap2 > ANCHOR_FAR))),
            bool(np.any((gap1 <= ANCHOR_NEAR) | (gap2 <= ANCHOR_NEAR))))


def run(ctx, inputs, params):
    tracks = pd.concat([read_table(o.path)[0] for o in inputs['tracks']], ignore_index=True)
    calls = pd.concat([read_table(o.path)[0] for o in inputs['boundaries']], ignore_index=True)
    loops = loop_table(one(inputs, 'loops'))
    reference = params['reference_condition']
    merge_bins = int(params['boundary_merge_bins'])
    samples = tracks[['sample', 'condition']].drop_duplicates().sort_values(['condition', 'sample'], kind='stable')
    order = [reference] + sorted(c for c in samples.condition.unique() if c != reference)
    if reference not in set(samples.condition):
        raise ValueError(f'no sample of the control condition {reference!r} among the tracks')

    rows = []
    for condition in order:
        members = sorted(samples.loc[samples.condition.eq(condition), 'sample'])
        own = {s: calls.loc[calls['sample'].eq(s)] for s in members}
        first = own[members[0]]
        for r in first.itertuples(index=False):
            agreed = all(((g.chrom.astype(str) == str(r.chrom)) & ((g.start - r.start).abs() <= merge_bins * BIN)).any()
                         for g in (own[s] for s in members[1:]))
            if agreed:
                spanned, anchor = classes(r.chrom, r.start, r.end, loops)
                rows.append((condition, 'primary' if condition != reference else 'reverse',
                             str(r.chrom), int(r.start), int(r.end), r.source, spanned, anchor))
    bounds = pd.DataFrame(rows, columns=['boundary_condition', 'reading', 'chrom', 'start', 'end', 'source',
                                         'spanned_by_loop', 'at_loop_anchor'])

    half = WINDOW // BIN
    offsets = np.arange(-half, half + 1)
    flank = np.abs(offsets) > half * (1 - params['dip_flank_fraction'])
    sdc = {(s, str(c)): g.sort_values('start').sdc.to_numpy(float) for (s, c), g in tracks.groupby(['sample', 'chrom'])}
    profiles, dips = [], []
    for condition in order:
        mine = bounds.loc[bounds.boundary_condition.eq(condition)]
        for cls in CLASSES:
            chosen = mine if cls == 'all' else mine.loc[mine[cls]]
            for s in samples.itertuples(index=False):
                values = np.full((len(chosen), len(offsets)), np.nan)
                for k, (chrom, start) in enumerate(zip(chosen.chrom, chosen.start)):
                    track = sdc[s.sample, chrom]
                    at = int(start) // BIN + offsets
                    ok = (at >= 0) & (at < len(track))
                    values[k, ok] = track[at[ok]]
                n = np.isfinite(values).sum(axis=0)
                mean = np.where(n > 0, np.nansum(values, axis=0) / np.maximum(n, 1), np.nan)
                reading = 'primary' if condition != reference else 'reverse'
                profiles.append(pd.DataFrame({'boundary_condition': condition, 'reading': reading,
                                              'boundary_class': cls, 'sample': s.sample, 'condition': s.condition,
                                              'offset_bp': offsets * BIN, 'mean_sdc': mean, 'n_boundaries': n}))
                centre = mean[half]
                outer = np.nanmean(mean[flank]) if np.isfinite(mean[flank]).any() else np.nan
                role = ('boundary condition' if s.condition == condition else 'control' if s.condition == reference
                        else 'other condition')
                dips.append((condition, reading, cls, s.sample, s.condition, role, len(chosen), centre, outer, outer - centre))
    profiles = pd.concat(profiles, ignore_index=True)
    dips = pd.DataFrame(dips, columns=['boundary_condition', 'reading', 'boundary_class', 'sample', 'condition',
                                       'sample_role', 'n_boundaries', 'centre_sdc', 'flank_sdc', 'dip'])
    dips.insert(5, 'metric', 'sdc_dip')
    seed = params.get('depth_seed')
    ident = identity({'depth_seed': seed})
    dest = replace(ctx, staging=ctx.staging / 'result' / 'boundary_sharpness' / (f'depth_seed{seed}' if seed is not None else ''))
    dest.staging.mkdir(parents=True, exist_ok=True)
    facts = dict(bin_size=BIN, reference_condition=reference, window_bp=2 * WINDOW,
                 loop_set=one(inputs, 'loops').object_id)
    files = {name: write_table(dest, f'{name}.parquet', with_identity(frame, ident), facts, tsv=True)
             for name, frame in (('boundaries', bounds), ('profiles', profiles), ('dips', dips))}
    return StepOutput(files=files, facts={k: facts for k in files},
                      stats={'n_boundaries': int(len(bounds)),
                             'n_spanned': int(bounds.spanned_by_loop.sum()), 'n_at_anchor': int(bounds.at_loop_anchor.sum())})
