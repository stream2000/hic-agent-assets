"""Adapter: a 1D signal (bedGraph intervals) averaged onto the Hi-C bins of each compartment track.

For every compartment track (one Hi-C sample: its bins and its E1) and every signal track, each bin's value is the
mean of the signal over the bases of the bin the signal covers: sum(value x overlap bp) / covered bp, the bigWig
`stats(type='mean', exact=True)` of pyBigWig (the per-bin mean deepTools multiBigwigSummary reads from a bigWig, here
computed exactly instead of from the file's zoom levels). Bases no interval covers, and intervals whose value is
missing, are left out of both sums; a bin with no covered base has no value (NaN), never zero. E1 of the bin (the
track's compartment axis, GC-oriented by compartment_call) is written beside it, so one table carries both
quantities per bin. Knows nothing of what the signal measures."""
import numpy as np
import pandas as pd

from ._common import COORDS, outputs, read_table, write_table

COLUMNS = ['sample', 'condition', 'signal', 'signal_sample', 'signal_condition', 'chrom', 'start', 'end', 'e1',
           'value', 'covered_bp']


def signal_table(obj):
    """chrom, start, end, value of a registered signal track (the importer keeps the value beside the coordinates)."""
    frame = read_table(obj.path)[0]
    if 'value' not in frame:
        frame['value'] = read_table(obj.path.parent / 'annotations.parquet')[0]['value'].to_numpy()
    frame = frame[COORDS + ['value']].drop_duplicates()
    frame = frame.assign(chrom=frame.chrom.astype(str), value=pd.to_numeric(frame.value, errors='raise'))
    if np.isinf(frame.value).any():
        raise ValueError(f"signal {obj.facts.get('sample')}: values must be finite or missing, never infinite")
    return frame


def _cumulative(starts, ends, values, x):
    """(integral of value, covered bases) over [0, x) for sorted, non-overlapping intervals, at each x."""
    k = np.searchsorted(starts, x, side='left')          # intervals that start before x
    width = (ends - starts).astype(float)
    cum_f = np.concatenate([[0.0], np.cumsum(values * width)])
    cum_c = np.concatenate([[0.0], np.cumsum(width)])
    last = np.maximum(k - 1, 0)
    part = np.where(k > 0, np.clip(np.minimum(x, ends[last]) - starts[last], 0, None), 0).astype(float)
    full_f = cum_f[np.maximum(k - 1, 0)]
    full_c = cum_c[np.maximum(k - 1, 0)]
    return full_f + np.where(k > 0, values[last] * part, 0.0), full_c + part


def bin_means(bins, signal):
    """value and covered_bp of each bin (chrom, start, end) from the signal intervals."""
    value = np.full(len(bins), np.nan)
    covered = np.zeros(len(bins), dtype='int64')
    for chrom, part in signal.loc[np.isfinite(signal.value)].groupby('chrom', sort=False):
        part = part.sort_values(['start', 'end'])
        s, e, v = part.start.to_numpy('int64'), part.end.to_numpy('int64'), part.value.to_numpy(float)
        if (s[1:] < e[:-1]).any():
            raise ValueError(f'signal has overlapping intervals on {chrom}; one value per base is required')
        at = np.flatnonzero(bins.chrom.to_numpy() == chrom)
        if not len(at):
            continue
        f0, c0 = _cumulative(s, e, v, bins.start.to_numpy('int64')[at])
        f1, c1 = _cumulative(s, e, v, bins.end.to_numpy('int64')[at])
        c = np.rint(c1 - c0).astype('int64')
        covered[at] = c
        with np.errstate(invalid='ignore', divide='ignore'):
            value[at] = np.where(c > 0, (f1 - f0) / np.where(c > 0, c1 - c0, 1), np.nan)
    return value, covered


def _assembly(facts):
    """The assembly a set's coordinates are on: its own fact, else its reference's; None when not known."""
    ref = facts.get('reference')
    return facts.get('assembly') or (ref.get('assembly') if isinstance(ref, dict) else None)


def check_same_genome(track_obj, bins, obj, signal):
    """Refuse a signal that cannot be on the map's coordinates: another assembly (both known and different), another
    coordinate system than 0-based half-open, or no interval on any chromosome of the track (other spellings,
    '21' against 'chr21', that the importer could not match). An all-NaN table is never returned for these."""
    name = obj.facts.get('signal_name') or obj.facts.get('sample')
    ours, theirs = _assembly(track_obj.facts), _assembly(obj.facts)
    if ours and theirs and ours != theirs:
        raise ValueError(f"signal {name} is on assembly {theirs} but the Hi-C map {track_obj.facts.get('sample')} is "
                         f"on {ours}: lift the signal over to {ours} (e.g. UCSC liftOver) and declare it again")
    system = obj.facts.get('coordinate_system')
    if system and system.replace(' ', '-') != '0-based-half-open':
        raise ValueError(f'signal {name}: coordinate_system {system}; bedGraph intervals must be 0-based half-open')
    on_map = set(bins.chrom)
    if len(signal) and not on_map & set(signal.chrom):
        show = lambda names: ', '.join(sorted(map(str, names))[:4]) + (' ...' if len(names) > 4 else '')
        raise ValueError(f"signal {name} has no interval on any chromosome of the Hi-C map {track_obj.facts.get('sample')} "
                         f"(signal: {show(set(signal.chrom))}; map: {show(on_map)}): rename the signal's chromosomes "
                         f"to the map's spelling or select chromosomes the signal covers")


def run(ctx, inputs, params):
    signals = [(obj, signal_table(obj)) for obj in inputs['signals']]
    names = [obj.facts.get('signal_name') or obj.facts.get('sample') for obj, _ in signals]
    if len(set(names)) != len(names):
        raise ValueError(f'two signal tracks share a name ({names}); give each a distinct signal_name or sample')
    rows = []
    for track_obj in inputs['tracks']:
        track = read_table(track_obj.path)[0]
        bins = track[COORDS + ['E1']].assign(chrom=track.chrom.astype(str)).reset_index(drop=True)
        for (obj, signal), name in zip(signals, names):
            check_same_genome(track_obj, bins, obj, signal)
            value, covered = bin_means(bins, signal)
            rows.append(bins[COORDS].assign(
                sample=track_obj.facts['sample'], condition=track_obj.facts.get('condition'), signal=name,
                signal_sample=obj.facts.get('sample'), signal_condition=obj.facts.get('condition'),
                e1=bins.E1.to_numpy(float), value=value, covered_bp=covered))
    frame = pd.concat(rows, ignore_index=True)[COLUMNS] if rows else pd.DataFrame(columns=COLUMNS)
    meta = dict(quantity='signal mean over the covered bases of each Hi-C bin, with the bin E1',
                definition='sum(value * overlap_bp) / covered_bp; uncovered bases and missing values left out; '
                           'no covered base = NaN',
                signals={n: dict(sample=o.facts.get('sample'), condition=o.facts.get('condition'),
                                 signal_unit=o.facts.get('signal_unit'),
                                 signal_normalization=o.facts.get('signal_normalization'), object_id=o.object_id)
                         for (o, _), n in zip(signals, names)},
                tracks=[t.object_id for t in inputs['tracks']],
                bin_size=sorted({(t.facts.get('binning') or {}).get('bin_size') for t in inputs['tracks']} - {None}))
    path = write_table(ctx, 'result/bin_signal/bins.parquet', frame, meta, tsv=True)
    return outputs({'bins': path}, {'bins': meta},
                   {'n_bins': int(len(frame)), 'n_signals': len(signals), 'n_tracks': len(inputs['tracks'])})
