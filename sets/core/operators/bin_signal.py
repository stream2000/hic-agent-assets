"""Adapter: a 1D signal (bedGraph intervals) averaged onto the Hi-C bins of each compartment track.

For every compartment track (one Hi-C sample: its bins and its E1) and every signal track, each bin's value is the
mean of the signal over the bases of the bin the signal covers: sum(value x overlap bp) / covered bp, the bigWig
`stats(type='mean', exact=True)` of pyBigWig (the per-bin mean deepTools multiBigwigSummary reads from a bigWig, here
computed exactly instead of from the file's zoom levels). Bases no interval covers, and intervals whose value is
missing, are left out of both sums; a bin with no covered base has no value (NaN), never zero. E1 of the bin (the
track's compartment axis, GC-oriented by compartment_call) is written beside it, so one table carries both
quantities per bin. Knows nothing of what the signal measures.

A bigWig track (adapter signal_bigwig: the file itself is the track) is read at the bins only, with pyBigWig
stats(type='mean' / 'coverage', exact=True) in the registered hicexplorer-3.7.2 image (bigwig_stats.py): the same
definition, computed by the reference tool, without dumping the genome-wide track."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import _chromnames
from ._common import (COORDS, align_chromosomes, assembly_table, data_chroms, outputs, read_table, reference,
                      require_bin_matches, write_table)
from ._interval_classes import class_intervals

COLUMNS = ['sample', 'condition', 'signal', 'signal_sample', 'signal_condition', 'chrom', 'start', 'end', 'e1',
           'value', 'covered_bp']
INTERVAL_COLUMNS = ['sample', 'condition', 'signal', 'signal_unit', 'signal_normalization',
                    'chrom', 'start', 'end', 'interval_class', 'value', 'covered_bp', 'interval_sample']


STATS = Path(__file__).with_name('bigwig_stats.py')


def is_bigwig(obj):
    return obj.facts.get('signal_format') == 'bigwig'


def signal_table(obj):
    """chrom, start, end, value of a registered signal track (the importer keeps the value beside the coordinates);
    None for a bigWig, which is read at the bins (bigwig_means)."""
    if is_bigwig(obj):
        return None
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


def bigwig_means(ctx, obj, bins, cache):
    """value and covered_bp of each bin from a bigWig track, read in the image at these bins only. The bins' chromosome
    names are the matrices'; the file is asked under its own (the import's chrom_renamed, file -> matrices). One image
    call per track and bin grid (cache: tracks of the same bin size share it)."""
    renamed = (obj.facts.get('derivation') or {}).get('chrom_renamed') or {}
    back = {v: k for k, v in renamed.items()}
    query = bins[COORDS].assign(chrom=bins.chrom.map(lambda c: back.get(c, c)))
    key = (obj.object_id, int(pd.util.hash_pandas_object(query, index=False).sum()))
    if key not in cache:
        work = Path(ctx.tmp) / 'bin_signal'
        work.mkdir(parents=True, exist_ok=True)
        tag = f'{len(cache)}'
        source, out, link = work / f'bins-{tag}.tsv', work / f'stats-{tag}.tsv', work / f'signal-{tag}.bw'
        query.to_csv(source, sep='\t', header=False, index=False)
        # libBigWig cannot open some paths ('+' in a folder name, met on the compartment_signal golden's files): the
        # file is opened through a plain link in the job's tmp, its target bound read-only
        link.symlink_to(Path(obj.path).resolve())
        ctx.container.run('stats', dict(script=STATS, bigwig=link, bins=source, out=out),
                          read=[STATS.parent, Path(obj.path).resolve()], log_name=f'stats-{tag}')
        # round_trip: the doubles pyBigWig returned, bit for bit (the default parser can be one ulp off)
        frame = pd.read_csv(out, sep='\t', header=None, names=['value', 'covered_bp'], float_precision='round_trip')
        if len(frame) != len(query):
            raise ValueError(f'bigWig read returned {len(frame)} rows for {len(query)} bins')
        cache[key] = (frame.value.to_numpy(float), frame.covered_bp.to_numpy('int64'))
    return cache[key]


def signal_means(ctx, grid, bins, obj, signal, cache):
    """Read signal in the grid's row order and report when neither input contributes any shared base."""
    sizes = obj.facts.get('chrom_lengths') or {}
    lengths = data_chroms(grid) or {}
    name = f"signal {obj.facts.get('signal_name') or obj.facts.get('sample') or obj.object_id}"
    if signal is None:
        query = align_chromosomes(pd.DataFrame({'chrom': list(sizes)}), bins, sizes, lengths) if sizes else bins
        check_same_genome(grid, query, obj, signal, grid_names=bins.chrom)
        values, covered = bigwig_means(ctx, obj, query, cache)
        source = pd.DataFrame({'chrom': list(sizes)})
    else:
        track = align_chromosomes(bins, signal, lengths, sizes)
        check_same_genome(grid, bins, obj, track, track_names=signal.chrom)
        values, covered = bin_means(bins, track)
        source = signal
    if len(bins) and not np.isfinite(values).any() and (signal is None or len(source)):
        raise ValueError(f"No bin bases had finite signal. Grid chromosomes: {_chromnames.show(bins.chrom)}. "
                         f"{name} chromosomes: {_chromnames.show(source.chrom) or 'unknown'}. "
                         "Check the assembly, coordinates and signal coverage.")
    return values, covered


def _assembly(facts):
    """The assembly a set's coordinates are on: its own fact, else its reference's; None when not known."""
    ref = facts.get('reference')
    return facts.get('assembly') or (ref.get('assembly') if isinstance(ref, dict) else None)


def check_same_genome(track_obj, bins, obj, signal, grid_names=None, track_names=None):
    """Refuse a signal that cannot be on the map's coordinates: another assembly (both known and different), another
    coordinate system than 0-based half-open, or no interval on any chromosome of the track (other spellings,
    '21' against 'chr21', that the importer could not match). An all-NaN table is never returned for these."""
    name = obj.facts.get('signal_name') or obj.facts.get('sample')
    target = f"grid {track_obj.facts.get('sample') or track_obj.object_id}"
    ours, theirs = _assembly(track_obj.facts), _assembly(obj.facts)
    if ours and theirs and ours != theirs:
        raise ValueError(f"signal {name} is on assembly {theirs} but the {target} is "
                         f"on {ours}: lift the signal over to {ours} (e.g. UCSC liftOver) and declare it again")
    system = obj.facts.get('coordinate_system')
    if system and system.replace(' ', '-') != '0-based-half-open':
        raise ValueError(f'signal {name}: coordinate_system {system}; bedGraph intervals must be 0-based half-open')
    on_map = set(bins.chrom)
    chroms = set(obj.facts.get('chrom_lengths') or {}) if signal is None else set(signal.chrom)
    if chroms and not on_map & chroms:
        show = lambda names: ', '.join(sorted(map(str, names))[:4]) + (' ...' if len(names) > 4 else '')
        raise ValueError(f"signal {name} has no interval on any chromosome of the {target} "
                         f"(signal: {show(set(track_names) if track_names is not None else chroms)}; "
                         f"grid: {show(set(grid_names) if grid_names is not None else on_map)}): rename the signal's chromosomes "
                         f"to the map's spelling or select chromosomes the signal covers")


def signal_names(objects, per_sample=False):
    """Name each track by signal_name, sample, external_set or object ID, in that order.

    The interval route allows one signal name across samples for reference comparisons. When the names collide
    within the relevant scope and the registered set names distinguish every track, use those set names instead.
    """
    sets = [obj.facts.get('external_set') for obj in objects]
    own = [obj.facts.get('signal_name') or obj.facts.get('sample') or set_name or obj.object_id
           for obj, set_name in zip(objects, sets)]
    keys = [(obj.facts.get('sample') or obj.object_id, name) for obj, name in zip(objects, own)] if per_sample else own
    if len(set(keys)) == len(keys):
        return own
    if None not in sets and len(set(sets)) == len(sets):
        return sets
    shared = sorted({str(n) for n, k in zip(own, keys) if keys.count(k) > 1})
    raise ValueError(f"the signal tracks {[str(n) for n in own]} share the name(s) {shared} and their set names "
                     f"{[str(n) for n in sets]} do not tell them apart: declare each signal set once under its own "
                     f"name, or give each a distinct signal_name in its declaration (declare: {{signal_name: ...}})")


def interval_signals(ctx, interval_sets, signals, params):
    """One covered-base mean per input interval and processed signal sample."""
    column = params['interval_class_column']
    rows, cache = [], {}
    names = signal_names([obj for obj, _ in signals], per_sample=True)
    for intervals in interval_sets:
        frame = class_intervals(intervals, column)
        source_sample = intervals.facts.get('sample') or intervals.object_id
        bins = frame[COORDS + ['interval_class']].assign(
            interval_sample=frame['sample'].fillna(source_sample) if 'sample' in frame else source_sample)
        if params['chroms']:
            bins = bins.loc[bins.chrom.isin(params['chroms'])]
        if bins.empty:
            raise ValueError('the interval set has no rows on the selected chromosomes')
        for (obj, signal), name in zip(signals, names):
            value, covered = signal_means(ctx, intervals, bins, obj, signal, cache)
            facts = obj.facts
            rows.append(bins.assign(sample=facts.get('sample') or obj.object_id, condition=facts.get('condition'),
                                    signal=name, signal_unit=facts.get('signal_unit'),
                                    signal_normalization=facts.get('signal_normalization'),
                                    value=value, covered_bp=covered))
    table = pd.concat(rows, ignore_index=True)[INTERVAL_COLUMNS]
    sources = [o.object_id for o in interval_sets]
    meta = dict(quantity='covered-base signal means per class interval',
                source=sources[0] if len(sources) == 1 else sources,
                class_column=column, signals=[o.object_id for o, _ in signals],
                **({'image': ctx.container.provenance()} if cache else {}))
    path = write_table(ctx, 'result/bin_signal/intervals.parquet', table, meta, tsv=True)
    return outputs({'bins': path}, {'bins': meta}, signal_stats(table, len(signals), len(interval_sets)))


def composition_values(ctx, obj, bins, kind):
    """Read exact assembly bin values on the compartment grid."""
    size = (obj.facts.get('binning') or {}).get('bin_size')
    if not size:
        raise ValueError(f"{obj.object_id} needs binning.bin_size. Supply it in the input registration "
                         "or in the upstream script's output facts.")
    assembly = _assembly(obj.facts)
    if not assembly:
        raise ValueError(f"{obj.object_id} needs reference.assembly. Supply it in the input registration "
                         "or in the upstream script's output facts.")
    paths = ctx.references.get(assembly, {}).get(kind, {})
    path = paths.get(size) or paths.get(str(size))
    if not path:
        raise ValueError(f"{obj.object_id}: {assembly} has no registered {kind} table at {size} bp. "
                         "A grid at a registered resolution has one.")
    source = read_table(path)[0]
    track = assembly_table(ctx, obj, source, f'{kind} table', frame=bins)
    column = 'GC' if kind == 'gc' else kind
    value = track.set_index(COORDS)[column].reindex(pd.MultiIndex.from_frame(bins[COORDS])).to_numpy()
    require_bin_matches(bins, source, np.isfinite(value).any(), f'{kind} table with finite values')
    return value


def signal_stats(frame, n_signals, n_tracks):
    return dict(n_bins=len(frame), n_signals=n_signals, n_tracks=n_tracks,
                fraction_covered=float(np.isfinite(frame.value).mean()) if len(frame) else None)


def switch_signals(ctx, obj, kind):
    bins = read_table(obj.path)[0]
    bins = bins.assign(chrom=bins.chrom.astype(str))
    value = composition_values(ctx, obj, bins, kind)
    before, after = bins.reference_pc1.to_numpy(), bins.pc1.to_numpy()
    valid = np.isfinite(before) & np.isfinite(after) & (before != 0) & (after != 0)
    labels = np.full(len(bins), None, dtype=object)
    labels[valid] = np.where(np.signbit(before[valid]) == np.signbit(after[valid]), 'stable', 'switched')
    table = bins.assign(signal=kind, interval_class=labels, value=value)[
        ['reference_condition', 'condition', *COORDS, 'reference_pc1', 'pc1', 'signal', 'interval_class', 'value']]
    meta = dict(quantity='assembly composition per switch bin', signal_track=kind, source=obj.object_id,
                bin_size=obj.facts['binning']['bin_size'])
    path = write_table(ctx, 'result/bin_signal/switch_bins.parquet', table, meta, tsv=True)
    return outputs({'bins': path}, {'bins': meta}, signal_stats(table, 1, 1))



def grid_signals(ctx, obj, kind, signals):
    """Annotate exact bin coordinates without requiring a compartment axis."""
    bins = read_table(obj.path)[0][COORDS].assign(chrom=lambda rows: rows.chrom.astype(str))
    if kind == 'registered':
        cache = {}
        rows = []
        for (signal_obj, signal), name in zip(signals, signal_names([item for item, _ in signals])):
            value, covered = signal_means(ctx, obj, bins, signal_obj, signal, cache)   # checks the genome too
            rows.append(bins.assign(signal=name, value=value, covered_bp=covered,
                                    sample=signal_obj.facts.get('sample'), condition=signal_obj.facts.get('condition')))
        table = pd.concat(rows, ignore_index=True)
    else:
        value = composition_values(ctx, obj, bins, kind)
        table = bins.assign(signal=kind, value=value, covered_bp=np.where(np.isfinite(value), bins.end - bins.start, 0))
    facts = dict(signal_track=kind, source=obj.object_id, **{name: obj.facts[name] for name in ('reference', 'binning')
                                                           if name in obj.facts})
    path = write_table(ctx, 'result/bin_signal/grid.parquet', table, facts, tsv=True)
    return outputs({'bins': path}, {'bins': facts}, signal_stats(table, len(signals) or 1, 1))


def run(ctx, inputs, params):
    kind = params.get('signal_track', 'registered')
    if switches := inputs.get('switches'):
        return switch_signals(ctx, switches[0], kind)
    signals = [(obj, signal_table(obj)) for obj in inputs.get('signals', [])]
    if intervals := inputs.get('intervals'):
        return interval_signals(ctx, intervals, signals, params)
    if kind == 'registered' and not signals:
        raise ValueError('Choose signal_sets or an assembly signal_track (gc, at, cpg_oe).')
    if grid := inputs.get('grid'):
        return grid_signals(ctx, grid[0], kind, signals)
    if kind != 'registered':
        signals = [(None, None)]
    names = signal_names([obj for obj, _ in signals]) if kind == 'registered' else [kind]
    rows, cache = [], {}
    for track_obj in inputs['tracks']:
        sample = track_obj.facts.get('sample')
        if not sample:
            raise ValueError(f"{track_obj.object_id} needs sample. Supply it in the input registration "
                             "or in the upstream script's output facts.")
        track = read_table(track_obj.path)[0]
        bins = track[COORDS + ['E1']].assign(chrom=track.chrom.astype(str)).reset_index(drop=True)
        for (obj, signal), name in zip(signals, names):
            facts = obj.facts if obj else {}
            if obj:
                value, covered = signal_means(ctx, track_obj, bins, obj, signal, cache)
            else:
                value = composition_values(ctx, track_obj, bins, kind)
                # A finite value represents the entire assembly bin on this grid.
                covered = np.where(np.isfinite(value), bins.end - bins.start, 0)
            rows.append(bins[COORDS].assign(
                sample=sample, condition=track_obj.facts.get('condition'), signal=name,
                signal_sample=facts.get('sample'), signal_condition=facts.get('condition'),
                e1=bins.E1.to_numpy(float), value=value, covered_bp=covered))
    frame = pd.concat(rows, ignore_index=True)[COLUMNS] if rows else pd.DataFrame(columns=COLUMNS)
    meta = dict(quantity='signal mean over the covered bases of each Hi-C bin, with the bin E1',
                definition='sum(value * overlap_bp) / covered_bp; uncovered bases and missing values left out; '
                           'no covered base = NaN',
                signals={n: dict(sample=o.facts.get('sample'), condition=o.facts.get('condition'),
                                 format='bigwig' if is_bigwig(o) else 'intervals', signal_unit=o.facts.get('signal_unit'),
                                 signal_normalization=o.facts.get('signal_normalization'), object_id=o.object_id)
                         for (o, _), n in zip(signals, names) if o},
                tracks=[t.object_id for t in inputs['tracks']],
                bin_size=sorted({(t.facts.get('binning') or {}).get('bin_size') for t in inputs['tracks']} - {None}),
                **({'image': ctx.container.provenance(),
                    'bigwig_read': "pyBigWig stats(type='mean' / 'coverage', exact=True) at the bins (bigwig_stats.py)"}
                   if cache else {}))
    if kind != 'registered':
        meta.update(quantity='assembly composition per Hi-C bin, with the bin E1', signal_track=kind,
                    definition='Exact assembly-bin value. covered_bp counts the full bin when the value is finite.')
    path = write_table(ctx, 'result/bin_signal/bins.parquet', frame, meta, tsv=True)
    return outputs({'bins': path}, {'bins': meta},
                   signal_stats(frame, len(signals), len(inputs['tracks'])))
