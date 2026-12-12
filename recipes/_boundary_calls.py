"""Boundary calls of any registered caller, for the boundary family's comparisons (plain pandas; no engine import).

The insulation track (insulation_track) is the family's shared input: it gives the bin grid and tells a bin the other
condition can evaluate from one it cannot. The boundaries compared can come from another caller as well:
- a domain caller's per-sample result (for example dihmm_domains or arrowhead_domains, whose first table is
  chrom/start/end domains);
- a per-sample table of positions (chrom with position or start, for example dihmm_domains' gap_boundaries table or a
  registered set of calls);
- an insulation_track table (its evaluable calls, the default caller).

Domain tables give boundaries by one of two rules:
- gaps: one boundary per gap of at most max_gap_bp between consecutive domains of a chromosome (a chromosome end is no
  boundary). Dixon et al. 2012 Supplementary Information p. 9 for DI-HMM domains (max_gap_bp 400 kb): the region
  between two domains is the boundary, an interval (most under 50 kb; two touching domains give a region of no width at
  their shared coordinate). The boundary keeps its region (region_start, region_end: the end of the domain before, the
  start of the one after) and is placed at the region's midpoint, the position dihmm_domains' gap_boundaries table and
  Dixon's own archived files give and the one their average profiles take (SI p. 13). Matching reads the region (Dixon
  compares boundary regions between cell types and species, SI p. 13); the dip and the evaluable bin read the position.
- ends: every domain start and end, each a region of no width. Nested domains (Arrowhead) have no gaps between
  consecutive domains, so `auto` takes ends when the domains of a chromosome overlap and gaps otherwise.
Positions are placed on the tracks' bin grid (start of the bin that holds them); a region covers the bins from the one
holding its start to the one holding its last base (first_bin, last_bin; a region of no width, and a call given as a
position, the one bin holding it)."""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from _hic import align_chroms

COORDS = ['chrom', 'start', 'end']
RULES = ('auto', 'gaps', 'ends')
REGION = ['region_start', 'region_end']         # a boundary region in bp (a domain caller's gap)
BINS = ['first_bin', 'last_bin']                # the region on the bin grid: starts of its first and last bin


def caller_of(path):
    """The measure whose job wrote `path`, read from hicrun's work layout (<work>/jobs/<measure>/<label>-<key>/out/),
    or None for a table from elsewhere."""
    parts = Path(str(path)).parts
    if 'jobs' in parts:
        i = len(parts) - 1 - parts[::-1].index('jobs')
        if i + 1 < len(parts) - 1:
            return parts[i + 1]
    return None


def _overlapping(domains):
    for _, g in domains.groupby('chrom', sort=False):
        g = g.sort_values('start', kind='stable')
        if (g.start.to_numpy()[1:] < g.end.cummax().to_numpy()[:-1]).any():
            return True
    return False


def domain_boundaries(domains, rule, max_gap_bp):
    """(chrom/position frame, rule used) of a domain table under `rule` (auto | gaps | ends)."""
    domains = domains.astype({'start': 'int64', 'end': 'int64'})
    if rule == 'auto':
        rule = 'ends' if _overlapping(domains) else 'gaps'
    rows = []
    if rule == 'ends':
        ends = pd.concat([domains[['chrom', 'start']], domains[['chrom', 'end']].rename(columns={'end': 'start'})])
        rows = [(c, x, x, x) for c, x in ends.itertuples(index=False, name=None)]
    else:
        for chrom, g in domains.sort_values(['chrom', 'start'], kind='stable').groupby('chrom', sort=False):
            starts, ends = g.start.to_numpy(), g.end.to_numpy()
            for before, after in zip(ends[:-1], starts[1:]):
                gap = int(after) - int(before)
                if 0 <= gap <= int(max_gap_bp):
                    rows.append((chrom, int(before) + gap // 2, int(before), int(after)))
    return pd.DataFrame(rows, columns=['chrom', 'position'] + REGION).astype(
        {'chrom': str, 'position': 'int64', 'region_start': 'int64', 'region_end': 'int64'}), rule


def read_calls(path, rule='auto', max_gap_bp=400000):
    """(chrom/position frame, how the table was read) of one sample's boundary calls (see the module text)."""
    if rule not in RULES:
        raise ValueError(f'calls_rule={rule!r}: one of {list(RULES)}')
    frame = pd.read_csv(path, sep='\t', dtype={'chrom': str})
    cols = set(frame.columns)
    if 'chrom' not in cols:
        raise ValueError(f'{path}: a table of boundary calls needs a chrom column (has {sorted(cols)})')
    if {'is_boundary', 'evaluable'} <= cols:
        keep = (frame.is_boundary.astype(str).str.lower().isin(['true', '1'])
                & frame.evaluable.astype(str).str.lower().isin(['true', '1']))
        return frame.loc[keep, ['chrom', 'start']].rename(columns={'start': 'position'}), 'evaluable insulation calls'
    if 'position' in cols:
        return frame[['chrom', 'position']].astype({'position': 'int64'}), 'positions (position column)'
    if {'start', 'end'} <= cols:
        pos, used = domain_boundaries(frame[COORDS], rule, max_gap_bp)
        how = (f'domain gaps of at most {int(max_gap_bp)} bp, one boundary region per gap, placed at its midpoint'
               if used == 'gaps' else 'every domain start and end')
        return pos, f'{how} (calls_rule {rule}' + (f' -> {used})' if rule == 'auto' else ')')
    if 'start' in cols:
        return frame[['chrom', 'start']].rename(columns={'start': 'position'}).astype({'position': 'int64'}), \
            'positions (start column)'
    raise ValueError(f'{path}: give domains (chrom start end), positions (chrom position) or calls (chrom start); '
                     f'has {sorted(cols)}')


def on_grid(positions, size, chroms=None, snap=True):
    """(calls as chrom/start/end, number dropped because their chromosome is not in `chroms`). snap: start = the start
    of the bin that holds the position, end = start + size; otherwise start = the position, end = position + 1 (the
    consensus clusters DI-HMM positions as they are and places each consensus boundary on the grid afterwards). Calls
    that carry a region (region_start, region_end: a domain caller's gap) keep it on the grid as first_bin and last_bin,
    the starts of the bins holding its start and its last base (a region of no width: the bin holding it); matching
    reads it (_boundary.match_counts)."""
    pos = positions.copy()
    pos['chrom'] = pos.chrom.astype(str)
    dropped = 0
    if chroms is not None:
        pos = align_chroms(pos, chroms, ('boundary calls', 'tracks'))
        keep = pos.chrom.isin(set(chroms))
        dropped = int((~keep).sum())
        pos = pos[keep]
    size = int(size)
    start = (pos.position.astype('int64') // size) * size if snap else pos.position.astype('int64')
    end = start + (size if snap else 1)
    out = pd.DataFrame({'chrom': pos.chrom.to_numpy(), 'start': start.to_numpy(), 'end': end.to_numpy()})
    if set(REGION) <= set(pos.columns):
        lo, hi = pos.region_start.astype('int64').to_numpy(), pos.region_end.astype('int64').to_numpy()
        out['first_bin'] = lo // size * size
        out['last_bin'] = np.maximum(out.first_bin.to_numpy(), np.where(hi > lo, (hi - 1) // size * size, lo // size * size))
    out = out.drop_duplicates(COORDS)
    return out.sort_values(['chrom', 'start'], kind='stable').reset_index(drop=True), dropped


def entries(spec):
    """{label: path} of a per-sample input given as a hicrun list [{label, path, ...}] or a dict {label: path}."""
    if isinstance(spec, dict):
        return {str(k): str(v) for k, v in spec.items()}
    if isinstance(spec, list):
        return {str(e['label']): str(e['path']) for e in spec}
    raise ValueError(f'calls: give a per-sample result of a boundary caller or {{sample: table}} (got {type(spec).__name__})')


def as_positions(spec, size, rule='auto', max_gap_bp=400000):
    """(positions, source text) of a `boundaries` input that is a caller's result or a table of positions rather than an
    insulation track or a reference_boundaries table, or None when the table is one of those (read it as before)."""
    label = None
    if isinstance(spec, list):
        if len(spec) != 1:
            return None
        label, spec = spec[0]['label'], spec[0]['path']
    head = pd.read_csv(spec, sep='\t', nrows=0).columns
    caller = caller_of(spec)
    if 'is_boundary' in head or 'evaluable' in head:
        return None
    if 'position' not in head and not ({'start', 'end'} <= set(head) and caller):
        return None
    pos, how = read_calls(spec, rule, max_gap_bp)
    grid, _ = on_grid(pos, size)
    who = caller or 'given table'
    # a fixed set is read at one bin per boundary (the dip, the evaluable bin): the position, a gap at its midpoint
    return grid[COORDS], f'{who} calls of {label or spec}: {how}'


def window_on_grid(window_bp, size):
    """The insulation window in bp a track and the boundary comparisons read at `size` bp bins: `window_bp` rounded to
    the nearest whole multiple of the bin size (cooltools needs a multiple), half a bin rounded up. cworld
    matrix2insulation, the reference implementation of Crane et al. 2015, converts its square to bins with ceil, so a
    tie goes the same way and the square is not smaller than asked (500 kb at 40 kb bins: 520 kb)."""
    size = int(size)
    return max(1, math.floor(int(window_bp) / size + 0.5)) * size


def check_window(p, window, size, measure):
    """The comparison's window (the `window` parameter on the tracks' grid); stops when the tracks have another one.
    hicrun makes insulation_track results given at another window again at this one (inputs_at), so this stops only
    tracks given as tables."""
    want = window_on_grid(p['window'], size)
    if int(window) != want:
        raise ValueError(
            f'the tracks were made with window {int(window)} bp; {measure} reads boundaries at window={int(p["window"])} '
            f'bp, {want} bp at {int(size)} bp bins (the nearest whole multiple, half a bin rounded up as cworld '
            'matrix2insulation does). Domain-scale comparisons default to 500 kb (Crane et al. 2015 Methods: a 500 kb '
            f'square captures best the major robust boundaries): pass the insulation_track result itself (hicrun makes it '
            'again at this window), make the tracks with insulation_track(..., '
            f'window={want}), or give window={int(window)} here to compare at the tracks\' window (200000: '
            'sub-domain scale).')
    return want
