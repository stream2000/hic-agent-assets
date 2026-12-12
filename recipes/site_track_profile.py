"""site_track_profile: the average of a per-bin track around sets of 1D sites or over sets of intervals, per sample,
and the difference of condition means against a reference condition.

The windows and their averaging are deepTools computeMatrix's (Ramirez et al. 2016; deepTools 3.5.5 heatmapper):
each window's value is the mean of the track over the window's bases that the track covers (a base-weighted mean of
the overlapping bins; bases without a finite value are left out, or count as 0 with missing='zero', as
--missingDataAsZero). The profile at a position is the mean over sites of the finite window values (plotProfile's
nan-mean).

- mode reference_point: windows of `bin_size` bp centred on the site's reference point at offsets
  -flank..+flank in steps of `bin_size` (deepTools reference-point with the reference bin centred on the site).
- mode scale_regions: `flank` upstream in `bin_size` windows, the body cut into `body_bins` pieces as deepTools
  scale-regions does (numpy linspace of the body's bases, integer edges), `flank` downstream.
With use_strand, a minus-strand site has its 5' end at `end` and its windows read right to left (deepTools).

Two options read a track the way insulation_profile does (the insulation_profile measure is this recipe with
them set):
- grid track_bins (reference_point only): the positions are the track bin holding the reference point and the whole
  bins beside it (bin = point // bin size), not windows centred on the point; each value is one bin's value.
- support every_sample: at each position only the sites with a value in every sample of the call are averaged, so the
  samples are read on the same sites (deepTools and the default `own` average each sample's own sites). The summary
  then also gives center_own, the centre over each sample's own finite sites (the `own` centre), beside it.

With reference_condition, contrast.tsv reads the change of each set three ways: at the centre, against the set's own
flanks ((centre - flank) of the condition minus that of the reference) and against each compare_to set ((centre -
that set's centre) change), each as the condition-mean value and its range over library pairs (the registered pairs,
else every condition x reference library).

In scale_regions mode the summary also reads each set with its intervals weighted by length (center_bp_weighted:
the mean over sites of the body value weighted by end - start, so long intervals weigh by their bases, as pooling the
bases of the whole set does; flank_mean_bp_weighted the same over the two outermost positions), and contrast.tsv adds
the readings center_bp_weighted and vs_flanks_bp_weighted (their changes; library-pair range, no block interval or
shift null). With pool = [numerator, denominator] (two count columns of the track, as trans and coverage of
distal_local_ratio), it also reads the set as one pool of contacts: center_pooled = the numerator summed over the
set's bodies merged into one set of bases (overlapping intervals count their shared bases once, so each contact end
counts once) / the denominator summed the same way (bins where both have a value), flank_mean_pooled the same over the
two outermost windows of every site merged, less the bases of any body of the set (summary center_minus_flank_pooled:
their difference, the per-sample value of vs_flanks_pooled for hic.compare), and contrast.tsv adds
center_pooled and vs_flanks_pooled (library-pair range; with the spatial reading, a 95 % arm-block interval: the merged
pieces by the arm of their middle, the same arm draws as the other readings): a ratio of sums, where
center_bp_weighted is a mean of the bins' ratios.

contrast_by_flank.tsv (with the spatial reading): the vs_flanks change at the flank and at a half, a quarter and an
eighth of it (whole bins, at least one; the two windows that far from the site, or from the body's ends), with its
library-pair range and a 95 % arm-block interval
(the contrast's arm draws); the row at the flank is the contrast's vs_flanks row. No shift null per width.

Spatial reading of the contrast (_spatial.py; permutation=circular_shift): every contrast row gets a 95 % interval
from resampling chromosome arms of the sites (bootstrap_blocks; one arm draw shared by all sets, so a set comparison
keeps its pairing), and the centre and flank readings a circular-shift null: in each of permutations draws every set
is moved along each chromosome by one uniform offset (wrapping at the track's chromosome end; the sites keep their
spacing and widths, the sets their relative layout), and the same change is read at the moved sites. The vs_permuted
row is the centre change minus the mean change at the moved sites: the change at the sites beyond the change of the
track at positions laid out the same way, with p_perm. Seeded by seed.

Inputs: tracks (a per-sample result: one per-bin table per sample with chrom/start/end and the value `column`; or
a path: a table with sample/condition columns, or a bedGraph), sites (named files {set: BED or narrowPeak}).
"""
import warnings

import numpy as np
import pandas as pd

from _boundary_calls import window_on_grid
from _chroms import homolog_groups, part_of, split_parts
from _set_overlap import membership
from _hic import Timer, _bare, name_map, read_job, write_result
from _spatial import arm_blocks, bp_offsets, interval, shift_floor

MAIN_COLUMNS = ('chrom', 'start', 'end')
warnings.filterwarnings('ignore', 'Mean of empty slice')


# a dict {sample: path} given to tracks reaches the job as a dict, with no condition per sample
DICT_TRACKS = ('tracks takes the result of the per-sample measure that made the tracks (pass the result itself, for '
               'example tracks=<the insulation_track or distal_local_ratio result>: it carries each sample\'s condition '
               'and unit) or one path to a table with sample and condition columns; a dict {{sample: path}} carries '
               'no condition (got a dict of {n} entries)')


def read_track_inputs(value):
    """[(label, condition, frame)] from the bound `tracks` input."""
    if isinstance(value, dict):
        raise ValueError(DICT_TRACKS.format(n=len(value)))
    if isinstance(value, list):
        return [(t['label'], t.get('group') or '', read_track(t['path'])) for t in value]
    frame = read_track(value)
    if 'sample' in frame.columns:
        cond = frame['condition'] if 'condition' in frame.columns else pd.Series('', index=frame.index)
        return [(s, str(cond[part.index[0]]), part.reset_index(drop=True)) for s, part in frame.groupby('sample', sort=False)]
    return [('track', '', frame)]


def read_track(path):
    head = pd.read_csv(path, sep='\t', nrows=1, header=None, comment='#')
    if str(head.iloc[0, 0]) == 'chrom':
        return pd.read_csv(path, sep='\t')
    frame = pd.read_csv(path, sep='\t', header=None, comment='#')  # bedGraph: chrom start end value
    if frame.shape[1] < 4:
        raise ValueError(f'{path}: a track needs chrom, start, end and a value (bedGraph) or a header with them')
    frame = frame.iloc[:, :4]
    frame.columns = ['chrom', 'start', 'end', 'value']
    return frame


def read_sites(path):
    """(sites, which rows): a BED / narrowPeak, or a headed table; a table with is_boundary (an insulation_track) gives
    its called rows, one with evaluable and no is_boundary (a reference_boundaries table) its evaluable rows."""
    head = pd.read_csv(path, sep='\t', nrows=1, header=None, comment='#')
    has_header = not str(head.iloc[0, 1]).lstrip('-').isdigit()
    frame = pd.read_csv(path, sep='\t', header=0 if has_header else None, comment='#')
    how = 'every row'
    if has_header:
        frame = frame.rename(columns={c: c.lower() for c in frame.columns})
        boundary_rule = None
        for flag, what in (('is_boundary', 'the is_boundary rows (a boundary track)'),
                           ('evaluable', 'the evaluable rows (a boundary table)')):
            if flag in frame.columns:
                frame = frame[frame[flag].astype(str).str.lower().isin(['true', '1'])].reset_index(drop=True)
                how = what
                boundary_rule = frame.get('threshold_rule')
                break
        names = {'chr': 'chrom', 'chromosome': 'chrom', 'chromstart': 'start', 'chromend': 'end'}
        frame = frame.rename(columns=names)
        if not {'chrom', 'start', 'end'} <= set(frame.columns):
            raise ValueError(f'{path}: sites need chrom, start and end columns (or a headerless BED)')
        out = pd.DataFrame({'chrom': frame.chrom.astype(str), 'start': frame.start.astype(int), 'end': frame.end.astype(int)})
        out['name'] = frame['name'].astype(str) if 'name' in frame.columns else ''
        out['strand'] = frame['strand'].astype(str) if 'strand' in frame.columns else '.'
        out['summit'] = frame['peak'].astype(int) if 'peak' in frame.columns else -1
        if boundary_rule is not None:
            out['threshold_rule'] = boundary_rule
        return out, how
    out = pd.DataFrame({'chrom': frame[0].astype(str), 'start': frame[1].astype(int), 'end': frame[2].astype(int)})
    out['name'] = frame[3].astype(str) if frame.shape[1] > 3 else ''
    out['strand'] = frame[5].astype(str) if frame.shape[1] > 5 else '.'
    out['summit'] = frame[9].astype(int) if frame.shape[1] > 9 else -1  # narrowPeak column 10, -1 = none
    return out, how


def expand_homolog_sites(sites, track_names):
    """Copy assembly-coordinate sites onto registered homologs when the track lacks the base contig."""
    groups = homolog_groups(track_names)
    if not groups:
        return sites
    tracks = {_bare(c) for c in track_names}
    targets = {base: contigs for base, contigs in groups.items() if base not in tracks}
    base = sites.chrom.map(_bare)
    copies = [sites.loc[base.eq(chrom)].assign(chrom=contig)
              for chrom, contigs in targets.items() for contig in contigs]
    return pd.concat([sites.loc[~base.isin(targets)], *copies], ignore_index=True) if copies else sites


class Track:
    """One chromosome-indexed per-bin track; window means as deepTools computes them from bigWig bases."""

    def __init__(self, frame, column, missing, label, track_names):
        self.missing = missing
        self.chroms = {}
        names = frame.chrom.astype(str)
        keys = name_map(names.unique(), track_names)
        seen = {}
        for chrom, part in frame.groupby(names, sort=False):
            key = keys[chrom]
            if key in seen:
                raise ValueError(f'track {label} has two spellings of one chromosome: {seen[key]!r} and {chrom!r}')
            seen[key] = chrom
            part = part.sort_values('start')
            s, e = part.start.to_numpy(np.int64), part.end.to_numpy(np.int64)
            if np.any(s[1:] < e[:-1]):
                raise ValueError(f'track bins overlap on {chrom}; a per-bin track has one value per base')
            v = pd.to_numeric(part[column], errors='coerce').to_numpy(float)
            ok = np.isfinite(v)
            length = (e - s).astype(float)
            cv = np.concatenate([[0.0], np.cumsum(np.where(ok, v * length, 0.0))])
            cl = np.concatenate([[0.0], np.cumsum(np.where(ok, length, 0.0))])
            self.chroms[key] = (s, e, v, ok, cv, cl)
        self.bin_size = int(np.median(np.concatenate([c[1] - c[0] for c in self.chroms.values()])))

    def has(self, chrom):
        return chrom in self.chroms

    def flat(self):
        """All chromosomes end to end (each at its own offset, its length = its last bin end): (offset and length per
        chromosome, and the arrays of means() over the whole genome), for reading many windows on many chromosomes in one
        call (means_flat)."""
        if getattr(self, '_flat', None) is None:
            place, at, parts = {}, 0, []
            for chrom, (s, e, v, ok, cv, cl) in self.chroms.items():
                place[chrom] = (at, int(e.max()) if len(e) else 0)
                parts.append((s + at, e + at, v, ok))
                at += place[chrom][1]
            s, e = np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts])
            v, ok = np.concatenate([x[2] for x in parts]), np.concatenate([x[3] for x in parts])
            length = (e - s).astype(float)
            cv = np.concatenate([[0.0], np.cumsum(np.where(ok, v * length, 0.0))])
            cl = np.concatenate([[0.0], np.cumsum(np.where(ok, length, 0.0))])
            self._flat = (place, (s, e, v, ok, cv, cl))
        return self._flat

    def grid(self, step):
        """{chrom: (index of its first bin in flat(), number of bins)} when every chromosome's bins are the step grid
        from 0 (the last bin may be short) and a missing value is skipped, so a one-bin window's mean is that bin's
        value; else None."""
        if self.missing == 'zero':
            return None
        out, at = {}, 0
        for chrom, (s, e, v, ok, cv, cl) in self.chroms.items():
            n = len(s)
            if n == 0 or not (np.array_equal(s, np.arange(n, dtype=np.int64) * step)
                              and np.array_equal(e[:-1], s[:-1] + step) and 0 < e[-1] - s[-1] <= step):
                return None
            out[chrom] = (at, n)
            at += n
        return out

    def means_flat(self, a, b):
        """means() for windows already clipped to their chromosome and moved to its offset of flat()."""
        s, e, v, ok, cv, cl = self.flat()[1]
        return self._means(s, e, v, ok, cv, cl, a, b)

    def means(self, chrom, a, b):
        """Mean of the track over [a, b) for arrays of windows on one chromosome."""
        s, e, v, ok, cv, cl = self.chroms[chrom]
        return self._means(s, e, v, ok, cv, cl, a, b)

    def sums(self, chrom, a, b):
        """(sum of value x bases, bases with a value) over [a, b) for arrays of windows on one chromosome."""
        s, e, v, ok, cv, cl = self.chroms[chrom]
        return self._sums(s, e, v, ok, cv, cl, a, b)

    def _means(self, s, e, v, ok, cv, cl, a, b):
        total, covered = self._sums(s, e, v, ok, cv, cl, a, b)
        a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
        if self.missing == 'zero':
            return total / (b - a)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(covered > 0, total / np.where(covered > 0, covered, 1), np.nan)

    def _sums(self, s, e, v, ok, cv, cl, a, b):
        a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
        i0 = np.searchsorted(e, a, side='right')     # first bin ending after a
        i1 = np.searchsorted(s, b, side='left')      # bins starting before b: [i0, i1)
        total, covered = cv[i1] - cv[i0], cl[i1] - cl[i0]
        has = i1 > i0
        # clip the first and the last overlapping bin to the window
        f = np.where(has, i0, 0)
        cut = np.where(has & ok[f], np.clip(a - s[f], 0, None), 0).astype(float)
        total -= cut * np.where(has & ok[f], v[f], 0.0)
        covered -= cut
        g = np.where(has, i1 - 1, 0)
        cut = np.where(has & ok[g], np.clip(e[g] - b, 0, None), 0).astype(float)
        total -= cut * np.where(has & ok[g], v[g], 0.0)
        covered -= cut
        return total, covered


def merged(chrom, a, b):
    """{chrom: (starts, ends)} of the windows [a, b) merged into non-overlapping pieces (empty windows dropped)."""
    chrom, a, b = np.asarray(chrom).astype(str), np.asarray(a, np.int64), np.asarray(b, np.int64)
    a = np.maximum(a, 0)
    out = {}
    for c in dict.fromkeys(chrom):
        on = (chrom == c) & (b > a)
        if not on.any():
            continue
        order = np.argsort(a[on], kind='stable')
        sa, sb = a[on][order], b[on][order]
        reach = np.maximum.accumulate(sb)
        new = np.concatenate([[True], sa[1:] > reach[:-1]])          # a piece starts past every earlier end
        idx = np.flatnonzero(new)
        out[c] = (sa[idx], np.maximum.reduceat(sb, idx))
    return out


def less(pieces, minus):
    """{chrom: (starts, ends)} of `pieces` without the bases of `minus` (both merged)."""
    out = {}
    for c, (sa, sb) in pieces.items():
        ma, mb = minus.get(c, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
        ra, rb = [], []
        for x, y in zip(sa, sb):
            i = np.searchsorted(mb, x, side='right')                  # the first body ending after x
            while x < y and i < len(ma) and ma[i] < y:
                if ma[i] > x:
                    ra.append(x)
                    rb.append(ma[i])
                x = max(x, mb[i])
                i += 1
            if x < y:
                ra.append(x)
                rb.append(y)
        if ra:
            out[c] = (np.array(ra, np.int64), np.array(rb, np.int64))
    return out


def pool_pieces(sites, a, b, centre_cols, k, short):
    """(bodies, flanks): the set's bodies merged, and its two outermost windows merged less every body; each
    {chrom: (starts, ends)}."""
    keep = ~short
    chrom = sites.chrom.astype(str).to_numpy()[keep]
    bodies = merged(chrom, sites.start.to_numpy(np.int64)[keep], sites.end.to_numpy(np.int64)[keep])
    if not k:
        return bodies, {}
    ends = merged(np.concatenate([chrom, chrom]), np.concatenate([a[keep, 0], a[keep, -1]]),
                  np.concatenate([b[keep, 0], b[keep, -1]]))
    return bodies, less(ends, bodies)


def pool_sums(pieces, num, den):
    """(chrom per piece, middle per piece, numerator sum per piece, denominator sum per piece)."""
    cs, mids, ns, ds = [], [], [], []
    for c, (sa, sb) in pieces.items():
        cs += [c] * len(sa)
        mids.append(sa + (sb - sa) // 2)
        has = num.has(c) and den.has(c)        # a chromosome this sample's track lacks adds nothing (same pieces)
        ns.append(num.sums(c, sa, sb)[0] if has else np.zeros(len(sa)))
        ds.append(den.sums(c, sa, sb)[0] if has else np.zeros(len(sa)))
    cat = lambda x, t: np.concatenate(x) if x else np.zeros(0, t)
    return np.array(cs, dtype=object), cat(mids, np.int64), cat(ns, float), cat(ds, float)


def pooled_ratio(n, d, w=None):
    w = np.ones(len(n)) if w is None else w
    den = float(np.sum(w * d))
    return float(np.sum(w * n)) / den if den > 0 else np.nan


def not_read(sets, p):
    """{parameter: reason} for a choice the site files could not carry, said on its Choices line (facts not_read):
    reference=summit where no site of a set has a summit, start or end and use_strand where no site of a set has a
    strand (each then reads the centre, or genome order)."""
    def which(test):
        miss = [n for n, s in sets.items() if test(s)]
        return '' if not miss else 'every set' if len(miss) == len(sets) else ', '.join(miss)
    no_strand = which(lambda s: not s.strand.isin(['+', '-']).any())
    out = {}
    if p['mode'] == 'reference_point' and p['reference'] == 'summit':
        w = which(lambda s: not (s.summit >= 0).any())
        if w:
            out['reference'] = f'no site has a summit (narrowPeak column 10 or a peak column) in {w}: read at the centre'
    elif p['mode'] == 'reference_point' and p['reference'] in ('start', 'end') and p['use_strand'] and no_strand:
        out['reference'] = f'no site has a strand (+ or -) in {no_strand}: its {p["reference"]} is read in genome order'
    if p['use_strand'] and no_strand:
        out['use_strand'] = f'no site has a strand (+ or -) in {no_strand}: read in genome order'
    return out


def reference_point(sites, p, minus):
    """Each site's reference point (bp) in reference_point mode."""
    st, en = sites.start.to_numpy(np.int64), sites.end.to_numpy(np.int64)
    ref = p['reference']
    if ref == 'center':
        return st + (en - st) // 2
    if ref == 'start':
        return np.where(minus, en, st)
    if ref == 'end':
        return np.where(minus, st, en)
    if ref == 'summit':
        summit = sites.summit.to_numpy(np.int64)
        return np.where(summit >= 0, st + summit, st + (en - st) // 2)
    raise ValueError(f"reference is center, start, end or summit, got {ref!r}")


def flank_bins(flank, step):
    """The flank in whole windows of `step` bp (deepTools: upstream and downstream lengths are whole bins): the
    insulation window's rule, the nearest whole multiple with half a bin rounded up (500 kb at 40 kb: 13 bins, 520 kb);
    0 stays 0."""
    return window_on_grid(flank, step) // step if int(flank) else 0


def windows(sites, p, step):
    """(window starts, window ends, position labels, flank bins, rows that are missing): starts and ends are arrays of
    shape (n_sites, n_positions) in reading order (5' to 3' with use_strand)."""
    k = flank_bins(p['flank'], step)
    minus = (sites.strand.to_numpy() == '-') if p['use_strand'] else np.zeros(len(sites), bool)
    st, en = sites.start.to_numpy(np.int64), sites.end.to_numpy(np.int64)
    if p['mode'] == 'reference_point':
        point = reference_point(sites, p, minus)
        offsets = np.arange(-k, k + 1) * step
        signed = np.where(minus[:, None], -offsets[None, :], offsets[None, :])
        if p.get('grid', 'site') == 'track_bins':
            a = (point // step)[:, None] * step + signed   # the bin holding the point and whole bins beside it
        else:
            a = point[:, None] + signed - step // 2
        labels = pd.DataFrame({'segment': 'site', 'position': np.arange(len(offsets)), 'offset_bp': offsets})
        return a, a + step, labels, k, np.zeros(len(sites), bool)
    if p['mode'] != 'scale_regions':
        raise ValueError(f"mode is reference_point or scale_regions, got {p['mode']!r}")
    if p.get('grid', 'site') == 'track_bins':
        raise ValueError('grid track_bins reads the bins around a reference point; it goes with mode reference_point')
    nb = int(p['body_bins'])
    if nb < 1:
        raise ValueError('body_bins must be at least 1')
    length = en - st
    # the body's bases cut as deepTools does: numpy linspace(0, length, nBins, endpoint=False, dtype=int), each piece
    # at least one base; flanks in bin_size windows. Windows in genome order; a minus-strand row is reversed after.
    rel = (np.stack([np.linspace(0, L, nb, endpoint=False).astype(np.int64) for L in length]) if len(length)
           else np.zeros((0, nb), np.int64))
    edges = np.concatenate([rel, length[:, None]], axis=1)
    lo, hi = edges[:, :-1], np.maximum(edges[:, 1:], edges[:, :-1] + 1)
    up_a = st[:, None] + (np.arange(-k, 0) * step)[None, :]
    dn_a = en[:, None] + (np.arange(k) * step)[None, :]
    a = np.concatenate([up_a, st[:, None] + lo, dn_a], axis=1)
    b = np.concatenate([up_a + step, st[:, None] + hi, dn_a + step], axis=1)
    a = np.where(minus[:, None], a[:, ::-1], a)
    b = np.where(minus[:, None], b[:, ::-1], b)
    short = length < step  # deepTools: a body shorter than the bin size gives a row of missing values
    a[short], b[short] = 0, 0
    labels = pd.DataFrame({'segment': ['upstream'] * k + ['body'] * nb + ['downstream'] * k,
                           'position': np.arange(2 * k + nb),
                           'offset_bp': np.concatenate([np.arange(-k, 0) * step, np.full(nb, np.nan), np.arange(k) * step]),
                           'body_fraction': np.concatenate([np.full(k, np.nan), np.arange(nb) / nb, np.full(k, np.nan)])})
    return a, b, labels, k, short


def site_matrix(track, sites, a, b, empty):
    out = np.full(a.shape, np.nan)
    for chrom in sites.chrom.unique():
        rows = np.flatnonzero((sites.chrom.to_numpy() == chrom) & ~empty)
        if len(rows):
            out[rows] = track.means(chrom, a[rows].ravel(), b[rows].ravel()).reshape(len(rows), -1)
    return out


def compare_to(p, sets):
    """The comparison sets named by compare_to (a set name or a list), each one of this call's sets."""
    names = p.get('compare_to') or []
    names = [names] if isinstance(names, str) else list(names)
    unknown = [n for n in names if n not in sets]
    if unknown:
        raise ValueError(f'compare_to {unknown} are not among the site sets of the call {list(sets)}')
    return names


def library_pairs(tracks, summ, ref):
    """{condition: [(sample, reference sample)]} and how they were formed: the registered pairs (pair_with) when every
    sample of the condition names a reference sample, else every condition x reference library."""
    meta = {t['label']: t for t in tracks} if isinstance(tracks, list) else {}
    cond_of = dict(zip(summ['sample'], summ['condition']))
    refs = [x for x, c in cond_of.items() if c == ref]
    out, how = {}, {}
    for cond in dict.fromkeys(c for c in cond_of.values() if c and c != ref):
        mine = [x for x, c in cond_of.items() if c == cond]
        named = [(x, (meta.get(x) or {}).get('pair_with') or '') for x in mine]
        if named and all(r in refs for _, r in named):
            out[cond], how[cond] = named, 'registered pairs (pair_with)'
        else:
            out[cond] = [(x, r) for x in mine for r in refs]
            how[cond] = f'every {cond} x {ref} library ({len(mine)} x {len(refs)})'
    return out, how


def contrasts(summ, tracks, ref, others):
    """Per set and condition the change against the reference condition read three ways: at the centre (no background:
    the track's own scale, against its genome median only where each library's track is centred on it), against the set's own flanks ((centre - flank) change), and against each
    comparison set ((centre - the comparison set's centre) change); each as the condition-mean value and its range over
    library pairs."""
    pairs, how = library_pairs(tracks, summ, ref)
    by = summ.set_index(['set', 'sample'])
    cond_of = dict(zip(summ['sample'], summ['condition']))
    rows = []
    for set_name in dict.fromkeys(summ['set']):
        readings = [('center', None), ('vs_flanks', None)] + [(f'vs {o}', o) for o in others if o != set_name]
        if 'center_bp_weighted' in summ:
            readings += [('center_bp_weighted', None), ('vs_flanks_bp_weighted', None)]
        if 'center_pooled' in summ:
            readings += [('center_pooled', None), ('vs_flanks_pooled', None)]
        for cond, plist in pairs.items():
            for reading, other in readings:
                def value(x):
                    r = by.loc[(set_name, x)]
                    if reading == 'center':
                        return r.center
                    if reading == 'vs_flanks':
                        return r.center - r.flank_mean
                    if reading == 'center_bp_weighted':
                        return r.center_bp_weighted
                    if reading == 'vs_flanks_bp_weighted':
                        return r.center_bp_weighted - r.flank_mean_bp_weighted
                    if reading == 'center_pooled':
                        return r.center_pooled
                    if reading == 'vs_flanks_pooled':
                        return r.center_pooled - r.flank_mean_pooled
                    return r.center - by.loc[(other, x)].center
                mine = [value(x) for x, c in cond_of.items() if c == cond]
                theirs = [value(x) for x, c in cond_of.items() if c == ref]
                per_pair = np.array([value(x) - value(r) for x, r in plist], float)
                fin = per_pair[np.isfinite(per_pair)]
                rows.append(dict(set=set_name, condition=cond, reference_condition=ref, reading=reading,
                                 change=float(np.nanmean(mine) - np.nanmean(theirs)), n_pairs=len(fin),
                                 pair_min=float(fin.min()) if len(fin) else np.nan,
                                 pair_max=float(fin.max()) if len(fin) else np.nan,
                                 n_pairs_above_zero=int((fin > 0).sum()), n_pairs_below_zero=int((fin < 0).sum()),
                                 pairing=how[cond]))
    return pd.DataFrame(rows), how


def contrast_notes(contrast, how):
    """One first-screen line per set and condition: the change at the centre, against the flanks and against each
    comparison set, with the library-pair range."""
    notes = []
    for (set_name, cond), g in contrast.groupby(['set', 'condition'], sort=False):
        parts = []
        for r in g.itertuples():
            what = {'center': 'at the sites on the track\'s own scale', 'vs_flanks': 'against its flanks',
                    'center_bp_weighted': 'at the centre with intervals weighted by length',
                    'vs_flanks_bp_weighted': 'against its flanks with intervals weighted by length',
                    'center_pooled': 'at the centre as one pool of contacts',
                    'vs_flanks_pooled': 'against its flanks as one pool of contacts',
                    'vs_permuted': 'against the same sites shifted along each chromosome'}.get(r.reading, f'against {r.reading[3:]}')
            spatial = ''
            if np.isfinite(getattr(r, 'block_low', np.nan)):
                spatial += f'block interval {r.block_low:+.3g} to {r.block_high:+.3g}'
            if np.isfinite(getattr(r, 'p_perm', np.nan)):
                spatial += (', ' if spatial else '') + f'p_perm {r.p_perm:.3g}'
            if r.reading == 'center' and np.isfinite(getattr(r, 'perm_mean', np.nan)):
                spatial += (', ' if spatial else '') + f'track change at shifted sites (perm_mean) {r.perm_mean:+.4g}'
            if r.reading == 'vs_permuted':
                parts.append(f'{what} {r.change:+.4g} ({spatial})')
                continue
            parts.append(f'{what} {r.change:+.4g} (library pairs {r.pair_min:+.3g} to {r.pair_max:+.3g}, '
                         f'{r.n_pairs_above_zero} of {r.n_pairs} above zero' + (f'; {spatial}' if spatial else '') + ')')
        notes.append(f'{set_name}, {cond} vs {g.reference_condition.iloc[0]}: change ' + '; '.join(parts)
                     + f'. Pairs: {how[cond]}.')
    return notes


def reading_values(mats, centre_idx, flank_idx, weights=None):
    """Per sample (centre, flank) as the summary computes them: the profile mean over sites (weighted by the sites'
    block multiplicities) at each needed column, the centre = nan-mean of the centre columns, the flank = nan-mean of
    the two outermost."""
    out = []
    for m in mats:
        fin = np.isfinite(m)
        w = np.ones(m.shape[0]) if weights is None else weights
        W = (fin * w[:, None]).sum(axis=0)
        prof = np.where(W > 0, (np.where(fin, m, 0.0) * w[:, None]).sum(axis=0) / np.where(W > 0, W, 1), np.nan)
        c = prof[centre_idx]
        f = prof[flank_idx] if len(flank_idx) else np.array([np.nan])
        out.append((np.nanmean(c) if np.isfinite(c).any() else np.nan, np.nanmean(f) if np.isfinite(f).any() else np.nan))
    return out


def changes(values, conds, ref, sets, others):
    """{(set, condition, reading): condition mean - reference mean} from per set the per-sample (centre, flank)."""
    out = {}
    for set_name in sets:
        for cond in dict.fromkeys(c for c in conds if c and c != ref):
            def mean(cc, f):
                v = [f(i) for i, c in enumerate(conds) if c == cc]
                v = np.array(v, float)
                return np.nanmean(v) if np.isfinite(v).any() else np.nan
            readings = {'center': lambda i: values[set_name][i][0],
                        'vs_flanks': lambda i: values[set_name][i][0] - values[set_name][i][1]}
            for o in others:
                if o != set_name:
                    readings[f'vs {o}'] = (lambda o: lambda i: values[set_name][i][0] - values[o][i][0])(o)
            for name, f in readings.items():
                out[(set_name, cond, name)] = mean(cond, f) - mean(ref, f)
    return out


FLANK_HALVINGS = 4     # the flank, a half, a quarter and an eighth of it (whole bins, at least one)


def flank_positions(mode, k, n, step):
    """[(width_bp, upstream position, downstream position)] for the flank and its halvings (k, k/2, k/4, k/8 bins,
    rounded down to whole bins, at least one; repeats dropped), narrowest first: the two windows width_bp from the
    site (reference_point) or from the body's ends (scale_regions); the last pair is the outermost, the flank the
    summary reads."""
    js = sorted({max(1, k >> i) for i in range(FLANK_HALVINGS)})
    if mode == 'reference_point':
        return [(j * step, k - j, k + j) for j in js]
    nb = n - 2 * k
    return [(j * step, k - j, k + nb + j - 1) for j in js]


def profile_at(m, w=None):
    """The profile (mean over sites with a value at each position), the sites weighted by w (block multiplicities)."""
    fin = np.isfinite(m)
    w = np.ones(m.shape[0]) if w is None else w
    W = w @ fin
    return np.where(W > 0, (w @ np.where(fin, m, 0.0)) / np.where(W > 0, W, 1), np.nan)


def width_values(prof, centre_cols, widths):
    """Per flank width the centre minus the mean of the two windows at that width, from one profile."""
    c = prof[centre_cols]
    c = np.nanmean(c) if np.isfinite(c).any() else np.nan
    out = []
    for _, a, b in widths:
        f = prof[[a, b]]
        out.append(c - (np.nanmean(f) if np.isfinite(f).any() else np.nan))
    return np.array(out, float)


def by_flank(kept, built, ref, pairs, how, p, step, references):
    """contrast_by_flank.tsv: per set, condition and flank width (the flank and its halvings) the vs_flanks change at
    that width, with
    the library-pair range and a 95 % interval from the contrast's arm draws (bootstrap_blocks, permutations draws,
    seeded by seed); no shift null. The row at the flank itself is the contrast's vs_flanks row."""
    conds = [c for _, c, _ in built]
    labels = [lab for lab, _, _ in built]
    sets = list(kept)
    per = {}
    for name in sets:
        sites, mats, centre_cols, k, short = kept[name]
        widths = flank_positions(p['mode'], k, mats[0].shape[1], step)
        per[name] = (widths, centre_cols, [width_values(profile_at(m), centre_cols, widths) for m in mats])

    def change(vals, cond):
        mine = np.array([v for v, c in zip(vals, conds) if c == cond], float)
        theirs = np.array([v for v, c in zip(vals, conds) if c == ref], float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmean(mine, axis=0) - np.nanmean(theirs, axis=0)
    allsites = pd.concat([kept[n][0][['chrom', 'start', 'end']].assign(_set=n) for n in sets], ignore_index=True)
    mid = (allsites.start + (allsites.end - allsites.start) // 2).to_numpy(np.int64)
    arms = references.get('arms') if p.get('bootstrap_blocks', 'arms') == 'arms' else None
    block, _, kind = arm_blocks(allsites.chrom.map(_bare), mid, arms, [])
    present = np.unique(block)
    boot = {(n, c): [] for n in sets for c in pairs}
    if len(present) >= 2:
        rng = np.random.default_rng([int(p['seed']), 1])   # the contrast's draws: the row at the flank keeps its interval
        local = np.searchsorted(present, block)
        for _ in range(int(p['permutations'])):
            counts = np.bincount(rng.integers(0, len(present), size=len(present)), minlength=len(present))
            w_all = counts[local].astype(float)
            for name in sets:
                widths, centre_cols, _ = per[name]
                w = w_all[allsites._set.eq(name).to_numpy()]
                vals = [width_values(profile_at(m, w), centre_cols, widths) for m in kept[name][1]]
                for cond in pairs:
                    boot[(name, cond)].append(change(vals, cond))
    rows = []
    index = {lab: i for i, lab in enumerate(labels)}
    for name in sets:
        widths, _, vals = per[name]
        for cond, plist in pairs.items():
            obs = change(vals, cond)
            per_pair = np.array([vals[index[x]] - vals[index[r]] for x, r in plist], float).reshape(len(plist), -1)
            b = np.array(boot[(name, cond)], float).reshape(-1, len(widths))
            for i, (width, _, _) in enumerate(widths):
                fin = per_pair[:, i][np.isfinite(per_pair[:, i])]
                draws = b[:, i][np.isfinite(b[:, i])] if len(b) else np.array([])
                lo, hi = interval(list(draws)) if draws.size else (np.nan, np.nan)
                rows.append(dict(set=name, condition=cond, reference_condition=ref, reading='vs_flanks',
                                 flank=int(p['flank']) if i == len(widths) - 1 else int(width), flank_bp=int(width),
                                 change=float(obs[i]), n_pairs=len(fin),
                                 pair_min=float(fin.min()) if len(fin) else np.nan,
                                 pair_max=float(fin.max()) if len(fin) else np.nan,
                                 n_pairs_above_zero=int((fin > 0).sum()), n_pairs_below_zero=int((fin < 0).sum()),
                                 block_low=lo, block_high=hi, n_blocks=len(present), pairing=how[cond]))
    return pd.DataFrame(rows), kind


def needed_columns(centre_cols, k, n):
    centre = np.flatnonzero(centre_cols)
    flank = [0, n - 1] if k else []
    cols = np.r_[centre, flank].astype(int)
    return cols, np.arange(len(centre)), np.arange(len(centre), len(cols))


def pooled_changes(parts, conds, ref, w_c=None, w_f=None):
    """{(set, condition, center_pooled | vs_flanks_pooled): condition mean - reference mean} of the pooled ratios, the
    pieces weighted by their arms' multiplicities (w_c, w_f: per set, per piece)."""
    out = {}
    for name, per in parts.items():
        vals = []
        for (_, _, nc, dc), (_, _, nf, df) in per:
            c = pooled_ratio(nc, dc, None if w_c is None else w_c[name])
            f = pooled_ratio(nf, df, None if w_f is None else w_f[name]) if len(nf) else np.nan
            vals.append((c, c - f))
        for cond in dict.fromkeys(c for c in conds if c and c != ref):
            for j, reading in enumerate(('center_pooled', 'vs_flanks_pooled')):
                def mean(cc):
                    v = np.array([x[j] for x, c in zip(vals, conds) if c == cc], float)
                    return np.nanmean(v) if np.isfinite(v).any() else np.nan
                out[(name, cond, reading)] = mean(cond) - mean(ref)
    return out


def spatial_contrast(kept, built, p, step, ref, others, references, notes, pool_parts=None):
    """Rows {(set, condition, reading): {block_low, block_high, n_blocks, p_perm, perm_mean, perm_low, perm_high}}."""
    conds = [c for _, c, _ in built]
    sets = list(kept)
    base = {}
    for name, (sites, mats, centre_cols, k, short) in kept.items():
        cols, ci, fi = needed_columns(centre_cols, k, mats[0].shape[1])
        base[name] = reading_values([m[:, cols] for m in mats], ci, fi)
    observed = changes(base, conds, ref, sets, others)
    draws, seed = int(p['permutations']), int(p['seed'])
    # block bootstrap over the arms of all sets' sites (one draw for all sets)
    allsites = pd.concat([kept[n][0][['chrom', 'start', 'end']].assign(_set=n) for n in sets], ignore_index=True)
    mid = (allsites.start + (allsites.end - allsites.start) // 2).to_numpy(np.int64)
    arms = references.get('arms') if p.get('bootstrap_blocks', 'arms') == 'arms' else None
    block, block_names, kind = arm_blocks(allsites.chrom.map(_bare), mid, arms, notes)
    n_blocks = len(np.unique(block))
    pool_parts = pool_parts or {}
    observed.update(pooled_changes(pool_parts, conds, ref))
    boot = {key: [] for key in observed}
    if n_blocks >= 2:
        rng = np.random.default_rng([seed, 1])
        present = np.unique(block)
        local = np.searchsorted(present, block)
        sliced = {}
        for name in sets:                   # per set, once: the needed columns and its rows of allsites
            sites, mats, centre_cols, k, short = kept[name]
            cols, ci, fi = needed_columns(centre_cols, k, mats[0].shape[1])
            sliced[name] = ([m[:, cols] for m in mats], ci, fi, allsites._set.eq(name).to_numpy())
        index = {n: i for i, n in enumerate(block_names)}

        def piece_blocks(chroms, mids):
            # a merged piece by the arm of its middle, in the sites' block space (an arm with no site: no weight)
            if not len(chroms):
                return np.zeros(0, int)
            b, names, _ = arm_blocks(pd.Series(chroms).map(_bare), mids, arms)
            at = np.array([index.get(n, -1) for n in names[b]], int)
            pos = np.searchsorted(present, np.maximum(at, 0))
            ok = (at >= 0) & (pos < len(present)) & (present[np.minimum(pos, len(present) - 1)] == at)
            return np.where(ok, pos, -1)
        pieces = {name: tuple(piece_blocks(*per[0][j][:2]) for j in (0, 1)) for name, per in pool_parts.items()}
        for _ in range(draws):
            counts = np.bincount(rng.integers(0, len(present), size=len(present)), minlength=len(present))
            w_all = counts[local].astype(float)
            vals = {}
            for name in sets:
                ms, ci, fi, mine = sliced[name]
                vals[name] = reading_values(ms, ci, fi, w_all[mine])
            for key, v in changes(vals, conds, ref, sets, others).items():
                boot[key].append(v)
            if pool_parts:
                weigh = lambda loc: np.where(loc >= 0, counts[np.maximum(loc, 0)], 0).astype(float)
                w_c = {n: weigh(x[0]) for n, x in pieces.items()}
                w_f = {n: weigh(x[1]) for n, x in pieces.items()}
                for key, v in pooled_changes(pool_parts, conds, ref, w_c, w_f).items():
                    boot[key].append(v)
    # circular shift of every set (one offset per chromosome and draw, shared by the sets)
    first = built[0][2]
    chroms = sorted({c for n in sets for c in kept[n][0].chrom}, key=_bare)
    lengths = [int(first.chroms[c][1].max()) for c in chroms]
    offsets = bp_offsets(lengths, draws, seed)
    code = {c: i for i, c in enumerate(chroms)}
    null = {key: [] for key in observed if key[2] in ('center', 'vs_flanks')}
    every = p.get('support', 'own') == 'every_sample'
    prep = {}
    track_bins = p.get('grid', 'site') == 'track_bins' and p['mode'] == 'reference_point'
    for name in sets:                       # per set, once: windows at the observed sites (a shift translates them)
        sites, mats, centre_cols, k, short = kept[name]
        names = sites.chrom.to_numpy(str)
        ci_ = np.array([code[c] for c in names], int) if len(names) else np.zeros(0, int)
        a0, b0, _, _, sh = windows(sites, p, step)
        cols, ci, fi = needed_columns(centre_cols, k, a0.shape[1])
        start0 = sites.start.to_numpy(np.int64)
        minus = (sites.strand.to_numpy() == '-') if p['use_strand'] else np.zeros(len(sites), bool)
        point = reference_point(sites, p, minus) if track_bins else None
        per_track = []
        for _, _, track in built:           # each track's chromosome offset and length per site (absent: -1)
            place = track.flat()[0]
            at = np.array([place.get(c, (-1, 0))[0] for c in names], np.int64)
            ln = np.array([place.get(c, (-1, 0))[1] for c in names], np.int64)
            grid = track.grid(step) if track_bins else None
            if grid is not None:            # windows are the track's own bins: index them (first bin, bins per site)
                first = np.array([grid.get(c, (0, 0))[0] for c in names], np.int64)
                nbin = np.array([grid.get(c, (0, 0))[1] for c in names], np.int64)
                grid = (first, nbin)
            per_track.append((at, ln, grid))
        cb = ((a0[:, cols] - ((point // step) * step)[:, None]) // step) if track_bins else None
        prep[name] = (ci_, np.array(lengths)[ci_] if len(ci_) else np.zeros(0, int), start0, a0[:, cols], b0[:, cols],
                      sh, ci, fi, per_track, point, cb)
    for d in range(draws):
        vals = {}
        for name in sets:
            ci_, L, start0, a0, b0, sh, ci, fi, per_track, point, cb = prep[name]
            delta = (start0 + offsets[d, ci_]) % L - start0
            a, b = a0 + delta[:, None], b0 + delta[:, None]
            if point is not None:           # windows on the track's bin grid: snap the moved point to its bin
                kb = (point + delta) // step
                fix = kb * step - (point // step) * step - delta
                a, b = a + fix[:, None], b + fix[:, None]
            ms = []
            for (_, _, track), (at, ln, grid) in zip(built, per_track):
                if grid is not None:
                    first, nbin = grid
                    local = kb[:, None] + cb
                    inside = (local >= 0) & (local < nbin[:, None])
                    g = first[:, None] + np.clip(local, 0, np.maximum(nbin - 1, 0)[:, None])
                    _, (_, _, v, ok, _, _) = track.flat()
                    m = np.where(inside & ok[g], v[g], np.nan)
                else:
                    lo = np.clip(a, 0, ln[:, None]) + at[:, None]
                    hi = np.clip(b, 0, ln[:, None]) + at[:, None]
                    m = track.means_flat(lo.ravel(), hi.ravel()).reshape(a.shape)
                m[sh | (at < 0)] = np.nan
                ms.append(m)
            if every:
                joint = np.all([np.isfinite(m) for m in ms], axis=0)
                ms = [np.where(joint, m, np.nan) for m in ms]
            vals[name] = reading_values(ms, ci, fi)
        for key, v in changes(vals, conds, ref, sets, others).items():
            if key in null:
                null[key].append(v)
    rows = {}
    for key, obs in observed.items():
        lo, hi = interval(boot[key]) if boot[key] else (np.nan, np.nan)
        row = dict(block_low=lo, block_high=hi, n_blocks=n_blocks)
        if key in null:
            nv = np.array(null[key], float)
            nv = nv[np.isfinite(nv)]
            if np.isfinite(obs) and nv.size:
                above = (1 + int((nv >= obs).sum())) / (1 + nv.size)
                below = (1 + int((nv <= obs).sum())) / (1 + nv.size)
                lo_, hi_ = interval(nv)
                row.update(p_perm=min(1.0, 2 * min(above, below)), perm_mean=float(nv.mean()), perm_low=lo_,
                           perm_high=hi_, perm_draws=int(nv.size))
        rows[key] = row
    notes.append(f'block-bootstrap interval (ENCODE GSC kind) of the contrast: *_block = 95 % interval from resampling {kind} of the sites '
                 f'({n_blocks} blocks); permutation test preserving genomic position (regioneR-style circular shift): p_perm = the centre or flank change against {draws} shifts of every set '
                 f'along each chromosome (sites keep their spacing and widths; only their placement on the track is '
                 f'broken), floor {shift_floor(draws):.3g}; vs_permuted = the centre change minus the mean change at the '
                 'shifted sites. Report these; the library-pair range describes the libraries, not the sites.')
    return rows, {'permutation': 'circular shift of every site set along each chromosome (bp, wrapping)',
                  'bootstrap_blocks': kind, 'permutations': draws, 'seed': seed}


def site_means(matrix, centre_cols, flank_bins):
    """Return each position's profile mean, each site's centre, and the centre and flank of the profile."""
    finite = np.isfinite(matrix)
    n_finite = finite.sum(axis=0)
    mean = np.divide(np.where(finite, matrix, 0).sum(axis=0), n_finite,
                     out=np.full(matrix.shape[1], np.nan), where=n_finite > 0)
    body = matrix[:, centre_cols]
    if body.shape[1] == 1:
        centre = body[:, 0]
    else:
        valid = np.isfinite(body)
        count = valid.sum(axis=1)
        centre = np.divide(np.where(valid, body, 0).sum(axis=1), count,
                           out=np.full(len(body), np.nan), where=count > 0)
    centre_mean = np.nanmean(mean[centre_cols]) if np.isfinite(mean[centre_cols]).any() else np.nan
    flank = np.nanmean(mean[[0, -1]]) if flank_bins and np.isfinite(mean[[0, -1]]).any() else np.nan
    return mean, n_finite, centre, centre_mean, flank


def _flank_label(bp):
    bp = int(bp)
    if bp >= 1_000_000 and bp % 1_000_000 == 0:
        return f'{bp // 1_000_000} Mb'
    if bp >= 1000 and bp % 1000 == 0:
        return f'{bp // 1000} kb'
    return f'{bp} bp'


def insulation_lines(kept, flank_bp, mode):
    """The profile has point estimates only. Explain the scale without assigning a direction to each value."""
    where = 'body mean' if mode == 'scale_regions' else 'offset 0'
    scale = (f'center ({where}) is relative to the chromosome baseline. Higher scores mean more contacts '
             'across the locus. A score alone does not establish a domain.')
    if flank_bp:
        scale += f' center_minus_flank subtracts the mean at +/-{_flank_label(flank_bp)} from center.'
    lines = [scale + ' These are point estimates without intervals.']
    # The sites determine which boundaries were selected. The score tracks may use other callers.
    rules = {str(rule) for sites, *_ in kept.values() if 'threshold_rule' in sites
             for rule in sites.threshold_rule.dropna().unique()}
    if 'crane_delta' in rules:
        lines.append('crane_delta calls boundaries at delta zero crossings where the delta strength '
                     '(boundary_strength) meets the cutoff.')
    if rules & {'Li', 'Otsu'} or np.isfinite(pd.to_numeric(list(rules), errors='coerce')).any():
        lines.append('With Li, Otsu or a numeric cutoff, boundaries are local minima whose prominence '
                     '(boundary_strength) passes the cutoff.')
    return lines


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    tracks = read_track_inputs(job['inputs']['tracks'])
    sets = job['inputs']['sites']
    if not isinstance(sets, dict) or not sets:
        raise ValueError('sites takes named files {set name: BED or narrowPeak}')
    column = p['column']
    numeric = [c for c in tracks[0][2].columns if c not in MAIN_COLUMNS + ('sample', 'condition')
               and pd.api.types.is_numeric_dtype(tracks[0][2][c])]
    if column is None:
        if list(tracks[0][2].columns[:4]) == ['chrom', 'start', 'end', 'value'] or len(numeric) == 1:
            column = 'value' if 'value' in tracks[0][2].columns else numeric[0]
        else:
            raise ValueError(f'name the track column to average (column=); numeric columns: {numeric}')
    for label, _, frame in tracks:
        if column not in frame.columns:
            raise ValueError(f'track of {label} has no column {column!r} (columns {list(frame.columns)})')
    missing = p['missing']
    if missing not in ('skip', 'zero'):
        raise ValueError(f"missing is 'skip' or 'zero', got {missing!r}")
    # Use actual track spellings for sites, arrays and spatial blocks. Only the alias index strips chr.
    spelling = {}
    for _, _, frame in tracks:
        for chrom in frame.chrom.astype(str).unique():
            spelling.setdefault(_bare(chrom), chrom)
    track_names = list(spelling.values())
    built = [(label, cond, Track(frame, column, missing, label, track_names)) for label, cond, frame in tracks]
    copies = [c for members in homolog_groups(track_names).values() if len(members) > 1 for c in members]
    pool = p.get('pool')
    pooled = {}
    if pool is not None:
        if p['mode'] != 'scale_regions' or not isinstance(pool, (list, tuple)) or len(pool) != 2:
            raise ValueError(f'pool takes [numerator, denominator] (two count columns of the track) in scale_regions '
                             f'mode; got {pool!r} in {p["mode"]}')
        for label, _, frame in tracks:
            off = [c for c in pool if c not in frame.columns]
            if off:
                raise ValueError(f'pool: track of {label} has no column {off} (columns {list(frame.columns)})')
            both = frame.copy()
            fin = np.isfinite(pd.to_numeric(both[pool[0]], errors='coerce')) & \
                np.isfinite(pd.to_numeric(both[pool[1]], errors='coerce'))
            both.loc[~fin, list(pool)] = np.nan          # a bin counts where both counts have a value
            pooled[label] = tuple(Track(both, c, 'skip', label, track_names) for c in pool)
    sizes = {t.bin_size for _, _, t in built}
    step = int(p['bin_size']) if p['bin_size'] else min(sizes)
    grid, support = p.get('grid', 'site'), p.get('support', 'own')
    if grid not in ('site', 'track_bins'):
        raise ValueError(f"grid is 'site' or 'track_bins', got {grid!r}")
    if support not in ('own', 'every_sample'):
        raise ValueError(f"support is 'own' or 'every_sample', got {support!r}")
    if grid == 'track_bins':
        if sizes != {step}:
            raise ValueError(f'grid track_bins reads whole track bins: every track and bin_size must have one bin size '
                             f'(tracks {sorted(sizes)}, bin_size {step})')
        off = [c for _, _, t in built for c, v in t.chroms.items() if np.any(v[0] % step)]
        if off:
            raise ValueError(f'grid track_bins needs track bins on the {step} bp grid; {off[:5]} start elsewhere')
    profiles, per_site, summary, notes = [], [], [], []
    if len(sizes) > 1:
        notes.append(f'tracks have different bin sizes {sorted(sizes)}; every window is {step} bp')
    labels = None
    part_rows = []
    homolog_rows = []
    rows_read = {}
    kept = {}
    pool_parts = {}             # {set: (bodies, flanks) and per sample the sums of each piece}
    for set_name, path in sets.items():
        sites, rows_read[set_name] = read_sites(path)
        sites = expand_homolog_sites(sites, track_names)
        n_all = len(sites)
        matched = name_map(sites.chrom.unique(), track_names, join=(f'set {set_name}', 'tracks ' + ', '.join(
            str(label) for label, _, _ in built)))
        known = sites.chrom.isin(matched)
        sites = sites.loc[known].reset_index(drop=True)
        if n_all - len(sites):
            notes.append(f'{set_name}: {n_all - len(sites)} of {n_all} sites are on chromosomes the track does not have '
                         f'and are left out (deepTools skips them too)')
        if not len(sites):
            raise ValueError(f'{set_name}: no site is on a chromosome of the track ({track_names[:8]})')
        sites['chrom'] = sites.chrom.map(matched)
        for chrom in sites.chrom.unique():
            for label, _, track in built:
                if chrom not in track.chroms:
                    raise ValueError(f'track {label} lacks chromosome {chrom} used by set {set_name} '
                                     'and present in another track')
        a, b, labels, k, short = windows(sites, p, step)
        if short.any():
            notes.append(f'{set_name}: {int(short.sum())} of {len(sites)} intervals are shorter than the {step} bp window '
                         'and have no values (deepTools skips a body shorter than the bin size)')
        centre_cols = (labels.segment.eq('body').to_numpy() if p['mode'] == 'scale_regions'
                       else (labels.offset_bp.eq(0)).to_numpy())
        site_id = np.where(sites.name.ne('') & sites.name.ne('.'), sites.name,
                           sites.chrom + ':' + sites.start.astype(str) + '-' + sites.end.astype(str))
        mats = [site_matrix(track, sites, a, b, short) for _, _, track in built]
        own_mats = mats
        if support == 'every_sample':
            joint = np.all([np.isfinite(m) for m in mats], axis=0)
            mats = [np.where(joint, m, np.nan) for m in mats]
            lost = int((~joint[:, centre_cols].any(axis=1)).sum())
            if lost:
                notes.append(f'{set_name}: {lost} of {len(sites)} sites have no centre value in every sample and are left '
                             'out at the centre (support every_sample)')
        kept[set_name] = (sites, mats, centre_cols, k, short)
        if pool is not None and p['mode'] == 'scale_regions':
            pieces = pool_pieces(sites, a, b, centre_cols, k, short)
            pool_parts[set_name] = [tuple(pool_sums(x, *pooled[label]) for x in pieces) for label, _, _ in built]
        chrom_parts = split_parts(sites.chrom.unique(), map_names=track_names)
        site_parts = np.asarray(part_of(sites.chrom, chrom_parts))
        by_chrom = sites.chrom.map(_bare).to_numpy() if copies else None
        for (label, cond, track), m, own in zip(built, mats, own_mats):
            mean, n_finite, centre, prof_centre, flank_mean = site_means(m, centre_cols, k)
            profiles.append(labels.assign(set=set_name, sample=label, condition=cond, mean=mean, n_sites=n_finite))
            per_site.append(pd.DataFrame({'set': set_name, 'site': site_id, 'chrom': sites.chrom, 'start': sites.start,
                                          'end': sites.end, 'strand': sites.strand, 'sample': label,
                                          'condition': cond, 'center': centre}))
            row = dict(sample=label, condition=cond, set=set_name, n_sites=len(sites), n_left_out=n_all - len(sites),
                       n_sites_with_center=int(np.isfinite(centre).sum()), center=prof_centre, flank_mean=flank_mean,
                       center_minus_flank=prof_centre - flank_mean, flank_bp=k * step)
            if support == 'every_sample':     # each sample on its own finite sites (the support own centre), beside
                with np.errstate(invalid='ignore'):
                    own_mean = np.nanmean(np.where(np.isfinite(own), own, np.nan)[:, centre_cols], axis=0) \
                        if len(own) else np.full(int(centre_cols.sum()), np.nan)
                row['center_own'] = float(np.nanmean(own_mean)) if np.isfinite(own_mean).any() else np.nan
            if p['mode'] == 'scale_regions':
                w = (sites.end - sites.start).to_numpy(float)
                wmean = lambda v: (float(np.sum(w[np.isfinite(v)] * v[np.isfinite(v)]) / np.sum(w[np.isfinite(v)]))
                                   if np.isfinite(v).any() else np.nan)
                row['center_bp_weighted'] = wmean(centre)
                edges = [wmean(m[:, j]) for j in (0, -1)] if k else []
                row['flank_mean_bp_weighted'] = (float(np.nanmean(edges)) if edges and np.isfinite(edges).any()
                                                 else np.nan)
                if pool is not None:
                    (_, _, nc, dc), (_, _, nf, df) = pool_parts[set_name][[x[0] for x in built].index(label)]
                    row['center_pooled'] = pooled_ratio(nc, dc)
                    row['flank_mean_pooled'] = pooled_ratio(nf, df) if k else np.nan
                    row['center_minus_flank_pooled'] = row['center_pooled'] - row['flank_mean_pooled']
            if p['share_threshold'] is not None:
                fin = np.isfinite(centre)
                row['share_above'] = float((centre[fin] > float(p['share_threshold'])).mean()) if fin.any() else np.nan
            summary.append(row)
            for contig in copies:
                on_copy = by_chrom == _bare(contig)
                if not on_copy.any():
                    continue
                _, _, centres, center, flank = site_means(m[on_copy], centre_cols, k)
                homolog_rows.append(dict(set=set_name, sample=label, condition=cond, homolog=contig,
                                         n_sites=int(on_copy.sum()), n_sites_with_center=int(np.isfinite(centres).sum()),
                                         center=center, flank_mean=flank, center_minus_flank=center - flank, flank_bp=k * step))
            for part in chrom_parts:
                on_part = site_parts == part
                _, _, centres, centre_mean, flank_mean = site_means(m[on_part], centre_cols, k)
                part_rows.append(dict(row_type='sample', part=part, set=set_name, sample=label, condition=cond,
                                      n_sites=int(on_part.sum()), n_sites_with_center=int(np.isfinite(centres).sum()),
                                      center=centre_mean, flank_mean=flank_mean, center_minus_flank=centre_mean - flank_mean,
                                      flank_bp=k * step))
    profile = pd.concat(profiles, ignore_index=True)
    sites_table = pd.concat(per_site, ignore_index=True)
    summ = pd.DataFrame(summary)
    tables = {}
    ref = p['reference_condition']
    conds = [c for c in dict.fromkeys(c for _, c, _ in built) if c]
    if ref is not None or len(conds) > 1:
        if ref is None:
            notes.append('several conditions and no reference_condition: no condition difference is computed')
        elif ref not in conds:
            raise ValueError(f'reference_condition {ref!r} is not among the tracks\' conditions {conds}')
        else:
            cm = profile.groupby(['set', 'condition', 'position'], sort=False).agg(
                mean=('mean', 'mean'), n_samples=('mean', lambda x: int(np.isfinite(x).sum()))).reset_index()
            refm = cm.loc[cm.condition.eq(ref)].drop(columns='condition').rename(
                columns={'mean': 'reference_mean', 'n_samples': 'n_reference_samples'})
            diff = cm.loc[cm.condition.ne(ref)].merge(refm, on=['set', 'position'])
            diff = labels.merge(diff, on='position')
            diff.insert(diff.columns.get_loc('condition') + 1, 'reference_condition', ref)
            diff['difference'] = diff['mean'] - diff['reference_mean']
            path = out / 'difference.tsv'
            diff.to_csv(path, sep='\t', index=False, float_format='%.17g')
            tables['difference'] = path
    for name, frame in [('summary', summ), ('profile', profile), ('per_site', sites_table)]:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    sfacts_all = {}
    membership_lines = []
    if ref is not None and ref in conds:
        others = compare_to(p, sets)
        membership_lines = membership({name: entry[0] for name, entry in kept.items()}, others)
        contrast, pairing = contrasts(summ, job['inputs']['tracks'], ref, others)
        if len(contrast) and p.get('permutation', 'none') != 'none':   # a measure that declares it (not insulation_profile)
            srows, sfacts = spatial_contrast(kept, built, p, step, ref, others, job.get('references') or {}, notes,
                                             pool_parts)
            extra = pd.DataFrame([srows.get((r.set, r.condition, r.reading), {}) for r in contrast.itertuples()])
            contrast = pd.concat([contrast.reset_index(drop=True), extra], axis=1)
            shifted = contrast[contrast.reading.eq('center') & contrast.get('perm_mean', pd.Series(dtype=float)).notna()].copy()
            if len(shifted):
                shifted['reading'] = 'vs_permuted'
                for c in ('change', 'block_low', 'block_high'):
                    shifted[c] = shifted[c] - shifted['perm_mean']
                shifted[['pair_min', 'pair_max', 'n_pairs_above_zero', 'n_pairs_below_zero']] = np.nan
                contrast = pd.concat([contrast, shifted], ignore_index=True)
                contrast = contrast.sort_values(['set', 'condition'], kind='stable').reset_index(drop=True)
            sfacts_all = sfacts
            widths, kind = by_flank(kept, built, ref, *library_pairs(job['inputs']['tracks'], summ, ref), p, step,
                                    job.get('references') or {})
            if len(widths):
                path = out / 'contrast_by_flank.tsv'
                widths.to_csv(path, sep='\t', index=False, float_format='%.17g')
                tables['contrast_by_flank'] = path
                notes.append(f'contrast_by_flank.tsv: the vs_flanks change at flank widths '
                             f'{", ".join(f"{w:,}" for w in dict.fromkeys(widths.flank_bp))} bp (flank='
                             f'{int(p["flank"]):,} bp for the contrast.tsv row), each with its library-pair range and a 95 % '
                             f'interval from resampling {kind} of the sites; no shift null at the narrower widths')
        else:
            if p.get('permutation') == 'none':
                notes.append('permutation=none: the flank comparison has a library-pair range. Circular shifts and block intervals are disabled.')
        if len(contrast):
            path = out / 'contrast.tsv'
            contrast.to_csv(path, sep='\t', index=False, float_format='%.17g')
            tables['contrast'] = path
            notes.extend(contrast_notes(contrast, pairing))
    elif p.get('compare_to'):
        notes.append('compare_to needs reference_condition: the contrast is a change between conditions')
    if part_rows:
        samples_by_part = pd.DataFrame(part_rows)
        part_tables = [samples_by_part]
        if ref is not None:
            for part, sample_rows in samples_by_part.groupby('part', sort=False):
                changes, _ = contrasts(sample_rows, job['inputs']['tracks'], ref, [])
                if len(changes):
                    part_tables.append(changes.assign(row_type='contrast', part=part))
        path = out / 'parts.tsv'
        pd.concat(part_tables, ignore_index=True).to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables['parts'] = path
    if homolog_rows:
        path = out / 'homologs.tsv'
        pd.DataFrame(homolog_rows).to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables['homologs'] = path
    tables = {k: tables[k] for k in ['summary', 'contrast', 'contrast_by_flank', 'parts', 'profile', 'per_site',
                                   'difference', 'homologs'] if k in tables}
    for r in summ.itertuples():
        notes.append(f'{r.sample} / {r.set}: {r.n_sites} sites, center {r.center:.4g}, flank {r.flank_mean:.4g}')
    flank_bp = flank_bins(p['flank'], step) * step
    if flank_bp != int(p['flank']):
        notes.append(f'flank {int(p["flank"]):,} bp is not whole windows of {step:,} bp: read at {flank_bp:,} bp '
                     '(the nearest whole number of windows, half a window rounded up, as the insulation window is)')
    lines = insulation_lines(kept, flank_bp, p['mode']) if column == 'log2_insulation_score' else []
    lines.extend(membership_lines)
    facts = dict(mode=p['mode'], column=column, bin_size=step, flank=int(p['flank']), flank_bp=flank_bp, missing=missing,
                 grid=('the track bin holding the reference point and whole bins beside it' if grid == 'track_bins'
                       else 'windows centred on the reference point (deepTools)'),
                 support=('at each position the sites with a value in every sample' if support == 'every_sample'
                          else 'each sample\'s own sites with a value'),
                 sites_read=rows_read, track_bin_sizes=sorted(sizes), sets=list(sets), seconds=timer.seconds(),
                 **({'on_these_data': lines} if lines else {}),
                 **sfacts_all, **({'not_read': unread} if (unread := not_read({n: v[0] for n, v in kept.items()}, p)) else {}),
                 tool='deepTools computeMatrix window definition (3.5.5 heatmapper: base-weighted mean of covered bases; '
                      'profile = nan-mean over sites), numpy')
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
