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

Two options read a track the way the old insulation_profile did (the insulation_profile measure is this recipe with
them set):
- grid track_bins (reference_point only): the positions are the track bin holding the reference point and the whole
  bins beside it (bin = point // bin size), not windows centred on the point; each value is one bin's value.
- support every_sample: at each position only the sites with a value in every sample of the call are averaged, so the
  samples are read on the same sites (deepTools and the default `own` average each sample's own sites).

Inputs: tracks (a per-sample result: one per-bin table per sample with chrom/start/end and the value `column`; or
a path: a table with sample/condition columns, or a bedGraph), sites (named files {set: BED or narrowPeak}).
"""
import warnings

import numpy as np
import pandas as pd

from _hic import Timer, _bare, read_job, write_result

MAIN_COLUMNS = ('chrom', 'start', 'end')
warnings.filterwarnings('ignore', 'Mean of empty slice')


def read_track_inputs(value):
    """[(label, condition, frame)] from the bound `tracks` input."""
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
        for flag, what in (('is_boundary', 'the is_boundary rows (a boundary track)'),
                           ('evaluable', 'the evaluable rows (a boundary table)')):
            if flag in frame.columns:
                frame = frame[frame[flag].astype(str).str.lower().isin(['true', '1'])].reset_index(drop=True)
                how = what
                break
        names = {'chr': 'chrom', 'chromosome': 'chrom', 'chromstart': 'start', 'chromend': 'end'}
        frame = frame.rename(columns=names)
        if not {'chrom', 'start', 'end'} <= set(frame.columns):
            raise ValueError(f'{path}: sites need chrom, start and end columns (or a headerless BED)')
        out = pd.DataFrame({'chrom': frame.chrom.astype(str), 'start': frame.start.astype(int), 'end': frame.end.astype(int)})
        out['name'] = frame['name'].astype(str) if 'name' in frame.columns else ''
        out['strand'] = frame['strand'].astype(str) if 'strand' in frame.columns else '.'
        out['summit'] = frame['peak'].astype(int) if 'peak' in frame.columns else -1
        return out, how
    out = pd.DataFrame({'chrom': frame[0].astype(str), 'start': frame[1].astype(int), 'end': frame[2].astype(int)})
    out['name'] = frame[3].astype(str) if frame.shape[1] > 3 else ''
    out['strand'] = frame[5].astype(str) if frame.shape[1] > 5 else '.'
    out['summit'] = frame[9].astype(int) if frame.shape[1] > 9 else -1  # narrowPeak column 10, -1 = none
    return out, how


class Track:
    """One chromosome-indexed per-bin track; window means as deepTools computes them from bigWig bases."""

    def __init__(self, frame, column, missing):
        self.missing = missing
        self.chroms = {}
        for chrom, part in frame.groupby(frame.chrom.astype(str), sort=False):
            part = part.sort_values('start')
            s, e = part.start.to_numpy(np.int64), part.end.to_numpy(np.int64)
            if np.any(s[1:] < e[:-1]):
                raise ValueError(f'track bins overlap on {chrom}; a per-bin track has one value per base')
            v = pd.to_numeric(part[column], errors='coerce').to_numpy(float)
            ok = np.isfinite(v)
            length = (e - s).astype(float)
            cv = np.concatenate([[0.0], np.cumsum(np.where(ok, v * length, 0.0))])
            cl = np.concatenate([[0.0], np.cumsum(np.where(ok, length, 0.0))])
            self.chroms[_bare(chrom)] = (s, e, v, ok, cv, cl)
        self.bin_size = int(np.median(np.concatenate([c[1] - c[0] for c in self.chroms.values()])))

    def has(self, chrom):
        return _bare(chrom) in self.chroms

    def means(self, chrom, a, b):
        """Mean of the track over [a, b) for arrays of windows on one chromosome."""
        s, e, v, ok, cv, cl = self.chroms[_bare(chrom)]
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
        if self.missing == 'zero':
            return total / (b - a)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(covered > 0, total / np.where(covered > 0, covered, 1), np.nan)


def windows(sites, p, step):
    """(window starts, window ends, position labels, flank bins, rows that are missing): starts and ends are arrays of
    shape (n_sites, n_positions) in reading order (5' to 3' with use_strand)."""
    flank = int(p['flank'])
    if flank % step:
        raise ValueError(f'flank {flank} must be a multiple of bin_size {step} (deepTools: upstream and downstream '
                         'lengths are whole bins)')
    k = flank // step
    minus = (sites.strand.to_numpy() == '-') if p['use_strand'] else np.zeros(len(sites), bool)
    st, en = sites.start.to_numpy(np.int64), sites.end.to_numpy(np.int64)
    if p['mode'] == 'reference_point':
        ref = p['reference']
        if ref == 'center':
            point = st + (en - st) // 2
        elif ref == 'start':
            point = np.where(minus, en, st)
        elif ref == 'end':
            point = np.where(minus, st, en)
        elif ref == 'summit':
            summit = sites.summit.to_numpy(np.int64)
            point = np.where(summit >= 0, st + summit, st + (en - st) // 2)
        else:
            raise ValueError(f"reference is center, start, end or summit, got {ref!r}")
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
    built = [(label, cond, Track(frame, column, missing)) for label, cond, frame in tracks]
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
    rows_read = {}
    for set_name, path in sets.items():
        sites, rows_read[set_name] = read_sites(path)
        n_all = len(sites)
        first = built[0][2]
        known = sites.chrom.map(first.has)
        sites = sites.loc[known].reset_index(drop=True)
        if n_all - len(sites):
            notes.append(f'{set_name}: {n_all - len(sites)} of {n_all} sites are on chromosomes the track does not have '
                         f'and are left out (deepTools skips them too)')
        if not len(sites):
            raise ValueError(f'{set_name}: no site is on a chromosome of the track ({sorted(first.chroms)[:8]})')
        a, b, labels, k, short = windows(sites, p, step)
        if short.any():
            notes.append(f'{set_name}: {int(short.sum())} of {len(sites)} intervals are shorter than the {step} bp window '
                         'and have no values (deepTools skips a body shorter than the bin size)')
        centre_cols = (labels.segment.eq('body').to_numpy() if p['mode'] == 'scale_regions'
                       else (labels.offset_bp.eq(0)).to_numpy())
        site_id = np.where(sites.name.ne('') & sites.name.ne('.'), sites.name,
                           sites.chrom + ':' + sites.start.astype(str) + '-' + sites.end.astype(str))
        mats = [site_matrix(track, sites, a, b, short) for _, _, track in built]
        if support == 'every_sample':
            joint = np.all([np.isfinite(m) for m in mats], axis=0)
            mats = [np.where(joint, m, np.nan) for m in mats]
            lost = int((~joint[:, centre_cols].any(axis=1)).sum())
            if lost:
                notes.append(f'{set_name}: {lost} of {len(sites)} sites have no centre value in every sample and are left '
                             'out at the centre (support every_sample)')
        for (label, cond, track), m in zip(built, mats):
            with np.errstate(invalid='ignore'):
                mean = np.nanmean(np.where(np.isfinite(m), m, np.nan), axis=0) if len(m) else np.full(m.shape[1], np.nan)
            n_finite = np.isfinite(m).sum(axis=0)
            mean = np.where(n_finite > 0, mean, np.nan)
            profiles.append(labels.assign(set=set_name, sample=label, condition=cond, mean=mean, n_sites=n_finite))
            with np.errstate(invalid='ignore'):
                centre = np.nanmean(np.where(np.isfinite(m[:, centre_cols]), m[:, centre_cols], np.nan), axis=1) \
                    if centre_cols.sum() > 1 else m[:, centre_cols][:, 0]
            per_site.append(pd.DataFrame({'set': set_name, 'site': site_id, 'chrom': sites.chrom, 'start': sites.start,
                                          'end': sites.end, 'strand': sites.strand, 'sample': label,
                                          'condition': cond, 'center': centre}))
            prof_centre = (np.nanmean(mean[centre_cols]) if np.isfinite(mean[centre_cols]).any() else np.nan)
            flank_mean = (np.nanmean(mean[[0, -1]]) if k and np.isfinite(mean[[0, -1]]).any() else np.nan)
            row = dict(sample=label, condition=cond, set=set_name, n_sites=len(sites), n_left_out=n_all - len(sites),
                       n_sites_with_center=int(np.isfinite(centre).sum()), center=prof_centre, flank_mean=flank_mean,
                       center_minus_flank=prof_centre - flank_mean)
            if p['share_threshold'] is not None:
                fin = np.isfinite(centre)
                row['share_above'] = float((centre[fin] > float(p['share_threshold'])).mean()) if fin.any() else np.nan
            summary.append(row)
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
    tables = {k: tables[k] for k in ['summary', 'profile', 'per_site', 'difference'] if k in tables}
    for r in summ.itertuples():
        notes.append(f'{r.sample} / {r.set}: {r.n_sites} sites, center {r.center:.4g}, flank {r.flank_mean:.4g}')
    facts = dict(mode=p['mode'], column=column, bin_size=step, flank=int(p['flank']), missing=missing,
                 grid=('the track bin holding the reference point and whole bins beside it' if grid == 'track_bins'
                       else 'windows centred on the reference point (deepTools)'),
                 support=('at each position the sites with a value in every sample' if support == 'every_sample'
                          else 'each sample\'s own sites with a value'),
                 sites_read=rows_read, track_bin_sizes=sorted(sizes), sets=list(sets), seconds=timer.seconds(),
                 tool='deepTools computeMatrix window definition (3.5.5 heatmapper: base-weighted mean of covered bases; '
                      'profile = nan-mean over sites), numpy')
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
