"""Contacts between two classes of genomic intervals: the mean O/E of every bin pair with one bin in class a and the
other in class b (XX, XY, YY), cis per distance band and trans, with HOMER SIMA's shuffled-position control.

Classes. X is the bins overlapping any interval of the first class (half-open, at least 1 bp), Y those of the second;
with one class, Y is every other bin of the analysed chromosomes ("other"). A class is a registered interval set
(class_sets: peaks, domains, LADs) or a list of regions (class_regions, "chr:start-end[;chr:start-end]"),
never both. A bin in both X and Y belongs to both.

O/E. Balanced observed (count x weight1 x weight2) over the sample's expected balanced.avg: cis at the pixel's diagonal
of its chromosome (cooltools expected_cis, whole-chromosome view), trans of its chromosome pair (expected_trans). A
class-pair value is the pixel-weighted mean over every ordered pixel (i in a, j in b) whose O/E is finite, so both
bins valid; in cis only diagonals d with low_bp <= d x bin_size < high_bp (high_bp -1: no end) and d >= the weight's
ignore_diags. This is cooltools.saddle's sum/count over a categorical track (the reference computes it so). Beside it:
the observed and expected sums and their ratio (HOMER SIMA's block score is (raw + 1) / (expected + 1) of its own
background model).

Control. random_draws draws; in each, every class is put on as many distinct bins as it has on each chromosome,
drawn uniformly from all bins of that chromosome (SIMA.pl randomArray: positions randomized within the domain; here
the domain is the chromosome); numpy default_rng(random_seed), draws in the order draw -> class (X, then Y unless Y is
"other", which is then the bins not in the drawn X) -> chromosome (matrix order). The same drawn positions for every
sample. shuffled_mean_oe is the mean over draws, observed_over_shuffled SIMA's ratio (column 14), shuffle_p the empirical
p (r + 1) / (n + 1) of the r draws at least as high (North 2002; SIMA's column 13 is r / n).

The pass is chunked over each chromosome's pixels: sum_k = x_k' S y_k for every membership column k (observed and the
draws) through one sparse product per chunk; pixel counts per diagonal from a cross-correlation of the valid
memberships (FFT), so zero pixels between valid bins count without being read."""
import re

import cooler
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.signal import fftconvolve

from ._common import COORDS, describe, identity, outputs, read_table, reference_spelling, with_identity, write_table
from .overview_science import diagonal_mask
from . import _chromnames

PAIRS = {'XX': ('X', 'X'), 'XY': ('X', 'Y'), 'YY': ('Y', 'Y')}
CHUNK = 5_000_000
SUMMARY = ['sample', 'condition', 'metric', 'value', 'class_a', 'class_b', 'contact', 'low_bp', 'high_bp', 'n_pairs',
           'sum_oe', 'observed_sum', 'expected_sum', 'oe_of_sums', 'shuffled_mean_oe', 'observed_over_shuffled',
           'n_draws', 'n_draws_at_least', 'shuffle_p', 'p_floor']


def parse_regions(text, sizes):
    """One class given as regions: 'chr:start-end' (commas allowed) or a whole chromosome, several joined by ';'."""
    rows = []
    for part in str(text).split(';'):
        part = part.strip().replace(',', '')
        if not part:
            continue
        m = re.fullmatch(r'([^:]+):(\d+)-(\d+)', part)
        chrom, start, end = (m.group(1), int(m.group(2)), int(m.group(3))) if m else (part, 0, None)
        if chrom not in sizes:
            raise ValueError(f'class region {part!r}: chromosome {chrom!r} is not in the matrix (it has {list(sizes)})')
        end = sizes[chrom] if end is None else end
        if not 0 <= start < end:
            raise ValueError(f'class region {part!r}: start must be below end')
        rows.append((chrom, start, end))
    if not rows:
        raise ValueError(f'class region {text!r} names no region')
    return pd.DataFrame(rows, columns=COORDS)


def bands_of(value):
    bands = []
    for band in value:
        lo, hi = (int(v) for v in band)
        if lo < 0 or (hi >= 0 and hi <= lo):
            raise ValueError(f'distance band {band}: give [low_bp, high_bp] with 0 <= low_bp < high_bp, or high_bp -1 for no end')
        bands.append((lo, hi))
    if not bands:
        raise ValueError('distance_bands is empty: give at least one cis band, e.g. [[0, -1]] for every cis distance')
    return bands


def membership(bins, intervals):
    """Bins (of the analysed chromosomes) overlapping any interval, half-open, >= 1 bp."""
    m = np.zeros(len(bins), bool)
    starts, ends, chroms = bins.start.to_numpy(), bins.end.to_numpy(), bins.chrom.to_numpy()
    for chrom, part in intervals.groupby('chrom', sort=False):
        sel = np.flatnonzero(chroms == chrom)
        if not len(sel):
            continue
        s, e = starts[sel], ends[sel]
        order = np.argsort(part.start.to_numpy())
        ist, ien = part.start.to_numpy()[order], part.end.to_numpy()[order]
        # bin k overlaps interval [a, b) iff s_k < b and a < e_k; bins are sorted, so each interval covers a run
        lo = np.searchsorted(e, ist, side='right')
        hi = np.searchsorted(s, ien, side='left')
        for a, b in zip(lo, hi):
            m[sel[a:b]] = True
    return m


def classes_of(inputs, params, matrix, bins, sizes, ctx):
    sets, regions = inputs.get('class_sets') or [], list(params['class_regions'] or [])
    if sets and regions:
        raise ValueError('give the classes either as interval sets (interval_class_sets) or as regions '
                         '(interval_class_regions), not both')
    if sets:
        frames, names = [], []
        for obj in sets:
            frame = read_table(obj.path)[0][COORDS].copy()
            frame['chrom'] = frame.chrom.astype(str)
            mapping = reference_spelling(ctx, matrix, frame.chrom.unique(), 'interval class set', names=sizes)
            frame['chrom'] = frame.chrom.map(lambda c: mapping.get(c, c))
            frames.append(frame)
            names.append(str(obj.facts.get('set_name') or obj.facts.get('name') or obj.facts.get('source') or describe(obj)))
    else:
        frames, names = [parse_regions(r, sizes) for r in regions], regions
    if not 1 <= len(frames) <= 2:
        raise ValueError(f'interval_class_contacts needs one or two classes; got {len(frames)}')
    info = []
    for name, frame in zip(names, frames):
        analysed = frame.loc[frame.chrom.isin(bins.chrom.unique())]
        info.append(dict(name=name, n_intervals=len(frame), n_intervals_analysed=len(analysed)))
        if len(frame) and not len(analysed):
            raise ValueError(f'class {name!r} has {len(frame)} intervals and none on the analysed chromosomes '
                             f'{list(bins.chrom.unique())}: check its chromosome spelling and the chroms selected')
    X = membership(bins, frames[0])
    complement = len(frames) == 1
    Y = ~X if complement else membership(bins, frames[1])
    labels = {'X': names[0], 'Y': 'other' if complement else names[1]}
    return X, Y, complement, labels, info


def draws_of(X, Y, complement, ranges, n, seed):
    """Membership columns: 0 = the classes, 1..n = the shuffled positions (the documented draw order)."""
    rng = np.random.default_rng(int(seed))
    xs, ys = np.zeros((len(X), n + 1), bool), np.zeros((len(X), n + 1), bool)
    xs[:, 0], ys[:, 0] = X, Y
    for k in range(1, n + 1):
        for cls, base, out in (('X', X, xs), ('Y', Y, ys)):
            if cls == 'Y' and complement:
                ys[:, k] = ~xs[:, k]
                continue
            for lo, hi in ranges:
                out[lo + rng.choice(hi - lo, size=int(base[lo:hi].sum()), replace=False), k] = True
    return xs, ys


def lag_counts(a, b):
    """c[d] = sum_i a[i + d] b[i] for d = -(n-1)..n-1 (index n-1+d), per column, exact integers."""
    n = a.shape[0]
    return np.rint(fftconvolve(a, b[::-1], axes=0)).astype(np.int64), n - 1


def diag_range(lo, hi, size, mask):
    return max(mask, -(-lo // size)), (None if hi < 0 else -(-hi // size) - 1)


def pixels(clr, h5, lo_bin, hi_bin, other=None):
    """(bin1, bin2, count) chunks of the stored upper triangle with bin1 in [lo_bin, hi_bin) and bin2 in other
    (default the same range)."""
    offsets = h5['indexes/bin1_offset']
    start, stop = int(offsets[lo_bin]), int(offsets[hi_bin])
    b2lo, b2hi = other or (lo_bin, hi_bin)
    for a in range(start, stop, CHUNK):
        b = min(a + CHUNK, stop)
        i, j, c = (h5['pixels/' + k][a:b] for k in ('bin1_id', 'bin2_id', 'count'))
        keep = (j >= b2lo) & (j < b2hi)
        yield i[keep], j[keep], c[keep].astype(float)


def weights_of(clr, weight):
    with clr.open('r') as h5:
        if 'bins/' + weight not in h5:
            raise ValueError(f'weight column {weight!r} is missing from {clr.filename}')
        w = h5['bins/' + weight][:].astype(float)
        divisive = bool(h5['bins/' + weight].attrs.get('divisive_weights', False))
    return 1 / w if divisive else w


def sample_values(clr, weight, exp_cis, exp_trans, xs, ys, chrom_ranges, gbin, bands, mask, trans, skipped=None):
    """{(pair, contact, lo, hi): (sums over columns, counts over columns, obs_sum, exp_sum)} and per-region rows. The
    chromosome pairs left out of the trans sums (no finite positive trans expected) are appended to `skipped` as 'c1|c2'."""
    size = clr.binsize
    w = weights_of(clr, weight)[gbin]                       # weights of the analysed bins, in the analysed order
    valid = np.isfinite(w) & (w != 0)
    w = np.where(valid, w, np.nan)
    ncol = xs.shape[1]
    acc, regions = {}, []
    key_of = lambda pair, contact, lo, hi: (pair, contact, lo, hi)
    with clr.open('r') as h5:
        for chrom, (lo_r, hi_r) in chrom_ranges.items():
            n = hi_r - lo_r
            first = int(gbin[lo_r])                           # global bin id of the chromosome's first bin
            e = exp_cis.get(chrom)
            if e is None:
                raise ValueError(f'the cis expected has no rows for {chrom}')
            ok_lag = np.isfinite(e) & (e > 0)
            sl = slice(lo_r, hi_r)
            vx, vy = xs[sl] & valid[sl, None], ys[sl] & valid[sl, None]
            cxy, z = lag_counts(vx.astype(float), vy.astype(float))     # sum_i vx[i+d] vy[i]
            cxx, _ = lag_counts(vx.astype(float), vx.astype(float))
            cyy, _ = lag_counts(vy.astype(float), vy.astype(float))
            lag_tables = {'XX': cxx, 'XY': cxy, 'YY': cyy}
            sums = {(p, b): np.zeros(ncol) for p in PAIRS for b in bands}
            osum = {(p, b): 0.0 for p in PAIRS for b in bands}
            for i, j, c in pixels(clr, h5, first, first + n):
                i, j = i - first, j - first
                d = j - i
                bal = c * w[lo_r + i] * w[lo_r + j]
                with np.errstate(invalid='ignore', divide='ignore'):
                    ev = e[np.minimum(d, len(e) - 1)]
                    oe = bal / ev
                fin = np.isfinite(oe) & ok_lag[np.minimum(d, len(e) - 1)] & (d < len(e))
                for band in bands:
                    dmin, dmax = diag_range(band[0], band[1], size, mask)
                    keep = fin & (d >= dmin) & ((d <= dmax) if dmax is not None else True)
                    if not keep.any():
                        continue
                    ii, jj, vv, bb = i[keep], j[keep], oe[keep], bal[keep]
                    off = ii != jj
                    rows = np.concatenate([ii, jj[off]]); cols = np.concatenate([jj, ii[off]])
                    S = sp.csr_matrix((np.concatenate([vv, vv[off]]), (rows, cols)), shape=(n, n))
                    O = sp.csr_matrix((np.concatenate([bb, bb[off]]), (rows, cols)), shape=(n, n))
                    for pair, (p, q) in PAIRS.items():
                        a_ = xs[sl] if p == 'X' else ys[sl]
                        b_ = xs[sl] if q == 'X' else ys[sl]
                        sums[(pair, band)] += np.einsum('ik,ik->k', a_, S @ b_.astype(float))
                        osum[(pair, band)] += float(a_[:, 0] @ (O @ b_[:, 0].astype(float)))
            for pair in PAIRS:
                cl = lag_tables[pair]
                for band in bands:
                    dmin, dmax = diag_range(band[0], band[1], size, mask)
                    top = min(n - 1, len(e) - 1) if dmax is None else min(dmax, n - 1, len(e) - 1)
                    lags = np.arange(dmin, top + 1)
                    lags = lags[ok_lag[lags]] if len(lags) else lags
                    if len(lags):
                        both = cl[z + lags] + cl[z - lags]
                        both[lags == 0] //= 2               # the diagonal pixel (i, i) is one ordered pair
                        counts = both.sum(axis=0)
                        esum = float((both[:, 0] * e[lags]).sum())
                    else:
                        counts, esum = np.zeros(ncol, np.int64), 0.0
                    key = key_of(pair, 'cis', band[0], band[1])
                    s0 = acc.setdefault(key, [np.zeros(ncol), np.zeros(ncol, np.int64), 0.0, 0.0])
                    s0[0] += sums[(pair, band)]; s0[1] += counts; s0[2] += osum[(pair, band)]; s0[3] += esum
                    regions.append(dict(metric=pair, contact='cis', low_bp=band[0], high_bp=band[1], region=chrom,
                                        sum_oe=float(sums[(pair, band)][0]), n_pairs=int(counts[0])))
        if trans:
            names = list(chrom_ranges)
            for a_i, c1 in enumerate(names):
                for c2 in names[a_i + 1:]:
                    (l1, h1), (l2, h2) = chrom_ranges[c1], chrom_ranges[c2]
                    ev = exp_trans.get((c1, c2), exp_trans.get((c2, c1)))
                    if ev is None or not np.isfinite(ev) or ev <= 0:
                        if skipped is not None:
                            skipped.append(f'{c1}|{c2}')
                        continue
                    g1, g2 = int(gbin[l1]), int(gbin[l2])
                    n1, n2 = h1 - l1, h2 - l2
                    T = sp.csr_matrix((n1, n2)); Ob = sp.csr_matrix((n1, n2))
                    for i, j, c in pixels(clr, h5, g1, g1 + n1, (g2, g2 + n2)):
                        bal = c * w[l1 + i - g1] * w[l2 + j - g2]
                        fin = np.isfinite(bal)
                        T = T + sp.csr_matrix((bal[fin] / ev, (i[fin] - g1, j[fin] - g2)), shape=(n1, n2))
                        Ob = Ob + sp.csr_matrix((bal[fin], (i[fin] - g1, j[fin] - g2)), shape=(n1, n2))
                    for pair, (p, q) in PAIRS.items():
                        m = {'X': xs, 'Y': ys}
                        a1, b2, b1, a2 = m[p][l1:h1], m[q][l2:h2], m[q][l1:h1], m[p][l2:h2]
                        s = np.einsum('ik,ik->k', a1, T @ b2.astype(float)) + np.einsum('ik,ik->k', b1, T @ a2.astype(float))
                        va = lambda mm, lo, hi: (mm[lo:hi] & valid[lo:hi, None]).sum(axis=0)
                        cnt = va(m[p], l1, h1) * va(m[q], l2, h2) + va(m[q], l1, h1) * va(m[p], l2, h2)
                        o = float(a1[:, 0] @ (Ob @ b2[:, 0].astype(float)) + b1[:, 0] @ (Ob @ a2[:, 0].astype(float)))
                        key = key_of(pair, 'trans', None, None)
                        s0 = acc.setdefault(key, [np.zeros(ncol), np.zeros(ncol, np.int64), 0.0, 0.0])
                        s0[0] += s; s0[1] += cnt; s0[2] += o; s0[3] += float(cnt[0]) * ev
                        regions.append(dict(metric=pair, contact='trans', low_bp=None, high_bp=None, region=f'{c1}|{c2}',
                                            sum_oe=float(s[0]), n_pairs=int(cnt[0])))
    return acc, regions



def run(ctx, inputs, params):
    matrices = inputs['matrices']
    if not matrices:
        raise ValueError('interval_class_contacts needs at least one matrix')
    expected = {o.facts['source_matrix']: o for o in inputs['expecteds']}
    trans_expected = {o.facts['source_matrix']: o for o in inputs.get('trans_expecteds') or []}
    trans = bool(params['trans'])
    clrs = [cooler.Cooler(o.uri) for o in matrices]
    first = clrs[0]
    sizes = {str(c): int(n) for c, n in first.chromsizes.items()}
    # the chromosomes as the first matrix spells them (the others are read by bin index on the same bin table, and their
    # expected tables are renamed to this spelling: a map spelling 1 and one spelling chr1 are one chromosome)
    asked = [_chromnames.rename([str(x)], sizes).get(str(x), str(x)) for x in params['chroms']]
    chroms = [c for c in first.chromnames if not asked or c in asked]
    if not chroms:
        raise ValueError(f"none of the chroms {params['chroms']} is in the matrix ({first.chromnames})")
    if trans and len(chroms) < 2:
        raise ValueError('the trans reading needs at least two chromosomes; turn class_trans off or select more chroms')
    all_bins = first.bins()[['chrom', 'start', 'end']][:]
    all_bins['chrom'] = all_bins.chrom.astype(str)
    gbin = np.flatnonzero(all_bins.chrom.isin(chroms).to_numpy())
    bins = all_bins.iloc[gbin].reset_index(drop=True)
    for clr, obj in zip(clrs[1:], matrices[1:]):
        other = clr.bins()[['chrom', 'start', 'end']][:]
        if clr.binsize != first.binsize or len(other) != len(all_bins) or not (other.start.to_numpy() == all_bins.start.to_numpy()).all():
            raise ValueError(f'{describe(obj)} has another bin table than {describe(matrices[0])}: the classes and their '
                             'shuffled positions are drawn once on one bin table; give maps of one assembly and resolution')
    chrom_ranges = {}
    for c in chroms:
        idx = np.flatnonzero(bins.chrom.to_numpy() == c)
        chrom_ranges[c] = (int(idx[0]), int(idx[-1]) + 1)
    bands = bands_of(params['distance_bands'])
    X, Y, complement, labels, info = classes_of(inputs, params, matrices[0], bins, sizes, ctx)
    n_draws = int(params['random_draws'])
    if n_draws < 0:
        raise ValueError('random_draws must be 0 or more')
    xs, ys = draws_of(X, Y, complement, list(chrom_ranges.values()), n_draws, params['random_seed'])
    ident = identity(params)
    rows, region_rows, masks, trans_skipped = [], [], {}, {}
    for clr, obj in zip(clrs, matrices):
        mask, mask_source = diagonal_mask(clr, params['weight'])
        masks[obj.facts['sample']] = mask_source
        if obj.object_id not in expected:
            raise ValueError(f'no cis expected for {describe(obj)}')
        table = read_table(expected[obj.object_id].path)[0]
        own = _chromnames.rename([str(c) for c in clr.chromnames], sizes)
        spelled = lambda name: own.get(str(name), str(name))
        exp_cis = {spelled(r): g.sort_values('dist')['balanced.avg'].to_numpy(dtype=float)
                   for r, g in table.loc[table.region1.astype(str) == table.region2.astype(str)].groupby('region1')}
        exp_trans = {}
        if trans:
            if obj.object_id not in trans_expected:
                raise ValueError(f'no trans expected for {describe(obj)} (class_trans needs the trans expected of each sample)')
            tt = read_table(trans_expected[obj.object_id].path)[0]
            exp_trans = {(spelled(a), spelled(b)): float(v) for a, b, v in zip(tt.region1, tt.region2, tt['balanced.avg'])}
        left_out = []
        acc, regions = sample_values(clr, params['weight'], exp_cis, exp_trans, xs, ys, chrom_ranges, gbin, bands, mask, trans, left_out)
        sample, condition = obj.facts['sample'], obj.facts['condition']
        trans_skipped[sample] = left_out
        for (pair, contact, lo, hi), (s, c, o, e) in acc.items():
            with np.errstate(invalid='ignore', divide='ignore'):
                means = np.where(c > 0, s / np.maximum(c, 1), np.nan)
            mean, shuffled = means[0], means[1:]
            shm = float(np.nanmean(shuffled)) if n_draws and np.isfinite(shuffled).any() else np.nan
            evaluable = bool(n_draws) and c[0] > 0
            at_least = int((shuffled >= mean).sum()) if evaluable else np.nan
            rows.append(dict(sample=sample, condition=condition, metric=pair, value=float(mean),
                             class_a=labels[PAIRS[pair][0]], class_b=labels[PAIRS[pair][1]], contact=contact,
                             low_bp=lo, high_bp=hi, n_pairs=int(c[0]), sum_oe=float(s[0]), observed_sum=o, expected_sum=e,
                             oe_of_sums=o / e if e else np.nan, shuffled_mean_oe=shm,
                             observed_over_shuffled=float(mean) / shm if evaluable and shm else np.nan, n_draws=n_draws,
                             n_draws_at_least=at_least, p_floor=1 / (1 + n_draws) if evaluable else np.nan,
                             shuffle_p=(at_least + 1) / (n_draws + 1) if evaluable else np.nan,
                             trans_pairs_skipped=len(left_out) if contact == 'trans' else np.nan))
        for r in regions:
            r.update(sample=sample, condition=condition, value=r['sum_oe'] / r['n_pairs'] if r['n_pairs'] else np.nan)
        region_rows += regions
    summary = pd.DataFrame(rows, columns=SUMMARY + ['trans_pairs_skipped'])
    if not trans:
        summary = summary.drop(columns='trans_pairs_skipped')      # the default (cis) tables keep their columns
    else:
        summary['trans_pairs_skipped'] = summary['trans_pairs_skipped'].astype('Int64')
    for column in ('low_bp', 'high_bp'):
        summary[column] = summary[column].astype('Int64')
    regions = pd.DataFrame(region_rows, columns=['sample', 'condition', 'metric', 'contact', 'low_bp', 'high_bp', 'region',
                                                 'value', 'sum_oe', 'n_pairs'])
    for column in ('low_bp', 'high_bp'):
        regions[column] = regions[column].astype('Int64')
    # the log2 ratio of each condition's mean value to the reference condition's (the "log2(condition / control) of
    # O/E" reading); conditions without a value, or a reference without one, get NaN
    keys = ['metric', 'contact', 'low_bp', 'high_bp']
    cond = (summary.groupby(['condition'] + keys, dropna=False, sort=False)['value']
            .agg(value='mean', n_samples='count').reset_index())
    ref = params.get('reference_condition')
    if ref:
        base = cond.loc[cond.condition == ref].set_index(keys)['value']
        cond['reference_condition'] = ref
        with np.errstate(invalid='ignore', divide='ignore'):
            cond['log2_vs_reference'] = [float(np.log2(v / base.get(tuple(k), np.nan))) if np.isfinite(base.get(tuple(k), np.nan)) else np.nan
                                         for v, k in zip(cond.value, cond[keys].itertuples(index=False, name=None))]
    facts = {'classes': info, 'class_x': labels['X'], 'class_y': labels['Y'], 'class_y_is_other': complement,
             'bins_x': int(X.sum()), 'bins_y': int(Y.sum()), 'bins_both': int((X & Y).sum()),
             'distance_bands': [list(b) for b in bands], 'trans': trans, 'random_draws': n_draws,
             'random_seed': int(params['random_seed']), 'bin_size': first.binsize, 'chroms': chroms,
             'membership': 'bins overlapping an interval (half-open, >= 1 bp)',
             'chrom_spelling': 'as the first matrix spells them; each map is read on the same bin table by bin index'}
    if trans:
        # chromosome pairs without a finite positive trans expected, per sample: not in the trans sums or their counts
        facts['trans_pairs_skipped'] = trans_skipped
    where = 'result/interval_class_contacts/' + (params['result_key'] + '/' if params['result_key'] else '')
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    summary_path = write_table(ctx, where + 'summary.parquet', with_identity(summary, ident), facts, tsv=True)
    regions_path = write_table(ctx, where + 'regions.parquet', with_identity(regions, ident), facts, tsv=True)
    cond_path = write_table(ctx, where + 'conditions.parquet', with_identity(cond, ident), facts, tsv=True)
    return outputs({'summary': summary_path, 'regions': regions_path, 'conditions': cond_path},
                   {k: facts for k in ('summary', 'regions', 'conditions')},
                   {'settings': {'diagonal mask source': '; '.join(dict.fromkeys(masks.values())) if len(set(masks.values())) == 1
                                 else '; '.join(f'{s}: {m}' for s, m in masks.items())},
                    'n_samples': len(matrices)})
