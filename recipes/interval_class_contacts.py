"""interval_class_contacts: how much regions of one class contact each other, against the rest of the genome, in cis
and in trans, with a null that keeps where and how clustered the classes are.

Classes are interval sets (named BED files; optionally a chromosome-end class of ends_bp at both ends of every
chromosome). A bin joins a class when its midpoint lies in one of the class's intervals (Chandra et al. 2015, as
region_contact_counts); a bin in no class is `other`, a bin in two classes is `overlap` (reported, in no class pair).

O/E as cooltools saddle computes it (cooltools 0.7.0 saddle, _make_cis_obsexp_fetcher / _make_trans_obsexp_fetcher):
cis = the balanced (or stored, weight NONE) matrix of each view region over the toeplitz of its expected_cis, with the
diagonals |d| < min_diag masked; trans = each chromosome pair's block over its expected_trans mean. Per class pair:
mean O/E = the sum of the finite O/E pixels over their number (zeros included), both triangles, as saddle's
interaction_sum / interaction_count on a categorical track. enrichment(k) = mean O/E(k, k) / mean O/E(k, other).

Null: null_draws circular shifts of the class labels along each chromosome (one random offset per chromosome and draw,
regioneR circularRandomizeRegions); the map's masked bins stay where they are. p_above / p_below = (1 + draws at or
beyond the observed) / (1 + draws), p = min(1, 2 min(p_above, p_below)), as interval_class_overlap.

enrichment_interior (with away_bp or away_from): the same enrichment with every class and `other` restricted to bins
whose midpoint is at least away_bp (default ends_bp, else 0) from both chromosome ends and from the intervals of the
away_from classes, so a class concentrated at ends or centromeres is read without their clustering.
expected_self_share (cis): over the class's within-class pixels, the mean share of their diagonal's O/E sum that lies
within the class: near 1, the class's own pixels make its expected (two ends of one chromosome with view chrom) and its
O/E is pulled toward 1.

mask (optional, common_mask's masked_bins.tsv): the class sums again with those bins left out too, against the same
expected; enrichment_common_mask, within_oe_common_mask and by_mask.tsv (each: this map's own pixels; common).

Classes fitted on trans contacts (a subcompartment_states result given as a classes file: its bins table, the class
of each bin and the fit that chose it): the trans readings leave out the chromosome pairs that fit read (odd x even
autosomes for the odd and even fits, every pair with the focal chromosome for a single-chromosome fit). There a class
contacts itself by construction (its bins were grouped by those very contacts), so only the pairs the fit never saw
can find that it does not.

Inputs: map, classes, strata, mask. Params: resolution, chroms, weight, ignore_diags, view, ends_bp, away_from, away_bp, null_draws,
null_seed, link_threshold_cis, link_threshold_trans.
"""
import itertools

import cooler
import cooltools
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz

from _hic import Timer, _bare, _unphased, arms_view, is_autosome, read_job, select_chroms, weight_ignore_diags, write_result


# Relative distance to the nearest end or annotated centromere. Bins in every band are eligible.
DISTANCE_BANDS = [0.05, 0.15]


def read_intervals(path):
    head = pd.read_csv(path, sep='\t', nrows=1, header=None, comment='#')
    has_header = not str(head.iloc[0, 1]).lstrip('-').isdigit()
    frame = pd.read_csv(path, sep='\t', header=0 if has_header else None, comment='#')
    if has_header:
        frame.columns = [str(c).lower() for c in frame.columns]
        frame = frame[['chrom', 'start', 'end']]
    else:
        frame = frame.iloc[:, :3]
        frame.columns = ['chrom', 'start', 'end']
    return frame.astype({'chrom': str, 'start': np.int64, 'end': np.int64})


def read_classes(named):
    """({class: intervals}, {chromosome: fit}) of the classes input: each named file a BED of one class, or a class
    table (chrom, start, end, class: a subcompartment_states bins table) whose class column names the classes; its fit
    column (odd, even, focal) says which chromosomes' trans contacts chose them."""
    classes, fits = {}, {}
    for name, path in named.items():
        head = pd.read_csv(path, sep='\t', nrows=0, comment='#').columns.str.lower()
        if 'class' not in head:
            classes[name] = read_intervals(path)
            continue
        table = pd.read_csv(path, sep='\t', comment='#')
        table.columns = table.columns.str.lower()
        table = table.dropna(subset=['class']).astype({'chrom': str, 'start': np.int64, 'end': np.int64})
        for label, part in table.groupby('class', sort=True):
            classes[str(label)] = part[['chrom', 'start', 'end']].reset_index(drop=True)
        if 'fit' in table:
            fits.update(table.groupby('chrom').fit.first().astype(str).to_dict())
    return classes, fits


def fitted_pairs(chroms, fits):
    """The chromosome pairs whose trans contacts chose the classes: odd x even autosomes for the odd and even fits
    (Rao et al. 2014: odd rows on even columns, and the reverse), every pair with a focal chromosome."""
    parity = {c: int(_unphased(c)) % 2 for c in chroms if is_autosome(c) and fits.get(c) in ('odd', 'even')}
    focal = {c for c in chroms if fits.get(c) == 'focal'}
    return {(a, b) for a, b in itertools.combinations(chroms, 2)
            if (a in parity and b in parity and parity[a] != parity[b]) or a in focal or b in focal}


def membership(bins, classes, ends_bp, sizes):
    """Class code per bin: 0..K-1 the classes, K other, K+1 overlap."""
    mid = ((bins.start.to_numpy(np.int64) + bins.end.to_numpy(np.int64)) // 2)
    chrom = np.array([_bare(c) for c in bins.chrom.astype(str)])
    names = list(classes)
    inside = np.zeros((len(bins), len(names) + (1 if ends_bp else 0)), bool)
    for k, name in enumerate(names):
        iv = classes[name]
        for c, part in iv.groupby(iv.chrom.map(_bare), sort=False):
            rows = np.flatnonzero(chrom == c)
            if not len(rows):
                continue
            part = part.sort_values('start')
            s, e = part.start.to_numpy(np.int64), part.end.to_numpy(np.int64)
            run_end = np.maximum.accumulate(e)
            i = np.searchsorted(s, mid[rows], side='right') - 1    # last interval starting at or before the midpoint
            ok = i >= 0
            hit = np.zeros(len(rows), bool)
            hit[ok] = run_end[i[ok]] > mid[rows][ok]
            inside[rows, k] = hit
    if ends_bp:
        names.append('chromosome_end')
        length = bins.chrom.astype(str).map(sizes).to_numpy(np.int64)
        inside[:, -1] = (mid < int(ends_bp)) | (mid >= length - int(ends_bp))
    n_in = inside.sum(axis=1)
    code = np.where(n_in == 1, inside.argmax(axis=1), np.where(n_in == 0, len(names), len(names) + 1))
    return code, names


def interior_mask(bins, sizes, classes, away_from, away_bp):
    """Bins whose midpoint is at least away_bp from both chromosome ends and from every interval of the away_from
    classes (and outside them)."""
    mid = ((bins.start.to_numpy(np.int64) + bins.end.to_numpy(np.int64)) // 2)
    length = bins.chrom.astype(str).map(sizes).to_numpy(np.int64)
    keep = (mid >= away_bp) & (mid < length - away_bp)
    chrom = np.array([_bare(c) for c in bins.chrom.astype(str)])
    for name in away_from:
        iv = classes[name]
        for c, part in iv.groupby(iv.chrom.map(_bare), sort=False):
            rows = np.flatnonzero(chrom == c)
            for s, e in part[['start', 'end']].to_numpy(np.int64):
                keep[rows[(mid[rows] > s - away_bp) & (mid[rows] < e + away_bp)]] = False
    return keep


def distance_strata(clr, bins, chroms, centromeres=None):
    """Band the distance of each bin midpoint as a fraction of chromosome length."""
    strata = np.full(len(bins), -1, dtype=int)
    for chrom in chroms:
        lo, hi = clr.extent(chrom)
        midpoint = ((bins.start.iloc[lo:hi] + bins.end.iloc[lo:hi]) // 2).to_numpy()
        length = int(clr.chromsizes[chrom])
        if centromeres is None:
            distance = np.minimum(midpoint, length - midpoint)
        else:
            intervals = centromeres.get(_bare(chrom), [])
            if not intervals:
                continue
            distance = np.full(len(midpoint), length)
            for start, end in intervals:
                distance = np.minimum(distance, np.maximum(0, np.maximum(start - midpoint, midpoint - end)))
        strata[lo:hi] = np.digitize(distance / length, DISTANCE_BANDS)
    return strata


def centromere_intervals(clr, chroms, arms_path, classes, away_from):
    intervals = {}
    for chrom, arms in arms_view(clr, arms_path, chroms).groupby('chrom', sort=False):
        short = arms.loc[arms.name.eq(f'{chrom}_p'), 'end']
        long = arms.loc[arms.name.eq(f'{chrom}_q'), 'start']
        if len(short) == len(long) == 1 and short.iloc[0] <= long.iloc[0]:
            intervals[_bare(chrom)] = [(int(short.iloc[0]), int(long.iloc[0]))]
    explicit = {}
    for name in away_from:
        for chrom, part in classes[name].groupby(classes[name].chrom.map(_bare), sort=False):
            explicit.setdefault(chrom, []).extend(part[['start', 'end']].itertuples(index=False, name=None))
    return {**intervals, **explicit}


def supplied_strata(given, bins, sizes):
    strata, _ = read_classes(given)
    if not strata:
        raise ValueError('strata needs named BED files or a chrom, start, end, class table with labels')
    labels, names = membership(bins, strata, None, sizes)
    return np.where(labels < len(names), labels, -1)


def matched_sums(blocks, code, strata, groups):
    n = int(strata.max()) + 1 if len(strata) else 0
    if not n:
        return None
    size = n * groups
    grouped = np.where((code >= 0) & (strata >= 0), code * n + strata, -1)
    sc, nc, st, nt = blocks.sums(one_hot(grouped, size))[:4]
    return n, {'cis': (sc, nc), 'trans': (st, nt)}


def matched_reading(matched, scope, k, other, total, same_stratum=False):
    """Weight both means by the class-pair opportunity count at each supported stratum pair."""
    if matched is None:
        return np.nan, np.nan, np.nan
    n, sums = matched
    S, N = sums[scope]
    a, b = slice(k * n, (k + 1) * n), slice(other * n, (other + 1) * n)
    within, control = N[a, a], N[a, b]
    supported = (within > 0) & (control > 0)
    if same_stratum:
        supported &= np.eye(n, dtype=bool)
    used = within[supported].sum()
    if not used:
        return np.nan, 0 if total else np.nan, 0
    denominator = (within[supported] * S[a, b][supported] / control[supported]).sum()
    value = S[a, a][supported].sum() / denominator if denominator else np.nan
    return value, used / total, int(used)


def self_share(blocks, code, k, min_diag):
    """For the cis pixels within class k: the mean, over those pixels, of the share of their diagonal's O/E sum that
    lies within the class (the part of each pixel's expected made of the class's own pixels)."""
    num = den = 0.0
    for idx, oe0, fin, _ in blocks.cis:
        inside = (code[idx] == k).astype(np.float32)
        if not inside.any():
            continue
        for d in range(max(1, min_diag), len(idx)):
            w = inside[:-d] * inside[d:] * np.diagonal(fin, d)
            n_w = float(w.sum())
            if not n_w:
                continue
            total = float(np.diagonal(oe0, d).sum())
            if total > 0:
                num += n_w * float((w * np.diagonal(oe0, d)).sum()) / total
                den += n_w
    return num / den if den else np.nan


def one_hot(code, groups):
    out = np.zeros((len(code), groups), np.float64)
    ok = code >= 0
    out[np.flatnonzero(ok), code[ok]] = 1.0
    return out


class Blocks:
    """The O/E blocks of the map (cis per view region, trans per chromosome pair), kept as the zero-filled O/E, the
    finite-pixel mask and, with a link threshold, the link mask; class-pair sums and counts for any labelling."""

    def __init__(self, clr, view, chroms, weight, min_diag, nproc, links=(None, None)):
        balance = weight if weight else False
        col = 'balanced.avg' if weight else 'count.avg'
        exp_cis = cooltools.expected_cis(clr, view_df=view, clr_weight_name=weight, ignore_diags=min_diag,
                                         smooth=False, aggregate_smoothed=False, nproc=nproc)
        self.cis, self.trans = [], []
        self.chrom_of = clr.bins()['chrom'][:].astype(str).to_numpy()
        for _, reg in view.iterrows():
            region = (reg.chrom, int(reg.start), int(reg.end))
            lo, hi = clr.extent(region)
            mat = clr.matrix(balance=balance).fetch(region).astype(float)
            e = exp_cis.loc[exp_cis.region1.eq(reg['name']) & exp_cis.region2.eq(reg['name'])].sort_values('dist')[col]
            with np.errstate(invalid='ignore', divide='ignore'):
                oe = mat / toeplitz(e.to_numpy(float)[: mat.shape[0]])
            for d in range(-min_diag + 1, min_diag):
                idx = np.arange(max(0, -d), min(oe.shape[0], oe.shape[0] - d))
                oe[idx, idx + d] = np.nan
            self.cis.append((np.arange(lo, hi),) + self._pack(oe, links[0]))
        if len(chroms) > 1:
            whole = pd.DataFrame({'chrom': chroms, 'start': 0, 'end': [int(clr.chromsizes[c]) for c in chroms],
                                  'name': chroms})
            exp_trans = cooltools.expected_trans(clr, view_df=whole, clr_weight_name=weight, nproc=nproc)
            for c1, c2 in itertools.combinations(chroms, 2):
                row = exp_trans.loc[(exp_trans.region1.eq(c1) & exp_trans.region2.eq(c2))
                                    | (exp_trans.region1.eq(c2) & exp_trans.region2.eq(c1))]
                mat = clr.matrix(balance=balance).fetch(c1, c2).astype(float)
                with np.errstate(invalid='ignore', divide='ignore'):
                    oe = mat / float(row[col].iloc[0])
                self.trans.append((c1, c2, np.arange(*clr.extent(c1)), np.arange(*clr.extent(c2)))
                                  + self._pack(oe, links[1]))

    def masked(self, bad):
        """The same blocks with the rows and columns of the bins in `bad` (a boolean over the map's bins) left out too:
        their O/E zeroed and their pixels out of the finite count, the expected unchanged."""
        keep = (~np.asarray(bad, bool)).astype(np.float32)
        out = Blocks.__new__(Blocks)
        out.chrom_of = self.chrom_of
        out.cis = [(idx, oe0 * np.outer(keep[idx], keep[idx]), fin * np.outer(keep[idx], keep[idx]),
                    None if link is None else link * np.outer(keep[idx], keep[idx]))
                   for idx, oe0, fin, link in self.cis]
        out.trans = [(c1, c2, i, j, oe0 * np.outer(keep[i], keep[j]), fin * np.outer(keep[i], keep[j]),
                      None if link is None else link * np.outer(keep[i], keep[j]))
                     for c1, c2, i, j, oe0, fin, link in self.trans]
        return out

    @staticmethod
    def _pack(oe, threshold):
        fin = np.isfinite(oe)
        link = None
        if threshold is not None:
            with np.errstate(invalid='ignore', divide='ignore'):
                link = (fin & (np.log2(np.where(fin, oe, 1.0)) >= float(threshold))).astype(np.float32)
        return np.where(fin, oe, 0.0).astype(np.float32), fin.astype(np.float32), link

    def sums(self, H, links=False, collect_pairs=False):
        """(cis S, cis N, trans S, trans N, cis links, trans links, per chromosome pair (S, N)) for one-hot H.
        Cis sums run over the full symmetric matrix of each region; trans sums add each block and its transpose."""
        g = H.shape[1]
        Sc, Nc, St, Nt, Lc, Lt = (np.zeros((g, g)) for _ in range(6))
        H32 = H.astype(np.float32)
        pairs = {}
        for idx, oe0, fin, link in self.cis:
            A = H32[idx]
            s = A.T @ oe0 @ A
            n = A.T @ fin @ A
            Sc += s
            Nc += n
            if collect_pairs:
                c = self.chrom_of[idx[0]]
                if (c, c) not in pairs:
                    pairs[c, c] = (np.zeros((g, g)), np.zeros((g, g)))
                cis_s, cis_n = pairs[c, c]
                cis_s += s
                cis_n += n
            if links and link is not None:
                Lc += A.T @ link @ A
        for c1, c2, i, j, oe0, fin, link in self.trans:
            A, B = H32[i], H32[j]
            s = (A.T @ oe0 @ B).astype(float)
            n = (A.T @ fin @ B).astype(float)
            St += s + s.T
            Nt += n + n.T
            if collect_pairs:
                pairs[c1, c2] = (s + s.T, n + n.T)
            if links and link is not None:
                hit = (A.T @ link @ B).astype(float)
                Lt += hit + hit.T
        return Sc, Nc, St, Nt, Lc, Lt, pairs


def enrichment(S, N, k, other):
    with np.errstate(invalid='ignore', divide='ignore'):
        return (S[k, k] / N[k, k]) / (S[k, other] / N[k, other])


def read_mask(path, clr):
    """The mask input (common_mask's masked_bins.tsv: chrom, start, end) as a boolean over the map's bins, on the map's
    bin grid."""
    t = pd.read_csv(path, sep='\t')
    bad = np.zeros(int(clr.info['nbins']), bool)
    if not len(t):
        return bad
    res = int(clr.binsize)
    if (t.start % res).any() or ((t.end - t.start) > res).any():
        raise ValueError(f'mask: its bins are not this map\'s {res} bp bins; call common_mask at resolution={res}')
    by_bare = {_bare(n): n for n in clr.chromnames}
    for c, g in t.groupby('chrom', sort=False):
        name = str(c) if str(c) in clr.chromnames else by_bare.get(_bare(str(c)))
        if name is not None:
            bad[clr.offset(name) + (g.start.to_numpy() // res)] = True
    return bad


def mask_basis(by_mask, n_bins, step=0.05, most=6):
    """The On these data sentence with a mask: per class and contact the enrichment under the map's own pixels and
    under the common ones, the classes whose enrichment moves most (5 % or more) first."""
    w = by_mask.pivot_table(index=['contact', 'class_name'], columns='mask', values='enrichment', sort=False)
    if not {'each', 'common'} <= set(w.columns):
        return ''
    w = w.assign(d=(w['common'] / w['each'] - 1).abs()).sort_values('d', ascending=False)
    moved = w[w.d >= step].head(most)
    lead = (f'mask given ({n_bins} bins): enrichment under this map\'s own pixels (the main) and under the pixels every '
            'map of the mask\'s call has (enrichment_common_mask)')
    if not len(moved):
        return lead + ': no class moves by 5% or more, so the two read the same'
    parts = '; '.join(f'{cls} {contact} {r.each:.3g} own, {r.common:.3g} common' for (contact, cls), r in moved.iterrows())
    return (f'{lead}: {parts}. A change between maps read on each map\'s own pixels also compares bins one map masks and '
            'another reads: report the change under both')


def end_widths(e, res):
    """The end widths ends_by_width.tsv reads: half, the call's own and double ends_bp, each on whole bins."""
    return sorted({max(res, int(round(e / 2 / res)) * res), e, 2 * e})


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    if p['resolution'] is not None and int(clr.binsize) != int(p['resolution']):
        raise ValueError(f'the map has {clr.binsize} bp bins, resolution {p["resolution"]} was asked')
    chroms = select_chroms(clr, p['chroms'])
    if not chroms:
        raise ValueError(f"chroms {p['chroms']!r} selects no chromosome of the map ({list(clr.chromnames)[:12]}); give a list")
    weight = None if str(p['weight']).upper() == 'NONE' else str(p['weight'])
    notes = []
    if weight is not None and weight not in clr.bins().columns:
        raise ValueError(f'the map has no weight column {weight!r}; weight=NONE reads the stored values')
    min_diag = (int(p['ignore_diags']) if p['ignore_diags'] is not None
                else (weight_ignore_diags(clr, weight) if weight else 2))
    arms_path = (job.get('references') or {}).get('arms')
    view = arms_view(clr, arms_path, chroms, p['view'], notes=notes)
    classes_in = job['inputs']['classes']
    if not isinstance(classes_in, dict) or not classes_in:
        raise ValueError('classes takes named files {class name: BED}')
    classes, fits = read_classes(classes_in)
    bins = clr.bins()[:]
    code, names = membership(bins, classes, p['ends_bp'], clr.chromsizes)
    K = len(names)
    labels = names + ['other', 'overlap']
    in_scope = bins.chrom.astype(str).isin(chroms).to_numpy()
    valid = in_scope.copy()
    if weight:
        valid &= np.isfinite(bins[weight].to_numpy(float))
    code = np.where(in_scope, code, -1)
    links = (p['link_threshold_cis'], p['link_threshold_trans'])
    blocks = Blocks(clr, view, chroms, weight, min_diag, int(job.get('nproc', 1)), links)
    # classes fitted on trans contacts: every trans reading leaves out the pairs the fit read
    fitted = fitted_pairs(chroms, fits)
    n_trans = len(blocks.trans)
    if fitted:
        blocks.trans = [t for t in blocks.trans if (t[0], t[1]) not in fitted and (t[1], t[0]) not in fitted]
        notes.append(f'The classes were fitted on trans contacts ({", ".join(sorted(set(fits.values())))} fits): the '
                     f'trans readings use the {len(blocks.trans)} of {n_trans} chromosome pairs the fit did not read; on '
                     'the pairs it read a class contacts itself by construction.')
    Sc, Nc, St, Nt, Lc, Lt, pairs = blocks.sums(one_hot(code, K + 2), links=True, collect_pairs=True)
    # the reading away from chromosome ends and the away_from classes (centromeres): both the class and other bins
    # restricted to bins at least away_bp from them
    away_from = list(p.get('away_from') or [])
    unknown = [a for a in away_from if a not in classes]
    if unknown:
        raise ValueError(f'away_from {unknown} are not among the classes {list(classes)}')
    # ends_bp alone gives no interior reading: class bins inside the end windows are already overlap in both readings
    away_bp = p.get('away_bp') if p.get('away_bp') is not None else (p['ends_bp'] if away_from else None)
    interior = None
    if p.get('away_bp') is not None or away_from:
        keep = interior_mask(bins, clr.chromsizes, classes, away_from, int(away_bp or 0))
        code_in = np.where(keep, code, -1)
        si, ni, ti, mi, _, _, _ = blocks.sums(one_hot(code_in, K + 2))
        interior = dict(code=code_in, cis=(si, ni), trans=(ti, mi))
        notes.append(f'enrichment_interior: classes and other restricted to bins at least {int(away_bp or 0)} bp from '
                     'the chromosome ends' + (f' and from {", ".join(away_from)}' if away_from else '')
                     + f' ({int((keep & valid).sum())} of {int(valid.sum())} valid bins); no null is drawn for it.')
    ends = distance_strata(clr, bins, chroms)
    centromeres = centromere_intervals(clr, chroms, arms_path, classes, away_from)
    cen = distance_strata(clr, bins, chroms, centromeres)
    strata = job['inputs'].get('strata')
    near_ends = matched_sums(blocks, code, ends, K + 2)
    near_centromeres = matched_sums(blocks, code, cen, K + 2)
    across_strata = matched_sums(blocks, code, supplied_strata(strata, bins, clr.chromsizes), K + 2) if strata else None
    matched = [('end_matched', near_ends, False), ('centromere_matched', near_centromeres, False)]
    if strata:
        matched.append(('strata_matched', across_strata, True))
    on_data = []
    if near_centromeres is None:
        on_data.append('Centromere-distance matching needs centromere positions from the arms reference or away_from classes.')
    elif any(_bare(c) not in centromeres for c in chroms):
        missing = sum(_bare(c) not in centromeres for c in chroms)
        on_data.append(f'Centromere positions were available for {len(chroms) - missing}/{len(chroms)} chromosomes. '
                       'The matched reading uses chromosomes with positions.')
    for scope, (S, N) in near_ends[1].items():
        end_other = K * near_ends[0]
        if N[end_other, end_other]:
            mean = S[end_other, end_other] / N[end_other, end_other]
            on_data.append(f'{scope} O/E among bins in no class in the nearest end band: {mean:.3g}.')
    rows = []
    for scope, S, N, L, thr in [('cis', Sc, Nc, Lc, links[0]), ('trans', St, Nt, Lt, links[1])]:
        for a in range(K + 2):
            for b in range(a, K + 2):
                r = dict(contact=scope, class_a=labels[a], class_b=labels[b], n_pixels=float(N[a, b]),
                         mean_oe=float(S[a, b] / N[a, b]) if N[a, b] else np.nan)
                if thr is not None:
                    r.update(link_threshold=thr, n_links=float(L[a, b]),
                             link_share=float(L[a, b] / N[a, b]) if N[a, b] else np.nan)
                rows.append(r)
    pair_means = pd.DataFrame(rows)
    # null: circular shifts of the labels along each chromosome
    draws, rng = int(p['null_draws']), np.random.default_rng(int(p['null_seed']))
    obs = {(s, k): enrichment(S, N, k, K) for s, (S, N) in [('cis', (Sc, Nc)), ('trans', (St, Nt))] for k in range(K)}
    null = {key: [] for key in obs}
    chrom_of = bins.chrom.astype(str).to_numpy()
    chrom_rows = {c: np.flatnonzero((chrom_of == c) & valid) for c in chroms}
    for _ in range(draws):
        shifted = code.copy()
        for c, r in chrom_rows.items():
            if len(r):
                shifted[r] = np.roll(code[r], int(rng.integers(len(r))))
        sc, nc, st, nt, _, _, _ = blocks.sums(one_hot(shifted, K + 2))
        for (s, k) in obs:
            S, N = (sc, nc) if s == 'cis' else (st, nt)
            null[(s, k)].append(enrichment(S, N, k, K))
    enr = []
    for (s, k), value in obs.items():
        S, N = (Sc, Nc) if s == 'cis' else (St, Nt)
        with np.errstate(invalid='ignore', divide='ignore'):
            row = dict(contact=s, class_name=names[k], n_bins=int(((code == k) & valid).sum()),
                       within_oe=float(S[k, k] / N[k, k]), with_other_oe=float(S[k, K] / N[k, K]),
                       enrichment=float(value), null_draws=draws)
        row['end_band_bin_share'] = int(((code == k) & valid & (ends == 0)).sum()) / row['n_bins'] if row['n_bins'] else np.nan
        for label, sums, same in matched:
            ratio, share, used = matched_reading(sums, s, k, K, N[k, k], same_stratum=same)
            why = ''
            if sums is None:
                why = 'centromere positions were not supplied'
            elif not used:
                why = 'no eligible class pixels with class-outside support in the same bands or strata'
            elif not np.isfinite(ratio):
                why = 'the matched class-outside mean O/E is zero'
            row.update({f'enrichment_{label}': ratio, f'{label}_pixel_share': share,
                        f'{label}_why_empty': why})
        if interior is not None:
            si, ni = interior[s]
            row.update(enrichment_interior=float(enrichment(si, ni, k, K)),
                       n_bins_interior=int(((interior['code'] == k) & valid).sum()))
            # empty by definition, so not read as none found: an away_from class is what the reading keeps away from
            row['interior_why_empty'] = ('an away_from class: the interior reading keeps away from it'
                                         if names[k] in away_from else
                                         'no valid bin of the class away from the ends and the away_from classes'
                                         if not row['n_bins_interior'] else '')
        if s == 'cis':
            row['expected_self_share'] = float(self_share(blocks, code, k, min_diag))
        if draws:
            v = np.array(null[(s, k)], float)
            v = v[np.isfinite(v)]
            if len(v) and np.isfinite(value):
                above = (1 + int((v >= value).sum())) / (1 + len(v))
                below = (1 + int((v <= value).sum())) / (1 + len(v))
                row.update(null_mean=float(v.mean()), null_low=float(np.quantile(v, 0.025)),
                           null_high=float(np.quantile(v, 0.975)), enrichment_over_null=float(value / v.mean()),
                           p_above=above, p_below=below, p=min(1.0, 2 * min(above, below)), p_floor=min(1.0, 2 / (1 + len(v))))
        enr.append(row)
    if interior is not None:
        moved = [f"{r['class_name']} {r['contact']} {r['enrichment']:.3g} -> {r['enrichment_interior']:.3g}" for r in enr
                 if np.isfinite(r.get('enrichment_interior', np.nan))]
        if moved:
            notes.append('enrichment -> enrichment_interior: ' + '; '.join(moved) + '.')
    # every class at half and double ends_bp too (readings.across over ends_bp): which bins count as the chromosome
    # ends is a choice the data does not settle, and it moves bins of every class into or out of the overlap class
    by_width = []
    if p['ends_bp']:
        e0 = int(p['ends_bp'])
        for e in end_widths(e0, int(clr.binsize)):
            if e == e0:
                sums, code_e = (Sc, Nc, St, Nt), code
            else:
                code_e = np.where(in_scope, membership(bins, classes, e, clr.chromsizes)[0], -1)
                sums, code_e = blocks.sums(one_hot(code_e, K + 2))[:4], code_e
            for s, (S, N) in [('cis', sums[:2]), ('trans', sums[2:])]:
                for k in range(K):
                    with np.errstate(invalid='ignore', divide='ignore'):
                        by_width.append(dict(contact=s, class_name=names[k], ends_bp=e,
                                             n_bins=int(((code_e == k) & valid).sum()),
                                             within_oe=float(S[k, k] / N[k, k]), with_other_oe=float(S[k, K] / N[k, K]),
                                             enrichment=float(enrichment(S, N, k, K))))
    end_cis = [r for r in enr if r['class_name'] == 'chromosome_end' and r['contact'] == 'cis']
    whole = all(int(v.start) == 0 and int(v.end) == int(clr.chromsizes[v.chrom]) for v in view.itertuples())
    if end_cis and whole:
        notes.append(f"chromosome_end cis: {end_cis[0]['expected_self_share']:.2f} of its within-class expected is its own "
                     'pixels (the two ends of a chromosome sit on its farthest diagonals), so its cis O/E is pulled toward 1; '
                     'read it in trans, or the ends of one chromosome with region_pair_contacts(ends_bp=...) on per_million.')
    # with a mask (common_mask over the maps of a comparison): the class sums again with the mask's bins left out too,
    # against the same expected; both written, this map's own pixels the main (no null drawn for the common reading)
    by_mask = []
    if job['inputs'].get('mask'):
        bad = read_mask(job['inputs']['mask'], clr)
        mc, nc_, mt, nt_ = blocks.masked(bad).sums(one_hot(code, K + 2))[:4]
        for row in enr:
            k = names.index(row['class_name'])
            S, N = (mc, nc_) if row['contact'] == 'cis' else (mt, nt_)
            with np.errstate(invalid='ignore', divide='ignore'):
                row.update(enrichment_common_mask=float(enrichment(S, N, k, K)),
                           within_oe_common_mask=float(S[k, k] / N[k, k]),
                           n_bins_common_mask=int(((code == k) & valid & ~bad).sum()))
            for mk, e, wo, nb in (('each', row['enrichment'], row['within_oe'], row['n_bins']),
                                  ('common', row['enrichment_common_mask'], row['within_oe_common_mask'],
                                   row['n_bins_common_mask'])):
                by_mask.append(dict(mask=mk, contact=row['contact'], class_name=row['class_name'], n_bins=nb,
                                    within_oe=wo, enrichment=e))
        on_data.append(mask_basis(pd.DataFrame(by_mask), int(bad.sum())))
    tables = {}
    frames = [('enrichment', pd.DataFrame(enr)), ('pairs', pair_means)]
    if by_mask:
        frames.append(('by_mask', pd.DataFrame(by_mask)))
    if by_width:
        frames.append(('ends_by_width', pd.DataFrame(by_width)))
    by_chromosome, class_pairs = [], []
    pair_columns = ['contact', 'chrom1', 'chrom2', 'class_a', 'class_b', 'n_pixels', 'sum_oe', 'mean_oe']
    block_columns = ['contact', 'chrom1', 'chrom2', 'class_name', 'within_sum_oe', 'within_n_pixels',
                     'outside_sum_oe', 'outside_n_pixels', 'enrichment']
    for (c1, c2), (S, N) in pairs.items():
        contact = 'cis' if c1 == c2 else 'trans'
        for k, name in enumerate(names):
            if N[k, k] or N[k, K]:
                by_chromosome.append((contact, c1, c2, name, S[k, k], N[k, k], S[k, K], N[k, K],
                                      enrichment(S, N, k, K)))
        for a, b in itertools.combinations_with_replacement(range(K + 2), 2):
            if N[a, b]:
                class_pairs.append((contact, c1, c2, labels[a], labels[b], N[a, b], S[a, b], S[a, b] / N[a, b]))
    frames.extend([('by_chromosome', pd.DataFrame(by_chromosome, columns=block_columns)),
                   ('class_pairs_by_chromosome', pd.DataFrame(class_pairs, columns=pair_columns))])
    bins_out = bins.loc[in_scope, ['chrom', 'start', 'end']].assign(
        class_name=[labels[c] for c in code[in_scope]], valid=valid[in_scope])
    frames.append(('bins', bins_out))
    for name, frame in frames:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    n_overlap = int(((code == K + 1) & valid).sum())
    if n_overlap:
        notes.append(f'{n_overlap} bins lie in two or more classes and are in no class pair (class overlap)')
    for k, name in enumerate(names):
        if not ((code == k) & valid).any():
            notes.append(f'class {name}: no valid bin has its midpoint in the class')
    if len(chroms) < 2:
        notes.append('one chromosome: no trans pairs')
    facts = dict(bin_size=int(clr.binsize), chroms=chroms, weight=weight or 'NONE', min_diag=min_diag,
                 **({'on_these_data': [t for t in on_data if t]} if on_data else {}),
                 view=list(view['name']), classes=names, null_draws=draws, seconds=timer.seconds(),
                 **({'trans_pairs_left_out': {'n': len(fitted), 'why': 'the classes were fitted on their trans contacts',
                                              'fits': sorted(set(fits.values()))}} if fitted else {}),
                 tool=f'cooltools {cooltools.__version__} expected_cis / expected_trans, saddle O/E definition '
                      '(class-pair sum over count of finite pixels), numpy')
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
