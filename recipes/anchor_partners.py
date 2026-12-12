"""anchor_set_partners: how much every window of the genome contacts a set of anchor regions in trans, in each map of
the call (a virtual 4C of a set of viewpoints), and which stretches outside the set gain contact with it in every map
of one condition against another.

Inputs: maps [{label, path, group}], anchors (BED with names). Params: resolution, chroms, weight, window_bp,
background_bp, mask, reference, condition, n_stretches.

For every map, window (window_bp, on the bin grid) and anchor on another chromosome: observed = the summed balanced
pixels between the window's bins and the anchor's bins; expected = that map's mean balanced pixel of the chromosome pair
(cooltools expected_trans) times the box's pixels read. Two sets of pixels are read, both written: each map's own
(mask each: the pixels with a balancing weight in that map) and the common ones (mask common: a weight in every map of
the call), so that maps can be compared on the same pixels. Per window and map: trans_oe = summed observed over summed
expected over the anchors on other chromosomes (an aggregate); median_anchor_oe and n_anchors_above_1 over the same
anchors, one O/E per anchor; local_ratio = trans_oe over the median trans_oe of the outside windows within
background_bp on either side, the window itself left out. Windows overlapping an anchor have role anchor, the others
outside. Sums run over the anchor rows' column sums by window (prefix sums), not window by window; the maps are read
in parallel processes, one per map, within the job's cores.

With reference and condition: per outside window, log2 of each condition map's trans_oe over the mean trans_oe of the
reference maps; min_log2fc is the smallest over the condition maps (the gain every condition map shows; none where a
side has no contact). A stretch is a run of consecutive outside windows of one chromosome whose min_log2fc is above 0;
its score is the summed min_log2fc. Two references for a score:
- the null (_stats.block_shuffle_max_run): the best run after the min_log2fc of each chromosome are shuffled in blocks
  of L windows, so that neighbours that move together stay together; single windows shuffled are written beside it. L
  is the integrated correlation length of the min_log2fc along the chromosomes (_stats.integrated_correlation_length),
  read once a call in bp at the finest width on each map's own pixels with the top runs left out, and set in windows of
  each width;
- the rulers: what two maps of one condition differ by, |summed log2(map i / map j)| over runs of the run's own
  number of windows, pooled over the pairs within the reference and within the condition, set against the run's gain
  in each condition map alone (single_map_gain). ruler_local: over the run's own windows; ruler_span_95 and ruler_max:
  the 95th percentile and the largest over every placement of that length along the genome; ruler = the larger of
  ruler_local and ruler_span_95 is the pass line, ruler_max the strict line beside it. None with one map per condition.
The window width is a fork the data does not settle: the runs are read at half, the call's own and double window_bp in
the same job (stretches_by_width.tsv), and On these data gives each region the widths x masks it passes both at.

Outputs: windows.tsv, summary.tsv; with reference and condition changes.tsv, stretches.tsv (at the call's width and
mask), stretches_by_mask.tsv (both masks), stretches_by_width.tsv (three widths x both masks) and stretch_anchors.tsv
(each top stretch's O/E with each anchor in each map, at the call's width)."""
import itertools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import warnings

import cooler
import cooltools
import numpy as np
import pandas as pd

from _hic import Timer, align_chroms, read_job, select_chroms, write_result
from _stats import block_shuffle_max_run, best_run, integrated_correlation_length
from region_pairs import read_bed

WINDOW_COLUMNS = ['sample', 'condition', 'mask', 'chrom', 'start', 'end', 'role', 'anchor', 'n_trans_anchors',
                  'n_pixels', 'masked_share', 'trans_observed', 'trans_expected', 'trans_oe', 'median_anchor_oe',
                  'n_anchors_above_1', 'local_ratio']
STRETCH_COLUMNS = ['window_bp', 'mask', 'stretch', 'chrom', 'start', 'end', 'n_windows', 'score', 'min_log2fc_mean',
                   'reference_oe', 'condition_oe_min', 'n_anchors_gaining', 'null_block_95', 'block_windows',
                   'null_window_95', 'single_map_gain', 'ruler_local', 'ruler_span_95', 'ruler', 'ruler_max',
                   'above_null', 'above_ruler', 'above_ruler_max']
MASKS = ('each', 'common')


def windows_of(clr, chroms, w):
    """[(chrom, start, end, first bin, last bin + 1)] of windows of w bp on the bin grid, bins counted from the
    chromosome's first bin."""
    out = []
    step = max(1, w // int(clr.binsize))
    for c in chroms:
        lo, hi = clr.extent(c)
        size = int(clr.chromsizes[c])
        for b in range(0, hi - lo, step):
            start = b * int(clr.binsize)
            out.append((c, start, min(size, start + step * int(clr.binsize)), b, min(hi - lo, b + step)))
    return out


def pair_means(clr, chroms, weight, nproc):
    """{frozenset(chrom pair): mean pixel of the pair} from cooltools expected_trans (summed values over valid pixels)."""
    view = pd.DataFrame({'chrom': chroms, 'start': 0, 'end': [int(clr.chromsizes[c]) for c in chroms], 'name': chroms})
    et = cooltools.expected_trans(clr, view_df=view, clr_weight_name=weight, nproc=nproc)
    col = 'balanced.sum' if weight else 'count.sum'
    return {frozenset((a, b)): (s / n if n else np.nan) for a, b, s, n in zip(et.region1, et.region2, et[col], et.n_valid)}


def anchor_rows(clr, anchors, chroms, weight):
    """{anchor name: {other chrom: anchor bins x chrom bins}}: balanced values, NaN where a bin has no weight."""
    mat = clr.matrix(balance=weight if weight else False)
    return {a.name: {c: np.asarray(mat.fetch((a.chrom, int(a.start), int(a.end)), c), float)
                     for c in chroms if c != a.chrom} for a in anchors.itertuples(index=False)}


def read_map(path, anchors, chroms, weight, nproc):
    """One map's anchor rows and chromosome-pair means; run in its own process, one per map."""
    clr = cooler.Cooler(path)
    return anchor_rows(clr, anchors, chroms, weight), pair_means(clr, chroms, weight, nproc)


def window_sums(rows, keep, anchors, wins):
    """{anchor: (observed, pixels read, box pixels)} arrays over the windows: the anchor's column sums of the pixels
    read, summed over each window's bins (np.add.reduceat); zero for windows on the anchor's own chromosome."""
    by_chrom = {}
    for n, (c, _, _, b0, b1) in enumerate(wins):
        by_chrom.setdefault(c, []).append((n, b0, b1))
    out = {}
    for a in anchors.itertuples(index=False):
        obs, npx, box = (np.zeros(len(wins)) for _ in range(3))
        for c, ws in by_chrom.items():
            if c == a.chrom:
                continue
            m = rows[a.name][c]
            read = keep[a.name][c]
            cols_obs = np.where(read, m, 0.0).sum(axis=0)
            cols_n = read.sum(axis=0)
            idx = np.array([n for n, _, _ in ws])
            starts = np.array([b0 for _, b0, _ in ws])
            obs[idx] = np.add.reduceat(cols_obs, starts)
            npx[idx] = np.add.reduceat(cols_n, starts)
            box[idx] = np.array([(b1 - b0) * m.shape[0] for _, b0, b1 in ws])
        out[a.name] = (obs, npx, box)
    return out


def local_ratio(frame, background_bp, w):
    """trans_oe over the median trans_oe of the outside windows within background_bp on either side, same chromosome,
    the window itself left out; none where no neighbour has a value."""
    k = max(1, int(background_bp) // int(w))
    ratio = np.full(len(frame), np.nan)
    for _, g in frame.groupby('chrom', sort=False):
        pos = g.index.to_numpy()
        oe = g.trans_oe.to_numpy(float)
        ok = g.role.eq('outside').to_numpy() & np.isfinite(oe)
        for n, i in enumerate(pos):
            near = [oe[m] for m in range(max(0, n - k), min(len(pos), n + k + 1)) if m != n and ok[m]]
            if near and np.isfinite(oe[n]) and np.median(near) > 0:
                ratio[i] = oe[n] / np.median(near)
    return ratio


def window_table(label, group, mask, sums, means, anchors, wins, background_bp, w):
    """One map's windows.tsv rows under one mask, and per-anchor (observed, expected) arrays for stretch_anchors."""
    n = len(wins)
    obs, expd, npx, nbox = (np.zeros(n) for _ in range(4))
    per_anchor_oe, per_anchor = [], {}
    for a in anchors.itertuples(index=False):
        o, k, b = sums[a.name]
        chrom_of = np.array([x[0] for x in wins])
        mu = np.array([means.get(frozenset((a.chrom, c)), np.nan) if c != a.chrom else np.nan for c in chrom_of])
        use = (k > 0) & np.isfinite(mu) & (mu > 0)
        e = np.where(use, mu * k, 0.0)
        obs += np.where(use, o, 0.0)
        expd += e
        npx += np.where(use, k, 0)
        nbox += b
        with np.errstate(invalid='ignore', divide='ignore'):
            per_anchor_oe.append(np.where(use, o / e, np.nan))
        per_anchor[a.name] = (np.where(use, o, 0.0), e)
    stack = np.vstack(per_anchor_oe)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)     # a window with no anchor read has no median
        median = np.nanmedian(stack, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        frame = pd.DataFrame({
            'sample': label, 'condition': group, 'mask': mask, 'chrom': [x[0] for x in wins],
            'start': [x[1] for x in wins], 'end': [x[2] for x in wins],
            'n_trans_anchors': np.isfinite(stack).sum(axis=0), 'n_pixels': npx.astype(int),
            'masked_share': np.where(nbox > 0, 1 - npx / np.where(nbox > 0, nbox, 1), np.nan),
            'trans_observed': obs, 'trans_expected': expd, 'trans_oe': np.where(expd > 0, obs / expd, np.nan),
            'median_anchor_oe': median,
            'n_anchors_above_1': (stack > 1).sum(axis=0)})
    names = []
    for c, s, e, _, _ in wins:
        hit = anchors[(anchors.chrom == c) & (anchors.start < e) & (anchors.end > s)]
        names.append(','.join(hit.name))
    frame['anchor'] = names
    frame['role'] = np.where(frame.anchor.ne(''), 'anchor', 'outside')
    frame['local_ratio'] = local_ratio(frame, background_bp, w)
    return frame[WINDOW_COLUMNS], per_anchor


def change_table(frame, reference, condition):
    """Per outside window: the reference maps' mean trans_oe, each condition map's log2 over it, min and max; and the
    wide trans_oe table (window x map)."""
    out = frame[frame.role.eq('outside')]
    wide = out.pivot_table(index=['chrom', 'start', 'end'], columns='sample', values='trans_oe', sort=False)
    refs = sorted(set(out.loc[out.condition.eq(reference), 'sample']))
    conds = sorted(set(out.loc[out.condition.eq(condition), 'sample']))
    if not refs or not conds:
        raise ValueError(f'reference {reference!r} has {len(refs)} maps and condition {condition!r} {len(conds)}; '
                         'both need at least one')
    wide = wide.reindex(columns=refs + conds)
    ref = wide[refs].mean(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        lfc = np.log2(wide[conds].div(ref, axis=0)).replace([np.inf, -np.inf], np.nan)  # no contact on one side
    order = {c: k for k, c in enumerate(dict.fromkeys(frame.chrom))}
    ch = pd.DataFrame({'reference_oe': ref, 'condition_oe_min': wide[conds].min(axis=1),
                       'condition_oe_max': wide[conds].max(axis=1), 'min_log2fc': lfc.min(axis=1, skipna=False),
                       'max_log2fc': lfc.max(axis=1, skipna=False), 'n_up': (lfc > 0).sum(axis=1),
                       'n_maps': len(conds)}).reset_index()
    place = lambda t: t.assign(_o=t.chrom.map(order)).sort_values(['_o', 'start']).drop(columns='_o').reset_index(drop=True)
    return place(ch), place(wide.reset_index()), refs, conds


def along(g, values):
    """values of one chromosome's windows in order, with NaN put between two windows that do not touch (an anchor window
    or a window with no change left out between them), so that no run crosses the gap."""
    out = []
    ends = g.end.to_numpy()
    for n, (start, v) in enumerate(zip(g.start.to_numpy(), np.asarray(values, float))):
        if n and start != ends[n - 1]:
            out.append(np.nan)
        out.append(v)
    return np.array(out)


def runs(values):
    """[(first, last)] of the runs of consecutive values above 0."""
    out, first = [], None
    for n, v in enumerate(values):
        if v > 0 and first is None:
            first = n
        if not v > 0 and first is not None:
            out.append((first, n - 1))
            first = None
    if first is not None:
        out.append((first, len(values) - 1))
    return out


def span_sums(reps, n):
    """|summed log2(map i / map j)| over every placement of n consecutive windows (no gap inside) along every chromosome,
    pooled over the pairs of maps within one condition."""
    out = []
    for per_chrom in reps:
        for x in per_chrom:
            if len(x) < n:
                continue
            gap = np.concatenate([[0], np.cumsum(~np.isfinite(x))])
            tot = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0))])
            ok = (gap[n:] - gap[:-n]) == 0
            out.append(np.abs(tot[n:] - tot[:-n])[ok])
    return np.concatenate(out) if out else np.array([])


def all_runs(changes, wide, refs, conds, mask, w):
    """Every run under one mask and window width, by score, with its single_map_gain and its local ruler; the
    min_log2fc of each chromosome in order (NaN at gaps); and per pair of maps within one condition, log2(map i / map j)
    of each chromosome in the same order. The local ruler of a run: the disagreement of two maps of one condition over
    the run's own windows, |sum of log2(map i / map j)|, the largest over the pairs within the reference and within the
    condition; empty with one map per condition."""
    rows, series = [], []
    pairs = [(i, j) for maps in (refs, conds) for i, j in itertools.combinations(maps, 2)]
    rep_series = [[] for _ in pairs]
    for c, g in changes.groupby('chrom', sort=False):
        g = g.reset_index(drop=True)
        wc = wide[wide.chrom == c].reset_index(drop=True)  # placed as changes: row for row
        with np.errstate(divide='ignore', invalid='ignore'):
            lfc = np.log2(wc[conds].div(wc[refs].mean(axis=1), axis=0)).replace([np.inf, -np.inf], np.nan)
            reps = [np.log2(wc[i] / wc[j]).replace([np.inf, -np.inf], np.nan) for i, j in pairs]
        rows_of = [n for n, start in enumerate(g.start) for _ in range(2 if n and start != g.end.iloc[n - 1] else 1)]
        values = along(g, g.min_log2fc)
        series.append(values)
        for k, d in enumerate(reps):
            rep_series[k].append(along(g, d))
        for i, j in runs(values):
            idx = sorted(set(rows_of[i:j + 1]))
            part = g.iloc[idx]
            s, e = int(part.start.iloc[0]), int(part.end.iloc[-1])
            rows.append(dict(window_bp=w, mask=mask, stretch=f'{c}:{s}-{e}', chrom=c, start=s, end=e, n_windows=len(part),
                             single_map_gain=float(lfc.iloc[idx].sum().min()),
                             ruler_local=max((abs(float(d.iloc[idx].sum())) for d in reps), default=np.nan),
                             score=float(part.min_log2fc.sum()), min_log2fc_mean=float(part.min_log2fc.mean()),
                             reference_oe=float(part.reference_oe.mean()),
                             condition_oe_min=float(part.condition_oe_min.mean()), series_i=len(series) - 1, at_i=i, at_j=j))
    allruns = pd.DataFrame(rows, columns=STRETCH_COLUMNS + ['series_i', 'at_i', 'at_j']).sort_values('score', ascending=False)
    return allruns, series, rep_series


def block_bp(allruns, series, n_top, w):
    """The correlation length of min_log2fc along the chromosomes in bp: the integrated correlation length, in windows of
    w, times w. Read with the windows of the top runs left out: a strong run is itself a stretch of neighbours moving
    together and would otherwise set the block length that keeps it whole in the null."""
    left_out = [x.copy() for x in series]
    for r in allruns.head(n_top).itertuples():
        left_out[r.series_i][r.at_i:r.at_j + 1] = np.nan
    return integrated_correlation_length(left_out) * w


def stretches(allruns, series, rep_series, refs, conds, per_anchor, win_idx, n_top, block):
    """The top n_top runs with the block null (blocks of `block` windows), the single-window null, the rulers and the
    anchors gaining. Rulers, from the disagreement of two maps of one condition, |summed log2(map i / map j)|, over
    runs of the run's own number of windows: ruler_local over the run's own windows; ruler_span_95 and ruler_max the
    95th percentile and the largest over every placement of that length along the genome; ruler = the larger of
    ruler_local and ruler_span_95 (the pass line); ruler_max the strict line beside it."""
    filled = [np.nan_to_num(x, nan=0.0) for x in series]
    cut_block = block_shuffle_max_run(filled, block)['cut']
    cut_one = block_shuffle_max_run(filled, 1)['cut']
    frame = allruns.head(n_top).drop(columns=['series_i', 'at_i', 'at_j'], errors='ignore').reset_index(drop=True)
    spans = {n: span_sums(rep_series, n) for n in set(frame.n_windows)}
    q95 = [float(np.quantile(spans[n], 0.95)) if len(spans[n]) else np.nan for n in frame.n_windows]
    top = [float(spans[n].max()) if len(spans[n]) else np.nan for n in frame.n_windows]
    frame = frame.assign(null_block_95=cut_block, block_windows=block, null_window_95=cut_one, ruler_span_95=q95,
                         ruler=np.fmax(frame.ruler_local.to_numpy(float), np.array(q95, float)), ruler_max=top,
                         n_anchors_gaining=0)
    frame['above_null'] = frame.score > cut_block
    for line, col in (('ruler', 'above_ruler'), ('ruler_max', 'above_ruler_max')):
        frame[col] = pd.Series([bool(g > r) if np.isfinite(r) else np.nan
                                for g, r in zip(frame.single_map_gain, frame[line])], dtype=object)
    frame = frame.reindex(columns=STRETCH_COLUMNS)
    anchors_rows, gains = [], []
    for r in frame.itertuples():
        idx = win_idx(r.chrom, r.start, r.end)
        gain = 0
        for a, by_map in per_anchor.items():
            oe = {}
            for lab in refs + conds:
                o, e = by_map[lab]
                oe[lab] = o[idx].sum() / e[idx].sum() if e[idx].sum() > 0 else np.nan
                anchors_rows.append(dict(mask=r.mask, stretch=r.stretch, anchor=a, sample=lab,
                                         role='reference' if lab in refs else 'condition', oe=oe[lab]))
            ref_mean = np.mean([oe[x] for x in refs])
            gain += int(np.isfinite(ref_mean) and all(oe[x] > ref_mean for x in conds))
        gains.append(gain)
    frame['n_anchors_gaining'] = gains
    return frame, cut_block, cut_one, pd.DataFrame(anchors_rows)


def passing(t, line='above_ruler'):
    """Rows above the null and the ruler (`line`: above_ruler or above_ruler_max; the null alone where there is no
    ruler, one map per condition)."""
    return t.above_null.astype(bool) & (t[line].eq(True) | t.ruler.isna())


def kb(w):
    return f'{w / 1000:g} kb'


def agreement(by_width, widths, main_w, main_mask, has_pairs, ref_pairs):
    """The first On these data sentence: the regions whose run passes the null and the ruler, with the widths x masks at
    which it does (k of K) and at which it also passes ruler_max (m of K); regions are the top runs of every width and
    mask merged where they overlap."""
    cells = [(w, mk) for w in widths for mk in MASKS]
    t = by_width.assign(ok=passing(by_width), strict=passing(by_width, 'above_ruler_max')).sort_values(
        ['chrom', 'start', 'end'], kind='stable')
    regions = []
    for r in t.itertuples():
        if regions and regions[-1]['chrom'] == r.chrom and r.start < regions[-1]['end']:
            g = regions[-1]
            g['end'] = max(g['end'], r.end)
        else:
            g = dict(chrom=r.chrom, start=r.start, end=r.end, cells=set(), strict=set())
            regions.append(g)
        if r.ok:
            g['cells'].add((r.window_bp, r.mask))
        if r.strict:
            g['strict'].add((r.window_bp, r.mask))
    hit = sorted((g for g in regions if g['cells']), key=lambda g: (-len(g['cells']), g['chrom'], g['start']))
    grid = (f'{len(cells)} widths x masks (window_bp {", ".join(kb(w) for w in widths)}; mask each and common; the '
            f'call\'s {kb(main_w)} {main_mask} is the main)')
    lines = 'the null and the ruler' if has_pairs else 'the null (one map per condition: no ruler)'
    if not hit:
        return (f'No run passes {lines} at any of the {grid}: no stretch outside the anchors is told apart from '
                'scattered gains' + (' and the libraries\' own difference' if has_pairs else '') +
                ' (stretches_by_width.tsv)')
    def where(g):
        at = [f'{kb(w)} {mk}' for w, mk in cells if (w, mk) in g['cells']]
        strict = f'; above ruler_max too at {len(g["strict"])} of {len(cells)}' if has_pairs else ''
        return f'{g["chrom"]}:{g["start"]}-{g["end"]} at {len(g["cells"])} of {len(cells)} ({", ".join(at)}{strict})'
    one_ref = ('' if ref_pairs or not has_pairs else
               ' With one reference map the rulers come from the condition maps alone: a difference of the reference '
               'library is not measured.')
    return (f'Runs above {lines}, over {grid}: ' + '; '.join(where(g) for g in hit[:5]) +
            '. Report a region with the widths and masks it passes at and with both rulers: ruler (what two maps of one '
            'condition differ by over this run or over 95% of runs of its length in the genome) and ruler_max (the most '
            'they differ by over any run of its length). One that passes at a few cells, or not ruler_max, rests on the '
            'width, the mask or the ruler (stretches_by_width.tsv).' + one_ref)


def basis(st, other, changes, conds, L_bp, block, cut_block, cut_one, mask, shares, w, finest, has_pairs):
    """The On these data sentences at the call's width and mask: the runs against the null and the rulers, and the
    two masks."""
    n_up = int((changes.min_log2fc > 0).sum())
    ruler_text = ('; a run passes the ruler when its gain in each condition map alone, summed over the run '
                  '(single_map_gain), is above what two maps of one condition differ by, |summed log2(map i / map j)|, '
                  'over the run\'s own windows (ruler_local) or over 95% of the runs of its length along the genome '
                  '(ruler_span_95), whichever is larger (ruler); ruler_max, the most they differ by over any run of its '
                  'length, is the strict line beside it'
                  if has_pairs else '; one map per condition: no ruler from the libraries\' own difference')
    lead = (f'At window_bp {kb(w)}, mask={mask}: {n_up} of {len(changes)} outside windows have more contact with the anchors '
            f'in every condition map ({", ".join(conds)}) than in the reference; a run of such windows scores its summed '
            f'smallest log2 gain. Neighbouring gains move together over about {L_bp:,.0f} bp (integrated correlation '
            f'length, read once at {kb(finest)} with each map\'s own pixels, the top runs left out), so the null shuffles '
            f'blocks of {block} window{"s" if block > 1 else ""}: best run by chance {cut_block:.2f} (single windows '
            f'shuffled: {cut_one:.2f}){ruler_text}')
    if not len(st):
        first = lead + '. No run'
    else:
        def one(r):
            ruler_part = (f' against ruler {r.ruler:.2f}, ruler_max {r.ruler_max:.2f}' if np.isfinite(r.ruler) else '')
            return (f'{r.stretch} ({r.n_windows} windows, score {r.score:.2f}, single_map_gain {r.single_map_gain:.2f}'
                    f'{ruler_part}; mean O/E {r.reference_oe:.2f} in the reference, {r.condition_oe_min:.2f} in the lower '
                    f'condition map; {int(r.n_anchors_gaining)} anchors gaining in every condition map)')
        both = st[passing(st)]
        null_only = st[st.above_null & st.above_ruler.eq(False)]
        parts = []
        if len(both):
            parts.append('Above the null' + (' and the ruler' if has_pairs else '') + ': '
                         + '; '.join(one(r) for r in both.itertuples()))
        if len(null_only):
            parts.append('Above the null, not the ruler (the libraries differ there by as much as the gain): '
                         + '; '.join(one(r) for r in null_only.itertuples()))
        if not parts:
            parts.append(f'None passes the null; the best run is {one(st.iloc[0])}: gains scattered as neighbouring '
                         'windows give them')
        first = lead + '. ' + '. '.join(parts)
    alt = 'common' if mask == 'each' else 'each'
    top_other = other.stretch.iloc[0] if len(other) else 'none'
    same = len(other) and len(st) and other.stretch.iloc[0] == st.stretch.iloc[0]
    second = (f'masked pixels: median {shares["each"]:.0%} of an outside window\'s anchor boxes on each map\'s own '
              f'pixels, {shares["common"]:.0%} on the pixels every map of the call has (mask=common). The top run with '
              f'mask={alt}: {top_other}' + (' (the same)' if same else '') +
              ' (stretches_by_mask.tsv). A change between maps read on each map\'s own pixels also compares pixels '
              'one map masks and another reads; where the two masks give other runs, report the run under both')
    return [first, second]


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    maps = job['inputs']['maps']
    clrs = {m['label']: cooler.Cooler(m['path']) for m in maps}
    group = {m['label']: m['group'] for m in maps}
    first = next(iter(clrs.values()))
    res = int(first.binsize)
    if any(int(c.binsize) != res for c in clrs.values()):
        raise ValueError('the maps have different bin sizes')
    if p['resolution'] is not None and res != int(p['resolution']):
        raise ValueError(f'the maps have {res} bp bins, resolution {p["resolution"]} was asked')
    chroms = select_chroms(first, p['chroms'])
    weight = None if str(p['weight']).upper() == 'NONE' else str(p['weight'])
    for label, clr in clrs.items():
        if weight is not None and weight not in clr.bins().columns:
            raise ValueError(f'{label} has no weight column {weight!r}; weight=NONE reads the stored values')
    w = int(p['window_bp']) if p['window_bp'] else res
    if w < res:
        raise ValueError(f'window_bp {w} is finer than the maps\' {res} bp bins')
    if p['mask'] not in MASKS:
        raise ValueError(f'mask {p["mask"]!r}: each or common')
    notes = []
    anchors = align_chroms(read_bed(job['inputs']['anchors']), first.chromnames, ('anchors', 'map'))
    anchors = anchors[anchors.chrom.isin(chroms)].reset_index(drop=True)
    if not len(anchors):
        raise ValueError('no anchor lies on the chosen chromosomes')
    if anchors.chrom.nunique() < 2:
        notes.append('every anchor lies on one chromosome: windows on that chromosome have no anchor in trans')
    nproc = int(job.get('nproc', 1))
    map_paths = {m['label']: m['path'] for m in maps}
    workers = max(1, min(nproc, len(map_paths)))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork')) as pool:
        n = len(map_paths)
        read = dict(zip(map_paths, pool.map(read_map, map_paths.values(), [anchors] * n, [chroms] * n, [weight] * n,
                                            [max(1, nproc // workers)] * n)))
    rows = {label: read[label][0] for label in clrs}
    means = {label: read[label][1] for label in clrs}
    keeps = {'each': {lab: {a: {c: np.isfinite(m) for c, m in r[a].items()} for a in r} for lab, r in rows.items()}}
    common = {a: {c: np.logical_and.reduce([np.isfinite(rows[lab][a][c]) for lab in clrs])
                  for c in rows[next(iter(clrs))][a]} for a in anchors.name}
    keeps['common'] = {lab: common for lab in clrs}
    # the window width is a fork the data does not settle: half, the call's own and double, read on the same rows
    step = max(1, w // res)
    widths = ([step // 2 * res] if step // 2 >= 1 else []) + [w, 2 * step * res]
    frames, anchor_sums, idx_of = {}, {}, {}
    for W in widths:
        wins = windows_of(first, chroms, W)
        starts_of = {}
        for n, (c, s, e, _, _) in enumerate(wins):
            starts_of.setdefault(c, []).append((s, e, n))
        idx_of[W] = lambda c, s, e, starts_of=starts_of: np.array([n for ws, we, n in starts_of[c] if ws >= s and we <= e],
                                                                   dtype=int)
        fs, anchor_sums[W] = [], {mk: {} for mk in MASKS}
        for mk in MASKS:
            for label in clrs:
                f, per_anchor = window_table(label, group[label], mk,
                                             window_sums(rows[label], keeps[mk][label], anchors, wins), means[label],
                                             anchors, wins, int(p['background_bp']), W)
                fs.append(f)
                for a, (o, e) in per_anchor.items():
                    anchor_sums[W][mk].setdefault(a, {})[label] = (o, e)
        frames[W] = pd.concat(fs, ignore_index=True)
    frame = frames[w]
    outside = frame[frame.role.eq('outside') & frame['mask'].eq(p['mask'])]
    top = outside.loc[outside.groupby('sample', sort=False).trans_oe.idxmax()]
    summary = (outside.groupby(['sample', 'condition'], sort=False)
               .agg(n_windows=('trans_oe', 'size'), median_trans_oe=('trans_oe', 'median'),
                    median_masked_share=('masked_share', 'median')).reset_index()
               .merge(top.assign(top_window=top.chrom + ':' + top.start.astype(str) + '-' + top.end.astype(str))
                      [['sample', 'top_window', 'trans_oe']].rename(columns={'trans_oe': 'top_trans_oe'}), on='sample'))
    tables = {'windows': frame, 'summary': summary}
    on_data = []
    facts_more = {}
    if p['reference'] and p['condition']:
        n_top = int(p['n_stretches'])
        runs_at = {}
        for W in widths:
            for mk in MASKS:
                changes, wide, refs, conds = change_table(frames[W][frames[W]['mask'].eq(mk)], p['reference'],
                                                          p['condition'])
                runs_at[(W, mk)] = (changes, wide) + all_runs(changes, wide, refs, conds, mk, W)
        # one block length per call, in bp: read at the finest width on each map's own pixels, then in windows of each
        finest = widths[0]
        L_bp = block_bp(*runs_at[(finest, 'each')][2:4], n_top, finest)
        info, by_width, anchor_tabs = {}, [], []
        for (W, mk), (changes, wide, allruns, series, rep_series) in runs_at.items():
            block = max(1, int(round(L_bp / W)))
            st, cut_block, cut_one, at = stretches(allruns, series, rep_series, refs, conds, anchor_sums[W][mk],
                                                   idx_of[W], n_top, block)
            info[(W, mk)] = (st, block, cut_block, cut_one, changes)
            by_width.append(st)
            if W == w:
                anchor_tabs.append(at)
        st, block, cut_block, cut_one, changes = info[(w, p['mask'])]
        other = info[(w, 'common' if p['mask'] == 'each' else 'each')][0]
        shares = {mk: float(frame[frame.role.eq('outside') & frame['mask'].eq(mk)].masked_share.median()) for mk in MASKS}
        by_width = pd.concat(by_width, ignore_index=True)
        tables.update(changes=changes, stretches=st, stretches_by_mask=by_width[by_width.window_bp.eq(w)],
                      stretches_by_width=by_width, stretch_anchors=pd.concat(anchor_tabs, ignore_index=True))
        has_pairs = len(refs) > 1 or len(conds) > 1
        on_data.append(agreement(by_width, widths, w, p['mask'], has_pairs, len(refs) > 1))
        on_data += basis(st, other, changes, conds, L_bp, block, cut_block, cut_one, p['mask'], shares, w, finest,
                         has_pairs)
        facts_more = dict(window_bp_side_by_side=widths, correlation_length_bp=round(float(L_bp), 1))
    elif p['reference'] or p['condition']:
        raise ValueError('give both reference= and condition=, or neither (each map read on its own)')
    paths = {}
    for name, f in tables.items():
        path = out / f'{name}.tsv'
        f.to_csv(path, sep='\t', index=False, float_format='%.10g')
        paths[name] = path
    facts = dict(bin_size=res, window_bp=w, background_bp=int(p['background_bp']), mask=p['mask'], chroms=chroms,
                 anchors=list(anchors.name), weight=weight or 'NONE', seconds=timer.seconds(),
                 tool=f'cooltools {cooltools.__version__} expected_trans, cooler matrix fetch', **facts_more)
    if on_data:
        facts['on_these_data'] = on_data
    write_result(job, tables=paths, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
