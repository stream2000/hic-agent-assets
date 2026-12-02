"""site_pair_contacts: contacts between pairs of 1D sites (within one set, or between two sets) on several maps, over
coolpup.py's shifted controls.

Inputs: maps [{label, path, group}] (cooler URIs at one resolution); sites (BED / narrowPeak / headed table) or
site_sets (named site tables, combined by site_sets_combine: shared or any, or each read on its own side by side); partners (optional second site set);
domains (optional interval table, for domain_relation and by_relation); genome (optional assembly .2bit, or FASTA with
its .fai, to read the sites' motif strands).
Params: chroms, weight, min_distance, max_distance, flank, center_window, shift_controls, min_shift, max_shift,
shift_seed, top_n, rank_column, strand_column, motif, p_threshold, motif_flank_bins, motif_class, domain_relation,
min_sites_per_bin, distance_classes, site_sets_combine, neighbour_ranks.

The first screen gives the share of the bins holding a site at the map's bin size. min_sites_per_bin = k > 1 keeps the
bins holding k or more site midpoints, each as one site (the bin's interval, a strand only when its sites agree), as
site clusters (de Wit et al. 2013 piled up contacts between clusters of pluripotency factor sites).

Steps (the pileup primitives are the loop family's, _loops.py):
1. sites: optionally the top_n by rank_column (before the chromosome restriction), spelled as the maps spell them, on
   the analysed chromosomes, identical intervals once; with strand_column each site keeps its motif strand, with
   genome each site gets the strand of its motif sites (_sites.motif_strands: FIMO 5.5.1 port, unanimous, as
   anchor_motif_orientation orients anchors);
2. pairs (_sites): every two sites on a chromosome with midpoints min_distance..max_distance apart (closed; coolpup.py
   pairwise mode), or one site of each set with partners; then the motif_class and domain_relation selections;
3. every pair piled up on every map: cooltools.pileup of the balanced O/E (+-flank; the expected per chromosome,
   unsmoothed balanced.avg, masked below the weight's ignore_diags); a pair counts where its center_window^2 centre is
   finite in every map: center_oe = summed balanced observed over summed expected at those centre pixels (the
   aggregate, as Juicer APA and loop_strength), center_oe_median the median per-pair O/E;
4. shifted controls (coolpup.py 1.1.0): each pair copied shift_controls times, both ends moved by one random distance
   in [min_shift, max_shift) with one random sign; a copy
   counts where its centre is finite in every map; center_oe_shifted_control and center_oe_over_shifted_control;
5. the headline, coolpup.py's own enrichment over shifted control: per map the balanced observed centre pixels pooled
   over the pairs (each pixel over the pairs where it is finite in this map) over the same pooled over the copies,
   pixel by pixel, then the mean of the centre pixels (pooled_observed_over_shifted_control; close pairs weigh more);
6. the aggregate window per map: the mean O/E over the pairs of step 3, each pixel over the pairs where it is finite in
   this map;
7. scaled_contacts: the balanced observed at the eligible pairs' centre pixels, per pixel, with every map scaled to
   100 million balanced cis contacts on the analysed chromosomes (loop_anchor_pair_contacts, van Ruiten et al. 2022);
8. distance classes: center_oe, center_oe_over_shifted_control (copies by their pair's class) and scaled_contacts over
   the eligible pairs of each of distance_classes classes of midpoint separation, equal on a log scale from
   min_distance to max_distance, and over all of them; with domains and domain_relation any, the same within and
   across domains (by_relation); with neighbour_ranks k, the same per neighbour rank 1..k and past k (by_rank); each
   with chromosome-block intervals of center_oe and of its over-control ratio (_stats.block_interval).
The work runs per map and chromosome (spawn pool): one expected and one chromosome read per
2 GB of windows, the pair windows kept on disk for step 6; memory follows the largest chromosome.

Outputs: summary.tsv (one row per map), values.tsv (per pair and map), pairs.tsv (the pairs), pileup.tsv (aggregate),
by_distance.tsv, by_relation.tsv, by_rank.tsv (center_oe, its over-control ratio and scaled_contacts per distance
class, domain relation or neighbour rank, and over every pair). With site_sets_combine each: those tables of the first
set, every other set's in sets/<name>/, by_site_set.tsv (every set's summary rows) and with neighbour_ranks
by_site_set_rank.tsv (every set's by_rank rows); the first line of the Result sets the sets side by side."""
from multiprocessing import get_context
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _domains import domains_in_view, read_domains, spell
from _hic import Timer, name_map, read_job, write_result
from _loops import (BEDPE, aliased, balanced_cis_total, check_window, chroms_of, cis_expected, expected_stack,
                    feature_ids, oe_stack, same_bins, shifted_controls, view_of, weight_mask)
from _sites import (CLASSES, boundary_domains, cross_pairs_of, domain_relation, in_class, motif_class, motif_strands,
                    pairs_of)
from _stats import block_interval
from stripes import column_of, read_sites

MOTIFS = Path(__file__).resolve().parent / 'motifs'     # JASPAR matrices of the asset set (MA0139.1 = CTCF)
# cooltools expected_cis walks the whole pixel table of the map whatever the view (diagsum_symm partitions all pixels
# and keeps those of the view's regions), so the expected is computed once per map over every chromosome of the call
# and each chromosome's rows go to its task; per region the chunk sums and their order are those of a one-chromosome
# call, so the values are the same. cooltools.pileup reads the whole view region (here a chromosome) as one sparse
# matrix per call and cuts the windows from it (seconds), so a call per chunk re-reads the chromosome. One call takes as many windows as BUDGET bytes of stack hold;
# the pair windows of a map and chromosome are kept on disk (STORE bytes at most) for the aggregate instead of a second
# read; above that the aggregate reads the chromosome again with the expected of the first pass.
BUDGET = 2 * 1024 ** 3
STORE = 4 * 1024 ** 3
SCALED_TOTAL = 1e8      # scaled_contacts: every map scaled to 100 million balanced cis contacts (as loop_anchor_pair_contacts)


def combined_sites(spec, how):
    """(sites, facts) from named site sets {name: BED}: shared = the sites present in every set (a site kept when a site
    of every other set overlaps it by half of either one's length, the ENCODE naive overlap of _motifs.reproducible,
    the kept sites merged), any = the sites of every set merged (overlapping and book-ended ones joined)."""
    from _motifs import merge_intervals, read_peaks, reproducible
    if not isinstance(spec, dict) or not spec:
        raise ValueError('site_sets: give named files {name: path} (e.g. one peak set per condition)')
    frames = {str(k): read_peaks(v) for k, v in spec.items()}
    if how not in ('shared', 'any'):
        raise ValueError(f'site_sets_combine is shared or any, got {how!r}')
    if len(frames) == 1:
        merged = merge_intervals(next(iter(frames.values())))
    elif how == 'shared':
        merged = reproducible(list(frames.values()), 0.5)
    else:
        merged = merge_intervals(pd.concat(list(frames.values()), ignore_index=True))
    return merged, {'sets': {k: int(len(v)) for k, v in frames.items()}, 'combine': how, 'n_sites': int(len(merged))}


def load_sites(path, clr, chroms, p, what, raw=None):
    raw = read_sites(path) if raw is None else raw
    n_input = len(raw)
    top_n, rank = p.get('top_n'), column_of(raw.columns, p.get('rank_column'))
    if (top_n is None) != (rank is None):
        raise ValueError('give top_n and rank_column together')
    if top_n is not None:
        score = pd.to_numeric(raw[rank], errors='coerce')
        if not np.isfinite(score).all():
            raise ValueError(f'rank_column {rank!r} must contain finite numbers')
        raw = (raw.assign(_rank=score).sort_values(['_rank', 'chrom', 'start', 'end'],
                                                   ascending=[False, True, True, True], kind='stable').head(int(top_n)))
    sites = raw[['chrom', 'start', 'end']].copy()
    strand = column_of(raw.columns, p.get('strand_column'))
    if strand is not None:
        sites['strand'] = raw[strand].astype(str).to_numpy()
    mapping = name_map(sites.chrom.astype(str).unique(), clr.chromnames)
    sites['chrom'] = sites.chrom.astype(str).map(mapping)
    sites = sites.dropna(subset=['chrom'])
    sites = sites.loc[sites.chrom.isin(chroms)].drop_duplicates(['chrom', 'start', 'end']).reset_index(drop=True)
    if n_input and not len(sites):
        raise ValueError(f'the {what} has {n_input} sites and none on the analysed chromosomes {chroms[:10]}')
    return sites, n_input, {k: v for k, v in mapping.items() if k != v}


def site_bins(sites, size):
    """(chrom, bin) of every site midpoint and the number of sites in each such bin."""
    mid = (sites.start.to_numpy(np.int64) + sites.end.to_numpy(np.int64)) // 2
    key = pd.DataFrame({'chrom': sites.chrom.to_numpy(), 'bin': mid // size})
    return key, key.value_counts().rename('n_sites').reset_index()


def density_line(what, sites, clr, chroms):
    """The share of the analysed chromosomes' bins that hold a site midpoint (first screen)."""
    size = clr.binsize
    n_bins = int(sum(-(-int(clr.chromsizes[c]) // size) for c in chroms))
    _, counts = site_bins(sites, size)
    held = len(counts)
    return held, n_bins, (f'{what}: {len(sites):,} sites hold {held:,} of {n_bins:,} bins ({held / n_bins:.1%}) at '
                          f'{size:,} bp; the sites per occupied bin run from 1 to {int(counts.n_sites.max()) if held else 0} '
                          f'(median {float(counts.n_sites.median()) if held else 0:g}).')


def cluster_sites(sites, size, k):
    """With k > 1: one site per bin holding at least k site midpoints (the bin's interval); a strand only when every
    site in the bin has the same one."""
    key, counts = site_bins(sites, size)
    keep = counts[counts.n_sites >= k]
    out = pd.DataFrame({'chrom': keep.chrom.to_numpy(), 'start': (keep.bin * size).to_numpy(np.int64),
                        'end': ((keep.bin + 1) * size).to_numpy(np.int64), 'n_sites_in_bin': keep.n_sites.to_numpy()})
    if 'strand' in sites.columns:
        st = pd.DataFrame({'chrom': key.chrom, 'bin': key.bin, 'strand': sites.strand.to_numpy()}).groupby(['chrom', 'bin'])
        one = st.strand.agg(lambda x: x.iloc[0] if x.nunique() == 1 else '').rename('strand').reset_index()
        out = out.merge(one.assign(start=one.bin * size)[['chrom', 'start', 'strand']], on=['chrom', 'start'], how='left')
    return out.sort_values(['chrom', 'start']).reset_index(drop=True)


def _chunks(frame, width):
    step = max(1, BUDGET // (width * width * 8))
    for s in range(0, len(frame), step):
        yield s, frame.iloc[s:s + step]


def _setup(uri, chrom, p, expected=None):
    clr = cooler.Cooler(uri)
    view = view_of(clr, [chrom])
    if expected is None:
        expected = cis_expected(clr, view, p['weight'])
    view_a, expected_a = aliased(view, expected)
    mask, source = weight_mask(clr, p['weight'], None)
    return clr, view, expected, view_a, expected_a, mask, source


def _map_total(task):
    """One map's balanced cis contacts on the analysed chromosomes (the scaled reading's denominator)."""
    uri, chroms, weight = task
    return balanced_cis_total(cooler.Cooler(uri), chroms, weight)


def _map_expected(task):
    """One map's cis expected over the chromosomes of the call (one pass over its pixels)."""
    uri, chroms, weight = task
    clr = cooler.Cooler(uri)
    return cis_expected(clr, view_of(clr, chroms), weight)


def _phase_a(task):
    """One map, one chromosome, one expected and one chromosome read per BUDGET of windows: the pairs' centre O/E, the
    copies' centre (all finite, sum), the pooled observed centre sums of pairs and copies, and the pair windows kept
    on disk for the aggregate when they fit STORE."""
    uri, chrom, pairs, controls, p, store, expected = task
    clr, view, expected, view_a, expected_a, mask, source = _setup(uri, chrom, p, expected)
    size, flank, cw = clr.binsize, p['flank'], p['center_window']
    width = 2 * (flank // size) + 1
    c = slice(width // 2 - cw // 2, width // 2 + cw // 2 + 1)
    pooled = {k: [np.zeros((cw, cw)), np.zeros((cw, cw), dtype=np.int64)] for k in ('pairs', 'controls')}

    def pool(kind, frame, centres):
        ex = expected_stack(frame, expected, view, size, cw, 'balanced.avg')
        obs = centres * ex
        pooled[kind][0] += np.nansum(obs, axis=0)
        pooled[kind][1] += np.isfinite(obs).sum(axis=0)
        fin = np.isfinite(obs)
        return np.where(fin, obs, 0).sum(axis=(1, 2)), np.where(fin, ex, 0).sum(axis=(1, 2))

    n = len(pairs)
    keep_windows = n > 0 and n * width * width * 8 <= STORE
    saved = (np.lib.format.open_memmap(store, mode='w+', dtype=np.float64, shape=(n, width, width))
             if keep_windows else None)
    centres = np.full((n, cw, cw), np.nan)
    centre_obs, centre_exp = np.zeros(n), np.zeros(n)
    complete = np.zeros(len(controls), bool)
    total = np.zeros(len(controls))
    ctrl_obs, ctrl_exp = np.zeros(len(controls)), np.zeros(len(controls))
    both = pd.concat([pairs[BEDPE], controls[BEDPE]], ignore_index=True)
    for s, part in _chunks(both, width):
        stack = oe_stack(clr, part, view_a, expected_a, flank, mask, p['weight'], 'balanced.avg')
        idx = np.arange(s, s + len(part))
        is_pair = idx < n
        if is_pair.any():
            rows = idx[is_pair]
            cen = stack[is_pair][:, c, c]
            centres[rows] = cen
            centre_obs[rows], centre_exp[rows] = pool('pairs', part.iloc[np.flatnonzero(is_pair)], cen)
            if saved is not None:
                saved[rows] = stack[is_pair]
        if (~is_pair).any():
            rows = idx[~is_pair] - n
            cen = stack[~is_pair][:, c, c]
            ok = np.isfinite(cen).all(axis=(1, 2))
            complete[rows] = ok
            total[rows] = np.where(ok, np.nan_to_num(cen).sum(axis=(1, 2)), 0.0)
            o, e = pool('controls', part.iloc[np.flatnonzero(~is_pair)], cen)
            ctrl_obs[rows], ctrl_exp[rows] = np.where(ok, o, 0.0), np.where(ok, e, 0.0)
    if saved is not None:
        saved.flush()
        del saved
    return dict(centres=centres, centre_obs=centre_obs, centre_exp=centre_exp, complete=complete, total=total,
                ctrl_obs=ctrl_obs, ctrl_exp=ctrl_exp, pooled=pooled, mask_source=source,
                stored=str(store) if keep_windows else None, expected=None if keep_windows else expected)


def _phase_b(task):
    """One map, one chromosome: the aggregate O/E window summed over the kept pairs (pixels finite in this map), from
    the windows of the first pass, or by reading the chromosome again with its expected."""
    i, stored, rows, uri, chrom, pairs, p, expected = task
    if stored:
        stack = np.load(stored, mmap_mode='r')
        width = stack.shape[1]
        sums, counts = np.zeros((width, width)), np.zeros((width, width), dtype=np.int64)
        for s in range(0, len(rows), CHUNK_ROWS):
            part = np.asarray(stack[rows[s:s + CHUNK_ROWS]])
            sums += np.nansum(part, axis=0)
            counts += np.isfinite(part).sum(axis=0)
        return i, sums, counts
    clr, view, expected, view_a, expected_a, mask, source = _setup(uri, chrom, p, expected)
    width = 2 * (p['flank'] // clr.binsize) + 1
    sums, counts = np.zeros((width, width)), np.zeros((width, width), dtype=np.int64)
    for _, part in _chunks(pairs, width):
        stack = oe_stack(clr, part, view_a, expected_a, p['flank'], mask, p['weight'], 'balanced.avg')
        sums += np.nansum(stack, axis=0)
        counts += np.isfinite(stack).sum(axis=0)
    return i, sums, counts


CHUNK_ROWS = 20000     # stored pair windows summed per step (memory only)


def run_pool(fn, tasks, nproc):
    workers = max(1, min(int(nproc), len(tasks)))
    if workers == 1:
        return [fn(t) for t in tasks]
    with get_context('spawn').Pool(workers) as pool:
        return pool.map(fn, tasks)


def group_reader(pairs, keep, owner, ckeep, c_obs, c_exp, k_obs, k_exp, totals, cw, controls):
    """A function (column, [(label, selection over the pairs, extra fields)], maps) -> one row per map and label: the
    summary's center_oe, center_oe_over_shifted_control and scaled_contacts over the eligible pairs selected (the
    copies by their pair), with chromosome-block intervals of the first two (_stats.block_interval over the
    chromosomes' summed observed and expected; the selection of every pair reproduces the summary)."""
    chrom, names = pd.factorize(pairs.chrom1)
    nb = len(names)
    cchrom = chrom[owner] if len(owner) else np.zeros(0, dtype=int)
    by = lambda codes, w: np.bincount(codes, weights=w, minlength=nb)
    nan = float('nan')

    def one(i, sel):
        s = keep & sel
        o, e = c_obs[i][s], c_exp[i][s]
        es = float(e.sum())
        oe = float(o.sum() / es) if s.any() and es > 0 else nan
        S = [by(chrom[s], o), by(chrom[s], e)]
        iv = block_interval(np.column_stack(S), lambda t: t[:, 0] / t[:, 1])
        row = dict(n_pairs=int(s.sum()), center_oe=oe, center_oe_block_low=iv['low'], center_oe_block_high=iv['high'])
        if controls:
            cs = ckeep & sel[owner]
            ko, ke = k_obs[i][cs], k_exp[i][cs]
            ce = float(ke.sum())
            ctrl = float(ko.sum() / ce) if ce > 0 else nan
            jv = block_interval(np.column_stack(S + [by(cchrom[cs], ko), by(cchrom[cs], ke)]),
                                lambda t: (t[:, 0] / t[:, 1]) / (t[:, 2] / t[:, 3]))
            row.update(center_oe_over_shifted_control=oe / ctrl if ctrl else nan,
                       center_oe_over_shifted_control_block_low=jv['low'],
                       center_oe_over_shifted_control_block_high=jv['high'])
        row.update(scaled_contacts=float(o.sum() / (s.sum() * cw * cw) * SCALED_TOTAL / totals[i])
                   if s.any() and totals[i] > 0 else nan, n_blocks=iv['n_blocks'])
        return row

    def table(column, labels, maps):
        return pd.DataFrame([{column: label, 'sample': m['label'], 'condition': m.get('group') or '', **extra,
                              **one(i, sel)} for label, sel, extra in labels for i, m in enumerate(maps)])
    return table


def condition_order(by, column, what, always=False):
    """The sentence for the Result's main section: whether the conditions' mean center_oe (mean over their maps) is in
    the same order at every value of `column` as over all pairs (the first label), naming the values where it is not.
    None with fewer than two conditions, and (unless `always`) when the order holds."""
    conds = list(dict.fromkeys(by.condition[by.condition.astype(str) != '']))
    if len(conds) < 2:
        return None
    means = by[by.condition.astype(str) != ''].groupby([column, 'condition'], sort=False).center_oe.mean()
    labels = list(dict.fromkeys(by[column]))
    base = labels[0]
    order = lambda r: [c for c in sorted(conds, key=lambda c: means.get((r, c), np.nan)) if np.isfinite(means.get((r, c), np.nan))]
    text = lambda r: f'{r} ' + ', '.join(f'{c} {means[(r, c)]:.3f}' for c in conds if np.isfinite(means.get((r, c), np.nan)))
    other = [r for r in labels[1:] if order(r) and order(r) != order(base)]
    if not other:
        return (f'the conditions\' mean center_oe is in the same order in every {what} as over all pairs.'
                if always else None)
    return (f'the conditions\' mean center_oe (mean over their maps, no spread here) is in another order at '
            f'{", ".join(other)} than over all pairs: {text(base)}; ' + '; '.join(text(r) for r in other)
            + f'. A pooled change does not hold at every {what}: say which one each claim reads (hic compare gives '
            'each one\'s effect with its spread).')


def reach_of(rows, k, col):
    """The neighbour ranks from 1 up whose chromosome-block interval of `col` lies wholly above 1 (0 = not rank 1)."""
    low = dict(zip(rows.neighbour_rank.astype(str), rows[f'{col}_block_low']))
    reach = 0
    for r in range(1, k + 1):
        lo = low.get(str(r))
        if lo is None or not np.isfinite(lo) or lo <= 1:
            break
        reach = r
    return reach


def reach_text(reach):
    return f'1-{reach}' if reach > 1 else '1' if reach else 'none'


def rank_reach(by_k, k, controls):
    """The sentence for the Result's main section: per map, the neighbour ranks from 1 up whose chromosome-block
    interval of the over-control ratio (center_oe without controls) lies wholly above 1, and the first rank whose
    interval reaches 1."""
    col = 'center_oe_over_shifted_control' if controls else 'center_oe'
    parts = []
    for sample, rows in by_k[by_k.neighbour_rank.astype(str) != 'all'].groupby('sample', sort=False):
        reach = reach_of(rows, k, col)
        parts.append(f'{sample} {reach_text(reach)}' + ('' if reach == k else f' (rank {reach + 1} reaches 1)'))
    return (f'{col} lies above 1 by its chromosome-block interval at neighbour ranks {"; ".join(parts)}'
            + '. A rank whose interval reaches 1 is not shown to be at the background: one rank at a time is a '
            'stricter reading than ranks pooled, and the reach moves with the site set (sites called from a signal track: '
            'read track_peaks\' sites at the cutoffs its line names, every set in one call with site_sets and '
            'site_sets_combine each); say which reading and which set each claim uses.')


SETS_ASK = ('Give the {what} at every set in the answer, each set named, not the first set\'s alone: which sites is a '
            'choice the data do not settle (a peak cutoff, a source), and a {what} that moves between the sets is part '
            'of the answer.')


def _order_same(per, n_sets):
    """Whether the maps stand in one order (ties kept) at every set; None with one map."""
    if len(per) < 2:
        return None
    ties = lambda j: [tuple(sorted(m for m in per if per[m][j] == v)) for v in sorted({per[m][j] for m in per})]
    return all(ties(j) == ties(0) for j in range(n_sets))


def sets_reach(by, names, k, controls):
    """The Result's first line with site_sets_combine each and neighbour_ranks: each map's reach (rank_reach) at every
    set side by side, whether the maps keep one order of reach at every set, and the answer's requirement."""
    col = 'center_oe_over_shifted_control' if controls else 'center_oe'
    by = by[by.neighbour_rank.astype(str) != 'all']
    per = {s: [reach_of(rows[rows.site_set.astype(str) == n], k, col) for n in names]
           for s, rows in by.groupby('sample', sort=False)}
    parts = '; '.join(f'{s} ' + ' / '.join(reach_text(r) for r in rs) for s, rs in per.items())
    move = max(max(rs) - min(rs) for rs in per.values())
    same = _order_same(per, len(names))
    order = ('' if same is None else '; the maps stand in one order of reach at every set' if same
             else '; the maps\' order of reach is not the same at every set')
    return (f'reach by site set: {col} lies above 1 by its chromosome-block interval at neighbour ranks, set by set '
            f'({" / ".join(names)}; the call\'s tables are of {names[0]}): {parts}{order}'
            + (f'; a reach moves by up to {move} rank{"s" if move > 1 else ""} between the sets' if move else
               '; every map\'s reach is the same at every set')
            + '. ' + SETS_ASK.format(what='reach'))


def sets_reading(by, names, controls):
    """The Result's first line with site_sets_combine each, no neighbour ranks: each map's main reading at every set."""
    col = 'pooled_observed_over_shifted_control' if controls else 'center_oe'
    per = {s: [float(rows.loc[rows.site_set.astype(str) == n, col].iloc[0]) if (rows.site_set.astype(str) == n).any()
               else np.nan for n in names] for s, rows in by.groupby('sample', sort=False)}
    parts = '; '.join(f'{s} ' + ' / '.join(f'{v:.3f}' for v in vs) for s, vs in per.items())
    same = _order_same({s: [round(v, 3) for v in vs] for s, vs in per.items()}, len(names))
    order = ('' if same is None else '; the maps stand in one order at every set' if same
             else '; the maps\' order is not the same at every set')
    return (f'{col} by site set ({" / ".join(names)}; the call\'s tables are of {names[0]}): {parts}{order}. '
            + SETS_ASK.format(what='reading'))


def one_set(ctx, sites, n_input, renamed, d, notes, facts):
    """Read one site set on every map (steps 2-8), writing its tables to d: (tables, facts, notes, said)."""
    job, p, maps, size, clr, chroms = (ctx[k] for k in ('job', 'p', 'maps', 'size', 'clr', 'chroms'))
    flank, cw, min_d, max_d, genome, timer = (ctx[k] for k in ('flank', 'cw', 'min_d', 'max_d', 'genome', 'timer'))
    partners_path = job['inputs'].get('partners')
    if partners_path:
        partners, n_partner_input, _ = load_sites(partners_path, clr, chroms, p, 'partner site set')
    k_min = int(p.get('min_sites_per_bin') or 1)
    sets_read = [('site set', 'sites')] + ([('partner site set', 'partners')] if partners_path else [])
    for what, key in sets_read:
        held, n_bins, line = density_line(what, sites if key == 'sites' else partners, clr, chroms)
        facts[f'{key}_bins_held'] = {'bins': held, 'of': n_bins, 'share': held / n_bins if n_bins else np.nan}
        notes.append(line + (' When the sites hold a large share of the bins, site-site pairs are close to all pairs at '
                             'those distances and their O/E sits near the distance expected; read the over-control '
                             'ratios, or keep the bins with several sites (min_sites_per_bin=k, site clusters).'
                             if k_min == 1 else ''))
    if genome:
        motif_path = MOTIFS / f'{p["motif"]}.meme'
        if not motif_path.is_file():
            raise ValueError(f'motif {p["motif"]!r} has no matrix in the asset set; there are: '
                             f'{sorted(x.stem for x in MOTIFS.glob("*.meme"))}')
        scan = dict(genome=genome, motif_path=motif_path, threshold=float(p['p_threshold']),
                    flank_bins=int(p['motif_flank_bins']))
        sites['strand'], facts['motif_scan'] = motif_strands(sites, **scan)
        if partners_path:
            partners['strand'], facts['motif_scan_partners'] = motif_strands(partners, **scan)
    if k_min > 1:
        for what, key in sets_read:
            before = sites if key == 'sites' else partners
            after = cluster_sites(before, clr.binsize, k_min)
            notes.append(f'{what}: min_sites_per_bin={k_min}: {len(after):,} bins hold {k_min} or more of the '
                         f'{len(before):,} sites; each is one site (its bin), {after.n_sites_in_bin.sum() if len(after) else 0:,} '
                         'sites in them.')
            facts[f'{key}_clusters'] = {'min_sites_per_bin': k_min, 'n_clusters': int(len(after))}
            if not len(after):
                raise ValueError(f'{what}: no bin holds {k_min} or more sites at {clr.binsize} bp; lower min_sites_per_bin')
            if key == 'sites':
                sites = after.drop(columns='n_sites_in_bin')
            else:
                partners = after.drop(columns='n_sites_in_bin')
    if partners_path:
        pairs = cross_pairs_of(sites, partners, min_d, max_d)
    else:
        pairs = pairs_of(sites, min_d, max_d)
    n_all = len(pairs)
    if 'strand1' in pairs.columns:
        pairs['motif_class'] = motif_class(pairs.strand1, pairs.strand2)
        counts = pd.Series(pairs.motif_class).replace('', 'no strand').value_counts().to_dict()
        facts['pairs_by_motif_class'] = {k: int(v) for k, v in counts.items()}
        pairs = pairs.loc[in_class(pairs.motif_class.to_numpy(), p['motif_class'])].reset_index(drop=True)
    domains_path = job['inputs'].get('domains')
    if domains_path:
        table, kind, source = read_domains(domains_path, chroms)
        table, _ = spell(table, clr.chromnames)
        table = table[table.chrom.isin(chroms)]
        if kind == 'boundaries':
            dom = boundary_domains(table, clr.binsize)
            source += ', each domain from one boundary bin through the next (both included)'
        else:
            whole = pd.DataFrame({'chrom': chroms, 'start': 0, 'end': [int(clr.chromsizes[c]) for c in chroms],
                                  'name': chroms})
            dom, _ = domains_in_view(table, kind, whole)
        facts['domains'] = {'kind': kind, 'source': source, 'n_domains': int(len(dom)), 'file': str(domains_path)}
        pairs['domain_relation'] = domain_relation(pairs, dom)
        facts['pairs_by_domain_relation'] = {k: int(v) for k, v in pairs.domain_relation.value_counts().items()}
        if p['domain_relation'] != 'any':
            pairs = pairs.loc[pairs.domain_relation == p['domain_relation']].reset_index(drop=True)
    elif p['domain_relation'] != 'any':
        raise ValueError('domain_relation within or across needs the domains input')
    if not len(pairs):
        raise ValueError(f'no site pair: {len(sites)} sites on {len(chroms)} chromosomes give {n_all} pairs '
                         f'{min_d:,}-{max_d:,} bp apart, none left after motif_class={p["motif_class"]} '
                         f'domain_relation={p["domain_relation"]} (pairs by motif class: '
                         f'{facts.get("pairs_by_motif_class", "no strands")}; by domain relation: '
                         f'{facts.get("pairs_by_domain_relation", "no domains")})')
    pairs['feature_id'] = feature_ids(pairs)
    pairs['distance_bp'] = ((pairs.start2 + pairs.end2) // 2 - (pairs.start1 + pairs.end1) // 2).astype('int64')
    n_shifts = int(p['shift_controls'])
    if n_shifts:
        controls, owner = shifted_controls(pairs, n_shifts, int(p['min_shift']), int(p['max_shift']),
                                           int(p['shift_seed']))
    else:
        controls, owner = pairs.iloc[:0][BEDPE].copy(), np.zeros(0, dtype=int)     # typed: concatenated with the pairs
    q = dict(weight=p['weight'], flank=flank, center_window=cw)
    pair_rows = {ch: np.flatnonzero(pairs.chrom1.to_numpy() == ch) for ch in pd.unique(pairs.chrom1)}
    ctrl_rows = {ch: np.flatnonzero(controls.chrom1.to_numpy() == ch) for ch in pair_rows}
    tmp = Path(job.get('tmp', d / 'tmp'))
    tmp.mkdir(parents=True, exist_ok=True)
    nproc = int(job.get('nproc', 1))
    expected = run_pool(_map_expected, [(m['path'], list(pair_rows), p['weight']) for m in maps], nproc)
    tasks = [(m['path'], ch, pairs.iloc[pair_rows[ch]][BEDPE].reset_index(drop=True),
              controls.iloc[ctrl_rows[ch]][BEDPE].reset_index(drop=True), q, str(tmp / f'windows-{i}-{j}.npy'),
              expected[i].loc[expected[i].region1.astype(str) == ch].reset_index(drop=True))
             for i, m in enumerate(maps) for j, ch in enumerate(pair_rows)]
    parts = run_pool(_phase_a, tasks, nproc)
    totals = run_pool(_map_total, [(m['path'], chroms, p['weight']) for m in maps], nproc)
    M, n, nc = len(maps), len(pairs), len(controls)
    C = np.full((M, n, cw, cw), np.nan)
    comp = np.zeros((M, nc), bool)
    tot = np.zeros((M, nc))
    c_obs, c_exp = np.zeros((M, n)), np.zeros((M, n))
    k_obs, k_exp = np.zeros((M, nc)), np.zeros((M, nc))
    pooled = {k: [np.zeros((M, cw, cw)), np.zeros((M, cw, cw), dtype=np.int64)] for k in ('pairs', 'controls')}
    k = 0
    for i in range(M):
        for ch in pair_rows:
            r = parts[k]
            k += 1
            C[i, pair_rows[ch]] = r['centres']
            c_obs[i, pair_rows[ch]], c_exp[i, pair_rows[ch]] = r['centre_obs'], r['centre_exp']
            comp[i, ctrl_rows[ch]] = r['complete']
            tot[i, ctrl_rows[ch]] = r['total']
            k_obs[i, ctrl_rows[ch]], k_exp[i, ctrl_rows[ch]] = r['ctrl_obs'], r['ctrl_exp']
            for kind in pooled:
                pooled[kind][0][i] += r['pooled'][kind][0]
                pooled[kind][1][i] += r['pooled'][kind][1]
    keep = np.isfinite(C).all(axis=(0, 2, 3))
    with np.errstate(invalid='ignore', divide='ignore'):
        centre = np.where(keep[None, :], C.mean(axis=(2, 3)), np.nan)
    ckeep = comp.all(axis=0) if nc else np.zeros(0, bool)
    ctrl_sum = np.zeros((M, n))
    ctrl_valid = np.zeros(n, dtype=np.int64)
    for i in range(M):
        np.add.at(ctrl_sum[i], owner[ckeep], tot[i, ckeep])
    np.add.at(ctrl_valid, owner[ckeep], cw * cw)
    tasks_b, k = [], 0
    for i, m in enumerate(maps):
        for ch, idx in pair_rows.items():
            r = parts[k]
            k += 1
            local = np.flatnonzero(keep[idx])
            if len(local):
                tasks_b.append((i, r['stored'], local, m['path'], ch,
                                None if r['stored'] else pairs.iloc[idx[local]][BEDPE].reset_index(drop=True), q,
                                r['expected']))
    agg = run_pool(_phase_b, tasks_b, nproc)
    width = 2 * (flank // size) + 1
    sums = np.zeros((M, width, width))
    cnts = np.zeros((M, width, width), dtype=np.int64)
    for i, s_, c_ in agg:
        sums[i] += s_
        cnts[i] += c_
    for r in parts:
        if r['stored']:
            Path(r['stored']).unlink(missing_ok=True)
    rows, values, cells = [], [], []
    valid = int(keep.sum()) * cw * cw
    yy, xx = np.mgrid[-(width // 2):width // 2 + 1, -(width // 2):width // 2 + 1]
    for i, m in enumerate(maps):
        # the aggregate (Juicer APA / coolpup.py --not_ooe, as loop_strength): balanced observed and expected summed over
        # the eligible pairs' centre pixels, then divided; the per-pair median beside it
        e_sum = float(c_exp[i][keep].sum())
        aggregate = float(c_obs[i][keep].sum() / e_sum) if keep.any() and e_sum > 0 else np.nan
        row = dict(sample=m['label'], condition=m.get('group'), n_pairs=int(n), n_eligible=int(keep.sum()),
                   site_bin_share=facts['sites_bins_held']['share'],
                   **({'partner_bin_share': facts['partners_bins_held']['share']} if partners_path else {}),
                   center_oe=aggregate, center_oe_median=float(np.median(centre[i][keep])) if keep.any() else np.nan)
        # the share of the whole map (loop_anchor_pair_contacts' scaled_contacts): the balanced observed at the eligible
        # pairs' centre pixels, per pixel, over the map's balanced cis total, x SCALED_TOTAL
        row.update(scaled_contacts=float(c_obs[i][keep].sum() / valid * SCALED_TOTAL / totals[i])
                   if valid and totals[i] > 0 else np.nan, balanced_cis_total=float(totals[i]))
        if n_shifts:
            ce = float(k_exp[i][ckeep].sum()) if nc else 0.0
            control = float(k_obs[i][ckeep].sum() / ce) if ce > 0 else np.nan
            with np.errstate(invalid='ignore', divide='ignore'):
                ratio = ((pooled['pairs'][0][i] / pooled['pairs'][1][i])
                         / (pooled['controls'][0][i] / pooled['controls'][1][i]))
            row = dict(sample=row['sample'], condition=row['condition'],
                       pooled_observed_over_shifted_control=float(np.nanmean(ratio)) if np.isfinite(ratio).any() else np.nan,
                       **{k_: v for k_, v in row.items() if k_ not in ('sample', 'condition')},
                       center_oe_shifted_control=control,
                       center_oe_over_shifted_control=aggregate / control if control else np.nan,
                       n_control_windows=int(nc), n_control_eligible=int(ckeep.sum()),
                       n_pooled_pixels=int(pooled['pairs'][1][i].sum()))
        rows.append(row)
        v = pairs[['feature_id'] + BEDPE + ['distance_bp']].copy()
        v['sample'], v['condition'] = m['label'], m.get('group')
        v['center_oe'] = centre[i]
        v['center_obs'], v['center_exp'] = np.where(keep, c_obs[i], np.nan), np.where(keep, c_exp[i], np.nan)
        if n_shifts:
            with np.errstate(invalid='ignore', divide='ignore'):
                v['center_oe_shifted_control'] = ctrl_sum[i] / ctrl_valid
            v['n_valid_control'] = ctrl_valid
        values.append(v)
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = sums[i] / cnts[i]
        cells.append(pd.DataFrame(dict(sample=m['label'], offset_x=xx.ravel(), offset_y=yy.ravel(),
                                       value_mean=mean.ravel(), n_valid=cnts[i].ravel())))
    summary = pd.DataFrame(rows)
    summary.to_csv(d / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    tables, said = {}, []
    groups = group_reader(pairs, keep, owner, ckeep, c_obs, c_exp, k_obs, k_exp, totals, cw, n_shifts and nc)
    k_cls = int(p.get('distance_classes') or 0)
    if k_cls > 1 and keep.any():
        # the same aggregates within distance classes, equal on a log scale from min_distance to max_distance
        # (left-closed, the last closed; contacts fall as a power of distance and the pairs grow with it, so equal-count
        # classes would give the nearest class a quarter of the range far past its start), and the whole range as `all`
        dist = np.abs(pairs.distance_bp.to_numpy()).astype(float)
        edges = np.geomspace(max(min_d, 1), max_d, k_cls + 1)
        cls = np.clip(np.searchsorted(edges[1:-1], dist, side='right'), 0, k_cls - 1)
        kb = lambda x: f'{x / 1e3:,.0f}'
        labels = [('all', np.ones(n, bool), dict(low_bp=float(edges[0]), high_bp=float(edges[-1])))] + [
            (f'{kb(edges[c])}-{kb(edges[c + 1])} kb', cls == c, dict(low_bp=float(edges[c]), high_bp=float(edges[c + 1])))
            for c in range(k_cls)]
        by_d = groups('distance_range', labels, maps)
        by_d.to_csv(d / 'by_distance.tsv', sep='\t', index=False, float_format='%.17g')
        if not p.get('neighbour_ranks'):     # with neighbour ranks the rank line answers; the classes stay in by_distance.tsv
            said.append(condition_order(by_d, 'distance_range', 'distance class', always=True))
        tables['by_distance'] = d / 'by_distance.tsv'
        facts['distance_classes'] = {'k': k_cls, 'edges_bp': [float(x) for x in edges],
                                     'classes': 'equal on a log scale from min_distance to max_distance, left-closed '
                                                '(the last closed); all = the whole range (the summary)'}
    if 'domain_relation' in pairs.columns and p['domain_relation'] == 'any' and keep.any():
        # within and across domains in the same call, beside every pair (any = the summary)
        rel = pairs.domain_relation.to_numpy()
        labels = [('any', np.ones(n, bool), {})] + [(r, rel == r, {}) for r in ('within', 'across', 'none')
                                                    if r != 'none' or (rel == r).any()]
        by_r = groups('domain_relation', labels, maps)
        by_r.to_csv(d / 'by_relation.tsv', sep='\t', index=False, float_format='%.17g')
        said.append(condition_order(by_r, 'domain_relation', 'domain relation'))
        tables['by_relation'] = d / 'by_relation.tsv'
    k_rank = int(p.get('neighbour_ranks') or 0)
    if k_rank:
        if partners_path:
            raise ValueError('neighbour_ranks reads pairs of one site set (the k-th next site along the chromosome); '
                             'with partners the pairs have no rank')
        rank = pairs['rank'].to_numpy()
        labels = ([('all', np.ones(n, bool), {})] + [(str(r), rank == r, {}) for r in range(1, k_rank + 1)]
                  + [(f'{k_rank + 1}+', rank > k_rank, {})])
        by_k = groups('neighbour_rank', labels, maps)
        by_k.to_csv(d / 'by_rank.tsv', sep='\t', index=False, float_format='%.17g')
        said.append(rank_reach(by_k, k_rank, bool(n_shifts and nc)))
        tables['by_rank'] = d / 'by_rank.tsv'
        facts['neighbour_ranks'] = {'k': k_rank, 'pairs_by_rank': {str(r): int((rank == r).sum()) for r in range(1, k_rank + 1)},
                                    'rank': 'sites in midpoint order along each chromosome: 1 = adjacent sites, 2 = one '
                                            'site between them; ranks past k pooled; the pairs min_distance to max_distance'}
    if tables:
        facts['group_interval'] = ('chromosome-block percentile interval (_stats.block_interval: 1000 draws, seed 0, '
                                   '95 %, none under 3 chromosomes) of center_oe and of its over-control ratio, the '
                                   'chromosomes holding pairs drawn with replacement')
    said = [x for x in said if x]
    if said:              # printed under the main reading of the Result (facts on_these_data)
        facts['on_these_data'] = said
    pd.concat(values, ignore_index=True).to_csv(d / 'values.tsv', sep='\t', index=False, float_format='%.17g')
    extra = [c_ for c_ in ('rank', 'strand1', 'strand2', 'motif_class', 'domain_relation') if c_ in pairs.columns]
    pairs[['feature_id'] + BEDPE + ['distance_bp'] + extra].to_csv(d / 'pairs.tsv', sep='\t', index=False)
    pd.concat(cells, ignore_index=True).to_csv(d / 'pileup.tsv', sep='\t', index=False, float_format='%.17g')
    if n - keep.sum():
        notes.append(f'{n - int(keep.sum())} of {n} pairs have a centre pixel missing in some map (masked bin, window '
                     'off the chromosome) and are left out of center_oe; the pooled headline keeps each map\'s finite '
                     'pixels')
    if 'strand' in sites.columns and (~sites.strand.isin(['+', '-'])).any():
        notes.append(f'{int((~sites.strand.isin(["+", "-"])).sum())} sites have no motif strand (+/-); their pairs '
                     'have no motif class')
    facts.update({'bin_size': int(size), 'chroms': chroms, 'n_sites_input': n_input, 'n_sites': int(len(sites)),
                  'n_pairs_in_range': int(n_all), 'n_pairs': int(n), 'motif_class': p['motif_class'],
                  'domain_relation': p['domain_relation'], 'second_set': bool(partners_path),
                  'pairing': {'min_distance': min_d, 'max_distance': max_d,
                              'distance': 'site midpoints, closed interval (coolpup.py pairwise mode)'},
                  'shifted_controls': ({'n_shifts': n_shifts, 'min_shift': int(p['min_shift']),
                                        'max_shift': int(p['max_shift']), 'seed': int(p['shift_seed']),
                                        'n_control_windows': int(nc)} if n_shifts else None),
                  'window_bins': int(width), 'center_window': cw,
                  'near_diagonal_mask': sorted({r['mask_source'] for r in parts}),
                  'common_support': 'center_oe: a pair counts where its centre is finite in every map; '
                                    'pooled headline and aggregate window: each map\'s finite pixels',
                  'aggregate': ('center_oe = sum of balanced observed / sum of expected over the centre pixels of the '
                                'eligible pairs (Juicer APA and coolpup.py --not_ooe sum before dividing; as loop_strength); '
                                'center_oe_median = median of the per-pair centre O/E; the shifted control the same over '
                                'the copies finite in every map'),
                  'chromosome_names': renamed or 'as given', 'seconds': timer.seconds()})
    tables = {'summary': d / 'summary.tsv', 'values': d / 'values.tsv', 'pairs': d / 'pairs.tsv',
              'pileup': d / 'pileup.tsv', **tables}
    return tables, facts, notes, said



def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    maps = job['inputs']['maps']
    size = same_bins(maps)
    clr = cooler.Cooler(maps[0]['path'])
    # every map is read with one weight column; name all maps that lack it before any work (a map left out reads its
    # condition on fewer libraries than the others, so the agent decides with the names in hand)
    lacking = [m['label'] for m in maps if p['weight'] not in cooler.Cooler(m['path']).bins().columns]
    if lacking:
        raise ValueError(f'{len(lacking)} of {len(maps)} maps have no weight column {p["weight"]!r}: '
                         f'{", ".join(lacking)}. Read every map with one column (weight=weight, the ICE weights of '
                         'every converted map), or leave these maps out and say that their conditions are read on '
                         'fewer libraries than the others (a change set against the replicate spread of another '
                         'sample set is not the same comparison)')
    chroms = chroms_of(clr, p['chroms'])
    flank, cw = int(p['flank']), int(p['center_window'])
    check_window(flank, size, cw)
    min_d, max_d = int(p['min_distance']), int(p['max_distance'])
    if min_d > max_d:
        raise ValueError('min_distance must not exceed max_distance')
    if p['motif_class'] not in CLASSES:
        raise ValueError(f'motif_class is one of {CLASSES}, got {p["motif_class"]!r}')
    genome = job['inputs'].get('genome')
    if p.get('strand_column') and genome:
        raise ValueError('give strand_column or genome, not both: the strands come from the table or from the scan')
    if p['motif_class'] != 'all' and not (p.get('strand_column') or genome):
        raise ValueError('motif_class needs the motif strand of each site: give genome= (the assembly .2bit, or a FASTA '
                         'with its .fai) to scan the sites for the motif, or strand_column=')
    if p['domain_relation'] not in ('any', 'within', 'across'):
        raise ValueError(f'domain_relation is any, within or across, got {p["domain_relation"]!r}')
    site_sets, sites_path = job['inputs'].get('site_sets'), job['inputs'].get('sites')
    if bool(site_sets) == bool(sites_path):
        raise ValueError('give sites (one site table) or site_sets (named site tables combined by site_sets_combine), '
                         'one of them')
    how = p.get('site_sets_combine') or 'shared'
    ctx = dict(job=job, p=p, maps=maps, size=size, clr=clr, chroms=chroms, flank=flank, cw=cw, min_d=min_d,
               max_d=max_d, genome=genome, timer=timer)
    if site_sets and how == 'each':
        if not isinstance(site_sets, dict) or len(site_sets) < 2:
            raise ValueError('site_sets_combine each reads two or more named site sets {name: path} side by side '
                             '(e.g. the sites of track_peaks at its cutoffs); one set: give sites')
        if job['inputs'].get('partners'):
            raise ValueError('site_sets_combine each reads each set\'s own pairs; with partners give one set as sites')
        names = [str(k) for k in site_sets]
        read, by_set, rank_sets = {}, [], []
        for j, (name, path) in enumerate(site_sets.items()):
            d = out if j == 0 else out / 'sets' / str(name)
            d.mkdir(parents=True, exist_ok=True)
            sites, n_input, renamed = load_sites(path, clr, chroms, p, f'site set {name}')
            read[str(name)] = one_set(ctx, sites, n_input, renamed, d, [], {})
            tables_j = read[str(name)][0]
            summ = pd.read_csv(tables_j['summary'], sep='\t')
            by_set.append(summ.assign(site_set=str(name), n_sites=int(len(sites))))
            if 'by_rank' in tables_j:
                rank_sets.append(pd.read_csv(tables_j['by_rank'], sep='\t').assign(site_set=str(name)))
        tables, facts, notes, _ = read[names[0]]
        lead = lambda frame: frame[['site_set'] + [c for c in frame.columns if c != 'site_set']]
        lead(pd.concat(by_set, ignore_index=True)).to_csv(out / 'by_site_set.tsv', sep='\t', index=False,
                                                          float_format='%.17g')
        tables = {**tables, 'by_site_set': out / 'by_site_set.tsv'}
        if rank_sets:
            lead(pd.concat(rank_sets, ignore_index=True)).to_csv(out / 'by_site_set_rank.tsv', sep='\t', index=False,
                                                                 float_format='%.17g')
            tables['by_site_set_rank'] = out / 'by_site_set_rank.tsv'
        k_rank = int(p.get('neighbour_ranks') or 0)
        controls = bool(int(p['shift_controls']))
        line = (sets_reach(pd.concat(rank_sets, ignore_index=True), names, k_rank, controls) if rank_sets
                else sets_reading(pd.concat(by_set, ignore_index=True), names, controls))
        # the first set's own rank line is in the line of every set
        facts['on_these_data'] = [line] + [x for x in read[names[0]][3] if x and ' at neighbour ranks ' not in x]
        facts['site_sets'] = {'combine': 'each', 'main': names[0],
                              'sets': {k: int(v[1]['n_sites']) for k, v in read.items()},
                              'pairs': {k: int(v[1]['n_pairs']) for k, v in read.items()},
                              'files': f'the first set ({names[0]}) in the tables of the call; every other set\'s '
                                       'tables in sets/<name>/; every set\'s summary in by_site_set.tsv'}
        counts = ', '.join(f'{k} {v:,}' for k, v in facts['site_sets']['sets'].items())
        notes.insert(0, f'site_sets each: {counts} sites, '
                        f'each set read on its own pairs; the tables are of {names[0]} (the first set), the others '
                        'beside it in by_site_set.tsv' + (' and by_site_set_rank.tsv' if rank_sets else ''))
        facts['seconds'] = timer.seconds()
    else:
        if site_sets:
            if p.get('strand_column') or p.get('top_n') is not None:
                raise ValueError('site_sets are combined to their intervals: strand_column and top_n read one site '
                                 'table; give genome= for the motif strands, or site_sets_combine each')
            raw, combined = combined_sites(site_sets, how)
            sites, n_input, renamed = load_sites(None, clr, chroms, p, 'site set', raw=raw)
        else:
            sites, n_input, renamed = load_sites(sites_path, clr, chroms, p, 'site set')
        notes, facts = [], {}
        if site_sets:
            facts['site_sets'] = combined
            notes.append(f'site_sets: {", ".join(f"{k} {v:,}" for k, v in combined["sets"].items())} sites; '
                         f'{combined["combine"]}: {combined["n_sites"]:,} sites'
                         + (' present in every set (half of either site overlapped in each other set)'
                            if combined['combine'] == 'shared' and len(combined['sets']) > 1 else
                            ' of any set, merged' if len(combined['sets']) > 1 else ''))
        tables, facts, notes, _ = one_set(ctx, sites, n_input, renamed, out, notes, facts)
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
