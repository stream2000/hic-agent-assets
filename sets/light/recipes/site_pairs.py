"""site_pair_contacts: contacts between pairs of 1D sites (within one set, or between two sets) on several maps, over
coolpup.py's shifted controls.

Inputs: maps [{label, path, group}] (cooler URIs at one resolution); sites (BED / narrowPeak / headed table);
partners (optional second site set); domains (optional interval table, for domain_relation); genome (optional
assembly FASTA, to read the sites' motif strands).
Params: chroms, weight, min_distance, max_distance, flank, center_window, shift_controls, min_shift, max_shift,
shift_seed, top_n, rank_column, strand_column, motif, p_threshold, motif_flank_bins, motif_class, domain_relation.

Steps (old site_pairs + measure_features loop mode, golden reference ref_site_pairs.py; the pileup primitives are the
loop family's, _loops.py):
1. sites: optionally the top_n by rank_column (before the chromosome restriction), spelled as the maps spell them, on
   the analysed chromosomes, identical intervals once; with strand_column each site keeps its motif strand, with
   genome each site gets the strand of its motif sites (_sites.motif_strands: FIMO 5.5.1 port, unanimous, as the
   old library oriented site pairs through loop-anchor-motifs);
2. pairs (_sites): every two sites on a chromosome with midpoints min_distance..max_distance apart (closed; coolpup.py
   pairwise mode), or one site of each set with partners; then the motif_class and domain_relation selections;
3. every pair piled up on every map: cooltools.pileup of the balanced O/E (+-flank; the expected per chromosome,
   unsmoothed balanced.avg, masked below the weight's ignore_diags); a pair counts where its center_window^2 centre is
   finite in every map (equal weight per pair): center_oe;
4. shifted controls (coolpup.py 1.1.0): each pair copied shift_controls times, both ends moved by one random distance
   in [min_shift, max_shift) with one random sign (the old operator's draws, one generator over all pairs); a copy
   counts where its centre is finite in every map; center_oe_shifted_control and center_oe_over_shifted_control;
5. the headline, coolpup.py's own enrichment over shifted control: per map the balanced observed centre pixels pooled
   over the pairs (each pixel over the pairs where it is finite in this map) over the same pooled over the copies,
   pixel by pixel, then the mean of the centre pixels (pooled_observed_over_shifted_control; close pairs weigh more);
6. the aggregate window per map: the mean O/E over the pairs of step 3, each pixel over the pairs where it is finite in
   this map.
The work runs per map and chromosome (spawn pool): one expected and one chromosome read per
2 GB of windows, the pair windows kept on disk for step 6; memory follows the largest chromosome.

Outputs: summary.tsv (one row per map), values.tsv (per pair and map), pairs.tsv (the pairs), pileup.tsv (aggregate)."""
from multiprocessing import get_context
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _domains import domains_in_view, read_domains, spell
from _hic import Timer, name_map, read_job, write_result
from _loops import (BEDPE, aliased, check_window, chroms_of, cis_expected, expected_stack, feature_ids, oe_stack,
                    same_bins, shifted_controls, view_of, weight_mask)
from _sites import CLASSES, cross_pairs_of, domain_relation, in_class, motif_class, motif_strands, pairs_of
from stripes import column_of, read_sites

MOTIFS = Path(__file__).resolve().parent / 'motifs'     # JASPAR matrices of the asset set (MA0139.1 = CTCF)
# cooltools.pileup reads the whole view region (here a chromosome) as one sparse matrix per call and cuts the windows
# from it, so a call per chunk re-reads the chromosome. One call takes as many windows as BUDGET bytes of stack hold;
# the pair windows of a map and chromosome are kept on disk (STORE bytes at most) for the aggregate instead of a second
# read; above that the aggregate reads the chromosome again with the expected of the first pass.
BUDGET = 2 * 1024 ** 3
STORE = 4 * 1024 ** 3


def load_sites(path, clr, chroms, p, what):
    raw = read_sites(path)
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


def _phase_a(task):
    """One map, one chromosome, one expected and one chromosome read per BUDGET of windows: the pairs' centre O/E, the
    copies' centre (all finite, sum), the pooled observed centre sums of pairs and copies, and the pair windows kept
    on disk for the aggregate when they fit STORE."""
    uri, chrom, pairs, controls, p, store = task
    clr, view, expected, view_a, expected_a, mask, source = _setup(uri, chrom, p)
    size, flank, cw = clr.binsize, p['flank'], p['center_window']
    width = 2 * (flank // size) + 1
    c = slice(width // 2 - cw // 2, width // 2 + cw // 2 + 1)
    pooled = {k: [np.zeros((cw, cw)), np.zeros((cw, cw), dtype=np.int64)] for k in ('pairs', 'controls')}

    def pool(kind, frame, centres):
        obs = centres * expected_stack(frame, expected, view, size, cw, 'balanced.avg')
        pooled[kind][0] += np.nansum(obs, axis=0)
        pooled[kind][1] += np.isfinite(obs).sum(axis=0)

    n = len(pairs)
    keep_windows = n > 0 and n * width * width * 8 <= STORE
    saved = (np.lib.format.open_memmap(store, mode='w+', dtype=np.float64, shape=(n, width, width))
             if keep_windows else None)
    centres = np.full((n, cw, cw), np.nan)
    complete = np.zeros(len(controls), bool)
    total = np.zeros(len(controls))
    both = pd.concat([pairs[BEDPE], controls[BEDPE]], ignore_index=True)
    for s, part in _chunks(both, width):
        stack = oe_stack(clr, part, view_a, expected_a, flank, mask, p['weight'], 'balanced.avg')
        idx = np.arange(s, s + len(part))
        is_pair = idx < n
        if is_pair.any():
            rows = idx[is_pair]
            cen = stack[is_pair][:, c, c]
            centres[rows] = cen
            pool('pairs', part.iloc[np.flatnonzero(is_pair)], cen)
            if saved is not None:
                saved[rows] = stack[is_pair]
        if (~is_pair).any():
            rows = idx[~is_pair] - n
            cen = stack[~is_pair][:, c, c]
            ok = np.isfinite(cen).all(axis=(1, 2))
            complete[rows] = ok
            total[rows] = np.where(ok, np.nan_to_num(cen).sum(axis=(1, 2)), 0.0)
            pool('controls', part.iloc[np.flatnonzero(~is_pair)], cen)
    if saved is not None:
        saved.flush()
        del saved
    return dict(centres=centres, complete=complete, total=total, pooled=pooled, mask_source=source,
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


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    maps = job['inputs']['maps']
    size = same_bins(maps)
    clr = cooler.Cooler(maps[0]['path'])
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
        raise ValueError('motif_class needs the motif strand of each site: give genome= (the assembly FASTA with its '
                         '.fai) to scan the sites for the motif, or strand_column=')
    if p['domain_relation'] not in ('any', 'within', 'across'):
        raise ValueError(f'domain_relation is any, within or across, got {p["domain_relation"]!r}')
    sites, n_input, renamed = load_sites(job['inputs']['sites'], clr, chroms, p, 'site set')
    partners_path = job['inputs'].get('partners')
    if partners_path:
        partners, n_partner_input, _ = load_sites(partners_path, clr, chroms, p, 'partner site set')
    notes, facts = [], {}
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
        table, kind, _ = read_domains(domains_path, chroms)
        table, _ = spell(table, clr.chromnames)
        whole = pd.DataFrame({'chrom': chroms, 'start': 0, 'end': [int(clr.chromsizes[c]) for c in chroms],
                              'name': chroms})
        dom, _ = domains_in_view(table[table.chrom.isin(chroms)], kind, whole)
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
        controls, owner = pd.DataFrame(columns=BEDPE), np.zeros(0, dtype=int)
    q = dict(weight=p['weight'], flank=flank, center_window=cw)
    pair_rows = {ch: np.flatnonzero(pairs.chrom1.to_numpy() == ch) for ch in pd.unique(pairs.chrom1)}
    ctrl_rows = {ch: np.flatnonzero(controls.chrom1.to_numpy() == ch) for ch in pair_rows}
    tmp = Path(job.get('tmp', out / 'tmp'))
    tmp.mkdir(parents=True, exist_ok=True)
    tasks = [(m['path'], ch, pairs.iloc[pair_rows[ch]][BEDPE].reset_index(drop=True),
              controls.iloc[ctrl_rows[ch]][BEDPE].reset_index(drop=True), q, str(tmp / f'windows-{i}-{j}.npy'))
             for i, m in enumerate(maps) for j, ch in enumerate(pair_rows)]
    nproc = int(job.get('nproc', 1))
    parts = run_pool(_phase_a, tasks, nproc)
    M, n, nc = len(maps), len(pairs), len(controls)
    C = np.full((M, n, cw, cw), np.nan)
    comp = np.zeros((M, nc), bool)
    tot = np.zeros((M, nc))
    pooled = {k: [np.zeros((M, cw, cw)), np.zeros((M, cw, cw), dtype=np.int64)] for k in ('pairs', 'controls')}
    k = 0
    for i in range(M):
        for ch in pair_rows:
            r = parts[k]
            k += 1
            C[i, pair_rows[ch]] = r['centres']
            comp[i, ctrl_rows[ch]] = r['complete']
            tot[i, ctrl_rows[ch]] = r['total']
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
        row = dict(sample=m['label'], condition=m.get('group'), n_pairs=int(n), n_eligible=int(keep.sum()),
                   center_oe=float(np.nansum(np.where(keep, C[i].sum(axis=(1, 2)), 0)) / valid) if valid else np.nan)
        if n_shifts:
            control = float(ctrl_sum[i].sum() / ctrl_valid.sum()) if ctrl_valid.sum() else np.nan
            with np.errstate(invalid='ignore', divide='ignore'):
                ratio = ((pooled['pairs'][0][i] / pooled['pairs'][1][i])
                         / (pooled['controls'][0][i] / pooled['controls'][1][i]))
            row = dict(sample=row['sample'], condition=row['condition'],
                       pooled_observed_over_shifted_control=float(np.nanmean(ratio)) if np.isfinite(ratio).any() else np.nan,
                       **{k_: v for k_, v in row.items() if k_ not in ('sample', 'condition')},
                       center_oe_shifted_control=control,
                       center_oe_over_shifted_control=row['center_oe'] / control if control else np.nan,
                       n_control_windows=int(nc), n_control_eligible=int(ckeep.sum()),
                       n_pooled_pixels=int(pooled['pairs'][1][i].sum()))
        rows.append(row)
        v = pairs[['feature_id'] + BEDPE + ['distance_bp']].copy()
        v['sample'], v['condition'] = m['label'], m.get('group')
        v['center_oe'] = centre[i]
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
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    pd.concat(values, ignore_index=True).to_csv(out / 'values.tsv', sep='\t', index=False, float_format='%.17g')
    extra = [c_ for c_ in ('strand1', 'strand2', 'motif_class', 'domain_relation') if c_ in pairs.columns]
    pairs[['feature_id'] + BEDPE + ['distance_bp'] + extra].to_csv(out / 'pairs.tsv', sep='\t', index=False)
    pd.concat(cells, ignore_index=True).to_csv(out / 'pileup.tsv', sep='\t', index=False, float_format='%.17g')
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
                  'common_support': 'center_oe: a pair counts where its centre is finite in every map, equal weight; '
                                    'pooled headline and aggregate window: each map\'s finite pixels',
                  'chromosome_names': renamed or 'as given', 'seconds': timer.seconds()})
    write_result(job, tables={'summary': out / 'summary.tsv', 'values': out / 'values.tsv', 'pairs': out / 'pairs.tsv',
                              'pileup': out / 'pileup.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
