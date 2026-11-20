"""Compartment-transition tracks of one sample, as Rao et al. 2017 (Cell; STAR Methods "Evaluation of genome
compartmentalization") compute them on each chromosome's 25 kb log2(observed/expected) intrachromosomal map:

- edge score of locus j: in column j, the gradient of every pixel (i, j) = mean(map[i, j..j+3]) - mean(map[i, j-4..j-1]);
  edges are stretches of >= 7 pixels of the column with |gradient| > 0.5, extended through adjacent pixels with
  |gradient| >= 0.3; the score counts the column's edge pixels;
- edge-score peaks: the candidate compartment transitions (boundary set J);
- sliding derivative correlation (SDC) of locus i: for every boundary j of J within 15 Mb of i, the gradient
  mean(map[j..j+5, c]) - mean(map[j-6..j-1, c]) of the column c just upstream (i-1) and just downstream (i+1) of i;
  the Spearman correlation of the two gradient vectors; a low SDC is a transition;
- the sample's compartment boundaries: edge-score peaks and SDC valleys merged.

The map is the cooler's balanced matrix over cooltools expected_cis (balanced.avg, the expected operator) or the .hic's
Juicer `dump oe` table (hic_region_matrix). Choices the text leaves open (peak rule, merge distance, empty pixels,
masked diagonals, which columns are "upstream/downstream of i") are parameters or fixed below; each is recorded in the
measure compartment_boundary_sharpness."""
from dataclasses import replace

import cooler
import numpy as np
import pandas as pd
from scipy import ndimage, signal, stats

from hicagent.asset_api import StepOutput
from ._common import data_chroms, identity, one, read_table, with_identity, write_table

BIN = 25_000                 # the 25 kb map of the source; the thresholds below are defined on it
EDGE_HALF = 4                # [i,j:j+3] - [i,j-4:j-1]: four pixels on each side of the column boundary
EDGE_STRONG = 0.5            # |gradient| > 0.5
EDGE_MIN_STRETCH = 7         # stretches of at least 7 pixels
EDGE_WEAK = 0.3              # extended through adjacent pixels with |gradient| >= 0.3
SDC_HALF = 6                 # mean([j:j+5,i]) - mean([j-6:j-1,i]): six pixels on each side of boundary j
SDC_REACH = 15_000_000       # boundaries within 15 Mb of i
VERTICAL = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]])


def log2_masked(oe, ignore_diags):
    """log2 O/E; an empty pixel (O/E 0), a masked bin and the first ignore_diags diagonals are NaN."""
    with np.errstate(divide='ignore', invalid='ignore'):
        m = np.log2(oe)
    m[~np.isfinite(m)] = np.nan
    n = m.shape[0]
    for d in range(min(ignore_diags, n)):
        k = np.arange(n - d)
        m[k, k + d] = np.nan
        m[k + d, k] = np.nan
    return m


def cooler_map(clr, expected, chrom, weight, ignore_diags):
    balanced = clr.matrix(balance=weight).fetch(chrom).astype(float)
    exp = expected.loc[expected.region1.astype(str).eq(chrom) & expected.region2.astype(str).eq(chrom)]
    avg = np.full(balanced.shape[0], np.nan)
    avg[exp.dist.to_numpy(int)] = exp['balanced.avg'].to_numpy(float)
    dist = np.abs(np.subtract.outer(np.arange(balanced.shape[0]), np.arange(balanced.shape[0])))
    with np.errstate(divide='ignore', invalid='ignore'):
        return log2_masked(balanced / avg[dist], ignore_diags)


def juicer_map(pixels, chrom, length, ignore_diags):
    n = -(-int(length) // BIN)
    oe = np.zeros((n, n))
    own = pixels.loc[pixels.chrom1.astype(str).eq(chrom) & pixels.chrom2.astype(str).eq(chrom)]
    i = own.start1.to_numpy(np.int64) // BIN
    j = own.start2.to_numpy(np.int64) // BIN
    v = own.value.to_numpy(float)
    oe[i, j] = v
    oe[j, i] = v
    return log2_masked(oe, ignore_diags)


def step_difference(m, half, axis):
    """mean over [k, k+half) minus mean over [k-half, k) along axis, empty pixels skipped; NaN where a side has none."""
    x = np.moveaxis(m, axis, 0)
    ok = np.isfinite(x)
    s = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(np.where(ok, x, 0.0), axis=0)])
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(ok, axis=0)])
    out = np.full(x.shape, np.nan)
    k = np.arange(half, x.shape[0] - half + 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        out[k] = (s[k + half] - s[k]) / (c[k + half] - c[k]) - (s[k] - s[k - half]) / (c[k] - c[k - half])
    return np.moveaxis(out, 0, axis)


def edge_scores(m):
    g = np.abs(np.nan_to_num(step_difference(m, EDGE_HALF, axis=1), nan=0.0))
    strong, _ = ndimage.label(g > EDGE_STRONG, structure=VERTICAL)
    long_enough = np.flatnonzero(np.bincount(strong.ravel()) >= EDGE_MIN_STRETCH)
    long_enough = long_enough[long_enough > 0]
    weak, _ = ndimage.label(g >= EDGE_WEAK, structure=VERTICAL)
    grown = np.unique(weak[np.isin(strong, long_enough)])
    return np.isin(weak, grown[grown > 0]).sum(axis=0).astype(float)


def local_peaks(track, prominence, valleys=False):
    x = -track if valleys else track.copy()
    ok = np.isfinite(x)
    if not ok.any():
        return np.array([], dtype=int)
    x[~ok] = x[ok].min()
    return signal.find_peaks(x, prominence=prominence)[0]


def sdc(m, boundaries, min_pairs):
    h = step_difference(m, SDC_HALF, axis=0)[boundaries]
    reach = SDC_REACH // BIN
    out = np.full(m.shape[0], np.nan)
    for i in range(1, m.shape[0] - 1):
        near = np.abs(boundaries - i) <= reach
        up, down = h[near, i - 1], h[near, i + 1]
        ok = np.isfinite(up) & np.isfinite(down)
        if ok.sum() >= min_pairs:
            r = stats.spearmanr(up[ok], down[ok]).statistic
            out[i] = r if np.isfinite(r) else np.nan
    return out


def merged(edge_peaks, valleys, edge, corr, merge_bins):
    """Edge-score peaks and SDC valleys within merge_bins of each other are one boundary, placed at the group's
    highest edge-score peak, else at its lowest SDC valley."""
    calls = sorted([(int(i), 'edge') for i in edge_peaks] + [(int(i), 'sdc') for i in valleys])
    groups = []
    for call in calls:
        if groups and call[0] - groups[-1][-1][0] <= merge_bins:
            groups[-1].append(call)
        else:
            groups.append([call])
    out = []
    for group in groups:
        e = [i for i, kind in group if kind == 'edge']
        s = [i for i, kind in group if kind == 'sdc']
        at = max(e, key=lambda i: (edge[i], -i)) if e else \
            min(s, key=lambda i: (corr[i] if np.isfinite(corr[i]) else np.inf, i))
        out.append((at, 'both' if e and s else ('edge' if e else 'sdc')))
    return out


def run(ctx, inputs, params):
    hic = inputs.get('hic_pixels') or []
    obj = one(inputs, 'hic_pixels') if hic else one(inputs, 'matrix')
    sizes = data_chroms(obj) or {}
    if hic:
        pixels = read_table(obj.path)[0]
        if int((obj.facts or {}).get('bin_size') or BIN) != BIN:
            raise ValueError(f"compartment_transition_tracks is defined on {BIN} bp maps (Rao 2017's thresholds); "
                             f"the .hic table of {obj.facts.get('sample')} is at {obj.facts.get('bin_size')} bp")
        if (obj.facts or {}).get('values', 'oe') != 'oe':
            raise ValueError('compartment_transition_tracks reads Juicer O/E (hic_region_matrix values=oe)')
        chroms = params['chroms'] or sorted(pd.unique(pixels.chrom1.astype(str)))
        if inputs.get('hic'):   # the pixel table carries no lengths: those of the .hic it was dumped from
            sizes = {**{str(c): int(n) for c, n in one(inputs, 'hic').facts['reference']['chroms']}, **sizes}
        source = f"Juicer dump oe {obj.facts.get('normalization')}"
    else:
        clr = cooler.Cooler(obj.uri)
        if int(clr.binsize) != BIN:
            raise ValueError(f'compartment_transition_tracks is defined on {BIN} bp maps (Rao 2017\'s thresholds); '
                             f"the matrix of {obj.facts['sample']} is at {clr.binsize} bp: call it at bin size {BIN}")
        expected = read_table(one(inputs, 'expected').path)[0]
        chroms = params['chroms'] or list(clr.chromnames)
        sizes = {**{c: int(n) for c, n in clr.chromsizes.items()}, **sizes}
        source = f"cooler balanced ({params['weight']}) / cooltools expected_cis balanced.avg"
    sample, condition = obj.facts['sample'], obj.facts['condition']
    tracks, bounds = [], []
    for chrom in chroms:
        m = (juicer_map(pixels, chrom, sizes[chrom], params['ignore_diags']) if hic
             else cooler_map(clr, expected, chrom, params['weight'], params['ignore_diags']))
        edge = edge_scores(m)
        peaks = local_peaks(edge, params['edge_peak_prominence'])
        corr = sdc(m, peaks, params['sdc_min_pairs'])
        valleys = local_peaks(corr, params['sdc_valley_prominence'], valleys=True)
        n = len(edge)
        start = np.arange(n, dtype=np.int64) * BIN
        tracks.append(pd.DataFrame({
            'sample': sample, 'condition': condition, 'chrom': chrom, 'start': start,
            'end': np.minimum(start + BIN, sizes.get(chrom) or n * BIN), 'edge_score': edge, 'sdc': corr,
            'edge_peak': np.isin(np.arange(n), peaks), 'sdc_valley': np.isin(np.arange(n), valleys)}))
        for at, kind in merged(peaks, valleys, edge, corr, params['boundary_merge_bins']):
            bounds.append((sample, condition, chrom, at * BIN, min(at * BIN + BIN, sizes.get(chrom) or n * BIN), kind))
    seed = params.get('depth_seed')
    ident = identity({'depth_seed': seed})
    # a depth branch runs this on drawn maps of the same samples: each seed its own folder, branch/depth_seed columns
    dest = replace(ctx, staging=ctx.staging / 'result' / 'compartment_transition_tracks'
                   / (f'depth_seed{seed}' if seed is not None else '') / sample)
    dest.staging.mkdir(parents=True, exist_ok=True)
    tracks = with_identity(pd.concat(tracks, ignore_index=True), ident)
    bounds = with_identity(pd.DataFrame(bounds, columns=['sample', 'condition', 'chrom', 'start', 'end', 'source']), ident)
    facts = dict(sample=sample, condition=condition, bin_size=BIN, map_source=source,
                 ignore_diags=int(params['ignore_diags']))
    return StepOutput(
        files={'tracks': write_table(dest, 'tracks.parquet', tracks, facts, tsv=True),
               'boundaries': write_table(dest, 'boundaries.parquet', bounds, facts, tsv=True)},
        facts={'tracks': facts, 'boundaries': facts},
        stats={'n_bins': int(len(tracks)), 'n_edge_peaks': int(tracks.edge_peak.sum()),
               'n_sdc_valleys': int(tracks.sdc_valley.sum()), 'n_boundaries': int(len(bounds)),
               'map_source': source})
