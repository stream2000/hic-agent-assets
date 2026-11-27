"""Virtual 4C: the contacts of one viewpoint bin with every bin of a window, per sample, from a region pixel table.

The table is the window's own map (cooler_region_matrix or hic_region_matrix over `region`, so .hic and cooler/mcool
read alike, C-2): the stored upper triangle, so the viewpoint's contacts are its row to the right (bin1 = viewpoint)
and its column to the left (bin2 = viewpoint), both read here. A bin with no stored pixel has 0 contacts; NaN values
(masked bins of a balanced cooler) stay NaN. A bin the balancing masked and that has no raw contact has no stored pixel
either, so the table cannot tell it from an empty bin: with the sample's cooler bound (`matrix`) its weight column is
read and such a bin is NaN, as Cooler.matrix(balance=True) gives it, and is counted as not evaluable. This is the viewpoint row of the matrix, as HiCExplorer hicPlotViewpoint
and the virtual 4C of a Juicebox/cooler slice read it (the matrix row, not a re-normalised 4C-seq profile)."""
import cooler
import numpy as np
import pandas as pd

from . import _chromnames
from ._common import outputs, write_table
from ._plotting import region as parse_region
from .overview_science import diagonal_mask


SUMMARY_MASK = 2


def window_mean(profile, resolution, mask, source):
    """Summarize finite O/E outside the inclusive near-diagonal exclusion."""
    outside = profile.loc[profile.distance_bp.abs() > mask * resolution, 'value']
    finite = outside[np.isfinite(outside)]
    reason = ''
    if outside.empty:
        reason = 'The window has no bins outside the excluded diagonals.'
    elif finite.empty:
        reason = 'Every bin outside the excluded diagonals has missing or non-finite O/E.'
    return {'mean_oe': finite.mean(), 'excluded_through_bins': mask, 'excluded_through_bp': mask * resolution,
            'mask_source': source, 'window_bins_outside_mask': len(outside), 'finite_bins': len(finite),
            'reason': reason}


def viewpoint_bin(text, resolution):
    """'chr19:47684688' (or chr19:47,684,688; a range chr:start-end takes its midpoint) -> (chrom, bin start)."""
    chrom, _, pos = str(text).replace(',', '').partition(':')
    if not pos:
        raise ValueError(f'viewpoint is written chrom:position (e.g. chr19:47684688); got {text!r}')
    start, _, end = pos.partition('-')
    point = (int(start) + int(end)) // 2 if end else int(start)
    return chrom, point // resolution * resolution


def masked_bins(clr, chrom, start, end, resolution, column):
    """Starts of the bins of [start, end) on chrom whose balancing weight `column` is NaN (cooler masks them: every contact of
    the bin is NaN, stored or not). None balancing (column NONE) or a column the cooler lacks masks nothing."""
    if column == 'NONE' or column not in clr.bins().columns:
        return set()
    own = _chromnames.rename([chrom], {str(c): None for c in clr.chromnames}).get(chrom, chrom)
    lo = start // resolution * resolution
    bins = clr.bins().fetch(f'{own}:{lo}-{end}')
    return set(bins.loc[bins[column].isna(), 'start'].astype(int))


def profile(pixels, chrom, vp, start, end, resolution, masked=()):
    """One row per bin of [start, end) on chrom: the viewpoint bin's value with it (0 where no pixel is stored). `masked`: the
    bin starts the balancing masked; their value is NaN, every bin when the viewpoint bin is one of them."""
    p = pixels[(pixels.chrom1.astype(str) == chrom) & (pixels.chrom2.astype(str) == chrom)]
    right = p.loc[p.start1 == vp, ['start2', 'value']].rename(columns={'start2': 'start'})
    left = p.loc[(p.start2 == vp) & (p.start1 != vp), ['start1', 'value']].rename(columns={'start1': 'start'})
    values = pd.concat([left, right]).groupby('start').value.first()
    bins = np.arange(start // resolution * resolution, end, resolution)
    out = pd.DataFrame({'chrom': chrom, 'start': bins, 'end': bins + resolution})
    out['value'] = values.reindex(bins).fillna(0.0).to_numpy() if len(values) else 0.0
    nan = values[values.isna()].index
    out.loc[out.start.isin(nan), 'value'] = np.nan
    masked = set(masked)
    out.loc[out.start.isin(masked) | (vp in masked), 'value'] = np.nan
    out['distance_bp'] = out.start - vp
    return out


def run(ctx, inputs, params):
    resolution = int(params['resolution'])
    chrom, start, end = parse_region(params['region'])
    vchrom, vp = viewpoint_bin(params['viewpoint'], resolution)
    same = _chromnames.rename([vchrom], {chrom: None}).get(vchrom, vchrom) == chrom
    if not same or end is None or not start <= vp < end:
        raise ValueError(f"the viewpoint {params['viewpoint']} must lie inside the window {params['region']} "
                         '(write the window as chrom:start-end around it)')
    frames, summaries, not_evaluable = [], [], {}
    matrices = {o.facts.get('sample'): o for o in inputs.get('matrix') or []}
    for obj in inputs['pixels']:
        pixels = pd.read_csv(obj.path, sep='\t') if str(obj.path).endswith('.tsv') else pd.read_parquet(obj.path)
        names = {str(c): None for c in pd.unique(pixels.chrom1.astype(str))}
        chrom = _chromnames.rename([chrom], names).get(chrom, chrom)   # chr19 / 19: the table's spelling
        masked = ()
        mask, mask_source = SUMMARY_MASK, 'Analysis default of 2 bins (cooltools when the balancing mask is unknown)'
        sample = obj.facts.get('sample')
        condition = obj.facts.get('condition')
        if matrices:
            if sample not in matrices:
                raise ValueError(f'no matrix is bound for the sample {sample} (bound: {sorted(map(str, matrices))})')
            clr = cooler.Cooler(matrices[sample].uri)
            if int(clr.binsize) != resolution:
                raise ValueError(f'resolution {resolution} is not the bin size of the bound matrix of {sample} ({clr.binsize})')
            masked = masked_bins(clr, chrom, start, end, resolution, str(params['normalization']))
            if params['values'] == 'oe' and str(params['normalization']) in clr.bins().columns:
                try:
                    mask, mask_source = diagonal_mask(clr, str(params['normalization']))
                except ValueError:
                    mask_source = 'Analysis default of 2 bins because the balancing mask metadata is invalid'
        frame = profile(pixels, chrom, vp, start, end, resolution, masked)
        if params['values'] == 'oe':
            summary = window_mean(frame, resolution, mask, mask_source)
            if vp in masked and summary['window_bins_outside_mask']:
                summary['reason'] = 'Balancing masked the viewpoint bin.'
            summaries.append(dict(sample=sample, condition=condition, profile_sample=sample, **summary))
        not_evaluable[str(sample)] = int(frame.value.isna().sum())
        frame.insert(0, 'condition', condition)
        frame.insert(0, 'sample', sample)
        frame.insert(2, 'values', params['values'])
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    table.insert(3, 'viewpoint', f'{chrom}:{vp}-{vp + resolution}')
    facts = dict(viewpoint=f'{chrom}:{vp}-{vp + resolution}', region=params['region'], resolution=resolution,
                 values=params['values'], samples=[o.facts.get('sample') for o in inputs['pixels']], not_evaluable_bins=not_evaluable)
    name = f"result/viewpoint_profile/{params['values']}.parquet"
    (ctx.staging / 'result/viewpoint_profile').mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, name, table, facts, tsv=True)
    if summaries:
        write_table(ctx, 'result/viewpoint_profile/window_oe.parquet', pd.DataFrame(summaries), tsv=True)
    return outputs({'profile': path}, facts={'profile': facts},
                   stats={'n_samples': len(frames), 'n_bins': int(len(table) / max(len(frames), 1)),
                          'n_not_evaluable_bins': sum(not_evaluable.values())})
