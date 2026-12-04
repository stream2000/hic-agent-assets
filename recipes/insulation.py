"""insulation_track: the cooltools diamond insulation score of one map, its boundary calls and the evaluable mask.

Inputs: map (cooler URI at `resolution`).
Params: resolution, window (read on the bin grid: the nearest whole multiple of the bin size, half a bin rounded up),
chroms, weight (a bins column, or NONE: the stored values), ignore_diags, threshold (Li | Otsu | <number> | crane_delta),
support_fraction, crane_flank_bp, crane_min_strength.

Outputs: track.tsv (one row per bin: chrom start end is_bad_bin log2_insulation_score n_valid_pixels boundary_strength
is_boundary evaluable window_bp), boundaries.tsv (the called bins: chrom start end strength evaluable), summary.tsv
(one row: window, threshold, cutoff, bins scored, boundaries called and evaluable)."""
import cooler
import cooltools
import numpy as np
import pandas as pd

from _boundary import insulation_frame
from _boundary_calls import window_on_grid
from _hic import Timer, part_counts, read_job, select_chroms, split_parts, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    if int(p['resolution']) != int(clr.binsize):
        raise ValueError(f'the map has {clr.binsize} bp bins, not resolution={p["resolution"]}; give the map\'s '
                         'resolution (a single-resolution .cool is read as it is)')
    weight = None if str(p['weight']).upper() == 'NONE' else p['weight']
    if weight is not None and weight not in clr.bins().columns:
        raise ValueError(f'the map has no weight column {weight!r} (columns {list(clr.bins().columns)}); balance it '
                         'first (cooler balance), name another column, or give weight=NONE to read the stored values '
                         '(raw counts, or a matrix the authors corrected)')
    chroms = select_chroms(clr, p['chroms'])
    if not chroms:
        raise ValueError(f'chroms={p["chroms"]!r} selects no chromosome of the map (it has {list(clr.chromnames)[:30]}); '
                         'give a list of chromosome names')
    threshold = p['threshold']
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        if threshold not in ('Li', 'Otsu', 'crane_delta'):
            raise ValueError(f"threshold is Li, Otsu, crane_delta or a number, not {threshold!r}")
    size, asked = int(clr.binsize), int(p['window'])
    window = window_on_grid(asked, size)
    track, facts = insulation_frame(clr, window, chroms, weight, int(p['ignore_diags']),
                                    float(p['support_fraction']), threshold, nproc=int(job.get('nproc', 1)),
                                    crane_flank_bp=int(p['crane_flank_bp']),
                                    crane_min_strength=float(p['crane_min_strength']))
    track.to_csv(out / 'track.tsv', sep='\t', index=False, float_format='%.17g')
    called = track.loc[track.is_boundary, ['chrom', 'start', 'end', 'boundary_strength', 'evaluable']].rename(
        columns={'boundary_strength': 'strength'})
    called.to_csv(out / 'boundaries.tsv', sep='\t', index=False, float_format='%.17g')
    per_chrom = {c: {'bins': int((track.chrom == c).sum()),
                     'finite_score': int(np.isfinite(track.log2_insulation_score[track.chrom == c]).sum()),
                     'evaluable': int(track.evaluable[track.chrom == c].sum()),
                     'boundaries': int(called.chrom.eq(c).sum())} for c in chroms}
    summary = {'window_bp': window, 'window_bins': window // size, 'threshold_rule': str(p['threshold']),
               'cutoff': facts.get('cutoff'), 'n_scored_bins': int(np.isfinite(track.boundary_strength).sum()),
               'n_evaluable_bins': int(track.evaluable.sum()), 'n_called': int(len(called)),
               'n_called_evaluable': int(called.evaluable.sum())}
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    notes = []
    if window != asked:
        notes.append(f'window {asked} bp is read as {window} bp ({window // size} bins of {size} bp), the nearest whole '
                     'multiple of the bin size (half a bin rounded up)')
    if window // size < 3:
        notes.append(f'the window is {window // size} bins of {size} bp: a diamond this small is noisy and resolves only '
                     'large boundaries (cooltools examples use about 10 bins or more)')
    if weight is None:
        notes.append('weight NONE: the score is computed on the stored pixel values (no balancing weights, no bad-bin '
                     'mask): raw counts carry coverage bias, an author-corrected matrix carries the authors\' '
                     'normalization; compare only maps read the same way')
    empty = [c for c, v in per_chrom.items() if v['finite_score'] == 0]
    if empty:
        notes.append(f'no finite insulation score on {empty} (no balanced bins at this resolution)')
    facts.update({'bin_size': size, 'window_bp': window, 'chroms': chroms, 'view': 'whole chromosomes',
                  'weight': 'NONE (stored values)' if weight is None else weight, 'ignore_diags': int(p['ignore_diags']),
                  'support_fraction': float(p['support_fraction']), 'per_chrom': per_chrom, 'seconds': timer.seconds(),
                  'tool': f'cooltools {cooltools.__version__} insulation (log2 diamond score, find_boundaries '
                          'prominence); evaluable = finite score, not a bad bin, n_valid_pixels >= support_fraction x the '
                          'largest, window inside the chromosome'})
    tables = {'track': out / 'track.tsv', 'boundaries': out / 'boundaries.tsv', 'summary': out / 'summary.tsv'}
    parts = part_counts(split_parts(chroms, map_names=clr.chromnames), n_called=called.chrom,
                        n_called_evaluable=called.chrom[called.evaluable.astype(bool)])
    if parts is not None:       # the counts per chromosome part (the autosomes and X apart)
        parts.to_csv(out / 'parts.tsv', sep='\t', index=False)
        tables['parts'] = out / 'parts.tsv'
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
