"""open_chromatin_index: per-bin open chromatin index (OCI, Chandra et al. 2015) of one map from raw counts.

Inputs: map (cooler URI; raw counts are read, the weight is not used).
Params: chroms (the focal chromosomes; their trans partners are every other chromosome of the map), distal_scope,
local_distance_bp, max_count, center_chrom, smoothing_bp.

Per focal bin (see _oci.oci_track): raw local and distal end counts, raw = 100 x distal / (local + distal) (SeqMonk
HiCCisTransQuantitation), minus the chromosome median, minus the mean over bins overlapping the window expanded by smoothing_bp / 2 at either end (SeqMonk
SmoothingSubtractionQuantitation). Outputs: track.tsv (per bin) and summary.tsv (one row: the map's pooled distal
percentage over the kept bins and the median raw percentage, readings compare can use)."""
import cooler
import numpy as np
import pandas as pd

from _hic import Timer, read_job, select_chroms, write_result
from _oci import oci_track


def main():
    job, out = read_job()
    p = job['params']
    if p['distal_scope'] == 'cis' and p.get('local_distance_bp') is None:
        # refused before the map is read: every job of the call would fail the same way
        raise ValueError('distal_scope=cis needs local_distance_bp (the distance from which cis contacts are distal; '
                         'the default null is for distal_scope=genome): pass local_distance_bp=20000000 (Chandra et al. '
                         '2015 Fig. S1E-F, the cis variant), another distance in bp, or distal_scope=genome')
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    if clr.binsize is None or clr.storage_mode != 'symmetric-upper':
        raise ValueError('the OCI needs a fixed-bin symmetric-upper cooler')
    cap = p.get('max_count')
    if (p['smoothing_bp'] or 0) < 0 or (cap is not None and int(cap) < 1):
        raise ValueError('give a positive max_count (or null) and a nonnegative smoothing_bp')
    chroms = select_chroms(clr, p['chroms'])
    local = p.get('local_distance_bp')
    tracks = [oci_track(clr, c, p['distal_scope'], None if local is None else int(local),
                        None if cap is None else int(cap), bool(p['center_chrom']), int(p['smoothing_bp'] or 0))
              for c in chroms]
    track = pd.concat(tracks, ignore_index=True)
    track.insert(0, 'feature_id', track.chrom.astype(str) + ':' + track.start.astype(str) + '-' + track.end.astype(str))
    track.to_csv(out / 'track.tsv', sep='\t', index=False)
    kept = np.isfinite(track.raw_ratio.to_numpy(float))
    local_sum = track.local_count[kept].sum().item()
    distal_sum = track.distal_count[kept].sum().item()
    summary = dict(distal_percent=100.0 * distal_sum / (local_sum + distal_sum) if local_sum + distal_sum else np.nan,
                   median_raw_ratio=float(np.median(track.raw_ratio[kept])) if kept.any() else np.nan,
                   n_bins=int(len(track)), n_kept=int(kept.sum()), local_count=local_sum, distal_count=distal_sum)
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False)
    others = [c for c in clr.chromnames if c not in chroms]
    facts = {'chroms': chroms, 'trans_partners': 'every other chromosome of the map' + (
                 f' (including the non-focal {others})' if others and p['distal_scope'] == 'genome' else ''),
             'distal_scope': p['distal_scope'], 'local_distance_bp': local, 'max_count': cap,
             'center_chrom': bool(p['center_chrom']), 'smoothing_bp': p['smoothing_bp'], 'bin_size': int(clr.binsize),
             'counting': 'contact ends for OCI; raw ditags touching the bin for the cap',
             'n_bins': int(len(track)), 'n_kept': int(kept.sum()),
             'n_removed_empty': int(((track.local_count + track.distal_count) == 0).sum()),
             'n_removed_over_cap': int(((track.local_count + track.distal_count) > 0).sum() - kept.sum()),
             'seconds': timer.seconds()}
    notes = []
    if p['distal_scope'] == 'genome' and not others and len(chroms) == 1:
        notes.append('the map holds one chromosome, so there are no trans contacts and every OCI is 0')
    write_result(job, tables={'track': out / 'track.tsv', 'summary': out / 'summary.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
