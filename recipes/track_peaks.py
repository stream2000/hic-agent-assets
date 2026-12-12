"""track_peaks: peaks of 1D signal tracks (bigWig or bedGraph: ChIP coverage, read-normalised) called with MACS3, as a
site set for the contact measures (site_pair_contacts sites=, anchor_overlap sites=).

Per track: the mean signal over covered bases in steps of `step` bp (_tracks.bin_means: pyBigWig exact means). The
background lambda of each step is max(the genome-wide mean over covered bases, the mean over `local_bp` centred on the
step): MACS callpeak's lambda without a control (lambda_bg and the 10 kb llocal of the treatment itself; Zhang et al.
2008). `macs3 bdgcmp -m FE` divides the track by it (fold enrichment) and `macs3 bdgpeakcall` calls the regions of fold
at or above the cutoff (min_length, max_gap: bdgpeakcall's -l and -g), each with its summit. A signal track holds no
read counts, so MACS's Poisson p and q (callpeak from reads) cannot be computed here; the cutoff is on fold enrichment.

Every cutoff of `cutoffs` and the main `fold_cutoff` is called; by_cutoff.tsv gives per track and cutoff the peaks
and, with several tracks, the sites combined (combine: shared = the first track's peaks that a peak of every other
track overlaps by half of either one, the ENCODE naive overlap as site_pair_contacts' site_sets_combine; any = every
track's peaks merged). sites.tsv holds the combined set at the main cutoff as summit-centred intervals (the peak's
width centred on its summit, so a measure reading a site's midpoint reads the summit), sites_at/fold<cutoff>.tsv
the same at every cutoff, peaks.tsv every track's peaks.
"""
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from _hic import Timer, name_map, read_job, select_chroms, write_result
from _tracks import _is_bigwig, bin_means, read_bedgraph

said_cutoffs = 8        # cutoffs the On these data line names; every one is in by_cutoff.tsv


def track_chroms(path):
    if _is_bigwig(path):
        import pyBigWig
        bw = pyBigWig.open(str(path))
        sizes = dict(bw.chroms())
        bw.close()
        return sizes
    t = read_bedgraph(path)
    return t.groupby('chrom').end.max().astype(int).to_dict()


def binned(path, sizes, chroms, step):
    """(bins with value and covered bp, genome mean over covered bases) of one track."""
    rows = []
    for c in chroms:
        starts = np.arange(0, sizes[c], step)
        rows.append(pd.DataFrame({'chrom': c, 'start': starts, 'end': np.minimum(starts + step, sizes[c])}))
    bins = pd.concat(rows, ignore_index=True)
    values, covered, _ = bin_means(path, bins)
    bins['value'] = values
    bins['covered'] = covered
    ok = np.isfinite(values) & (covered > 0)
    total = float(np.sum(values[ok] * covered[ok]))
    genome_mean = total / float(covered[ok].sum()) if ok.any() else np.nan
    return bins, genome_mean


def write_bdg(frame, column, path):
    frame[['chrom', 'start', 'end', column]].to_csv(path, sep='\t', header=False, index=False, float_format='%.6g')


def macs3(*args, cwd):
    exe = shutil.which('macs3')
    if not exe:
        raise RuntimeError('macs3 is not on PATH (this recipe runs in the registered image macs3-3.0.4)')
    out = subprocess.run([exe, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"macs3 {' '.join(map(str, args[:1]))} failed: {out.stderr.strip()[-2000:]}")


def read_narrowpeak(path):
    cols = ['chrom', 'start', 'end', 'name', 'score', 'strand', 'signal', 'p', 'q', 'summit_offset']
    rows = [line.rstrip('\n').split('\t') for line in open(path) if line.strip() and not line.startswith('track')]
    t = pd.DataFrame(rows, columns=cols[:len(rows[0])] if rows else cols)
    if not len(t):
        return pd.DataFrame(columns=['chrom', 'start', 'end', 'summit'])
    t[['start', 'end', 'summit_offset']] = t[['start', 'end', 'summit_offset']].astype(int)
    t['summit'] = t.start + t.summit_offset
    return t[['chrom', 'start', 'end', 'summit']]


def overlaps_half(a, b):
    """Per row of a: whether some interval of b on its chromosome overlaps it by half of either one."""
    keep = np.zeros(len(a), dtype=bool)
    for c, idx in a.groupby('chrom').groups.items():
        other = b[b.chrom == c].sort_values('start')
        if not len(other):
            continue
        bs, be = other.start.to_numpy(), other.end.to_numpy()
        reach = int((be - bs).max())
        for k, (s, e) in zip(idx, a.loc[idx, ['start', 'end']].to_numpy()):
            lo = np.searchsorted(bs, s - reach)
            hi = np.searchsorted(bs, e)
            ov = np.minimum(e, be[lo:hi]) - np.maximum(s, bs[lo:hi])
            need = np.minimum(e - s, be[lo:hi] - bs[lo:hi]) / 2   # half of either one: the smaller half suffices
            keep[a.index.get_loc(k)] = bool(np.any((ov > 0) & (ov >= need)))
    return keep


def merge_any(frames):
    t = pd.concat(frames, ignore_index=True).sort_values(['chrom', 'start', 'end']).reset_index(drop=True)
    out = []
    for c, g in t.groupby('chrom', sort=False):
        cur = None
        for r in g.itertuples(index=False):
            if cur is not None and r.start <= cur['end']:
                cur['end'] = max(cur['end'], r.end)
                if r.fold > cur['fold']:
                    cur.update(summit=r.summit, fold=r.fold)
                cur['tracks'].add(r.track)
                continue
            if cur is not None:
                out.append(cur)
            cur = dict(chrom=c, start=r.start, end=r.end, summit=r.summit, fold=r.fold, tracks={r.track})
        out.append(cur)
    t = pd.DataFrame(out)
    if len(t):
        t['tracks'] = [','.join(sorted(x)) for x in t.tracks]
    return t


def combine(peaks, names, how):
    """The site set from every track's peaks (summit and fold per peak)."""
    first = peaks[names[0]]
    if len(names) == 1:
        return first.assign(tracks=names[0])
    if how == 'shared':
        keep = np.ones(len(first), dtype=bool)
        for n in names[1:]:
            keep &= overlaps_half(first, peaks[n])
        return first[keep].assign(tracks=','.join(names)).reset_index(drop=True)
    return merge_any([peaks[n] for n in names])


def median_spacing(sites):
    """The median distance (bp) between neighbouring sites on a chromosome (their summits, else their midpoints): the
    spacing a count of neighbour ranks rests on; NaN with no two sites on one chromosome."""
    if len(sites) < 2:
        return np.nan
    pos = sites.summit if 'summit' in sites.columns else (sites.start + sites.end) // 2
    gaps = pd.DataFrame({'chrom': sites.chrom.to_numpy(), 'pos': pos.to_numpy()}).sort_values(['chrom', 'pos']) \
        .groupby('chrom').pos.diff().dropna()
    return float(gaps.median()) if len(gaps) else np.nan


def summit_sites(sites):
    """The peak's width centred on its summit: a measure reading a site's midpoint reads the summit."""
    w = (sites.end - sites.start).to_numpy()
    start = sites.summit.to_numpy() - w // 2
    return sites.assign(start=np.maximum(start, 0), end=np.maximum(start, 0) + w)


def fold_at(bins, peaks):
    """The fold enrichment of the step holding each summit."""
    out = np.full(len(peaks), np.nan)
    for c, idx in peaks.groupby('chrom').groups.items():
        b = bins[bins.chrom == c]
        j = np.searchsorted(b.start.to_numpy(), peaks.loc[idx, 'summit'].to_numpy(), side='right') - 1
        out[peaks.index.get_indexer(idx)] = b.fe.to_numpy()[np.clip(j, 0, len(b) - 1)]
    return out


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    tracks = job['inputs'].get('tracks')
    if isinstance(tracks, str):
        tracks = {Path(tracks).stem: tracks}
    if not isinstance(tracks, dict) or not tracks:
        raise ValueError('tracks takes {name: bigWig or bedGraph}: one track, or several (replicates of one condition, '
                         'or the conditions whose sites are combined)')
    names = list(tracks)
    step, local_bp = int(p['step']), int(p['local_bp'])
    main_cut = float(p['fold_cutoff'])
    cutoffs = sorted({float(x) for x in (p.get('cutoffs') or [])} | {main_cut})
    how = p['combine']
    if how not in ('shared', 'any'):
        raise ValueError(f"combine is 'shared' or 'any', got {how!r}")
    work = out / 'macs3'
    work.mkdir(exist_ok=True)
    sizes = {n: track_chroms(tracks[n]) for n in names}
    for n in names[1:]:
        aliases = name_map(sizes[names[0]], sizes[n], join=(names[0], n))
        sizes[n] = {c: sizes[n][alias] for c, alias in aliases.items()}
    common = [c for c in sizes[names[0]] if all(c in sizes[n] for n in names[1:])]
    chroms = select_chroms(SimpleNamespace(chromnames=common), p['chroms'])
    if not chroms:
        raise ValueError(f'no chromosome of {p["chroms"]!r} is in every track (they share {common[:20]})')
    notes, facts_tracks, peaks_at = [], {}, {}
    half = max(1, local_bp // step // 2)
    for n in names:
        bins, genome_mean = binned(tracks[n], sizes[n], chroms, step)
        v = np.nan_to_num(bins.value.to_numpy(), nan=0.0)
        local = np.empty(len(bins))
        for c, idx in bins.groupby('chrom', sort=False).indices.items():
            x = v[idx]
            cs = np.concatenate([[0.0], np.cumsum(x)])
            i = np.arange(len(x))
            lo, hi = np.maximum(i - half, 0), np.minimum(i + half + 1, len(x))
            local[idx] = (cs[hi] - cs[lo]) / (hi - lo)
        bins['value'] = v
        bins['lambda'] = np.maximum(local, genome_mean)
        tb, lb, fb = work / f'{n}.treat.bdg', work / f'{n}.lambda.bdg', work / f'{n}.fe.bdg'
        write_bdg(bins, 'value', tb)
        write_bdg(bins, 'lambda', lb)
        macs3('bdgcmp', '-t', tb, '-c', lb, '-m', 'FE', '-o', fb, cwd=work)
        fe = pd.read_csv(fb, sep='\t', header=None, names=['chrom', 'start', 'end', 'fe'])
        fe = fe.sort_values(['chrom', 'start']).reset_index(drop=True)
        for cut in cutoffs:
            np_path = work / f'{n}.fold{cut:g}.narrowPeak'
            macs3('bdgpeakcall', '-i', fb, '-c', cut, '-l', int(p['min_length']), '-g', int(p['max_gap']), '-o', np_path,
                  cwd=work)
            pk = read_narrowpeak(np_path)
            pk['fold'] = fold_at(fe, pk) if len(pk) else []
            peaks_at[(n, cut)] = pk.assign(track=n)
        for f in (tb, lb):
            f.unlink()
        facts_tracks[n] = dict(path=str(tracks[n]), genome_mean=genome_mean, covered_bp=int(bins.covered.sum()))
    rows, sites_at = [], {}
    for cut in cutoffs:
        per = {n: peaks_at[(n, cut)] for n in names}
        sites = combine(per, names, how)
        sites_at[cut] = sites
        for n in names:
            pk = per[n]
            rows.append(dict(cutoff=cut, main=int(cut == main_cut), track=n, n_peaks=len(pk),
                             median_width=float((pk.end - pk.start).median()) if len(pk) else np.nan,
                             n_sites=len(sites), median_spacing_bp=median_spacing(sites),
                             share_of_first_kept=(len(sites) / len(per[names[0]]) if how == 'shared' and len(per[names[0]])
                                                  else np.nan)))
    by_cutoff = pd.DataFrame(rows)
    peaks = pd.concat([peaks_at[(n, main_cut)] for n in names], ignore_index=True)
    sites = summit_sites(sites_at[main_cut])
    sites = sites.assign(name=[f'site{i + 1}' for i in range(len(sites))])
    sites = sites[['chrom', 'start', 'end', 'name', 'summit', 'fold', 'tracks']]
    tables = {}
    for name, frame in (('sites', sites), ('peaks', peaks[['track', 'chrom', 'start', 'end', 'summit', 'fold']]),
                        ('by_cutoff', by_cutoff)):
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.6g')
        tables[name] = path
    # every cutoff's set beside sites.tsv, in its columns, for the measures that read the set at several cutoffs in one
    # call (site_pair_contacts site_sets with site_sets_combine each)
    (out / 'sites_at').mkdir(exist_ok=True)
    sites_files = {}
    for cut in cutoffs:
        at = summit_sites(sites_at[cut])
        at = at.assign(name=[f'site{i + 1}' for i in range(len(at))])[['chrom', 'start', 'end', 'name', 'summit', 'fold',
                                                                        'tracks']]
        sites_files[f'{cut:g}'] = path = out / 'sites_at' / f'fold{cut:g}.tsv'
        at.to_csv(path, sep='\t', index=False, float_format='%.6g')
    shutil.rmtree(work, ignore_errors=True)
    # what these data say about the cutoff: how far the set moves across the cutoffs
    per_cut = by_cutoff.drop_duplicates('cutoff').set_index('cutoff')
    counts = per_cut.n_sites
    shown = [c for c in cutoffs if c == main_cut] + [c for c in cutoffs if c != main_cut][:said_cutoffs - 1]
    shared = how == 'shared' and len(names) > 1
    lead = (f'sites ({how} of {", ".join(names)}' if len(names) > 1 else f'sites (peaks of {names[0]}')
    k = cutoffs.index(main_cut)
    side = [c for c in (cutoffs[k - 1] if k else None, cutoffs[k + 1] if k + 1 < len(cutoffs) else None) if c is not None]
    said = [f'{lead}) by fold cutoff: '
            + '; '.join(f'{c:g}: {int(counts[c])}' + (f' ({per_cut.share_of_first_kept[c]:.0%} of {names[0]} kept)'
                                                      if shared else '')
                        + (f', median spacing {per_cut.median_spacing_bp[c] / 1e3:.3g} kb'
                           if np.isfinite(per_cut.median_spacing_bp[c]) else '') + (' (main)' if c == main_cut else '')
                        for c in sorted(shown))
            + (f'. The set at the strictest cutoff is {counts[max(cutoffs)] / counts[min(cutoffs)]:.0%} of the loosest'
               if len(cutoffs) > 1 and counts[min(cutoffs)] else '')
            + '. A count read over the sites (how many sites the contacts reach, the share at loop anchors) rests on the '
              f'set: read it at the main cutoff {main_cut:g}'
            + (f' and at {" and ".join(f"{c:g}" for c in side)} ({" and ".join(str(int(counts[c])) for c in side)} sites)'
               if side else '')
            + '; give it in the answer at each of them, each with its cutoff named, not at the main cutoff alone. '
            + 'Every cutoff\'s set is in sites_at/fold<cutoff>.tsv beside sites.tsv: site_pair_contacts reads '
            + (f'{" and ".join(f"{c:g}" for c in [main_cut, *side])} in one call (site_sets={{' + ', '.join(
                f"fold{c:g}: sites_at/fold{c:g}.tsv" for c in [main_cut, *side]) + '} with site_sets_combine each).')]
    if len(names) > 1:
        per_track = by_cutoff[by_cutoff.cutoff == main_cut].set_index('track').n_peaks
        said.append(f'at fold {main_cut:g}, peaks per track: ' + ', '.join(f'{n} {int(per_track[n])}' for n in names)
                    + (f'; {len(sites)} of the {int(per_track[names[0]])} peaks of {names[0]} have a peak of every other '
                       'track overlapping by half (shared)' if how == 'shared' else f'; {len(sites)} merged (any)'))
    facts = dict(tracks=facts_tracks, chromosomes=chroms, step=step, local_bp=local_bp, fold_cutoff=main_cut,
                 cutoffs=cutoffs, combine=how, n_sites=len(sites), on_these_data=said,
                 sites_at_cutoffs={k: str(v) for k, v in sites_files.items()},
                 tool='MACS3 3.0.4 bdgcmp -m FE, bdgpeakcall', seconds=timer.seconds())
    notes.append(f'lambda per {step} bp step: max(genome mean over covered bases, mean over {local_bp} bp centred); '
                 f'fold enrichment by macs3 bdgcmp -m FE; peaks by macs3 bdgpeakcall -c <cutoff> -l {p["min_length"]} '
                 f'-g {p["max_gap"]}.')
    write_result(job, tables=tables, facts=facts, notes=notes,
                 files={f'sites_at_fold{k}': v for k, v in sites_files.items()})


if __name__ == '__main__':
    main()
