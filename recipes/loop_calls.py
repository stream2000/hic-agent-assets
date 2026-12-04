"""loop_calls: each sample's own loop calls, their number and their lengths.

Inputs: map (a cooler URI; for caller dots the calling layer, for caller hiccups the finest layer whose raw counts
Juicer pre reads); hic (optional: the sample's own .hic, bound by hicrun from the registry also beside a cooler, or
given as {sample: .hic}: HiCCUPS then reads it and its stored vector); registered_loop (optional: the sample's
registered loop calls, registry files.features.loop, bound by hicrun only when every compared sample has them);
beside_of (set by hicrun for the registered reading beside a call: that call's tables of the sample).
Params: caller, resolution, hiccups_resolutions, normalization, chroms, weight, view, lambda_bin_fdr,
max_loci_separation, clustering_radius, n_lambda_bins, max_nans_tolerated.

auto (default): the registered calls when hicrun bound them, else hiccups. hicrun binds them as the main reading only when no equal-depth branch runs; when one runs, the
branch calls the drawn maps, so the full-depth reading is called the same way (one caller at both depths) and the registered calls are read in a reading of their own beside it (beside_of: the call's loops),
which counts the loops the registered list and the call share. registered: read the registered file; the caller is the registry's `algorithm`, else read from
the file's own columns (Juicer merged_loops, cooltools dots, Mustache), else said to be unknown.
hiccups: Juicer Tools 1.22.01 HiCCUPS, merged 5/10/25 kb (_hiccups.py), on the GPU when the job has a CUDA device.
dots: cooltools 0.7.0 dots at the map's resolution on the map's own unsmoothed per-chromosome expected.
Calls are intrachromosomal; identical BEDPE coordinates count once. Outputs: loops.tsv (one
row per loop: feature_id, BEDPE, length_bp, resolution_bp, the caller's own columns, selected_on: this map), summary.tsv (one row: n_loops and
the length statistics), resolution.tsv (the resolution mix of the calls)."""
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

import _hiccups
from _hic import Timer, read_job, write_result
from _loops import (BEDPE, aliased, chroms_of, cis_expected, feature_ids, length_stats, loop_length, resolution_mix,
                    spelled, view_of)
from _hic import arms_view, name_map

DOTS_COLUMNS = ['count', 'la_exp.donut.value', 'la_exp.vertical.value', 'la_exp.horizontal.value',
                'la_exp.lowleft.value', 'la_exp.donut.qval', 'la_exp.vertical.qval', 'la_exp.horizontal.qval',
                'la_exp.lowleft.qval', 'region']


def hic_normalizations(path, resolution):
    import hictkpy
    return list(hictkpy.MultiResFile(str(path))[int(resolution)].avail_normalizations())


def drawn_map(uri):
    """True for a map hicrun drew to equal depth (a map_draw job's drawn.cool; hicrun passes no other marker)."""
    return '/jobs/map_draw/' in str(uri).split('::')[0]


def read_registered(rec):
    """(loops with the BEDPE columns and the file's own columns, facts) of a registered loop file. The caller is the
    registry's `algorithm`, else what the file's columns show (Juicer merged_loops.bedpe, cooltools dots, Mustache),
    else the file name (merged_loops*: Juicer HiCCUPS output), else unknown."""
    path = Path(rec['path'])
    with open(path) as handle:
        head = [handle.readline() for _ in range(2)]
    first = head[0].rstrip('\n').split('\t')
    if not head[0].strip():                                                 # an empty file (Juicer: nothing called)
        table = pd.DataFrame({c: pd.Series(dtype=str if c in ('chrom1', 'chrom2') else np.int64) for c in BEDPE})
        seen = ('Juicer HiCCUPS (file name merged_loops*; the file is empty: no loop called)'
                if path.name.startswith('merged_loops') else None)
    elif first[0].lstrip('#') == 'chr1' and 'fdrDonut' in first:            # Juicer merged_loops.bedpe
        table = pd.read_csv(path, sep='\t', comment=None, skiprows=[1] if head[1].startswith('#') else None)
        table.columns = [c.lstrip('#') for c in table.columns]
        table = table.rename(columns={'chr1': 'chrom1', 'x1': 'start1', 'x2': 'end1', 'chr2': 'chrom2', 'y1': 'start2',
                                      'y2': 'end2'})
        table = table.drop(columns=[c for c in _hiccups.DROP if c in table.columns])
        version = head[1].strip('# \n') if head[1].startswith('#') else ''
        seen = f'Juicer HiCCUPS (merged_loops.bedpe columns{", " + version if version else ""})'
    elif 'la_exp.donut.value' in first:                                    # cooltools dots
        table = pd.read_csv(path, sep='\t')
        table = table[[c for c in BEDPE + DOTS_COLUMNS if c in table.columns and c != 'region']]
        seen = 'cooltools dots (la_exp columns)'
    elif first[:3] == ['BIN1_CHR', 'BIN1_START', 'BIN1_END']:                # Mustache
        table = pd.read_csv(path, sep='\t').rename(columns=dict(zip(
            ['BIN1_CHR', 'BIN1_START', 'BIN1_END', 'BIN2_CHROMOSOME', 'BIN2_START', 'BIN2_END'], BEDPE)))
        seen = 'Mustache (BIN1_CHR/DETECTION_SCALE columns)'
    else:                                                                   # a plain BEDPE
        table = pd.read_csv(path, sep='\t', header=None, comment='#', usecols=range(6), names=BEDPE)
        seen = ('Juicer HiCCUPS (file name merged_loops*; the file has no caller columns)'
                if path.name.startswith('merged_loops') else None)
    caller = rec.get('algorithm') or seen or 'not stated (a plain BEDPE without a caller in the registry)'
    facts = {'caller': caller, 'source': 'registered', 'registered_file': str(path),
             'caller_from': 'registry algorithm' if rec.get('algorithm') else 'file columns or name' if seen else 'none',
             **{f'registered_{k}': rec[k] for k in ('resolution', 'normalization') if k in rec},
             'tool': 'none: the registered calls are read, nothing is called'}
    for c in ('start1', 'end1', 'start2', 'end2'):
        table[c] = table[c].astype(np.int64)
    return table, facts


def agreement(registered, called, label):
    """(row, line): how far a registered list and a call of the same sample agree. Exact = the same six coordinates;
    near = both anchors within the wider of the two anchor widths (a call at another resolution or shifted by a bin)."""
    key = lambda t: set(map(tuple, t[BEDPE].astype(str).to_numpy()))
    exact = len(key(registered) & key(called))
    near_reg = 0
    for chrom, r in registered.groupby(registered.chrom1.astype(str)):
        c = called.loc[called.chrom1.astype(str) == chrom]
        if not len(c):
            continue
        rw, cw = (r.end1 - r.start1).to_numpy()[:, None], (c.end1 - c.start1).to_numpy()[None, :]
        tol = np.maximum(rw, cw)
        hit = ((np.abs(r.start1.to_numpy()[:, None] - c.start1.to_numpy()[None, :]) <= tol)
               & (np.abs(r.start2.to_numpy()[:, None] - c.start2.to_numpy()[None, :]) <= tol))
        near_reg += int(hit.any(axis=1).sum())
    n_r, n_c = len(registered), len(called)
    row = dict(sample=label, n_registered=n_r, n_called=n_c, n_shared_exact=exact, n_registered_only_exact=n_r - exact,
               n_called_only_exact=n_c - exact, n_registered_near_a_call=near_reg,
               frac_registered_shared_exact=exact / n_r if n_r else float('nan'),
               frac_called_shared_exact=exact / n_c if n_c else float('nan'),
               frac_registered_near_a_call=near_reg / n_r if n_r else float('nan'))
    line = (f'{n_r} registered loops, {n_c} called here; {exact} at the same coordinates ({n_r - exact} only registered, '
            f'{n_c - exact} only called), {near_reg} registered within one anchor width of a call')
    return row, line


def short_caller(caller):
    for name in ('HiCCUPS', 'cooltools dots', 'Mustache'):
        if name in caller:
            return name
    return 'unknown caller'


def hiccups_route(job, p, clr, chroms, out, log):
    tmp = Path(job['tmp'])
    res = sorted(int(r) for r in p['hiccups_resolutions'])
    threads = max(1, int(job.get('nproc', 1)))
    hic = (job['inputs'].get('hic') or None)
    gpu = job.get('backend') == 'cuda'
    facts = {'caller': 'HiCCUPS', 'tool': f'juicer_tools 1.22.01 hiccups{"" if gpu else " --cpu"} (CustardPy 3.6.1 image)',
             'resolutions': res, 'threads': threads, 'backend': 'cuda' if gpu else 'cpu',
             **({'gpu': job.get('gpu')} if gpu else {})}
    notes = []
    if hic and drawn_map(job['inputs']['map']):
        # an equal-depth branch: the map is a drawn cooler (map_draw), the .hic is the full-depth file; calling on the
        # .hic would repeat the full-depth calls under the equal-depth label
        notes.append('equal-depth branch: called on the drawn cooler (Juicer pre route), not on the full-depth .hic')
        facts['hic_file_ignored'] = 'equal-depth draw'
        hic = None
    norm = p['normalization']
    if hic:
        have = hic_normalizations(hic, res[0])
        if norm == 'auto':
            norm = 'SCALE' if 'SCALE' in have else 'KR' if 'KR' in have else None
            if norm is None:
                raise ValueError(f'the .hic {hic} holds neither SCALE nor KR (it has {have}); give normalization=')
        elif norm not in have:
            raise ValueError(f'the .hic {hic} has no {norm} vector (it has {have})')
        import hictkpy
        names = list(hictkpy.MultiResFile(str(hic))[res[0]].chromosomes())
        mapping = name_map(chroms, names)
        wanted = [mapping[c] for c in chroms if c in mapping] if p['chroms'] not in (None, 'all') else []
        rows, gaps, more, command = _hiccups.call(hic, tmp / 'hiccups', tmp, res, norm, wanted, threads, log, gpu=gpu)
        facts.update(input='the sample\'s own .hic', hic=str(hic), normalization=norm, command=command)
    else:
        if clr.binsize != res[0]:
            raise ValueError(f'HiCCUPS on a cooler reads the raw counts of the {res[0]} bp layer (the finest of '
                             f'hiccups_resolutions); the map is at {clr.binsize} bp: give resolution={res[0]}')
        norm = 'KR' if norm == 'auto' else norm
        uri = job['inputs']['map']
        hic_path, plan, gaps, more = _hiccups.prepare_cooler(uri, tmp, res, norm, log)
        wanted = chroms if p['chroms'] not in (None, 'all') else []
        rows, gaps2, more2, command = _hiccups.call(hic_path, tmp / 'hiccups', tmp, res, norm, wanted, threads, log,
                                                    plan=plan, gpu=gpu)
        known = {(g['chrom'], g['resolution']) for g in gaps}
        gaps += [g for g in gaps2 if (g['chrom'], g['resolution']) not in known]
        more += more2
        facts.update(input=f'raw cis pixels of the {res[0]} bp cooler layer, Juicer pre -d -k {norm} -r '
                           f'{",".join(map(str, res))}', normalization=norm, command=command,
                     java_heap_gb=plan['heap_gb'], java_heap_need_gb=plan['need_gb'], cis_pixels=plan['cis_pixels'])
        hic_path.unlink()
    notes += more
    loops = pd.DataFrame(rows)
    if not len(loops):
        loops = pd.DataFrame(columns=BEDPE)
    for c in ('start1', 'end1', 'start2', 'end2'):
        loops[c] = loops[c].astype(np.int64)
    extra = [c for c in loops.columns if c not in BEDPE]
    for c in extra:
        loops[c] = pd.to_numeric(loops[c], errors='coerce')
    if gaps:
        facts['not_called'] = gaps
        for g in gaps:
            notes.append(f'no loops called on {g["chrom"] or "every chromosome"} at {_hiccups.kb(g["resolution"])}: '
                         f'{g["because"]}')
    return loops, facts, notes


def dots_route(job, p, clr, chroms):
    import cooltools
    view = view_of(clr, chroms, arms_view(clr, job['references'].get('arms'), chroms, 'arms')
                   if p['view'] == 'arms' else None)
    expected = cis_expected(clr, view, p['weight'], nproc=int(job.get('nproc', 1)))
    view_a, expected_a = aliased(view, expected)
    raw = cooltools.dots(clr, expected=expected_a, expected_value_col='balanced.avg', clr_weight_name=p['weight'],
                         view_df=view_a, max_loci_separation=int(p['max_loci_separation']),
                         max_nans_tolerated=int(p['max_nans_tolerated']), n_lambda_bins=int(p['n_lambda_bins']),
                         lambda_bin_fdr=float(p['lambda_bin_fdr']), clustering_radius=int(p['clustering_radius']),
                         nproc=int(job.get('nproc', 1)))
    raw = raw.loc[raw.chrom1.eq(raw.chrom2) & raw.chrom1.isin(chroms)].reset_index(drop=True)
    keep = [c for c in DOTS_COLUMNS if c in raw.columns and c != 'region']
    loops = raw[BEDPE + keep].copy()
    facts = {'caller': 'cooltools dots', 'tool': f'cooltools {cooltools.__version__} dots', 'resolution': int(clr.binsize),
             'view': p['view'], 'weight': p['weight'],
             'expected': 'cooltools expected_cis per region, unsmoothed balanced.avg, masked below the weight\'s ignore_diags',
             'dots_parameters': {k: p[k] for k in ('lambda_bin_fdr', 'max_loci_separation', 'clustering_radius',
                                                   'n_lambda_bins', 'max_nans_tolerated')}}
    return loops, facts, []


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    chroms = chroms_of(clr, p['chroms'])
    registered = job['inputs'].get('registered_loop')
    beside_of = job['inputs'].get('beside_of')      # set: this is the registered reading beside a call
    caller = p['caller']
    if caller == 'auto':
        caller = 'registered' if registered else 'hiccups'
    with open(out / 'tool.log', 'w') as log:
        if caller == 'registered':
            if not registered:
                raise ValueError('caller registered reads the registered loop calls (registry files.features.loop), '
                                 'and this sample has none bound: hicrun binds them only when every compared sample '
                                 'has them, and when an equal-depth branch runs they are read beside the call (the '
                                 "result's beside reading), not as the main reading; give depth_draws=0 to read them "
                                 'as the main reading')
            loops, facts = read_registered(registered)
            notes = [f'read the registered loop calls ({facts["caller"]}; {facts["registered_file"]}): nothing was called'
                     + ('; the reading beside the call, not its main columns' if beside_of is not None else
                        '' if p['caller'] == 'registered' else "; caller='hiccups' calls them here instead")]
        elif caller == 'hiccups':
            loops, facts, notes = hiccups_route(job, p, clr, chroms, out, log)
        elif caller == 'dots':
            loops, facts, notes = dots_route(job, p, clr, chroms)
        else:
            raise ValueError(f"caller is 'auto', 'registered', 'hiccups' or 'dots', got {p['caller']!r}")
    facts.setdefault('source', 'called')
    if p['caller'] == 'auto':
        facts['caller_rule'] = ('auto: registered loop calls were bound, so they were read' if registered else
                                'auto: no registered loop calls bound, so HiCCUPS called them')
    loops = loops.loc[loops.chrom1.astype(str).eq(loops.chrom2.astype(str))].reset_index(drop=True)
    loops, n_unknown, mapping = spelled(loops, clr)     # the .hic may spell chromosomes '1' where the map has 'chr1'
    if n_unknown:
        notes.append(f'{n_unknown} calls on chromosomes the map does not have were left out')
    if caller == 'registered':
        outside = ~loops.chrom1.isin(chroms)
        if outside.any():
            notes.append(f'{int(outside.sum())} registered calls on chromosomes outside chroms={p["chroms"]!r} were '
                         'left out')
        loops = loops.loc[~outside].reset_index(drop=True)
    n_called = len(loops)
    loops = loops.drop_duplicates(BEDPE).reset_index(drop=True)
    loops.insert(6, 'feature_id', feature_ids(loops))
    loops.insert(7, 'length_bp', loop_length(loops) if len(loops) else [])
    loops.insert(8, 'resolution_bp', (loops.end1 - loops.start1).to_numpy(int) if len(loops) else [])
    loops['selected_on'] = job.get('label') or 'unknown'     # called on this map (_loops: selected_on)
    loops.to_csv(out / 'loops.tsv', sep='\t', index=False)
    stats = length_stats(loops)
    # the caller column names who called the loops; registered calls say so (a registered list of another caller is
    # not a HiCCUPS call); the tables of a called set are as before the registered route (heavy version 1)
    name = (facts['caller'] if facts['source'] == 'called' else
            f'{short_caller(facts["caller"])} (registered{", lab" if beside_of is not None else ""})')
    # the widest anchor of the calls: two lengths closer than it are within the calls' precision (the reading's
    # least_difference); missing with no loop
    stats['anchor_bin_bp'] = int(loops.resolution_bp.max()) if len(loops) else np.nan
    summary = pd.DataFrame([dict(sample=job['label'], caller=name, **stats)])
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False)
    tables = {'loops': out / 'loops.tsv', 'summary': out / 'summary.tsv', 'resolution': out / 'resolution.tsv'}
    if beside_of is not None and facts['source'] == 'registered':
        if beside_of.get('loops'):
            called = pd.read_csv(beside_of['loops'], sep='\t', usecols=BEDPE)
            row, line = agreement(loops, called, job['label'])
            pd.DataFrame([dict(caller=name, **row)]).to_csv(out / 'agreement.tsv', sep='\t', index=False)
            tables['agreement'] = out / 'agreement.tsv'
            facts['beside'] = f'{name}: {line}'
        else:
            facts['beside'] = f'{name}: {len(loops)} registered loops (the call beside it failed, nothing to compare)'
    resolution_mix(loops).to_csv(out / 'resolution.tsv', sep='\t', index=False)
    facts.update(n_called=int(n_called), n_duplicate_coordinates=int(n_called - len(loops)), chroms=chroms,
                 deduplication='identical BEDPE coordinates count once; nothing else is merged',
                 seconds=timer.seconds())
    if not len(loops):
        notes.append('the caller found no loop: n_loops is 0 and the length statistics are missing')
    write_result(job, tables=tables, files={'tool_log': out / 'tool.log'},
                 facts=facts, notes=notes)


if __name__ == '__main__':
    main()
