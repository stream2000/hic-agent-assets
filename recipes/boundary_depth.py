"""boundary_insulation_change: each sample's insulation depth (-log2 insulation score, higher = stronger boundary) at one
fixed boundary set, and at boundaries called in another sample (held out). Per-sample values; hicrun.compare compares
conditions.

Inputs: tracks ([{label, path, group}] insulation_track tables, one window and resolution); boundaries (optional): the
fixed set (a reference_boundaries result, one sample's insulation_track, or a table with chrom/start).
Params: reference_condition (the condition whose samples call the held-out positions), held_out (bool).

Given set: the positions evaluable in every track (joint); per sample the median and mean depth there; a sample whose
map was used to call the set is flagged self_called (its depth there reads high: it was selected on it).
Held out: each sample A of reference_condition is a caller: its
evaluable calls, kept where every other sample is evaluable, and every other sample's median depth there (A itself is
not measured there). A sample's held-out depth is the mean over its callers; a reference condition with one sample
measures it at its own calls (flagged self_called).

Outputs: summary.tsv (one row per sample), positions.tsv (each fixed position with every sample's depth and joint),
by_caller.tsv (held out: one row per caller and measured sample), by_chrom.tsv (median_depth and held_out_median_depth
of each sample per chromosome, on the same positions: the blocks of one map, for an order between conditions of one
map each)."""
import numpy as np
import pandas as pd

from _boundary import calls, depth_matrix, fixed_positions, read_tracks
from _boundary_calls import as_positions, check_window
from _hic import Timer, read_job, write_result


def held_out(tracks, groups, reference, per_chrom):
    """One row per caller and measured sample; `per_chrom` gets the same median per chromosome."""
    callers = [s for s in tracks if groups[s] == reference]
    if not callers:
        raise ValueError(f'reference_condition {reference!r} has no track (conditions: {sorted(set(groups.values()))})')
    rows = []
    alone = len(callers) == 1
    for a in callers:
        pos = calls(tracks[a])
        measured = [s for s in tracks if s != a] + ([a] if alone else [])
        depth, ok = depth_matrix({s: tracks[s] for s in measured}, pos)
        joint = ok.all(axis=1).to_numpy()
        chrom = pos['chrom'].astype(str).to_numpy()
        for s in measured:
            d = depth[s].to_numpy()[joint]
            rows.append({'calling_sample': a, 'sample': s, 'condition': groups[s], 'n_calls': len(pos),
                         'n_positions': int(joint.sum()), 'median_depth': float(np.median(d)) if d.size else np.nan,
                         'mean_depth': float(d.mean()) if d.size else np.nan, 'self_called': s == a})
            for c in dict.fromkeys(chrom[joint]):
                dc = depth[s].to_numpy()[joint & (chrom == c)]
                per_chrom.append({'calling_sample': a, 'sample': s, 'chrom': c, 'median_depth': float(np.median(dc))})
    return pd.DataFrame(rows)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    tracks, groups, window, size = read_tracks(job['inputs']['tracks'])
    check_window(p, window, size, 'boundary_insulation_change')
    spec = job['inputs'].get('boundaries')
    reference = p.get('reference_condition')
    if spec is None and not (p['held_out'] and reference):
        raise ValueError('give boundaries= (a fixed boundary set: reference_boundaries of the reference condition, one '
                         'sample\'s insulation_track, or a positions table) or held_out=true with reference_condition=')
    facts, notes = {'window_bp': window, 'bin_size': size, 'samples': list(tracks)}, []
    rows = {s: {'sample': s, 'condition': groups[s], 'window_bp': window} for s in tracks}
    tables = {}
    by_chrom = {}      # (sample, chrom): {median_depth, held_out_median_depth}, the summary's readings per chromosome
    if spec is not None:
        given = as_positions(spec, size)
        pos, called_on, source = ((given[0], [], given[1]) if given is not None else fixed_positions(spec, size))
        depth, ok = depth_matrix(tracks, pos)
        joint = ok.all(axis=1).to_numpy()
        table = pos.copy()
        for s in tracks:
            table[s] = depth[s].to_numpy()
        table['joint'] = joint
        table.to_csv(out / 'positions.tsv', sep='\t', index=False, float_format='%.17g')
        tables['positions'] = out / 'positions.tsv'
        chrom = pos['chrom'].astype(str).to_numpy()
        for s in tracks:
            for c in dict.fromkeys(chrom[joint]):
                by_chrom.setdefault((s, c), {})['median_depth'] = float(np.median(depth[s].to_numpy()[joint & (chrom == c)]))
            d = depth[s].to_numpy()[joint]
            rows[s].update(positions='given', n_set=len(pos), n_positions=int(joint.sum()),
                           n_evaluable_own=int(ok[s].sum()), median_depth=float(np.median(d)) if d.size else np.nan,
                           mean_depth=float(d.mean()) if d.size else np.nan, self_called=s in called_on)
        facts.update(positions_source=source, called_on=called_on, n_set=len(pos), n_joint=int(joint.sum()))
        if called_on:
            notes.append(f'the fixed set was called on {";".join(called_on)}: their depth there is read where the set was '
                         'selected and reads high (self_called); the held-out columns avoid that')
        if not joint.any():
            short = min(tracks, key=lambda s: ok[s].sum())
            notes.append(f'no position of the set is evaluable in every track; fewest: {short} ({int(ok[short].sum())} of '
                         f'{len(pos)})')
    if p['held_out'] and reference:
        per_chrom = []
        by = held_out(tracks, groups, reference, per_chrom)
        if per_chrom:          # a sample's held-out depth on a chromosome: the mean over its callers, as the summary
            pc = pd.DataFrame(per_chrom).groupby(['sample', 'chrom'], sort=False).median_depth.mean()
            for (s, c), v in pc.items():
                by_chrom.setdefault((s, c), {})['held_out_median_depth'] = float(v)
        by.to_csv(out / 'by_caller.tsv', sep='\t', index=False, float_format='%.17g')
        tables['by_caller'] = out / 'by_caller.tsv'
        for s in tracks:
            mine = by[(by['sample'] == s) & by.median_depth.notna()]
            rows[s].update(held_out_median_depth=float(mine.median_depth.mean()) if len(mine) else np.nan,
                           held_out_n_callers=len(mine), held_out_callers=';'.join(mine.calling_sample),
                           held_out_self_called=bool(mine.self_called.any()) if len(mine) else False)
        facts['held_out'] = {'reference_condition': reference,
                             'callers': sorted(set(by.calling_sample)) if len(by) else []}
        if len(facts['held_out']['callers']) == 1:
            notes.append(f'{reference} has one sample: it is measured at its own calls (held_out_self_called), which '
                         'favours it')
    elif p['held_out']:
        notes.append('held-out depth not computed: give reference_condition= (the condition whose samples call the '
                     'positions)')
    summary = pd.DataFrame(list(rows.values()))
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    if by_chrom:
        pd.DataFrame([{'sample': s, 'chrom': c, **v} for (s, c), v in by_chrom.items()]).to_csv(
            out / 'by_chrom.tsv', sep='\t', index=False, float_format='%.17g')
        tables['by_chrom'] = out / 'by_chrom.tsv'
    facts['seconds'] = timer.seconds()
    facts['definition'] = ('insulation depth = -log2 insulation score of the track (higher = stronger boundary); '
                           'median over the positions evaluable in every measured track')
    write_result(job, tables={'summary': out / 'summary.tsv', **tables}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
