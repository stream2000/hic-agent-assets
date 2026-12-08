"""boundary_insulation_change: each sample's insulation depth (-log2 insulation score, higher = stronger boundary) at one
fixed boundary set, and at boundaries called in another sample (held out). Per-sample values; hicrun.compare compares
conditions.

Inputs: tracks ([{label, path, group}] insulation_track tables, one window and resolution); boundaries (optional): the
fixed set (a reference_boundaries result, one sample's insulation_track, or a table with chrom/start).
Params: reference_condition (the condition whose samples call the held-out positions), held_out (bool),
baseline_condition (optional: the condition a recovery is counted from).

Given set: the positions evaluable in every track (joint); per sample the median and mean depth there. Which maps the
set was selected on (_selection: the table's selected_on column, the sample of one sample's calls, else unknown, or
selected_on=) against the maps read: per sample the selection columns (n_selected_high ... selected_on_read_mixed); a
map the set was selected on reads high there.
Held out: each sample A of reference_condition is a caller: its
evaluable calls, kept where every other sample is evaluable, and every other sample's median depth there (A itself is
not measured there). A sample's held-out depth is the mean over its callers; a reference condition with one sample
measures it at its own calls (held_out_ selection columns: selected on the map read).

Local dip (beside each depth): at the same positions, the lower of the highest log2 insulation scores within one window
(flank_windows times the track's square) on each side of the bin, minus the score at the bin: the dip against its own flanks rather than
against the chromosome mean the score is scaled to (like cooltools' boundary strength, a minimum's prominence, here
bounded to one window and read at the fixed bin). Where the flanks' own score moves against the chromosome mean (the
domains around the boundary gain or lose contacts), the two readings move differently.

Flank level: at each position the lower flank maximum itself (score units), so depth = local dip - flank level; a
centre depth and a local dip that move apart do so by the flank level. Background: each reading over every evaluable
bin of the sample's track (what it gives where no boundary was selected; the local dip is above 0 there, as the highest
of many noisy flank scores sits above the bin). Second window: with tracks_beside (the tracks at window_beside, made by
the core), the depth and the local dip at the same sets again, in by_window.tsv (one row per sample and window).

Recovery per boundary (recovery.tsv, with held-out positions and a reference of two samples or more): at each
reference caller's positions, each other condition's local dip (mean over its samples) as a share of the reference's
(mean over its other samples); with baseline_condition, the gain from the baseline as a share of the reference's gain.
Shares of positions under the low cut, 1/2 and the high cut of split_at (1/3, 2/3: not recovered, partly, recovered;
_boundary.split_counts), with the same rule on single samples of the condition and on one reference sample against its
others (what the rule gives where nothing changed).

Outputs: summary.tsv (one row per sample), positions.tsv (each fixed position with every sample's depth and joint),
by_caller.tsv (held out: one row per caller and measured sample), by_chrom.tsv (median_depth, held_out_median_depth and
their local dips of each sample per chromosome, on the same positions: the blocks of one map, for an order between conditions of one
map each), parts.tsv (the same per chromosome part where the tracks' chromosomes fall in more than one: the autosomes
and X apart)."""
import numpy as np
import pandas as pd

from _boundary import (calls, depth_matrix, fixed_positions, local_depth, local_depth_all, read_tracks, split_counts,
                       split_cuts)
from _boundary_calls import check_window
from _hic import Timer, part_of, read_job, split_parts, write_result
from _selection import COLUMNS, attach, join, selection_read
from _stats import block_interval


def med(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else np.nan


def held_out(tracks, groups, reference, per_chrom, flank, parts=None):
    """One row per caller and measured sample (the depth and the local dip, and the selection columns of _selection:
    the caller's calls are selected on its map, read on the others and, with one caller, on its own); `per_chrom` gets
    the same medians per chromosome (chrom) and per chromosome part (part, where `parts` holds more than one)."""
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
        read = selection_read({i: a for i in range(int(joint.sum()))}, measured)
        for s in measured:
            d = depth[s].to_numpy()[joint]
            local = local_depth(tracks[s], pos, flank)
            level = local - depth[s].to_numpy()        # the lower flank maximum, score units
            rows.append({'calling_sample': a, 'sample': s, 'condition': groups[s], 'n_calls': len(pos),
                         'n_positions': int(joint.sum()), 'median_depth': float(np.median(d)) if d.size else np.nan,
                         'mean_depth': float(d.mean()) if d.size else np.nan, 'median_local_depth': med(local[joint]),
                         'median_flank_level': med(level[joint]), **read[s]})
            for key, c, on in blocks(chrom, joint, parts):
                per_chrom.append({'calling_sample': a, 'sample': s, key: c,
                                  'median_depth': float(np.median(depth[s].to_numpy()[on])),
                                  'median_local_depth': med(local[on])})
    return pd.DataFrame(rows)


def blocks(chrom, joint, parts=None):
    """(key, name, mask) of each chromosome holding joint positions, then of each chromosome part (_hic.split_parts:
    the autosomes and X apart) holding some."""
    for c in dict.fromkeys(chrom[joint]):
        yield 'chrom', c, joint & (chrom == c)
    of = np.asarray(part_of(chrom, parts or {}), dtype=object)
    for name in parts or {}:
        if (joint & (of == name)).any():
            yield 'part', name, joint & (of == name)


def at_window(tracks, groups, spec, size, reference, held, flank):
    """{sample: the summary readings} on one set of tracks (the second window's, for by_window.tsv): the depth and the
    local dip at the given set's joint positions and at the held-out positions, as in the summary."""
    out = {s: {} for s in tracks}
    if spec is not None:
        pos = fixed_positions(spec, size)[0]
        depth, ok = depth_matrix(tracks, pos)
        joint = ok.all(axis=1).to_numpy()
        for s in tracks:
            local = local_depth(tracks[s], pos, flank)
            out[s].update(median_depth=med(depth[s].to_numpy()[joint]), median_local_depth=med(local[joint]))
    if held and reference:
        by = held_out(tracks, groups, reference, [], flank)
        for s in tracks:
            mine = by[(by['sample'] == s) & by.median_depth.notna()]
            out[s].update(held_out_median_depth=float(mine.median_depth.mean()) if len(mine) else np.nan,
                          held_out_median_local_depth=float(mine.median_local_depth.mean()) if len(mine) else np.nan)
    return out


NEAR_FLOOR = 2          # a sample whose local dip is within this many times its floor at ordinary bins is named
SPLIT = ('not_recovered', 'partly_recovered', 'recovered')    # under the low cut, between the cuts, at least the high cut


def recovery(tracks, groups, reference, baseline, flank, floor, cuts, side='lower'):
    """Per boundary, how much of the reference condition's dip each other condition reaches (recovery.tsv): at the
    held-out positions of each reference caller, the local dip of a condition (mean over its samples) against the
    reference's (mean over its other samples). With a baseline condition: the gain from the baseline as a share of the
    reference's gain, (B - C) / (A - C); without one, or beside it: the end-point ratio B / A. Positions: the reference
    dip above its floor (and, for the gain, above the baseline's). Calibration: each single sample of the condition, and
    each single other reference sample against the remaining ones, on the positions where those remaining ones pass the
    same rule (what the rule gives where nothing changed). With two reference samples that floor is the other sample
    against the calling one (reference_floor_on selecting: the calling sample's dip at its own calls runs deep by
    selection, so the ratio runs low and the floor leans high). The three-way split (`cuts`, _boundary.split_cuts) and
    the share under 1/2, averaged over the callers. None when the reference has fewer than two samples. side: the
    dip's flank rule (local_depth: lower, both flanks rise above the bin; higher, one is enough); main is the lower
    rule's gain (with a baseline) or ratio."""
    callers = [s for s in tracks if groups[s] == reference]
    if len(callers) < 2:
        return None
    conds = [c for c in dict.fromkeys(groups[s] for s in tracks) if c not in (reference, baseline)]
    acc = {}

    def under(r):
        """Shares of the readable positions under the low cut, between the cuts and at least the high cut
        (split_counts), and under 1/2."""
        low, mid, high, _ = split_counts(r, cuts)
        n = low + mid + high
        return [low / n, mid / n, high / n, float(np.mean(r[np.isfinite(r)] < 0.5))] if n else [np.nan] * 4
    for a in callers:
        pos = calls(tracks[a])
        measured = [s for s in tracks if s != a]
        _, ok = depth_matrix({s: tracks[s] for s in measured}, pos)
        joint = ok.all(axis=1).to_numpy()
        if not joint.any():
            continue
        dip = {s: local_depth(tracks[s], pos, flank, side)[joint] for s in measured}
        chrom = pos.chrom.astype(str).to_numpy()[joint]
        others = [s for s in callers if s != a]
        mean = lambda ss: np.mean([dip[s] for s in ss], axis=0)
        C = mean([s for s in measured if groups[s] == baseline]) if baseline else None
        rules = [('gain', C), ('ratio', None)] if C is not None else [('ratio', None)]

        def eligible_on(A, low, base):
            """The positions a reference dip A is read on: above its floor (and the baseline's)."""
            keep = np.isfinite(A) & (A > low)
            if base is not None:
                keep &= np.isfinite(base) & (A > base)
            return A, keep

        def eligible(ref_samples, base):
            """eligible_on for the mean over ref_samples, against their mean floor."""
            return eligible_on(mean(ref_samples), np.mean([floor[s] for s in ref_samples]), base)

        for rule, base in rules:
            A, keep = eligible(others, base)
            frac = ((lambda x, ref, k: (x[k] - base[k]) / (ref[k] - base[k])) if base is not None else
                    (lambda x, ref, k: x[k] / ref[k]))
            self_rep = []
            for j in (others if len(others) > 1 else []):
                Aj, kj = eligible([o for o in others if o != j], base)
                self_rep.append(under(frac(dip[j], Aj, kj)))
            if len(others) == 1:        # two reference samples: the other against the calling one
                Aa, ka = eligible_on(local_depth(tracks[a], pos, flank, side)[joint], floor[a], base)
                self_rep.append(under(frac(dip[others[0]], Aa, ka)))
            for c in conds:
                bs = [s for s in measured if groups[s] == c]
                row = acc.setdefault((c, rule), {'n': [], 'cond': [], 'rep': [], 'self': [], 'blocks': []})
                row['n'].append(int(keep.sum()))
                r = frac(mean(bs), A, keep)
                row['cond'].append(under(r))
                ok = np.isfinite(r)
                row['blocks'].append(pd.DataFrame({'chrom': chrom[keep][ok], 'n': 1.0, 'third': r[ok] < cuts[0],
                                                   'two_thirds': r[ok] < cuts[1]}).groupby('chrom').sum())
                row['rep'].append(np.nanmean([under(frac(dip[b], A, keep)) for b in bs], axis=0))
                if self_rep:
                    row['self'].append(np.nanmean(self_rep, axis=0))
    out = []
    for (c, rule), v in acc.items():
        r = {'condition': c, 'against': reference, 'baseline': baseline if rule == 'gain' else '', 'rule': rule,
             'flank_rule': side,
             'role': ('beside' if rule != ('gain' if baseline else 'ratio') else 'main' if side == 'lower' else 'flank'),
             'n_callers': len(v['n']),
             'n_positions': float(np.mean(v['n'])),
             'reference_floor_on': 'held_out' if len(callers) > 2 else 'selecting'}
        for key, name in (('cond', ''), ('rep', '_replicate'), ('self', '_reference_replicate')):
            m = np.nanmean(v[key], axis=0) if v[key] else [np.nan] * 4
            for part, x in zip(SPLIT, m):
                r[f'share_{part}{name}'] = float(x)
            r[f'share_under_half{name}'] = float(m[3])
        for name, ci in split_intervals(v['blocks']).items():
            r[f'{name}_block_low'], r[f'{name}_block_high'] = (np.nan if x is None else x for x in (ci['low'], ci['high']))
        out.append(r)
    return pd.DataFrame(out)


def split_intervals(per_caller):
    """Chromosome-block intervals (_stats.block_interval) of the not-recovered and recovered shares: per chromosome and
    caller the positions read and those under 1/3 and 2/3; the share is the callers' mean of under / read, as in the
    table."""
    if not per_caller:
        return {}
    blocks = sorted(set().union(*(set(t.index) for t in per_caller)))
    sums = np.column_stack([t.reindex(blocks).fillna(0)[col].to_numpy(float)
                            for t in per_caller for col in ('n', 'third', 'two_thirds')])
    k = len(per_caller)

    def share(col, flip):
        def statistic(T):
            with np.errstate(invalid='ignore', divide='ignore'):
                x = np.mean([T[:, 3 * i + col] / T[:, 3 * i] for i in range(k)], axis=0)
            return 1 - x if flip else x
        return statistic

    return {'share_not_recovered': block_interval(sums, share(1, False), blocks=blocks),
            'share_recovered': block_interval(sums, share(2, True), blocks=blocks)}


def recoveries(tracks, groups, reference, baseline, flank, window, floor, cuts):
    """recovery() under both flank rules at one window (window_bp column); the higher rule's floor is its own dip at
    ordinary bins. None when the reference has fewer than two samples."""
    low = recovery(tracks, groups, reference, baseline, flank, floor, cuts, 'lower')
    if low is None:
        return None
    high_floor = {s: med(local_depth_all(tracks[s], flank, 'higher')[1]) for s in tracks}
    high = recovery(tracks, groups, reference, baseline, flank, high_floor, cuts, 'higher')
    return pd.concat([low, high], ignore_index=True).assign(window_bp=window)


RECOVERY_SAID = 8       # conditions the on_these_data sentences name; the rest are in recovery.tsv


def recovery_said(rec):
    """One sentence: the three-way split of each condition against the reference, the not-recovered share with its
    chromosome-block interval, under 1/2 in brackets. What one reference sample against its others gives stays in
    recovery.tsv."""
    main = rec[rec.role == 'main']
    if not len(main):
        return []
    r0 = main.iloc[0]
    rule = (f"regains under 1/3, 1/3 to 2/3 and at least 2/3 of {r0.against}'s gain from {r0.baseline}" if r0.rule == 'gain'
            else f"keeps under 1/3, 1/3 to 2/3 and at least 2/3 of {r0.against}'s dip")
    ci = lambda r: (f' [{r.share_not_recovered_block_low:.2f}-{r.share_not_recovered_block_high:.2f}]'
                    if np.isfinite(r.get('share_not_recovered_block_low', np.nan)) else '')
    each = '; '.join(f'{r.condition} {r.share_not_recovered:.2f}{ci(r)} / {r.share_partly_recovered:.2f} / '
                     f'{r.share_recovered:.2f} ({r.share_under_half:.2f})' for _, r in main.head(RECOVERY_SAID).iterrows())
    more = f'; {len(main) - RECOVERY_SAID} more in recovery.tsv' if len(main) > RECOVERY_SAID else ''
    label = ' [chromosome-block 95% interval]' if any(ci(r) for _, r in main.head(RECOVERY_SAID).iterrows()) else ''
    end = ('; the end point without the baseline (rule ratio) is in recovery.tsv'
           if r0.rule == 'gain' and (rec.rule == 'ratio').any() else '')
    said = [f"per boundary, of {r0.against}'s held-out boundaries ({r0.n_positions:.0f} with its dip above its floor), "
            f"the share where each condition {rule} (not recovered{label} / partly / as {r0.against}; under 1/2 in "
            f"brackets): {each}{more}{end}"]
    return said + other_readings(rec, main.head(RECOVERY_SAID))


def other_readings(rec, main):
    """One sentence: each condition's not-recovered share under the other flank rule and at the second window (the
    rows of recovery.tsv beside the main one, same rule), and whether any lies apart from the main share beyond both
    intervals (then the share depends on how the dip is read)."""
    if 'flank_rule' not in rec or 'window_bp' not in rec:
        return []
    w0 = int(main.window_bp.iloc[0])
    kb = lambda w: f'{int(w) // 1000} kb'
    name = lambda r: (f'{"one rising flank" if r.flank_rule == "higher" else "both flanks"}'
                      + ('' if int(r.window_bp) == w0 else f' at {kb(r.window_bp)}'))
    span = lambda r: (r.share_not_recovered_block_low, r.share_not_recovered_block_high)
    parts, apart, compared = [], {}, 0
    for _, m in main.iterrows():
        alt = rec[(rec.condition == m.condition) & (rec.rule == m.rule) & (rec.role != 'main')]
        if not len(alt):
            continue
        txt = []
        for _, r in alt.iterrows():
            lo, hi = span(r)
            iv = f' [{lo:.2f}-{hi:.2f}]' if np.isfinite(lo) else ''
            txt.append(f'{name(r)} {r.share_not_recovered:.2f}{iv}')
            mlo, mhi = span(m)
            if np.isfinite(lo) and np.isfinite(mlo):
                compared += 1
                if lo > mhi or hi < mlo:
                    apart.setdefault(m.condition, []).append(name(r))
        parts.append(f'{m.condition}: ' + ', '.join(txt))
    if not parts:
        return []
    which = '; '.join(f'{c} ({", ".join(v)})' for c, v in list(apart.items())[:6])
    verdict = (f'apart from the main share beyond both intervals for {which}: the share depends on how the '
               'dip is read. Both flanks asks whether the boundary again separates both neighbouring domains (a '
               'prominence, as cooltools reads it); one rising flank, whether an insulation step comes back at the '
               'position (the ΔIS form); the square sets which boundaries. Give the split with its flank rule and '
               'window, and these beside it' if apart else
               'within the intervals of the main share: the reading does not move it' if compared else '')
    return [f'not recovered read another way (main: both flanks at {kb(w0)}): ' + '; '.join(parts)
            + (f'; {verdict}' if verdict else '')]


def turned(a, b):
    """Pairs of conditions (by their mean over samples) that two readings order the other way: (pairs, compared)."""
    x = pd.DataFrame({'a': a, 'b': b}).dropna()
    names, out = list(x.index), []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            da, db = x.a.iloc[i] - x.a.iloc[j], x.b.iloc[i] - x.b.iloc[j]
            if da * db < 0:
                out.append(f'{names[i]} against {names[j]}')
    return out, len(names) * (len(names) - 1) // 2


def close_pairs(frame, col, floor_col, most=3):
    """'; ... differ by less than their floors ...': pairs of conditions (means over samples) whose local dips differ by
    less than their floors at ordinary bins differ: the floor is what the dip reads where no boundary is, so such an order
    can come from the maps' noise rather than the boundaries."""
    m = frame.groupby('condition', sort=False)[[col, floor_col]].mean().dropna()
    names, out = list(m.index), []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = m.iloc[i], m.iloc[j]
            if abs(a[col] - b[col]) < abs(a[floor_col] - b[floor_col]):
                out.append(f'{names[i]} and {names[j]} ({a[col]:.3g}, {b[col]:.3g})')
    if not out:
        return ''
    return ('; their dips differ by less than their floors do, so the order may be the floor\'s: ' + '; '.join(out[:most])
            + (f'; {len(out) - most} more pairs' if len(out) > most else ''))


def on_these_data(rows, wrows, window, window_beside):
    """What this call's own values say about which reading fits (facts on_these_data, under the main reading): do the
    depth and the local dip order the conditions alike (else the flank level parts them), does the local dip clear its
    floor at ordinary bins, and does the second window order the conditions as the first."""
    out = []
    held = any(np.isfinite(r.get('held_out_median_depth', np.nan)) for r in rows.values())
    pre = 'held_out_' if held else ''
    where = 'held-out positions' if held else 'given set'
    frame = pd.DataFrame(list(rows.values()))
    cond = lambda col: frame.groupby('condition', sort=False)[col].mean() if col in frame else pd.Series(dtype=float)
    say = lambda pairs, n: ('alike' if not pairs else f'the other way in {len(pairs)} of {n} pairs of conditions ('
                            + '; '.join(pairs[:3]) + ('; ...' if len(pairs) > 3 else '') + ')')
    depth, local = cond(pre + 'median_depth'), cond(pre + 'median_local_depth')
    if depth.notna().sum() >= 2 and local.notna().sum() >= 2:
        pairs, n = turned(depth, local)
        level = frame[pre + 'median_flank_level'] if pre + 'median_flank_level' in frame else pd.Series(dtype=float)
        out.append(f'the depth and the local dip at the {where} order the conditions ' + say(pairs, n)
                   + (f': the flank level ({level.min():.3g} to {level.max():.3g} over the samples) parts them; the '
                      'depth follows the domains around the boundaries, the local dip does not' if pairs else ''))
    loc, floor = frame.get(pre + 'median_local_depth'), frame.get('background_median_local_depth')
    if loc is not None and floor is not None and loc.notna().any() and floor.notna().any():
        low = frame.loc[loc <= NEAR_FLOOR * floor, 'sample'].tolist()
        out.append(f'the local dip at the {where} is {loc.min():.3g} to {loc.max():.3g} over the samples, its floor at '
                   f'ordinary bins {floor.min():.3g} to {floor.max():.3g}'
                   + (f'; within {NEAR_FLOOR:g} times its own floor in {", ".join(low[:6])}' + (', ...' if len(low) > 6 else '')
                      + ': most of their dip is what an ordinary bin shows, so their order against each other is not '
                      'read from it' if low else '')
                   + close_pairs(frame, pre + 'median_local_depth', 'background_median_local_depth'))
    if wrows:
        w = pd.DataFrame(wrows)
        col = pre + 'median_depth'
        at = lambda bp: w[w.window_bp == bp].groupby('condition', sort=False)[col].mean()
        if at(window).notna().sum() >= 2:
            pairs, n = turned(at(window), at(window_beside))
            out.append(f'at the second window ({window_beside // 1000} kb) the {"held-out " if held else ""}depth '
                       + (f'orders the conditions as at {window // 1000} kb' if not pairs else
                          f'orders the conditions {say(pairs, n)} against {window // 1000} kb'))
    return out


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    tracks, groups, window, size = read_tracks(job['inputs']['tracks'])
    check_window(p, window, size, 'boundary_insulation_change')
    flank_of = lambda w: max(1, int(round(float(p['flank_windows']) * w / size)))   # bins to each side of the dip
    flank = flank_of(window)
    cuts = split_cuts(p['split_at'])
    spec = job['inputs'].get('boundaries')
    reference = p.get('reference_condition')
    if spec is None and not (p['held_out'] and reference):
        raise ValueError('give boundaries= (a fixed boundary set: reference_boundaries of the reference condition, one '
                         'sample\'s insulation_track, or a positions table) or held_out=true with reference_condition=')
    facts, notes = {'window_bp': window, 'bin_size': size, 'samples': list(tracks)}, []
    rows = {s: {'sample': s, 'condition': groups[s], 'window_bp': window} for s in tracks}
    tables = {}
    by_chrom = {}      # (sample, chrom): {median_depth, held_out_median_depth}, the summary's readings per chromosome
    by_part = {}       # (sample, part): the same per chromosome part, where the tracks' chromosomes fall in more than one
    parts = split_parts(dict.fromkeys(c for t in tracks.values() for c in t.chrom.astype(str)))
    into = {'chrom': by_chrom, 'part': by_part}
    if spec is not None:
        pos, marks, source = fixed_positions(spec, size)
        if p.get('selected_on') not in (None, 'auto'):           # the caller's value holds for every position
            marks, source = [join(p['selected_on'])] * len(pos), f'{source}; selected_on given'
        depth, ok = depth_matrix(tracks, pos)
        joint = ok.all(axis=1).to_numpy()
        local = {s: local_depth(tracks[s], pos, flank) for s in tracks}
        level = {s: local[s] - depth[s].to_numpy() for s in tracks}
        table = pos.copy()
        for s in tracks:
            table[s] = depth[s].to_numpy()
        table['joint'] = joint
        table.to_csv(out / 'positions.tsv', sep='\t', index=False, float_format='%.17g')
        tables['positions'] = out / 'positions.tsv'
        chrom = pos['chrom'].astype(str).to_numpy()
        for s in tracks:
            for key, c, on in blocks(chrom, joint, parts):
                into[key].setdefault((s, c), {}).update(median_depth=float(np.median(depth[s].to_numpy()[on])),
                                                        median_local_depth=med(local[s][on]))
            d = depth[s].to_numpy()[joint]
            rows[s].update(positions='given', n_set=len(pos), n_positions=int(joint.sum()),
                           n_evaluable_own=int(ok[s].sum()), median_depth=float(np.median(d)) if d.size else np.nan,
                           mean_depth=float(d.mean()) if d.size else np.nan, median_local_depth=med(local[s][joint]),
                           median_flank_level=med(level[s][joint]))
        facts.update(positions_source=source, n_set=len(pos), n_joint=int(joint.sum()))
        # the maps the set was selected on, against the maps read (_selection): a member reads high where it selected
        attach([rows[s] for s in tracks], {i: m for i, (m, j) in enumerate(zip(marks, joint)) if j}, list(tracks),
               facts, notes, unit='boundaries')
        if not joint.any():
            short = min(tracks, key=lambda s: ok[s].sum())
            notes.append(f'no position of the set is evaluable in every track; fewest: {short} ({int(ok[short].sum())} of '
                         f'{len(pos)})')
    if p['held_out'] and reference:
        per_chrom = []
        by = held_out(tracks, groups, reference, per_chrom, flank, parts)
        for key in ('chrom', 'part') if per_chrom else ():
            # a sample's held-out depth on a chromosome (a part): the mean over its callers, as the summary
            pc = pd.DataFrame([r for r in per_chrom if key in r])
            if not len(pc):
                continue
            pc = pc.groupby(['sample', key], sort=False)[['median_depth', 'median_local_depth']].mean()
            for (s, c), v in pc.iterrows():
                into[key].setdefault((s, c), {}).update(held_out_median_depth=float(v.median_depth),
                                                        held_out_median_local_depth=float(v.median_local_depth))
        by.to_csv(out / 'by_caller.tsv', sep='\t', index=False, float_format='%.17g')
        tables['by_caller'] = out / 'by_caller.tsv'
        for s in tracks:
            mine = by[(by['sample'] == s) & by.median_depth.notna()]
            rows[s].update(held_out_median_depth=float(mine.median_depth.mean()) if len(mine) else np.nan,
                           held_out_median_local_depth=float(mine.median_local_depth.mean()) if len(mine) else np.nan,
                           held_out_median_flank_level=float(mine.median_flank_level.mean()) if len(mine) else np.nan,
                           held_out_n_callers=len(mine), held_out_callers=';'.join(mine.calling_sample),
                           **{f'held_out_{c}': int(mine[c].max() if c.endswith('mixed') else mine[c].sum())
                              if len(mine) else 0 for c in COLUMNS})
        facts['held_out'] = {'reference_condition': reference,
                             'callers': sorted(set(by.calling_sample)) if len(by) else []}
        if len(facts['held_out']['callers']) == 1:
            notes.append(f'{reference} has one sample: it is measured at its own calls (held_out_n_selected_high), '
                         'which favours it')
    elif p['held_out']:
        notes.append('held-out depth not computed: give reference_condition= (the condition whose samples call the '
                     'positions)')
    for s in tracks:        # each reading at every evaluable bin: its value where no boundary was selected
        c, l, f = local_depth_all(tracks[s], flank)
        rows[s].update(background_median_depth=med(c), background_median_local_depth=med(l),
                       background_median_flank_level=med(f))
    rec = None
    baseline = p.get('baseline_condition')
    if baseline and baseline not in set(groups.values()):
        raise ValueError(f'baseline_condition {baseline!r} has no track (conditions: {sorted(set(groups.values()))})')
    if p['held_out'] and reference:
        rec = recoveries(tracks, groups, reference, baseline, flank, window,
                         {s: rows[s]['background_median_local_depth'] for s in tracks}, cuts)
        if rec is None:
            notes.append(f'recovery.tsv not written: {reference} has one sample, so its own dip at the positions it '
                         'called would be read where it was selected')
    side = job['inputs'].get('tracks_beside')
    if side:            # the same readings at the second window (tracks made by the core at window_beside)
        t2, g2, w2, size2 = read_tracks(side)
        if size2 != size or set(t2) != set(tracks) or any(g2[s] != groups[s] for s in t2):
            raise ValueError('tracks_beside must be the same samples, conditions and bin grid as tracks '
                             f'({size2} bp, {sorted(t2)} against {size} bp, {sorted(tracks)})')
        cols = ['median_depth', 'median_local_depth', 'held_out_median_depth', 'held_out_median_local_depth']
        second = at_window(t2, g2, spec, size, reference, p['held_out'], flank_of(w2))
        wrows = []
        for s in tracks:
            wrows.append({'sample': s, 'condition': groups[s], 'window': p['window'], 'window_bp': window,
                          **{c: rows[s].get(c, np.nan) for c in cols}})
            wrows.append({'sample': s, 'condition': groups[s], 'window': p.get('window_beside'), 'window_bp': w2,
                          **{c: second[s].get(c, np.nan) for c in cols}})
        pd.DataFrame(wrows).to_csv(out / 'by_window.tsv', sep='\t', index=False, float_format='%.17g')
        tables['by_window'] = out / 'by_window.tsv'
        facts['window_beside_bp'] = w2
        if rec is not None and len(rec):
            f2 = flank_of(w2)
            floor2 = {s: med(local_depth_all(t2[s], f2)[1]) for s in t2}
            more = recoveries(t2, g2, reference, baseline, f2, w2, floor2, cuts)
            if more is not None:
                rec = pd.concat([rec, more.assign(role='beside')], ignore_index=True)     # window_beside rows
    if rec is not None and len(rec):
        rec.to_csv(out / 'recovery.tsv', sep='\t', index=False, float_format='%.17g')
        tables['recovery'] = out / 'recovery.tsv'
    said = on_these_data(rows, wrows if side else None, window, facts.get('window_beside_bp'))
    if rec is not None and len(rec) and baseline:      # a recovery question: the split under On these data
        said += recovery_said(rec)
    if said:            # printed under the main reading of the Result (facts on_these_data)
        facts['on_these_data'] = said
    summary = pd.DataFrame(list(rows.values()))
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    if by_chrom:
        pd.DataFrame([{'sample': s, 'chrom': c, **v} for (s, c), v in by_chrom.items()]).to_csv(
            out / 'by_chrom.tsv', sep='\t', index=False, float_format='%.17g')
        tables['by_chrom'] = out / 'by_chrom.tsv'
    if by_part:
        pd.DataFrame([{'sample': s, 'part': c, 'chroms': ', '.join(parts[c]), **v} for (s, c), v in by_part.items()]).to_csv(
            out / 'parts.tsv', sep='\t', index=False, float_format='%.17g')
        tables['parts'] = out / 'parts.tsv'
    facts['seconds'] = timer.seconds()
    facts['definition'] = ('insulation depth = -log2 insulation score of the track (higher = stronger boundary); '
                           'median over the positions evaluable in every measured track')
    facts['local_definition'] = (f'local dip = the lower of the highest log2 insulation scores within {flank} bins '
                                 f'({flank * size} bp, flank_windows {p["flank_windows"]:g} of the {window} bp window) on '
                                 'each side of the bin, minus the score at the bin; '
                                 'median over the same positions; flank level = that lower flank maximum (score '
                                 'units), so at each position depth = local dip - flank level; background = each '
                                 'reading over every evaluable bin of the sample\'s track')
    write_result(job, tables={'summary': out / 'summary.tsv', **tables}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
