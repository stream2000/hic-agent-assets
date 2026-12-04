"""boundary_consensus_retention: one consensus boundary set per condition (calls reproduced across its replicates) and
how many consensus boundaries the conditions share, in both directions, for the insulation caller and for any other
registered caller given as `calls`, side by side.

Inputs: tracks ([{label, path, group}] insulation_track tables; group = condition; one window and resolution), and
optional calls (the same samples' calls of another caller: a per-sample result such as dihmm_domains or
arrowhead_domains, or {sample: table}; read by _boundary_calls).
Params: tolerance_bins, min_replicates (all | majority | <n>), reference_condition, null_draws, null_seed, calls_rule,
max_gap_bp, caller_name, split_at.

Consensus: per chromosome, the replicates' evaluable calls are clustered from the
leftmost unused call, a cluster holding the calls within tolerance_bins bins of that first call; a cluster with calls
from >= min_replicates replicates is one consensus boundary at the median start rounded down to the bin grid.
Retention: a consensus boundary of A is matched when B has a consensus boundary
within the tolerance (inclusive); unmatched ones are A-only when B can evaluate that bin in at least min_replicates of
its replicates, else not evaluable in B; A-only ones are split into partial (some single B replicate calls within the
tolerance) and none.
Another caller: its calls are clustered at their positions (bp), each consensus
boundary is placed on the tracks' bin grid, and every call counts as evaluable; the tracks still tell A-only from not
evaluable in B, exactly as for the insulation calls. A domain caller's gaps (DI-HMM) are regions (Dixon et al. 2012 SI
p. 9: a boundary is the region between two domains, up to 400 kb): every "within the tolerance" (the clusters, the
match between conditions, the partial calls, the same-type floor, the held-out and per-replicate reads, the circular-
shift null) reads the space between two regions (_boundary.match_counts: counted once, so a region of one bin reads as
a position), and a consensus boundary keeps the median first and last bin of its cluster. The position (the region's
midpoint; the consensus boundary at the median of its calls' positions) is where the dip is read and the bin whose
evaluability counts: both read one bin, and the midpoint is the bin Dixon's average profiles take (SI p. 13).
Insulation calls are one bin each and read as before.
The other condition's dip at the one-type boundaries: at each consensus boundary of A, the local dip (_boundary.local_depth:
against both flanks within one window) of B (mean over B's replicates) as a share of A's (mean over A's replicates),
where A's dip is above 0; the A-only boundaries are split at the cuts of split_at (_boundary.split_counts: B's dip under
1/3 of A's, 1/3 to 2/3, at least 2/3; the same rule as boundary_insulation_change's per-boundary split), with the
boundaries not readable counted apart and the matched boundaries' share under the low cut beside it (the rule at
boundaries B also calls). It reads the same for every caller.
Same-type floor (conditions with two or more replicates): for each ordered pair of one condition's replicates, the
calls of the first with no call of the second within the tolerance (at bins the second can evaluate), split the same way
by the second's dip against the first's: the low-cut share between two maps of one type, where nothing changed
(floor.tsv; same_A_lost_share, with the lowest and highest pair).
Held-out check of one-type calls (conditions with two or more replicates): the calls of one replicate with no consensus
boundary of the other condition within the tolerance (and evaluable there), selected high on that replicate and low on
the other condition's maps, split the same way twice: with the selecting replicate's own dip as the denominator, and
with the mean of the same condition's other replicates (which did not select them). The second reads the one-type calls
free of the noise that selected them on their own condition's side. It reads the cross-type split again, on other
maps: a sensitivity of that split to the selecting map, not a floor.

Lacking shares: of A's consensus boundaries B can evaluate, the share with no B consensus boundary within the tolerance
(only_A over matched + only_A: an upper bound on the share B lacks, as one missed replicate call loses a boundary), the
share no B replicate calls nearby (only_A_none over the same: a lower bound, as one call keeps it), and the per-replicate
share: for each A replicate held out, the consensus of A's other replicates is read for a call within the tolerance on
the held-out replicate (A's own miss rate, nothing changed) and on every B replicate; 1 - (1 - B's miss rate) / (1 - A's
miss rate) is the share B lacks beyond the rate at which one map misses a boundary that is there (replicates.tsv).

Second window: with tracks_beside (the same samples' tracks at window_beside, made by the core), the insulation
comparison is made again on them, with the same rule and radius; by_window.tsv holds its counts and shares at both
windows (one row per pair and window, as by_radius.tsv).

Outputs: boundaries.tsv (caller condition chrom start end n_replicates_called), pairs.tsv (one row per caller and pair
of conditions: n_A n_B matched_A_in_B share_A_in_B matched_B_in_A share_B_in_A only_A only_B only_A_minus_only_B not_evaluable_*
only_*_partial only_*_none, only_A_share and only_A_none_share with their chromosome-block intervals, and the
split of the A-only boundaries by B's dip), null.tsv (each caller and direction: the share against the circular-shift
null), classes.tsv (each consensus boundary with its class in the other condition, both conditions' dips there, their
ratio and the maps it was selected on), floor.tsv (one row per caller and ordered pair of one condition's replicates),
heldout.tsv (one row per caller, direction, selecting replicate and read),
by_replicates.tsv and by_radius.tsv (the counts and shares of every caller and pair under each registered min_replicates
value that gives another requirement, and at tolerance_bins half, as given and double; one choice changed at a time,
the other at the call's value; the row at the call's own values is the pairs.tsv row; each difference with a 95 %
chromosome-block interval: chromosomes drawn with replacement 1000 times, seed 0), parts.tsv where the tracks'
chromosomes fall in more than one part (the autosomes and X apart): the counts of every caller and pair per part."""
import itertools
import warnings

import numpy as np
import pandas as pd

from _boundary import (COORDS, calls, chrom_sizes, circular_shift, classify, consensus, local_depth, match_counts,
                       on_track_names, read_tracks, split_counts, split_cuts, start_within)
from _boundary_calls import caller_of, check_window, entries, on_grid, read_calls
from _hic import Timer, part_of, read_job, split_parts, write_result
from _selection import LOW, join
from _stats import block_interval, block_sums, share_columns

INSULATION = 'insulation'


def required(rule, n):
    if rule == 'all':
        return n
    if rule == 'majority':
        return n // 2 + 1
    k = int(rule)
    if not 1 <= k <= n:
        raise ValueError(f'min_replicates={rule} is outside 1..{n} for a condition with {n} replicates')
    return k


RULES = ('all', 'majority', '1')     # the registered min_replicates values written along that choice


def radii(t):
    """The tolerance_bins values written along that choice: the call's, its half (whole bins) and its double."""
    return sorted({t // 2, t, 2 * t})


def supported(tracks, members, need):
    """{condition: the bins at least need[condition] of its replicates can evaluate}."""
    out = {}
    for c, labels in members.items():
        ev = pd.concat([tracks[s].loc[tracks[s].evaluable, COORDS] for s in labels])
        counts = ev.groupby(['chrom', 'start', 'end']).size()
        out[c] = counts[counts >= need[c]].reset_index()[COORDS]
    return out


def consensus_sets(by_sample, members, need, size, tol, conds, placed):
    sets = {c: consensus({s: by_sample[s] for s in members[c]}, need[c], size, tol) for c in conds}
    if placed:          # a given caller's positions are clustered as they are; each consensus boundary is one bin
        sets = {c: f.assign(start=f.start.astype('int64') // size * size).assign(end=lambda x: x.start + size)
                for c, f in sets.items()}
    return sets


def setting_row(caller, a, b, sets, support, any_call, tol, draws=1000, seed=0):
    """The counts of one pair of conditions under one setting (rows of by_replicates.tsv and by_radius.tsv), with a
    chromosome-block interval of each difference: chromosomes drawn with replacement, the per-chromosome differences
    summed (boundaries of one chromosome are not independent units, as in the main reading's test; _stats.block_interval,
    none under three chromosomes)."""
    A, B = sets[a], sets[b]
    hit_a, only_a, _, _, none_a = classify(A, B, support[b], tol, any_call[b])
    hit_b, only_b, _, _, none_b = classify(B, A, support[a], tol, any_call[a])
    row = dict(caller=caller, condition_a=a, condition_b=b, n_A=len(A), n_B=len(B), matched_A_in_B=hit_a,
               share_A_in_B=hit_a / len(A) if len(A) else np.nan, matched_B_in_A=hit_b,
               share_B_in_A=hit_b / len(B) if len(B) else np.nan, only_A=only_a, only_B=only_b,
               only_A_minus_only_B=only_a - only_b, only_A_none=none_a, only_B_none=none_b,
               only_none_A_minus_only_none_B=none_a - none_b,
               share_A_lacking_consensus_in_B=only_a / (hit_a + only_a) if hit_a + only_a else np.nan,
               share_A_lacking_any_call_in_B=none_a / (hit_a + only_a) if hit_a + only_a else np.nan)
    per = {}            # chromosome: the [only, none] differences on it, and its boundaries (any one makes it a block)
    for sign, S, T, src, dst in ((1, A, B, a, b), (-1, B, A, b, a)):
        only = (match_counts(S, T, tol) == 0) & (match_counts(S, support[dst], 0) > 0)
        none = only & (match_counts(S, any_call[dst], tol) == 0)
        for chrom, o, n in zip(S.chrom.astype(str), only, none):
            d = per.setdefault(chrom, [0, 0, 0])
            d[0] += sign * int(o)
            d[1] += sign * int(n)
            d[2] += 1
    if per:
        sums = np.array(list(per.values()), dtype=float)
        for k, col in enumerate(('only_A_minus_only_B', 'only_none_A_minus_only_none_B')):
            got = block_interval(sums, lambda t, k=k: t[:, k], draws=draws, seed=seed)
            row[f'{col}_block_low'], row[f'{col}_block_high'] = (np.nan if got[e] is None else got[e] for e in ('low', 'high'))
        row['n_chroms'] = len(sums)
    return row


SPECIFIC = {'only_A_share': ('only_partial', 'only_none'), 'only_A_none_share': ('only_none',)}


def specific_shares(a, b):
    """The share of A among the specific boundaries of a pair (only_A over only_A + only_B; only_A_none_share: those
    with no call of the other condition nearby; only_A_lost_share: those where the other condition's dip is under the
    low cut of A's) with its chromosome-block interval: the boundaries of one chromosome are not independent units, so
    chromosomes are drawn (_stats.share_columns). `a`, `b`: (chromosome, class, lost) of each consensus boundary of A
    matched in B, and of B in A."""
    out = {}
    for name, kinds in SPECIFIC.items():
        out.update(share_columns(name, a[0] + b[0], [k in kinds for k in a[1]] + [False] * len(b[1]),
                                 [False] * len(a[1]) + [k in kinds for k in b[1]]))
    out.update(share_columns('only_A_lost_share', a[0] + b[0], list(a[2]) + [False] * len(b[2]),
                             [False] * len(a[2]) + list(b[2])))
    return out


def dip_of(tracks, labels, positions, flank):
    """The local dip (_boundary.local_depth, both flanks within `flank` bins) at `positions`, mean over the tracks of
    `labels` that read it."""
    if not len(positions):
        return np.array([])
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)        # a position no track reads: NaN
        return np.nanmean([local_depth(tracks[s], positions, flank) for s in labels], axis=0)


def dip_ratio(own, other):
    """The other condition's dip as a share of the own condition's, where the own dip is above 0 (else NaN: not
    readable)."""
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(np.isfinite(own) & np.isfinite(other) & (own > 0), other / own, np.nan)


def same_floor(caller, cond, members, by_sample, tracks, size, tol, flank, cuts):
    """Rows of floor.tsv for one condition (>= 2 replicates): for each ordered pair (a, b) of its replicates, a's calls
    (on the tracks' bins) with no call of b within the tolerance, at bins b can evaluate, split by b's dip against a's
    (dip_ratio, split_counts): the low-cut share where nothing changed between two maps of one type, the floor of a
    one-type boundary's other dip."""
    rows = []
    for a, b in itertools.permutations(members[cond], 2):
        ca = by_sample[a].assign(start=lambda x: x.start.astype('int64') // size * size)
        ca = ca.drop_duplicates(['chrom', 'start']).reset_index(drop=True)
        tb = tracks[b]
        pick = ca[(match_counts(ca, by_sample[b], tol) == 0) & (match_counts(ca, tb.loc[tb.evaluable, COORDS], 0) > 0)]
        pick = pick.reset_index(drop=True)
        lost, weak, kept, unread = split_counts(dip_ratio(dip_of(tracks, [a], pick, flank),
                                                          dip_of(tracks, [b], pick, flank)), cuts)
        n = lost + weak + kept
        rows.append(dict(caller=caller, condition=cond, called_on=a, read_on=b, n_one_replicate=len(pick), n_read=n,
                         n_lost=lost, n_weakened=weak, n_kept=kept, n_unreadable=unread,
                         share_lost=lost / n if n else np.nan))
    return rows


def floor_columns(rows, x):
    """same_<x>_lost_share (mean over the ordered replicate pairs) and its lowest and highest pair."""
    v = [e['share_lost'] for e in rows if np.isfinite(e['share_lost'])]
    nan = float('nan')
    return {f'same_{x}_lost_share': float(np.mean(v)) if v else nan, f'same_{x}_lost_share_low': min(v) if v else nan,
            f'same_{x}_lost_share_high': max(v) if v else nan, f'same_{x}_pairs': len(v)}


def class_gaps(a, b):
    """Chromosome-block intervals of the differences between the three classes of a pair (matched_A_in_B, only_A,
    only_B), so which is largest is said only where the gap holds over the chromosomes. `a`, `b`: (chromosome, class,
    lost) of A's consensus boundaries in B and B's in A."""
    only = lambda cls: [k in ('only_partial', 'only_none') for k in cls]
    blocks = a[0] + b[0]
    m = [k == 'matched' for k in a[1]] + [False] * len(b[1])
    oa = only(a[1]) + [False] * len(b[1])
    ob = [False] * len(a[1]) + only(b[1])
    _, S = block_sums(blocks, m, oa, ob)
    out = {}
    for name, f in (('matched_A_minus_only_A', lambda t: t[:, 0] - t[:, 1]),
                    ('matched_A_minus_only_B', lambda t: t[:, 0] - t[:, 2]),
                    ('only_A_minus_only_B', lambda t: t[:, 1] - t[:, 2])):
        ci = block_interval(S, f)
        out[f'{name}_block_low'] = np.nan if ci['low'] is None else ci['low']
        out[f'{name}_block_high'] = np.nan if ci['high'] is None else ci['high']
    return out


def heldout(caller, src, dst, members, by_sample, target, support_dst, tracks, size, tol, flank, cuts):
    """Rows of heldout.tsv for one direction (src with >= 2 replicates): per selecting replicate r of src, its calls
    with no consensus boundary of dst within the tolerance (and evaluable there), split by dst's dip against src's
    (dip_ratio, split_counts) twice: read on r (selected: r chose them) and on src's other replicates (held_out)."""
    rows = []
    if len(members[src]) < 2:
        return rows
    for r in members[src]:
        rest = [s for s in members[src] if s != r]
        sites = by_sample[r].assign(start=lambda x: x.start.astype('int64') // size * size)
        sites = sites.drop_duplicates(['chrom', 'start']).reset_index(drop=True)
        pick = sites[(match_counts(sites, target, tol) == 0) & (match_counts(sites, support_dst, 0) > 0)]
        pick = pick.reset_index(drop=True)
        other = dip_of(tracks, members[dst], pick, flank)
        for read, labels in (('selected', [r]), ('held_out', rest)):
            lost, weak, kept, unread = split_counts(dip_ratio(dip_of(tracks, labels, pick, flank), other), cuts)
            n = lost + weak + kept
            rows.append(dict(caller=caller, condition=src, against=dst, selected_on=join(r, *[m + LOW for m in members[dst]]),
                             read=read, read_on=join(*labels), n_one_type=len(pick), n_read=n, n_lost=lost,
                             n_weakened=weak, n_kept=kept, share_lost=lost / n if n else np.nan))
    return rows


def replicate_miss(caller, src, dst, members, by_sample, tracks, support_dst, rule, size, tol, placed):
    """Rows of replicates.tsv for one direction (needs >= 2 replicates of src): for each held-out replicate r of src,
    the consensus of src's other replicates (the call's rule applied to them), at bins dst can evaluate, read for a call
    within the tolerance on r itself (the miss rate when nothing changed: the same condition, a map that did not select
    them) and on each replicate of dst (the same rate in the other condition). Each replicate reads only the sites its
    own track can evaluate."""
    rows = []
    if len(members[src]) < 2:
        return rows
    for r in members[src]:
        rest = [s for s in members[src] if s != r]
        S = consensus_sets(by_sample, {'rest': rest}, {'rest': required(rule, len(rest))}, size, tol, ['rest'],
                           placed)['rest']
        S = S[match_counts(S, support_dst, 0) > 0]
        for read in [r] + list(members[dst]):
            t = tracks[read]
            Sv = S[match_counts(S, t.loc[t.evaluable, COORDS], 0) > 0]
            hit = match_counts(Sv, by_sample[read], tol) > 0
            rows.append(dict(caller=caller, condition=src, against=dst, held_out=r, selected_on=join(*rest),
                             read_on=read, read_condition=src if read == r else dst, n_sites=len(Sv),
                             missed=int((~hit).sum()), miss_share=float((~hit).mean()) if len(Sv) else np.nan))
    return rows


def lacking(rows, src, dst):
    """(miss rate on src's held-out replicates, miss rate on dst's replicates, the share of src's boundaries dst lacks
    beyond that rate: 1 - (1 - dst rate) / (1 - src rate))."""
    own = [e['miss_share'] for e in rows if e['read_condition'] == src and np.isfinite(e['miss_share'])]
    other = [e['miss_share'] for e in rows if e['read_condition'] == dst and np.isfinite(e['miss_share'])]
    if not own or not other:
        return np.nan, np.nan, np.nan
    m_own, m_other = float(np.mean(own)), float(np.mean(other))
    return m_own, m_other, (1 - (1 - m_other) / (1 - m_own)) if m_own < 1 else np.nan


SAID_PAIRS = 8        # pairs the on_these_data sentences name (a time course against one reference); the rest are in pairs.tsv


def lacking_said(pairs, ref):
    """On these data: the share of A's boundaries B lacks, its two bounds and the per-replicate share, for the pairs
    against the reference condition (or the first pairs), insulation calls."""
    rows = [r for r in pairs if r['caller'] == INSULATION and (not ref or r['condition_a'] == ref)]
    out = []
    for r in rows[:SAID_PAIRS]:
        a, b = r['condition_a'], r['condition_b']
        if not np.isfinite(r.get('share_A_lacking_consensus_in_B', np.nan)):
            continue
        text = (f'of {a}\'s boundaries {b} lacks {r["share_A_lacking_consensus_in_B"]:.3g} with no {b} consensus '
                f'nearby (upper bound) and {r["share_A_lacking_any_call_in_B"]:.3g} with no {b} call (lower bound)')
        if np.isfinite(r.get('share_A_lacking_in_B_per_replicate', np.nan)):
            text += (f'; per replicate {r["share_A_lacking_in_B_per_replicate"]:.3g} beyond calling noise (a held-out '
                     f'{a} replicate misses {r["replicate_miss_A_own"]:.3g} of the other {a} replicates\' boundaries, a '
                     f'{b} replicate {r["replicate_miss_A_in_B"]:.3g})')
        out.append(text)
    if len(rows) > SAID_PAIRS:
        out.append(f'{len(rows) - SAID_PAIRS} more pairs in pairs.tsv (share_A_lacking_*)')
    return out


def window_said(by_window, window, beside):
    """On these data: whether the second window keeps the sign of the specific difference, per pair."""
    if not by_window:
        return []
    w = pd.DataFrame(by_window)
    key = ['condition_a', 'condition_b']
    a = w[w.window_bp == window].set_index(key)
    b = w[w.window_bp == beside].set_index(key).reindex(a.index)
    col = 'only_A_minus_only_B'

    def sign(f, k):           # +1 / -1 where the chromosome-block interval leaves out 0, else 0
        lo, hi = f.loc[k, col + '_block_low'], f.loc[k, col + '_block_high']
        return 1 if lo > 0 else -1 if hi < 0 else 0 if np.isfinite(lo) else int(np.sign(f.loc[k, col]))

    turn = [f'{x} against {y}' for (x, y) in a.index if sign(a, (x, y)) * sign(b, (x, y)) < 0]
    off = [f'{x} against {y}' for (x, y) in a.index if (sign(a, (x, y)) == 0) != (sign(b, (x, y)) == 0)]
    text = (f'at the second window ({beside // 1000} kb) the specific difference (A-only minus B-only) turns in '
            f'{len(turn)} of {len(a)} pairs' + (f' ({"; ".join(turn[:3])}' + ('; ...' if len(turn) > 3 else '') + ')'
                                                if turn else '')
            + (f', and is apart from 0 at one window only in {len(off)} ({"; ".join(off[:3])}'
               + ('; ...' if len(off) > 3 else '') + ')' if off else '')
            + ' (each sign read on chromosome draws)')
    return [text]


def part_rows(pairs, classes, parts):
    """The counts of every caller and pair (pairs.tsv) per chromosome part (the autosomes and X apart), from the class of
    each consensus boundary in the other condition (classes.tsv): n, matched and its share, specific (only), and the
    difference of the specific counts."""
    of = classes.assign(part=part_of(classes.chrom.astype(str), parts))
    rows = []
    for r in pairs:
        for name, members in parts.items():
            row = dict(caller=r['caller'], condition_a=r['condition_a'], condition_b=r['condition_b'], part=name,
                       chroms=', '.join(members))
            for src, dst, x, y in ((r['condition_a'], r['condition_b'], 'A', 'B'), (r['condition_b'], r['condition_a'], 'B', 'A')):
                c = of['class'][of.caller.eq(r['caller']) & of.condition.eq(src) & of.against.eq(dst) & of.part.eq(name)]
                m, only = int(c.eq('matched').sum()), int(c.isin(['only_partial', 'only_none']).sum())
                row.update({f'n_{x}': len(c), f'matched_{x}_in_{y}': m,
                            f'share_{x}_in_{y}': m / len(c) if len(c) else np.nan, f'only_{x}': only})
            row['only_A_minus_only_B'] = row['only_A'] - row['only_B']
            rows.append(row)
    return pd.DataFrame(rows)


def same_names(tracks, first=None):
    """Every track's chromosomes named as `first` (default the first track) names them (_boundary.on_track_names: '1'
    and 'chr1' are one chromosome), so a pooled map's track and a single map's compare their boundaries, never a silent
    'not evaluable'."""
    first = next(iter(tracks.values())) if first is None else first
    for t in tracks.values():
        t['chrom'] = on_track_names(t.chrom.astype(str).to_numpy(), first)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    tracks, groups, window, size = read_tracks(job['inputs']['tracks'])
    check_window(p, window, size, 'boundary_consensus_retention')
    same_names(tracks)
    tol_bins = int(p['tolerance_bins'])
    tol = tol_bins * size
    flank = max(1, window // size)          # the dip against its flanks within one window, as boundary_insulation_change
    cuts = split_cuts(p['split_at'])
    members = {}
    for s, g in groups.items():
        members.setdefault(g, []).append(s)
    conds = list(members)
    ref = p.get('reference_condition')
    if ref:
        if ref not in members:
            raise ValueError(f'reference_condition {ref!r} is not among the tracks\' conditions {conds}')
        conds = [ref] + [c for c in conds if c != ref]
    if len(conds) < 2:
        raise ValueError(f'boundary_consensus_retention compares conditions; the tracks hold one condition ({conds})')
    need = {c: required(p['min_replicates'], len(m)) for c, m in members.items()}
    track_chroms = sorted({str(c) for t in tracks.values() for c in t.chrom.unique()})
    # the callers compared: the tracks' own calls, then the given caller's calls placed on the tracks' bin grid
    callers = {INSULATION: {s: calls(tracks[s]) for s in tracks}}
    notes, caller_facts = [], {INSULATION: f'evaluable insulation calls of the tracks (window {window} bp)'}
    given = job['inputs'].get('calls')
    if given:
        paths = entries(given)
        missing = [s for s in tracks if s not in paths]
        if missing:
            raise ValueError(f'calls has no table for {missing}; give the same samples\' calls as the tracks '
                             f'(calls has {sorted(paths)})')
        name = p.get('caller_name') or caller_of(next(iter(paths.values()))) or 'calls'
        if name == INSULATION:
            name = 'calls'
        callers[name], hows, drops = {}, set(), {}
        for s in tracks:
            pos, how = read_calls(paths[s], p['calls_rule'], p['max_gap_bp'])
            pos = pos.assign(chrom=on_track_names(pos.chrom.astype(str).to_numpy(), next(iter(tracks.values()))))
            callers[name][s], dropped = on_grid(pos, size, track_chroms, snap=False)
            hows.add(how)
            if dropped:
                drops[s] = dropped
        regions = all('first_bin' in f.columns for f in callers[name].values())
        caller_facts[name] = ('; '.join(sorted(hows)) + ('; clustered and matched by their regions (the space between '
                                                         'two regions within the tolerance), each consensus boundary '
                                                         'at the median position of its calls' if regions else
                                                         '; clustered at their positions, each consensus boundary')
                              + f' placed on the tracks\' {size} bp bins, every call evaluable')
        if drops:
            notes.append(f'{name}: calls on chromosomes the tracks do not cover left out: '
                         + ', '.join(f'{s} {n}' for s, n in drops.items()))
    support = supported(tracks, {c: members[c] for c in conds}, need)
    # the same counts under the other registered replicate rules and radii (one choice changed at a time): the
    # consensus sets are re-clustered from the same calls, no other track is read
    rules, seen = [], {tuple(need[c] for c in conds)}
    rules.append((str(p['min_replicates']), need, support))
    for rule in RULES:
        alt = {c: required(rule, len(members[c])) for c in conds}
        if tuple(alt[c] for c in conds) not in seen:
            seen.add(tuple(alt[c] for c in conds))
            rules.append((rule, alt, supported(tracks, {c: members[c] for c in conds}, alt)))
    by_rule, by_radius = [], []
    sizes = chrom_sizes(tracks)
    pairs, nulls, classes, sets_all, held, reps, floors = [], [], [], [], [], [], []
    for caller, by_sample in callers.items():
        placed = caller != INSULATION
        floor = {c: same_floor(caller, c, members, by_sample, tracks, size, tol, flank, cuts) for c in conds}
        floors += [e for c in conds for e in floor[c]]
        sets = consensus_sets(by_sample, members, need, size, tol, conds, placed)
        any_call = {c: pd.concat([by_sample[s] for s in members[c]], ignore_index=True).drop_duplicates()
                    for c in conds}
        for k, (rule, alt, alt_support) in enumerate(rules):
            alt_sets = sets if k == 0 else consensus_sets(by_sample, members, alt, size, tol, conds, placed)
            for a, b in itertools.combinations(conds, 2):
                by_rule.append({**setting_row(caller, a, b, alt_sets, alt_support, any_call, tol), 'min_replicates': rule,
                                'min_replicates_a': alt[a], 'min_replicates_b': alt[b], 'tolerance_bins': tol_bins})
        for t in radii(tol_bins):
            alt_sets = sets if t == tol_bins else consensus_sets(by_sample, members, need, size, t * size, conds, placed)
            for a, b in itertools.combinations(conds, 2):
                by_radius.append({**setting_row(caller, a, b, alt_sets, support, any_call, t * size),
                                  'tolerance_bins': t, 'min_replicates': str(p['min_replicates'])})
        sets_all += [sets[c].assign(caller=caller, condition=c, window_bp=window) for c in conds]
        for a, b in itertools.combinations(conds, 2):
            A, B = sets[a], sets[b]
            hit_a, only_a, ne_a, part_a, none_a = classify(A, B, support[b], tol, any_call[b])
            hit_b, only_b, ne_b, part_b, none_b = classify(B, A, support[a], tol, any_call[a])
            row = dict(caller=caller, window_bp=window, tolerance_bins=tol_bins, condition_a=a, condition_b=b,
                       n_replicates_a=len(members[a]), n_replicates_b=len(members[b]), min_replicates_a=need[a],
                       min_replicates_b=need[b], n_A=len(A), n_B=len(B), matched_A_in_B=hit_a,
                       share_A_in_B=hit_a / len(A) if len(A) else np.nan, matched_B_in_A=hit_b,
                       share_B_in_A=hit_b / len(B) if len(B) else np.nan, only_A=only_a, only_B=only_b,
                       only_A_minus_only_B=only_a - only_b,
                       not_evaluable_A_in_B=ne_a, not_evaluable_B_in_A=ne_b, only_A_partial=part_a,
                       only_A_none=none_a, only_B_partial=part_b, only_B_none=none_b,
                       only_none_A_minus_only_none_B=none_a - none_b)
            for src, dst, x, y, hit, only, none in ((a, b, 'A', 'B', hit_a, only_a, none_a),
                                                    (b, a, 'B', 'A', hit_b, only_b, none_b)):
                ev = hit + only
                row[f'evaluable_{x}_in_{y}'] = ev
                row[f'share_{x}_lacking_consensus_in_{y}'] = only / ev if ev else np.nan
                row[f'share_{x}_lacking_any_call_in_{y}'] = none / ev if ev else np.nan
                rr = replicate_miss(caller, src, dst, members, by_sample, tracks, support[dst], p['min_replicates'],
                                    size, tol, placed)
                reps += rr
                (row[f'replicate_miss_{x}_own'], row[f'replicate_miss_{x}_in_{y}'],
                 row[f'share_{x}_lacking_in_{y}_per_replicate']) = lacking(rr, src, dst)
            cls_of = {}
            for src, dst, x, y in ((a, b, 'A', 'B'), (b, a, 'B', 'A')):
                S, T = sets[src], sets[dst]
                m = match_counts(S, T, tol) > 0
                can = match_counts(S, support[dst], 0) > 0
                part = match_counts(S, any_call[dst], tol) > 0
                cls = np.where(m, 'matched', np.where(can, np.where(part, 'only_partial', 'only_none'), 'not_evaluable'))
                own, other = dip_of(tracks, members[src], S, flank), dip_of(tracks, members[dst], S, flank)
                ratio = dip_ratio(own, other)
                only = np.isin(cls, ['only_partial', 'only_none'])
                lost, weak, kept, unread = split_counts(ratio[only], cuts)
                m_lost, m_weak, m_kept, _ = split_counts(ratio[m], cuts)
                cls_of[src] = (list(S.chrom.astype(str)), list(cls), list(only & (ratio < cuts[0])))
                # the maps each boundary was selected on: its own condition's; a matched one the other's too; a one-type
                # one the other's low (chosen where the other condition has no consensus boundary)
                mine, theirs = join(*members[src]), join(*members[dst])
                low = join(*[r + LOW for r in members[dst]])
                selected = np.where(m, join(mine, theirs), np.where(only, join(mine, low), mine))
                classes.append(S.assign(caller=caller, condition=src, against=dst, cls=cls, own_dip=own,
                                        other_dip=other, ratio=ratio, selected_on=selected).rename(columns={'cls': 'class'}))
                n_m = m_lost + m_weak + m_kept
                row.update({f'only_{x}_lost_in_{y}': lost, f'only_{x}_weakened_in_{y}': weak,
                            f'only_{x}_kept_in_{y}': kept, f'only_{x}_unreadable_in_{y}': unread,
                            f'matched_{x}_lost_in_{y}_share': m_lost / n_m if n_m else np.nan,
                            **floor_columns(floor[src], x)})
                h = heldout(caller, src, dst, members, by_sample, T, support[dst], tracks, size, tol, flank, cuts)
                held += h
                for read in ('selected', 'held_out'):
                    vals = [e['share_lost'] for e in h if e['read'] == read and np.isfinite(e['share_lost'])]
                    row[f'only_{x}_lost_in_{y}_{read}'] = float(np.mean(vals)) if vals else np.nan
                if int(p['null_draws']) > 0 and len(S) and len(T):
                    r = circular_shift(S, sizes, start_within(T, tol), B=int(p['null_draws']), seed=int(p['null_seed']))
                    nulls.append(dict(caller=caller, window_bp=window, tolerance_bins=tol_bins, condition=src,
                                      against=dst, n=len(S), observed=r['observed'], null_mean=r['null_mean'],
                                      null_low=r['null_low'], null_high=r['null_high'], fold=r['fold'],
                                      p_above=r['p_above'], p_below=r['p_below'], p=r['p'], p_floor=r['p_floor'],
                                      B=r['B'], seed=r['seed']))
            row['only_lost_A_minus_only_lost_B'] = row['only_A_lost_in_B'] - row['only_B_lost_in_A']
            row.update(specific_shares(cls_of[a], cls_of[b]))
            row.update(class_gaps(cls_of[a], cls_of[b]))
            pairs.append(row)
            for x, y, src, dst in (('A', 'B', a, b), ('B', 'A', b, a)):
                if row[f'only_{x}']:
                    g = lambda k: row[k.format(x=x, y=y)]
                    notes.append(f'{caller}, {src}-only ({g("only_{x}")}): {dst}\'s dip there under {cuts[0]:.3g} of '
                                 f'{src}\'s at {g("only_{x}_lost_in_{y}")}, {cuts[0]:.3g} to {cuts[1]:.3g} at '
                                 f'{g("only_{x}_weakened_in_{y}")}, at least {cuts[1]:.3g} at {g("only_{x}_kept_in_{y}")} '
                                 f'({g("only_{x}_unreadable_in_{y}")} not readable: no dip of {src} there); at the matched '
                                 f'{src} boundaries under {cuts[0]:.3g} at a share of {g("matched_{x}_lost_in_{y}_share"):.3g}'
                                 + (f'; between two {src} replicates (one calls, the other does not) under '
                                    f'{cuts[0]:.3g} at a share of {g("same_{x}_lost_share"):.3g}'
                                    if np.isfinite(g('same_{x}_lost_share')) else '')
                                 + (f'; one replicate\'s one-type calls under {cuts[0]:.3g} at a share of '
                                    f'{g("only_{x}_lost_in_{y}_held_out"):.3g} read on the other {src} replicates, '
                                    f'{g("only_{x}_lost_in_{y}_selected"):.3g} on the selecting one'
                                    if np.isfinite(g('only_{x}_lost_in_{y}_held_out')) else ''))
    if len(callers) > 1:
        notes.append('callers side by side (consensus boundaries per condition): ' + '; '.join(
            f'{r["caller"]} {r["condition_a"]} {r["n_A"]} / {r["condition_b"]} {r["n_B"]}, shared {r["matched_A_in_B"]}'
            for r in pairs) + '. Read shares within one caller: the callers call different numbers of boundaries.')
    # the same insulation comparison at the second window (tracks_beside: the tracks made at window_beside), and at
    # the call's window, one row each per pair (by_window.tsv); the calls= caller does not follow the window
    by_window, window_beside = [], None
    side = job['inputs'].get('tracks_beside')
    if side:
        t2, g2, w2, size2 = read_tracks(side)
        same_names(t2, next(iter(tracks.values())))
        if size2 != size or set(t2) != set(tracks) or any(g2[s] != groups[s] for s in t2):
            raise ValueError('tracks_beside must be the same samples, conditions and bin grid as tracks '
                             f'({size2} bp, {sorted(t2)} against {size} bp, {sorted(tracks)})')
        windows = ((p['window'], window, tracks, support, callers[INSULATION]),
                   (p.get('window_beside'), w2, t2, supported(t2, {c: members[c] for c in conds}, need),
                    {s: calls(t2[s]) for s in t2}))
        for asked, actual, tr, sup, by_sample in windows:
            ws = consensus_sets(by_sample, members, need, size, tol, conds, False)
            anyc = {c: pd.concat([by_sample[s] for s in members[c]], ignore_index=True).drop_duplicates() for c in conds}
            for a, b in itertools.combinations(conds, 2):
                by_window.append({**setting_row(INSULATION, a, b, ws, sup, anyc, tol), 'window': asked,
                                  'window_bp': actual, 'tolerance_bins': tol_bins,
                                  'min_replicates': str(p['min_replicates'])})
        window_beside = w2
    boundaries = pd.concat(sets_all, ignore_index=True)
    boundaries.to_csv(out / 'boundaries.tsv', sep='\t', index=False)
    pd.DataFrame(pairs).to_csv(out / 'pairs.tsv', sep='\t', index=False, float_format='%.17g')
    pd.DataFrame(nulls).to_csv(out / 'null.tsv', sep='\t', index=False, float_format='%.17g')
    classes = pd.concat(classes, ignore_index=True)
    classes.to_csv(out / 'classes.tsv', sep='\t', index=False, float_format='%.6g')
    tables = {}
    parts = split_parts(dict.fromkeys(c for t in tracks.values() for c in t.chrom.astype(str)))
    if parts:           # the counts per chromosome part (the autosomes and X apart)
        part_rows(pairs, classes, parts).to_csv(out / 'parts.tsv', sep='\t', index=False, float_format='%.17g')
        tables['parts'] = out / 'parts.tsv'
    pd.DataFrame(held).to_csv(out / 'heldout.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(floors, columns=['caller', 'condition', 'called_on', 'read_on', 'n_one_replicate', 'n_read', 'n_lost',
                                  'n_weakened', 'n_kept', 'n_unreadable', 'share_lost']).to_csv(
        out / 'floor.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(reps, columns=['caller', 'condition', 'against', 'held_out', 'selected_on', 'read_on', 'read_condition',
                                'n_sites', 'missed', 'miss_share']).to_csv(out / 'replicates.tsv', sep='\t', index=False,
                                                                           float_format='%.6g')
    pd.DataFrame(by_rule).to_csv(out / 'by_replicates.tsv', sep='\t', index=False, float_format='%.17g')
    pd.DataFrame(by_radius).to_csv(out / 'by_radius.tsv', sep='\t', index=False, float_format='%.17g')
    notes += [f'{c}: one replicate; its consensus set is that replicate\'s evaluable calls (no reproducibility '
              'requirement)' for c in conds if len(members[c]) == 1]
    said = lacking_said(pairs, ref) + window_said(by_window, window, window_beside)
    if by_window:
        pd.DataFrame(by_window).to_csv(out / 'by_window.tsv', sep='\t', index=False, float_format='%.17g')
        tables['by_window'] = out / 'by_window.tsv'
    facts = {'window_bp': window, 'window_beside_bp': window_beside, 'bin_size': size, 'tolerance_bp': tol, 'conditions': conds,
             'replicates': {c: list(members[c]) for c in conds}, 'min_replicates': need, 'seconds': timer.seconds(),
             'callers': caller_facts,
             'counting_unit': 'each consensus boundary counted once per direction; shares have the source condition\'s '
                              'consensus boundaries as denominator',
             'dip': f'local dip (the lower of the highest log2 insulation scores within {flank} bins on each side, minus '
                    'the score at the bin), mean over a condition\'s replicates; ratio = the other condition\'s dip over '
                    f'the own, where the own is above 0; split at {cuts[0]:.4g} and {cuts[1]:.4g} (split_at)',
             'floor': 'calls of one replicate with no call of another replicate of the same condition within the '
                      'tolerance (evaluable on it), split by the second\'s dip against the first\'s: where nothing changed',
             'heldout': 'calls of one replicate with no consensus boundary of the other condition within the tolerance '
                        '(evaluable there), split by the other condition\'s dip against the own, the own read on the '
                        'selecting replicate (selected) and on the same condition\'s other replicates (held_out)',
             'lacking': 'share of a condition\'s consensus boundaries the other condition lacks, over those it can '
                        'evaluate (matched + only): with no consensus boundary of the other nearby (upper bound: a single '
                        'missed replicate call loses it), with no call of any of its replicates nearby (lower bound: a '
                        'single call keeps it), and per replicate: 1 - (1 - the other condition\'s replicate miss rate) / '
                        '(1 - the own held-out replicate miss rate) at the consensus of the own other replicates',
             'null': 'circular shift of the source consensus set along each chromosome (regioneR), share matched in '
                     'the target; p = two-sided, (1 + b) / (1 + B)'}
    write_result(job, tables={'pairs': out / 'pairs.tsv', 'boundaries': out / 'boundaries.tsv', 'null': out / 'null.tsv',
                              'classes': out / 'classes.tsv', 'heldout': out / 'heldout.tsv', 'floor': out / 'floor.tsv',
                              'replicates': out / 'replicates.tsv',
                              'by_replicates': out / 'by_replicates.tsv', 'by_radius': out / 'by_radius.tsv', **tables},
                 facts={**facts, **({'on_these_data': said} if said else {})}, notes=notes)


if __name__ == '__main__':
    main()
