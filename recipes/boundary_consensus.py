"""boundary_consensus_retention: one consensus boundary set per condition (calls reproduced across its replicates) and
how many consensus boundaries the conditions share, in both directions, for the insulation caller and for any other
registered caller given as `calls`, side by side.

Inputs: tracks ([{label, path, group}] insulation_track tables; group = condition; one window and resolution), and
optional calls (the same samples' calls of another caller: a per-sample result such as dihmm_domains or
arrowhead_domains, or {sample: table}; read by _boundary_calls).
Params: tolerance_bins, min_replicates (all | majority | <n>), reference_condition, null_draws, null_seed, calls_rule,
max_gap_bp, caller_name.

Consensus: per chromosome, the replicates' evaluable calls are clustered from the
leftmost unused call, a cluster spanning at most tolerance_bins bins; a cluster with calls from >= min_replicates
replicates is one consensus boundary at the median start rounded down to the bin grid.
Retention: a consensus boundary of A is matched when B has a consensus boundary
within the tolerance (inclusive); unmatched ones are A-only when B can evaluate that bin in at least min_replicates of
its replicates, else not evaluable in B; A-only ones are split into partial (some single B replicate calls within the
tolerance) and none.
Another caller: its calls are clustered at their positions (bp), each consensus
boundary is placed on the tracks' bin grid, and every call counts as evaluable; the tracks still tell A-only from not
evaluable in B, exactly as for the insulation calls.
The other condition's insulation at each consensus boundary: the deepest point (insulation depth = -log2 insulation
score, averaged over the other condition's replicates that can evaluate the bin, bins with fewer than min_replicates such
replicates left out) within the tolerance of the boundary; given per class beside the depth at the matched boundaries
and over all the other condition's bins. It reads the same for every caller.
Held-out check of one-type calls (conditions with two or more replicates): the calls of one replicate with no consensus
boundary of the other condition within the tolerance (and evaluable there) are read on the same condition's other
replicates, which did not select them (insulation depth as above, mean over those replicates), and on the other
condition; the per-site difference held-out own minus other is the reading (matched calls of that replicate read the
same way beside it: their difference is the two conditions' depth offset, and one_type_minus_matched removes it).
Selecting and reading on one map would favour the selecting condition; the held-out replicates do
not.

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
insulation depth readings), null.tsv (each caller and direction: the share against
the circular-shift null), classes.tsv (each consensus boundary with its class in the other condition and both
conditions' insulation depth there), heldout.tsv (one row per caller, direction and selecting replicate),
by_replicates.tsv and by_radius.tsv (the counts and shares of every caller and pair under each registered min_replicates
value that gives another requirement, and at tolerance_bins half, as given and double; one choice changed at a time,
the other at the call's value; the row at the call's own values is the pairs.tsv row; each difference with a 95 %
chromosome-block interval: chromosomes drawn with replacement 1000 times, seed 0)."""
import itertools

import numpy as np
import pandas as pd

from _boundary import (COORDS, calls, chrom_sizes, circular_shift, classify, consensus, match_counts, read_tracks,
                       start_within)
from _boundary_calls import caller_of, check_window, entries, on_grid, read_calls
from _hic import Timer, read_job, write_result
from _stats import block_interval, share_columns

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
    with no call of the other condition nearby) with its chromosome-block interval: the boundaries of one chromosome
    are not independent units, so chromosomes are drawn (_stats.share_columns). `a`, `b`: (chromosome, class) of each consensus
    boundary of A matched in B, and of B in A."""
    out = {}
    for name, kinds in SPECIFIC.items():
        out.update(share_columns(name, a[0] + b[0], [k in kinds for k in a[1]] + [False] * len(b[1]),
                                 [False] * len(a[1]) + [k in kinds for k in b[1]]))
    return out


def near_depth(tracks, members, need, size, tol_bins):
    """{condition: Series (chrom, start) -> the deepest mean insulation depth within tol_bins bins}."""
    out = {}
    for c, labels in members.items():
        frames = []
        for s in labels:
            t = tracks[s]
            frames.append(pd.Series(np.where(t.evaluable, -t.log2_insulation_score.to_numpy(float), np.nan),
                                    index=pd.MultiIndex.from_arrays([t.chrom.astype(str), t.start.astype(int)])))
        both = pd.concat(frames, axis=1)
        n_ok = both.notna().sum(axis=1)
        mean = both.mean(axis=1).where(n_ok >= need[c])
        parts = []
        for chrom, ser in mean.groupby(level=0, sort=False):
            ser = ser.droplevel(0).sort_index()
            grid = ser.reindex(range(int(ser.index.min()), int(ser.index.max()) + size, size))
            near = grid.rolling(2 * tol_bins + 1, center=True, min_periods=1).max()
            parts.append(pd.Series(near.to_numpy(), index=pd.MultiIndex.from_product([[chrom], near.index])))
        out[c] = pd.concat(parts) if parts else pd.Series(dtype=float)
    return out


def at(series, frame):
    key = pd.MultiIndex.from_arrays([frame.chrom.astype(str), frame.start.astype(int)])
    return series.reindex(key).to_numpy(float)


def depth_reading(other, cls, background):
    """The other condition's insulation depth per class of one direction (numbers, no cutoff)."""
    def med(x):
        x = x[np.isfinite(x)]
        return float(np.median(x)) if x.size else np.nan
    matched = other[cls == 'matched']
    only = other[np.isin(cls, ['only_partial', 'only_none'])]
    m_ok = matched[np.isfinite(matched)]
    q25 = float(np.percentile(m_ok, 25)) if m_ok.size else np.nan
    o_ok = only[np.isfinite(only)]
    return {'matched_median': med(matched), 'matched_q25': q25, 'only_median': med(only),
            'only_above_matched_q25': float((o_ok >= q25).mean()) if o_ok.size and np.isfinite(q25) else np.nan,
            'only_with_depth': int(o_ok.size), 'background_median': med(background)}


def heldout(caller, src, dst, members, by_sample, target, support_dst, tracks, near_dst, size, tol_bins, tol):
    """Rows of the held-out check for one direction: one per selecting replicate of src (needs >= 2 replicates)."""
    rows = []
    if len(members[src]) < 2:
        return rows
    for r in members[src]:
        rest = [s for s in members[src] if s != r]
        own = near_depth(tracks, {'held': rest}, {'held': 1}, size, tol_bins)['held']
        sites = by_sample[r].assign(start=lambda x: x.start.astype('int64') // size * size)
        sites = sites.drop_duplicates(['chrom', 'start']).reset_index(drop=True)
        matched = match_counts(sites, target, tol) > 0
        can = match_counts(sites, support_dst, 0) > 0
        row = dict(caller=caller, condition=src, against=dst, selected_on=r, read_on=','.join(rest),
                   tolerance_bins=tol_bins)
        for tag, keep in (('one_type', ~matched & can), ('matched', matched)):
            pick = sites[keep]
            a, b = at(own, pick), at(near_dst, pick)
            ok = np.isfinite(a) & np.isfinite(b)
            d = a[ok] - b[ok]
            row[f'n_{tag}'] = int(keep.sum())
            row[f'n_{tag}_read'] = int(ok.sum())
            row[f'{tag}_heldout_median'] = float(np.median(a[ok])) if ok.any() else np.nan
            row[f'{tag}_other_median'] = float(np.median(b[ok])) if ok.any() else np.nan
            row[f'{tag}_diff_median'] = float(np.median(d)) if d.size else np.nan
            row[f'{tag}_share_heldout_deeper'] = float((d > 0).mean()) if d.size else np.nan
            if tag == 'one_type':
                by_chrom = pd.Series(d).groupby(pick.chrom.to_numpy()[ok]).median()
                row['chroms_heldout_deeper'] = int((by_chrom > 0).sum())
                row['chroms_read'] = int(by_chrom.size)
        # the difference at the calls both conditions make is the two conditions' depth offset; subtract it
        row['one_type_minus_matched'] = row['one_type_diff_median'] - row['matched_diff_median']
        rows.append(row)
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
            rows.append(dict(caller=caller, condition=src, against=dst, held_out=r, selected_on=','.join(rest),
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


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    tracks, groups, window, size = read_tracks(job['inputs']['tracks'])
    check_window(p, window, size, 'boundary_consensus_retention')
    tol_bins = int(p['tolerance_bins'])
    tol = tol_bins * size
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
            callers[name][s], dropped = on_grid(pos, size, track_chroms, snap=False)
            hows.add(how)
            if dropped:
                drops[s] = dropped
        caller_facts[name] = ('; '.join(sorted(hows)) + '; clustered at their positions, each consensus boundary placed '
                              f'on the tracks\' {size} bp bins, every call evaluable')
        if drops:
            notes.append(f'{name}: calls on chromosomes the tracks do not cover left out: '
                         + ', '.join(f'{s} {n}' for s, n in drops.items()))
    support = supported(tracks, {c: members[c] for c in conds}, need)
    near = near_depth(tracks, members, need, size, tol_bins)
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
    pairs, nulls, classes, sets_all, held, reps = [], [], [], [], [], []
    for caller, by_sample in callers.items():
        placed = caller != INSULATION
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
                cls_of[src] = (list(S.chrom.astype(str)), list(cls))
                other, own = at(near[dst], S), at(near[src], S)
                classes.append(S.assign(caller=caller, condition=src, against=dst, cls=cls, own_depth=own,
                                        other_depth=other).rename(columns={'cls': 'class'}))
                d = depth_reading(other, cls, near[dst].to_numpy(float))
                row.update({f'matched_{x}_depth_in_{y}_median': d['matched_median'],
                            f'matched_{x}_depth_in_{y}_q25': d['matched_q25'],
                            f'only_{x}_depth_in_{y}_median': d['only_median'],
                            f'only_{x}_above_matched_q25_in_{y}': d['only_above_matched_q25'],
                            f'only_{x}_with_depth_in_{y}': d['only_with_depth'],
                            f'depth_{y}_background_median': d['background_median']})
                h = heldout(caller, src, dst, members, by_sample, T, support[dst], tracks, near[dst], size, tol_bins,
                            tol)
                held += h
                for col, key in (('one_type_diff_median', ''), ('one_type_minus_matched', '_vs_matched')):
                    vals = [e[col] for e in h if np.isfinite(e[col])]
                    row[f'only_{x}_heldout_minus_{y}{key}'] = float(np.median(vals)) if vals else np.nan
                if int(p['null_draws']) > 0 and len(S) and len(T):
                    r = circular_shift(S, sizes, start_within(T, tol), B=int(p['null_draws']), seed=int(p['null_seed']))
                    nulls.append(dict(caller=caller, window_bp=window, tolerance_bins=tol_bins, condition=src,
                                      against=dst, n=len(S), observed=r['observed'], null_mean=r['null_mean'],
                                      null_low=r['null_low'], null_high=r['null_high'], fold=r['fold'],
                                      p_above=r['p_above'], p_below=r['p_below'], p=r['p'], p_floor=r['p_floor'],
                                      B=r['B'], seed=r['seed']))
            row.update(specific_shares(cls_of[a], cls_of[b]))
            pairs.append(row)
            for x, y, src, dst in (('A', 'B', a, b), ('B', 'A', b, a)):
                q, share = row[f'matched_{x}_depth_in_{y}_q25'], row[f'only_{x}_above_matched_q25_in_{y}']
                if row[f'only_{x}'] and np.isfinite(q):
                    notes.append(f'{caller}, {src}-only ({row[f"only_{x}"]}): {dst} insulation depth there median '
                                 f'{row[f"only_{x}_depth_in_{y}_median"]:.3g}; at the matched {src} boundaries lower '
                                 f'quartile {q:.3g}, median {row[f"matched_{x}_depth_in_{y}_median"]:.3g}; over all '
                                 f'{dst} bins median {row[f"depth_{y}_background_median"]:.3g}; share of the {src}-only '
                                 f'boundaries at or above that quartile {share:.3g}')
    for h in held:
        if h['n_one_type_read']:
            notes.append(f'{h["caller"]}, held-out check, {h["condition"]} calls of {h["selected_on"]} with no {h["against"]} '
                         f'consensus boundary ({h["n_one_type_read"]} read): insulation depth on {h["read_on"]} median '
                         f'{h["one_type_heldout_median"]:.3g}, on {h["against"]} {h["one_type_other_median"]:.3g}; '
                         f'per-site difference median {h["one_type_diff_median"]:.3g}, held-out deeper at '
                         f'{h["one_type_share_heldout_deeper"]:.3g} of sites and on {h["chroms_heldout_deeper"]} of '
                         f'{h["chroms_read"]} chromosomes; at its matched calls (the two conditions\' depth offset) '
                         f'{h["matched_diff_median"]:.3g}, so {h["one_type_minus_matched"]:.3g} beyond it')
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
    pd.concat(classes, ignore_index=True).to_csv(out / 'classes.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(held).to_csv(out / 'heldout.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(reps, columns=['caller', 'condition', 'against', 'held_out', 'selected_on', 'read_on', 'read_condition',
                                'n_sites', 'missed', 'miss_share']).to_csv(out / 'replicates.tsv', sep='\t', index=False,
                                                                           float_format='%.6g')
    pd.DataFrame(by_rule).to_csv(out / 'by_replicates.tsv', sep='\t', index=False, float_format='%.17g')
    pd.DataFrame(by_radius).to_csv(out / 'by_radius.tsv', sep='\t', index=False, float_format='%.17g')
    notes += [f'{c}: one replicate; its consensus set is that replicate\'s evaluable calls (no reproducibility '
              'requirement)' for c in conds if len(members[c]) == 1]
    said = lacking_said(pairs, ref) + window_said(by_window, window, window_beside)
    tables = {}
    if by_window:
        pd.DataFrame(by_window).to_csv(out / 'by_window.tsv', sep='\t', index=False, float_format='%.17g')
        tables['by_window'] = out / 'by_window.tsv'
    facts = {'window_bp': window, 'window_beside_bp': window_beside, 'bin_size': size, 'tolerance_bp': tol, 'conditions': conds,
             'replicates': {c: list(members[c]) for c in conds}, 'min_replicates': need, 'seconds': timer.seconds(),
             'callers': caller_facts,
             'counting_unit': 'each consensus boundary counted once per direction; shares have the source condition\'s '
                              'consensus boundaries as denominator',
             'other_depth': 'insulation depth (-log2 insulation score) of the other condition: mean over its replicates '
                            'that can evaluate the bin (at least min_replicates of them), the deepest bin within the '
                            'tolerance of the boundary; background = the same over all its bins',
             'heldout': 'calls of one replicate with no consensus boundary of the other condition within the tolerance '
                        '(evaluable there), read on the same condition\'s other replicates (which did not select them) '
                        'and on the other condition; difference = held-out own minus other, insulation depth as '
                        'other_depth; matched calls of the replicate read the same way give the depth offset between '
                        'the conditions, subtracted in one_type_minus_matched',
             'lacking': 'share of a condition\'s consensus boundaries the other condition lacks, over those it can '
                        'evaluate (matched + only): with no consensus boundary of the other nearby (upper bound: a single '
                        'missed replicate call loses it), with no call of any of its replicates nearby (lower bound: a '
                        'single call keeps it), and per replicate: 1 - (1 - the other condition\'s replicate miss rate) / '
                        '(1 - the own held-out replicate miss rate) at the consensus of the own other replicates',
             'null': 'circular shift of the source consensus set along each chromosome (regioneR), share matched in '
                     'the target; p = two-sided, (1 + b) / (1 + B)'}
    write_result(job, tables={'pairs': out / 'pairs.tsv', 'boundaries': out / 'boundaries.tsv', 'null': out / 'null.tsv',
                              'classes': out / 'classes.tsv', 'heldout': out / 'heldout.tsv',
                              'replicates': out / 'replicates.tsv',
                              'by_replicates': out / 'by_replicates.tsv', 'by_radius': out / 'by_radius.tsv', **tables},
                 facts={**facts, **({'on_these_data': said} if said else {})}, notes=notes)


if __name__ == '__main__':
    main()
