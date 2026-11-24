"""Verdict verb: can a condition's replicates be pooled, is any sample an outlier, and do the samples group by their
conditions — one stated rule on the genome-wide (chrom=ALL) HiCRep SCC that replicate_similarity measured. Every SCC
table given (the equal-depth draws, branch=depth, and the maps as they are, branch=main) is judged on its own; the
equal-depth table is the primary reading (HiCRep's packages downsample the deeper map to the shallower before SCC,
and Yardimci et al. 2019 downsampled every pairwise comparison: SCC falls with depth).

For a sample s of condition c (c with at least two samples):
  own   = the highest SCC of s to another sample of c (its closest replicate);
  other = the highest SCC of s to any sample of another condition;
  usual = the lowest SCC of the same-condition pairs of the other conditions (how alike the dataset's other
          replicates are at worst).
  consistent       own >= other (no other condition: consistent);
  closer_to_other  own < other, own >= usual (or no other condition has replicates): s is closer to a sample of
                   another condition than to its own replicates, while its replicate pair is as alike as the other
                   replicate pairs; the similarity does not group s with its condition. Two readings fit and the SCC
                   cannot tell them apart: the two conditions do not differ on this map, or a label is wrong;
  outlier          own < other and own < usual: s is closer to another condition than to its replicate, and its
                   replicate is less alike than any other replicate pair in the data.
A condition: single_sample (one sample), review (some sample is an outlier), not_distinct (some sample is closer to
another condition: the replicates agree, but the similarity does not tell the condition from that one; check the
labels first), poolable (every sample consistent).
A sample without a condition label is not_evaluable (nothing says which samples are its replicates); when no sample
has one, the only condition row is not_evaluable too. So is every sample and the condition when all labelled samples
are in one condition (e.g. an import that put every sample under 'unlabeled'): with no other condition there is
nothing to compare the replicates against, every sample would read consistent and the condition poolable whatever the
data, so the check says not_evaluable instead of passing.

Labels against the similarity (the `labels` table): when some sample is closer to another condition than to its
replicates (outlier or closer_to_other), every relabelling that swaps the labels of two samples of different conditions,
or rotates three, is tried. One is proposed when, on the conditions it touches, it makes them separate cleanly by the
replicate rule (each condition's same-condition SCC all above every SCC across them) where the given labels do not,
and it raises the sum of same-condition SCC, and the given labels miss separating those conditions by at least the
range of the replicate-pair SCCs under the proposed labels (the strength rule of measures/replicate_rule.yaml; conditions
that are merely alike, such as a washout close to its control, miss by less): labels_disagree, a likely label swap, with the merge check under the
proposed labels (level=regrouped). The simplest is proposed (fewest changed labels, then the highest sum);
relabellings that fit equally are all named (the similarity gives the groups, not their names). When no relabelling
fits but some sample is closer to another condition than to its replicates, groups_differ: the similarity does not
group the samples by their conditions, said as such with the samples named. labels_consistent only when every sample
is consistent; not_evaluable without labels or with one labelled condition. Swaps
and 3-cycles first: a label error is most often two tubes or files exchanged. When none fits, moving one outlier (or
closer_to_other) sample to another condition is tried by the same rule (one of the two conditions may be left with a
single sample, the other's pairs being the threshold; the same-condition SCC compared as a mean): a sample assigned
to the wrong condition outright, or whose treatment did not take, which a swap cannot explain (a treated replicate
as alike the controls as they are to each other, the other treated replicate unlike everyone).
Sample names against the labels: a sample whose name contains another condition's name as a word (bounded by a
non-letter, case ignored) and not its own is named in the labels table (level=name). The similarity cannot see a swap
between conditions that are alike (an untreated and a vehicle-only control), the names can; when the similarity finds
no swap but names disagree, the dataset row is names_disagree. Either way, a condition holding or named by a sample
whose label is in doubt (changed by the proposed relabelling, or named against its label) is check_labels, whatever
its own status (poolable, not_distinct or review): its pooling verdict rests on labels that may be wrong, and an
outlier there is the mislabelled sample as likely as a bad library (replay 11-15, label swap: the outlier of the
treated condition was the control sample labelled treated).
Conditions against each other (the `separation` table): for every pair of conditions, the replicate rule of
measures/replicate_rule.yaml on SCC (a similarity): beyond replicate variation when every same-condition pair of the
two is more alike than every pair across them, margin = lowest same-condition SCC minus highest SCC across, graded by
the range of the same-condition SCCs (strength). This is the within-data form of Yardimci et al. 2019's threshold
(the midpoint between the least reproducible replicate pair and the most reproducible non-replicate pair) and of
Yang et al. 2017's separation of biological replicates from non-replicates; the absolute thresholds of those papers
hold only at their resolution, h and depth.
Proposals only: nothing is excluded or merged. Each SCC table (each depth branch and seed) is judged on its own;
the rows carry its branch and depth_seed.
Across the tables: a swapped label is a property of the samples and groups them the same way on the maps as they are
and on every equal-depth draw; among samples this alike that no grouping is real, the best relabelling follows the
draw (replay 11-15: conditions of one experiment with no clear change on the maps, the original depth proposed one
move, the equal-depth draw a different swap). When some table proposes a relabelling and not every table proposes
the same groups, those tables say labels_unsettled instead of labels_disagree, and the conditions they doubted are
not check_labels on that account (a name naming another condition still is). With one table there is nothing to
compare: its proposal stands."""
from itertools import combinations, permutations

import numpy as np
import pandas as pd

from ._common import outputs, read_table, write_table

COLUMNS = ['branch', 'depth_seed', 'level', 'condition', 'sample', 'n_samples', 'own_scc', 'own_partner',
           'other_scc', 'other_partner', 'usual_scc', 'status', 'reason', 'closest']
REASON = {
    'consistent': 'closest replicate at least as alike as any sample of another condition',
    'closer_to_other': 'closer to a sample of another condition than to its own replicates (its replicate pair is as '
                       'alike as the other replicate pairs): the similarity does not group it with its condition; '
                       'either the two conditions do not differ on this map or a label is wrong (the labels table '
                       'says whether a relabelling explains it)',
    'outlier': 'closer to another condition than to its replicates, and its replicate pair is less alike than every other replicate pair',
    'no_replicate': 'only sample of its condition: nothing to compare (a time point is not a replicate)',
    'poolable': 'every sample of the condition is closest to its own replicates',
    'not_distinct': 'its replicates agree as well as the other replicate pairs, but a sample is closer to another '
                    'condition: the similarity does not tell this condition from that one (the labels table says '
                    'whether a relabelling explains it; when none does, the conditions do not differ on this map and '
                    'the replicates can be pooled)',
    'review': 'a sample of the condition is an outlier: check it before pooling',
    'single_sample': 'one sample: nothing to pool',
    'check_labels': 'a sample of the condition, or one named after it, may be mislabelled (labels table): check the '
                    'labels before pooling (an outlier under the given labels may be that sample)',
    'no_scc': 'the SCC of this sample with its replicates was not computed (replicate_similarity says why: a chromosome '
              'shorter than the SCC window leaves no value): there is nothing to compare, and nothing to pool on',
    'unlabelled': 'no condition label: its replicates are unknown, nothing to compare',
    'no_labels': 'no sample has a condition label: the replicates to compare are unknown, so pooling cannot be judged',
    'one_condition': 'every sample is in one condition: no other condition to compare the replicates against, so the '
                     'check cannot fail and says nothing (label the samples by condition to judge pooling)',
}
LABEL_COLUMNS = ['branch', 'depth_seed', 'level', 'sample', 'condition', 'proposed_condition', 'changed', 'status',
                 'swap', 'outliers_given', 'outliers_proposed', 'within_scc_given', 'within_scc_proposed', 'reason']
LABEL_REASON = {
    'labels_consistent': 'every sample is closest to its own replicates: the similarity groups the samples by their labels',
    'groups_differ': 'the similarity does not group the samples by their conditions (samples closer to another '
                     'condition than to their replicates); no swap or move of labels separates the conditions by more '
                     'than the replicate pairs vary: on this map these conditions are alike (a label swap between '
                     'conditions this alike cannot be seen here; the sample names are checked separately)',
    'labels_disagree': 'with the proposed labels the conditions separate cleanly and same-condition samples are more alike: '
                       'the similarity groups the samples differently from the labels, possibly swapped labels or a '
                       'sample of another condition (or whose treatment did not take); check the sample labels first',
    'labels_unsettled': 'a relabelling fits this SCC table, but not every SCC table of the run (the original depth '
                        'and each equal-depth draw) proposes the same groups: the grouping follows the draw, as it '
                        'does among samples this alike, while a swapped label groups the samples the same way on '
                        'every table; read as conditions alike on this map, not as a label error',
    'not_evaluable': 'fewer than two labelled conditions: no labels to check',
    'names_disagree': 'the similarity finds no swap (the conditions may simply be alike), but sample names name another '
                      'condition than their label: check the sample labels first',
    'name_names_other': 'the sample name names another condition than its label',
}


def name_mismatches(condition_of):
    """{sample: the other condition its name names}: the name contains another condition's name as a word (not
    preceded or followed by a letter or digit, except a following digit, as in R1; case ignored) and not its own."""
    import re
    word = lambda c, name: re.search(rf'(?<![A-Za-z0-9]){re.escape(str(c))}(?![A-Za-z])', str(name), re.I)
    conditions = sorted(set(map(str, condition_of.values())), key=len, reverse=True)
    out = {}
    for sample, own in condition_of.items():
        if word(own, sample):
            continue
        other = next((c for c in conditions if c != str(own) and word(c, sample)), None)
        if other is not None:
            out[sample] = other
    return out


def _names_text(names, condition_of):
    return 'sample names naming another condition: ' + '; '.join(
        f'{s} (labelled {condition_of[s]}) names {c}' for s, c in sorted(names.items()))


def judge(total, condition_of):
    """Rows (samples, then conditions) for one SCC table: total holds the chrom=ALL pairs, self pairs dropped."""
    members = {}
    for s in sorted(condition_of):
        members.setdefault(condition_of[s], []).append(s)
    scc = {(a, b): v for a, b, v in total[['sample_a', 'sample_b', 'scc']].itertuples(index=False)}
    pairs = {c: [scc.get((a, b), np.nan) for i, a in enumerate(m) for b in m[i + 1:]] for c, m in members.items()}

    def best(s, partners):
        vals = [(scc.get((s, p), np.nan), p) for p in partners]
        vals = [(v, p) for v, p in vals if np.isfinite(v)]
        return max(vals) if vals else (np.nan, None)

    rows, status_of = [], {}
    if len(members) == 1:
        (c, m), = members.items()
        rows = [dict(level='sample', condition=c, sample=s, n_samples=len(m), status='not_evaluable',
                     reason=REASON['one_condition']) for s in m]
        return rows + [dict(level='condition', condition=c, sample=None, n_samples=len(m), status='not_evaluable',
                            reason=REASON['one_condition'])]
    for c, m in members.items():
        usual = [v for o, vs in pairs.items() if o != c for v in vs if np.isfinite(v)]
        usual = min(usual) if usual else np.nan
        for s in m:
            own, own_p = best(s, [p for p in m if p != s])
            other, other_p = best(s, [p for p in condition_of if condition_of[p] != c])
            if len(m) < 2:
                status = 'no_replicate'
            elif not np.isfinite(own):
                status = 'not_evaluable'
            elif not np.isfinite(other) or own >= other:
                status = 'consistent'
            elif np.isfinite(usual) and own < usual:
                status = 'outlier'
            else:
                status = 'closer_to_other'
            status_of[s] = status
            closest = (f"closest to {other_p} ({condition_of[other_p]}, SCC {other:.3g}); closest replicate {own_p} "
                       f"(SCC {own:.3g})" + (f"; least alike replicate pair elsewhere SCC {usual:.3g}" if np.isfinite(usual) else '')
                       if status in ('outlier', 'closer_to_other') else None)
            rows.append(dict(level='sample', condition=c, sample=s, n_samples=len(m), own_scc=own, own_partner=own_p,
                             other_scc=other, other_partner=other_p, usual_scc=usual, status=status,
                             reason=REASON['no_scc' if status == 'not_evaluable' else status],
                             closest=closest))
    for c, m in members.items():
        status = ('single_sample' if len(m) < 2 else 'not_evaluable' if any(status_of[s] == 'not_evaluable' for s in m)
                  else 'review' if any(status_of[s] == 'outlier' for s in m)
                  else 'not_distinct' if any(status_of[s] == 'closer_to_other' for s in m) else 'poolable')
        rows.append(dict(level='condition', condition=c, sample=None, n_samples=len(m), status=status,
                         reason=REASON['no_scc' if status == 'not_evaluable' else status]))
    return rows


def _outliers(rows):
    return sum(r['status'] == 'outlier' for r in rows if r['level'] == 'sample')


def _within_sum(scc, condition_of):
    members = {}
    for s in condition_of:
        members.setdefault(condition_of[s], []).append(s)
    return float(sum(scc.get((a, b), 0.0) for m in members.values() for i, a in enumerate(m) for b in m[i + 1:]))


def _clean(scc, labels, touched, single=False):
    """Every pair of the touched conditions separates by the replicate rule on SCC: each one's same-condition pairs
    are all more alike than every pair across the two (needs two samples in each; with single, one of the two may
    have a single sample, and the other's pairs are the threshold: a sample moved out of a pair)."""
    members = {c: [s for s in labels if labels[s] == c] for c in touched}
    for c1, c2 in combinations(sorted(touched), 2):
        sizes = sorted((len(members[c1]), len(members[c2])))
        if sizes[1] < 2 or (sizes[0] < 2 and not single) or sizes[0] < 1:
            return False
        within = [scc.get((a, b), np.nan) for c in (c1, c2) for a, b in combinations(members[c], 2)]
        across = [scc.get((a, b), np.nan) for a in members[c1] for b in members[c2]]
        if not np.isfinite(within + across).all() or not min(within) > max(across):
            return False
    return True


def _shortfall(scc, labels, touched):
    """How far the labels miss separating the touched conditions: the largest SCC across two of them minus the
    smallest same-condition SCC among them (positive = they do not separate)."""
    members = {c: [s for s in labels if labels[s] == c] for c in touched}
    within = [scc.get((a, b), np.nan) for c in touched for a, b in combinations(members[c], 2)]
    across = [scc.get((a, b), np.nan) for c1, c2 in combinations(sorted(touched), 2) for a in members[c1] for b in members[c2]]
    return float(np.nanmax(across) - np.nanmin(within)) if within and across else np.nan


def _replicate_range(scc, labels):
    """Range of all same-condition pair SCCs under these labels (the replicate rule's noise, measures/replicate_rule.yaml)."""
    members = {}
    for s in labels:
        members.setdefault(labels[s], []).append(s)
    v = [scc.get((a, b), np.nan) for m in members.values() for a, b in combinations(m, 2)]
    v = [x for x in v if np.isfinite(x)]
    return float(max(v) - min(v)) if len(v) >= 2 else np.nan


def relabel(total, condition_of):
    """(label rows, regrouped rows, conditions whose labels are in doubt) for one SCC table (module docstring)."""
    by_name = name_mismatches(condition_of) if len(set(condition_of.values())) >= 2 else {}
    doubted = {condition_of[s] for s in by_name} | set(by_name.values())
    name_rows = [dict(level='name', sample=s, condition=condition_of[s], proposed_condition=c, status='name_names_other',
                      reason=LABEL_REASON['name_names_other']) for s, c in sorted(by_name.items())]
    scc = {(a, b): v for a, b, v in total[['sample_a', 'sample_b', 'scc']].itertuples(index=False) if np.isfinite(v)}
    given = judge(total, condition_of) if condition_of else []
    base = dict(outliers_given=_outliers(given), within_scc_given=_within_sum(scc, condition_of))
    if len(set(condition_of.values())) < 2:
        return [dict(level='dataset', status='not_evaluable', reason=LABEL_REASON['not_evaluable'], **base)], [], set()
    found = []
    if any(r['status'] in ('outlier', 'closer_to_other') for r in given if r['level'] == 'sample'):
        samples = sorted(condition_of)
        moves = [dict(zip(c, c[::-1])) for c in combinations(samples, 2)]
        moves += [dict(zip(c, p)) for c in combinations(samples, 3) for p in permutations(c)
                  if all(x != y for x, y in zip(c, p))]
        for move in moves:
            labels = dict(condition_of, **{s: condition_of[t] for s, t in move.items()})
            if any(condition_of[s] == labels[s] for s in move):
                continue
            touched = {condition_of[s] for s in move}
            total_ = round(_within_sum(scc, labels), 9)
            # the given labels must miss by more than the replicate-pair range (the strength rule): conditions that are
            # simply alike (a washout close to its control) miss by less, and any relabelling of them fits by chance
            if _clean(scc, labels, touched) and not _clean(scc, condition_of, touched) \
                    and total_ > round(base['within_scc_given'], 9) \
                    and _shortfall(scc, condition_of, touched) >= _replicate_range(scc, labels):
                found.append(((len(move), -total_), labels, judge(total, labels)))
    if not found and any(r['status'] in ('outlier', 'closer_to_other') for r in given if r['level'] == 'sample'):
        # no swap or rotation: a sample assigned to the wrong condition outright (or whose treatment did not take)
        # keeps no group size; move one sample to another condition, judged by the same rule (one of the two may be
        # left with a single sample); the same-condition SCC is compared as a mean, the number of pairs changes
        mean = lambda lab: (_within_sum(scc, lab) / max(1, sum(len(m) * (len(m) - 1) // 2 for m in
                            [[x for x in lab if lab[x] == c] for c in set(lab.values())])))
        moved = [r['sample'] for r in given if r['level'] == 'sample' and r['status'] in ('outlier', 'closer_to_other')]
        for sample in moved:
            for target in sorted(set(condition_of.values()) - {condition_of[sample]}):
                labels = dict(condition_of, **{sample: target})
                touched = {condition_of[sample], target}
                if _clean(scc, labels, touched, single=True) and not _clean(scc, condition_of, touched) \
                        and mean(labels) > mean(condition_of) \
                        and _shortfall(scc, condition_of, touched) >= _replicate_range(scc, labels):
                    found.append(((1, -round(mean(labels), 9)), labels, judge(total, labels)))
    found.sort(key=lambda x: x[0])
    if found:
        best = [f for f in found if f[0] == found[0][0]]
        _, labels, rows = best[0]
        groups = lambda lab: ' | '.join(sorted(', '.join(sorted(s for s in lab if lab[s] == c)) for c in set(lab.values())))
        # equal relabellings that make the same groups differ only in which group carries which name: the similarity
        # gives the groups, not their names
        names = '; '.join(dict.fromkeys(', '.join(f'{s} -> {lab[s]}' for s in sorted(lab) if lab[s] != condition_of[s])
                                        for _, lab, _ in best))
        swap = (f"groups by similarity: {groups(labels)}; groups by the labels: {groups(condition_of)}; "
                f"relabelling{'s that fit equally' if len(best) > 1 else ''}: {names}")
        if by_name:
            swap += '; ' + _names_text(by_name, condition_of)
        head = dict(level='dataset', status='labels_disagree', swap=swap, outliers_proposed=_outliers(rows),
                    within_scc_proposed=_within_sum(scc, labels), reason=LABEL_REASON['labels_disagree']
                    + ('; the similarity tells the groups, not which group carries which name' if len(best) > 1 else ''),
                    **base)
        samples = [dict(level='sample', sample=s, condition=condition_of[s], proposed_condition=labels[s],
                        changed=labels[s] != condition_of[s]) for s in sorted(condition_of)]
        doubted |= {condition_of[s] for _, lab, _ in best for s in lab if lab[s] != condition_of[s]}
        return [head] + samples + name_rows, [dict(r, level='regrouped') for r in rows if r['level'] == 'condition'], doubted
    if by_name:
        return [dict(level='dataset', status='names_disagree', swap=_names_text(by_name, condition_of),
                     reason=LABEL_REASON['names_disagree'], **base)] + name_rows, [], doubted
    apart = [r for r in given if r['level'] == 'sample' and r['status'] in ('outlier', 'closer_to_other')]
    if apart:
        # no relabelling fits, but the similarity still does not group these samples with their conditions: say so
        detail = 'samples closer to another condition than to their replicates: ' + '; '.join(
            f"{r['sample']} (labelled {r['condition']}) is closest to {r['other_partner']} "
            f"({condition_of[r['other_partner']]}, SCC {r['other_scc']:.3g}), its closest replicate {r['own_partner']} "
            f"(SCC {r['own_scc']:.3g})" for r in apart)
        return [dict(level='dataset', status='groups_differ', swap=detail, reason=LABEL_REASON['groups_differ'],
                     **base)], [], set()
    return [dict(level='dataset', status='labels_consistent', reason=LABEL_REASON['labels_consistent'], **base)], [], set()


SEPARATION_COLUMNS = ['branch', 'depth_seed', 'condition_a', 'condition_b', 'n_a', 'n_b', 'within_min', 'within_min_pair',
                      'within_max', 'across_max', 'across_max_pair', 'margin', 'noise', 'verdict', 'strength', 'evidence']


def separation(total, condition_of):
    """Rows (one per pair of conditions) of the replicate rule on SCC (module docstring): beyond replicate variation
    when every same-condition pair of the two is more alike than every pair across them."""
    scc = {(a, b): v for a, b, v in total[['sample_a', 'sample_b', 'scc']].itertuples(index=False) if np.isfinite(v)}
    members = {}
    for s in sorted(condition_of):
        members.setdefault(condition_of[s], []).append(s)
    if len(members) < 2:
        # nothing to separate: said, not an empty table (the card reads the table's branch and its rows)
        return [dict(condition_a=next(iter(members), None), condition_b=None, n_a=len(condition_of), n_b=0,
                     verdict='not_evaluable', evidence='fewer than two labelled conditions')]
    rows = []
    for c1, c2 in combinations(sorted(members, key=str), 2):
        m1, m2 = members[c1], members[c2]
        within_pairs = [(scc[p], p) for m in (m1, m2) for p in combinations(m, 2) if p in scc]
        across_pairs = [(scc[(a, b)], (a, b)) for a in m1 for b in m2 if (a, b) in scc]
        within, across = [v for v, _ in within_pairs], [v for v, _ in across_pairs]
        row = dict(condition_a=c1, condition_b=c2, n_a=len(m1), n_b=len(m2))
        if not within or not across:
            rows.append(dict(row, verdict='not_evaluable', evidence='no replicate pair in either condition'
                             if not within else 'no pair across'))
            continue
        margin = min(within) - max(across)
        noise = max(within) - min(within) if len(within) >= 2 else np.nan
        verdict = 'beyond_replicate_variation' if margin > 0 else 'within_replicate_variation'
        strength = ('' if not np.isfinite(noise) else 'clear' if margin > 0 and margin >= noise
                    else 'marginal' if abs(margin) < noise else 'not_clear')
        single = [c for c, m in ((c1, m1), (c2, m2)) if len(m) < 2]
        # the pairs the bar is set by (the least alike replicate pair, the most alike pair across): one outlying
        # replicate lowers the bar for every other condition, and a reader must be able to see which pair that is
        pair_name = lambda p: f'{p[0]}-{p[1]}'
        rows.append(dict(row, within_min=min(within), within_max=max(within), across_max=max(across), margin=margin,
                         within_min_pair=pair_name(min(within_pairs)[1]), across_max_pair=pair_name(max(across_pairs)[1]),
                         noise=noise, verdict=verdict, strength=strength,
                         evidence=f"weak: {', '.join(map(str, single))} has a single sample" if single else ''))
    return rows


def _proposed_groups(labels):
    """The groups a labels_disagree table proposes (each a set of samples, names left out: the similarity gives the
    groups, not which carries which name), or None."""
    head = next((r for r in labels if r['level'] == 'dataset'), None)
    if not head or head['status'] != 'labels_disagree':
        return None
    by = {}
    for r in labels:
        if r['level'] == 'sample':
            by.setdefault(r['proposed_condition'], set()).add(r['sample'])
    return frozenset(frozenset(g) for g in by.values())


def _unsettled(tables):
    """True when some SCC table proposes a relabelling and the tables do not all propose the same groups (module
    docstring, across the tables); False with one table."""
    judged = [t for t in tables if len(set(t['condition_of'].values())) >= 2]
    proposals = [_proposed_groups(t['labels']) for t in judged]
    if len(judged) < 2 or not any(proposals):
        return False
    return len(set(proposals)) > 1


def run(ctx, inputs, params):
    rows, label_rows, apart_rows, n, tables = [], [], [], {}, []
    for obj in inputs['scc']:
        frame, settings = read_table(obj.path)
        meta = settings['sample_metadata']
        labelled = lambda c: c is not None and not (isinstance(c, float) and np.isnan(c)) and str(c) != ''
        condition_of = {s: m['condition'] for s, m in meta.items() if labelled(m.get('condition'))}
        total = frame.loc[frame.chrom.eq('ALL') & frame.sample_a.ne(frame.sample_b)]
        total = total.loc[total.sample_a.isin(condition_of) & total.sample_b.isin(condition_of)]
        branch = frame['branch'].iloc[0] if 'branch' in frame and len(frame) else 'main'
        seed = frame['depth_seed'].iloc[0] if 'depth_seed' in frame and len(frame) else None
        tag = dict(branch=branch, depth_seed=None if seed is None or pd.isna(seed) else int(seed))
        judged = judge(total, condition_of) if condition_of else []
        judged += [dict(level='sample', condition=None, sample=s, n_samples=None, status='not_evaluable',
                        reason=REASON['unlabelled']) for s in sorted(meta) if s not in condition_of]
        if not condition_of:
            judged.append(dict(level='condition', condition=None, sample=None, n_samples=len(meta),
                               status='not_evaluable', reason=REASON['no_labels']))
        labels, regrouped, doubted = relabel(total, condition_of)
        named = {condition_of[s] for s in name_mismatches(condition_of)} | set(name_mismatches(condition_of).values()) \
            if len(set(condition_of.values())) >= 2 else set()
        tables.append(dict(tag=tag, judged=judged, labels=labels, regrouped=regrouped, doubted=doubted, named=named,
                           total=total, condition_of=condition_of))
        n[branch] = n.get(branch, 0) + 1
    unsettled = _unsettled(tables)
    for t in tables:
        doubted = t['doubted']
        if unsettled:
            doubted = t['named']
            for row in t['labels']:
                if row['level'] == 'dataset' and row['status'] == 'labels_disagree':
                    row.update(status='labels_unsettled', reason=LABEL_REASON['labels_unsettled'])
        for row in t['judged']:
            if row['level'] == 'condition' and row['status'] in ('poolable', 'not_distinct', 'review') and row['condition'] in doubted:
                row.update(status='check_labels', reason=REASON['check_labels'])
        tag = t['tag']
        rows += [dict(row, **tag) for row in t['judged']]
        label_rows += [dict(row, **tag) for row in t['labels']]
        rows += [dict(row, **tag) for row in t['regrouped']]
        apart_rows += [dict(row, **tag) for row in separation(t['total'], t['condition_of'])]
    table = pd.DataFrame(rows, columns=COLUMNS)
    table['depth_seed'] = table['depth_seed'].astype('Int64')
    label_table = pd.DataFrame(label_rows, columns=LABEL_COLUMNS)
    label_table['depth_seed'] = label_table['depth_seed'].astype('Int64')
    apart = pd.DataFrame(apart_rows, columns=SEPARATION_COLUMNS)
    apart['depth_seed'] = apart['depth_seed'].astype('Int64')
    facts = {'rule': 'replicate_merge_check: own>=other consistent; own<other and own<usual outlier; else closer_to_other',
             'scc': 'chrom=ALL (chromosome-length-weighted genome SCC)'}
    (ctx.staging / 'result/replicate_merge_check').mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, 'result/replicate_merge_check/merge_check.parquet', table, facts, tsv=True)
    labels = write_table(ctx, 'result/replicate_merge_check/labels.parquet', label_table, facts, tsv=True)
    separated = write_table(ctx, 'result/replicate_merge_check/separation.parquet', apart, facts, tsv=True)
    # the primary reading: the equal-depth SCC when it was measured (the first seed), else the maps as they are
    primary = table.branch.eq('depth') & table.depth_seed.eq(table.loc[table.branch.eq('depth'), 'depth_seed'].min()) \
        if table.branch.eq('depth').any() else table.branch.eq('main')
    conditions = table.loc[table.level.eq('condition') & primary]
    head = label_table.loc[label_table.level.eq('dataset')]
    verdicts = head.loc[head.branch.eq('depth') if 'depth' in set(head.branch) else head.branch.eq('main'), 'status']
    return outputs({'check': path, 'labels': labels, 'separation': separated},
                   facts={'check': facts, 'labels': facts, 'separation': facts},
                   stats={'n_tables': n, 'reads': 'depth' if 'depth' in n else 'main',
                          'conditions': dict(zip(conditions.condition.astype(str), conditions.status)),
                          'outliers': sorted(table.loc[table.status.eq('outlier'), 'sample'].unique().tolist()),
                          'labels': list(dict.fromkeys(verdicts))})
