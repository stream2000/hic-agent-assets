"""Verdict verb: do a condition's replicates agree on one quantity (the P(s) curve, compartment strength), by the
pooling rule of replicate_merge_check read on that quantity's pair differences instead of SCC.

Input: pair tables as sample_pair_difference writes them (sample_a, condition_a, sample_b, condition_b, difference;
one row per pair and, for a curve, per log distance bin). Each table, and within it each branch, depth seed and
analysis, is judged on its own. The distance of two samples is the mean of `difference` over the table's rows for
that pair (for P(s): the mean |log2(Pa/Pb)| over the log distance bins, every bin weighted alike, as the curves are
read on log-log axes; for compartment strength: the one |log2(Sa/Sb)|). A pair with no finite difference has no
distance.

The rule is replicate_merge_check.judge() with the distance as a dissimilarity (similarity = -distance), so the
three numbers keep their meaning:
  own   = the smallest distance of s to another sample of its condition (its closest replicate);
  other = the smallest distance of s to any sample of another condition;
  usual = the largest same-condition distance of the other conditions (how far apart the dataset's other
          replicates are at worst).
  consistent       own <= other;
  closer_to_other  own > other, own <= usual: its replicate pair differs no more than the other replicate pairs,
                   and this quantity does not tell its condition from that one (common: a treatment that leaves
                   P(s) or compartment strength unchanged). Not a label check: the labels are read on SCC
                   (sample_grouping);
  outlier          own > other and own > usual: its replicate is farther from it than any other replicate pair is
                   apart, and another condition's sample is nearer.
A condition: poolable (every sample consistent), not_distinct (replicates agree, the quantity does not separate the
condition from another), review (an outlier: the replicates disagree on this quantity), single_sample;
not_evaluable without labels or with one labelled condition (nothing to compare the replicate pair against).

Basis: biological replicates should be more alike than non-replicates (Yang et al. 2017; Yardimci et al. 2019 judge
reproducibility measures by separating replicate pairs from non-replicate pairs, and name deciding whether two
replicates can be pooled as a use). The papers that pool replicates after looking at P(s) and saddle strength say
only that the replicates were similar (e.g. Schwarzer et al. 2017: the replicate maps "showed extensive
similarities, allowing us to pool"); no paper gives a rule for these two quantities, so the SCC rule is carried over
and that is said on the card. Proposals only: nothing is excluded or merged."""
import numpy as np
import pandas as pd

from ._common import outputs, read_table, write_table
from .replicate_merge_check import judge

GROUPS = ('branch', 'depth_seed', 'analysis')
COLUMNS = ['branch', 'depth_seed', 'analysis', 'level', 'condition', 'sample', 'n_samples', 'own_distance',
           'own_partner', 'other_distance', 'other_partner', 'usual_distance', 'n_rows', 'status', 'reason', 'closest']
REASON = {
    'consistent': 'its closest replicate is at least as near as any sample of another condition',
    'closer_to_other': 'nearer to a sample of another condition than to its replicate, while its replicate pair '
                       'differs no more than the other replicate pairs: the replicates agree, and this quantity does '
                       'not tell the two conditions apart (the labels are checked on SCC, sample_grouping)',
    'outlier': 'nearer to another condition than to its replicate, and its replicate pair differs more than every '
               'other replicate pair: the replicates disagree on this quantity',
    'no_replicate': 'only sample of its condition: nothing to compare (a time point is not a replicate)',
    'poolable': 'every sample is nearest to its own replicates',
    'not_distinct': 'the replicates agree as well as the other replicate pairs, but this quantity does not tell the '
                    'condition from another (a sample is nearer to it): no reason not to pool on this quantity',
    'review': 'a sample of the condition is an outlier on this quantity: check it before pooling',
    'single_sample': 'one sample: nothing to pool',
    'not_evaluable': 'fewer than two labelled conditions: no other replicate pair to compare against',
    'unlabelled': 'no condition label: its replicates are unknown',
}


def distances(part):
    """{(a, b): (mean difference over the pair's finite rows, number of rows)} both ways, and {sample: condition}."""
    out, condition_of = {}, {}
    for (a, b), rows in part.groupby(['sample_a', 'sample_b'], sort=False):
        d = pd.to_numeric(rows['difference'], errors='coerce').astype(float)
        d = d[np.isfinite(d)]
        value = (float(d.mean()) if len(d) else np.nan, len(rows))
        out[(a, b)] = out[(b, a)] = value
    for side in 'ab':
        for s, c in zip(part[f'sample_{side}'], part[f'condition_{side}']):
            if c is not None and not (isinstance(c, float) and np.isnan(c)) and str(c) != '':
                condition_of[s] = c
            else:
                condition_of.setdefault(s, None)
    return out, condition_of


def agreement(part):
    """Rows (samples, then conditions) for one pair table part (one branch, seed and analysis)."""
    dist, labels = distances(part)
    condition_of = {s: c for s, c in labels.items() if c is not None}
    if len(set(condition_of.values())) < 2:
        rows = [dict(level='sample', condition=condition_of.get(s), sample=s, status='not_evaluable',
                     reason=REASON['unlabelled' if s not in condition_of else 'not_evaluable']) for s in sorted(labels)]
        return rows + [dict(level='condition', condition=c, sample=None, n_samples=sum(v == c for v in condition_of.values()),
                            status='not_evaluable', reason=REASON['not_evaluable'])
                       for c in sorted(set(condition_of.values()), key=str) or [None]]
    total = pd.DataFrame([dict(sample_a=a, sample_b=b, scc=-v[0]) for (a, b), v in dist.items()
                          if a in condition_of and b in condition_of])
    rows = []
    for r in judge(total, condition_of):
        flip = lambda x: -x if x is not None and np.isfinite(x) else np.nan
        own, other, usual = (flip(r.get(k, np.nan)) for k in ('own_scc', 'other_scc', 'usual_scc'))
        row = dict(level=r['level'], condition=r['condition'], sample=r['sample'], n_samples=r['n_samples'],
                   status=r['status'], reason=REASON[r['status']] if r['status'] in REASON else r['reason'])
        if r['level'] == 'sample':
            row.update(own_distance=own, own_partner=r.get('own_partner'), other_distance=other,
                       other_partner=r.get('other_partner'), usual_distance=usual,
                       n_rows=dist.get((r['sample'], r.get('own_partner')), (None, None))[1])
            if r['status'] in ('outlier', 'closer_to_other'):
                row['closest'] = (f"nearest to {r['other_partner']} ({condition_of[r['other_partner']]}, {other:.3g}); "
                                  f"its replicate {r['own_partner']} at {own:.3g}"
                                  + (f"; the farthest replicate pair elsewhere {usual:.3g}" if np.isfinite(usual) else ''))
        rows.append(row)
    rows += [dict(level='sample', condition=None, sample=s, status='not_evaluable', reason=REASON['unlabelled'])
             for s in sorted(labels) if s not in condition_of]
    return rows


def run(ctx, inputs, params):
    rows, n = [], 0
    for obj in inputs['pairs']:
        frame = read_table(obj.path)[0]
        if 'analysis' not in frame:
            frame['analysis'] = params['result_key'] or obj.facts.get('value')
        groups = [c for c in GROUPS if c in frame]
        for key, part in frame.groupby(groups, sort=False, dropna=False):
            key = dict(zip(groups, key if isinstance(key, tuple) else (key,)))
            rows += [dict(r, **key) for r in agreement(part)]
            n += 1
    table = pd.DataFrame(rows, columns=COLUMNS)
    table['depth_seed'] = pd.to_numeric(table['depth_seed'], errors='coerce').astype('Int64')
    facts = {'rule': 'replicate_merge_check rule on the mean pair difference: own<=other consistent; own>other and '
                     'own>usual outlier; else closer_to_other', 'distance': 'mean of difference over the pair rows'}
    # one subdirectory per depth seed the table carries, as sample_pair_difference: the step runs in every depth
    # block of a family, and one file name would keep only the last block on delivery
    seeds = table['depth_seed'].dropna().unique()
    where = ('result/replicate_agreement/' + (params['result_key'] + '/' if params['result_key'] else '')
             + (f'depth_seed{int(seeds[0])}/' if len(seeds) == 1 else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, where + 'agreement.parquet', table, facts, tsv=True)
    conditions = table.loc[table.level.eq('condition')]
    return outputs({'agreement': path}, facts={'agreement': facts},
                   stats={'n_tables': n, 'conditions': sorted(set(zip(conditions.condition.astype(str), conditions.status)))})
