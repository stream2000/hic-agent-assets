"""Propose groups from fixed SCC measurements without recomputing HiCRep. Given the equal-depth SCC (branch=depth)
beside the SCC of the maps as they are (branch=main), the evidence, neighbours and clusters read the equal-depth one
(its first seed): SCC falls with depth, and HiCRep's packages and Yardimci et al. 2019 compare at equal depth."""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import scc_cluster
from ._common import output, read_table, write_json, write_table
from hicagent.asset_api import StepInput, StepOutput

NEIGHBOR_COLUMNS = ['branch', 'depth_seed', 'sample', 'condition', 'nearest', 'nearest_scc', 'second', 'second_scc', 'margin',
                    'farthest', 'farthest_scc', 'n_partners', 'paired_control', 'paired_control_scc',
                    'other_controls_mean_scc']


def primary(tables):
    """(object, frame, settings, branch, depth_seed) of the SCC table read: the lowest-seed equal-depth table when one
    is given, else the maps as they are."""
    read = []
    for obj in tables:
        frame, settings = read_table(obj.path)
        branch = frame['branch'].iloc[0] if 'branch' in frame and len(frame) else 'main'
        seed = frame['depth_seed'].iloc[0] if 'depth_seed' in frame and len(frame) else None
        seed = None if seed is None or pd.isna(seed) else int(seed)
        read.append((branch != 'depth', -1 if seed is None else seed, obj, frame, settings, branch, seed))
    return min(read, key=lambda x: x[:2])[2:]


def run(ctx, inputs, params):
    obj, frame, settings, branch, seed = primary(inputs['scc'])
    matrices = {s: SimpleNamespace(facts=facts) for s, facts in settings['sample_metadata'].items()}
    registered = defaultdict(list)
    for sample in sorted(matrices):
        registered[matrices[sample].facts['condition']].append(sample)
    for side in ('a', 'b'):
        frame['condition_' + side] = frame['sample_' + side].map(
            {s: m.facts['condition'] for s, m in matrices.items()})
    root = ctx.staging / 'result/similarity_groups'
    root.mkdir(parents=True)
    out = StepOutput(files={}, facts={})
    clusters = []
    for k in params['cluster_counts']:
        cluster_ctx = SimpleNamespace(staging=ctx.staging / f'cluster_k{k}')
        obj = StepInput('similarity', 'scc_matrix', obj.path, None, settings)
        grouped = scc_cluster.run(cluster_ctx, {'scc': [obj]},
                                  dict(k=k, linkage_method=params['linkage_method']))
        record = grouped.facts['grouping']
        for group, members in record['groups'].items():
            for sample in members:
                clusters.append(dict(branch=branch, depth_seed=seed, sample=sample, k=k, cluster=group,
                                     linkage_method=params['linkage_method'], status='proposal', not_evaluable=''))
        if record['status'] == 'not_evaluable':      # no clustering at this k: one row per sample, no cluster, the reason
            clusters.extend(dict(branch=branch, depth_seed=seed, sample=sample, k=k, cluster=None,
                                 linkage_method=params['linkage_method'], status='not_evaluable',
                                 not_evaluable=record['not_evaluable']) for sample in sorted(matrices))
    out.files['clusters'] = write_table(ctx, 'result/similarity_groups/clusters.parquet',
        pd.DataFrame(clusters, columns=['branch', 'depth_seed', 'sample', 'k', 'cluster', 'linkage_method', 'status',
                                        'not_evaluable']), tsv=True)
    out.facts['clusters'] = {'cluster_counts': params['cluster_counts']}
    proposal = params['proposal'] or {
        condition: dict(members=members, excluded=[],
                        reason='Registered experimental condition, for the user to confirm; where the similarity '
                               'groups the samples otherwise (replicate_merge_check labels.tsv), check the sample '
                               'labels first and compare both groupings before confirming.')
        for condition, members in registered.items()}
    write_json(ctx, 'result/similarity_groups/grouping_proposal.json', proposal)
    if not params['proposal']:
        out.stats['effective_params'] = {'proposal': 'grouped by the dataset\'s conditions, no sample excluded: ' + '; '.join(
            f"{c} ({', '.join(r['members'])})" for c, r in proposal.items()) + ' (in full: grouping_proposal.json)'}
    if not params['cluster_counts']:
        out.stats['unused_params'] = {'linkage_method': 'cluster_counts is empty: no hierarchical clustering'}
    memberships = []
    for condition, record in proposal.items():
        for field, included in [('members', True), ('excluded', False)]:
            for sample in record.get(field, []):
                memberships.append(dict(sample=sample, condition=matrices[sample].facts['condition'],
                    replicate=matrices[sample].facts.get('replicate'), proposed_condition=condition,
                    included=included, reason=record['reason'], status='proposal'))
    out.files['groups'] = write_table(ctx, 'result/similarity_groups/groups.parquet',
        pd.DataFrame(memberships, columns=['sample', 'condition', 'replicate',
            'proposed_condition', 'included', 'reason', 'status']), tsv=True)
    out.facts['groups'] = {'status': 'proposal'}
    evidence = []
    total = frame.loc[frame.chrom.eq('ALL') & frame.sample_a.ne(frame.sample_b)]
    for sample in sorted(matrices):
        part = total.loc[total.sample_a.eq(sample)]
        within = part.loc[part.condition_a.eq(part.condition_b), 'scc']
        others = part.loc[part.condition_a.ne(part.condition_b)]
        between = others.scc
        # no finite SCC to another condition (none was computed: the replicate_similarity rows say why) has no closest
        closest = others.loc[between.idxmax()] if between.notna().any() else None
        evidence.append(dict(branch=branch, depth_seed=seed, sample=sample, condition=matrices[sample].facts['condition'],
            within_score=within.mean(), between_score=between.mean(),
            n_within=len(within), n_between=len(between),
            within_min=within.min(), within_max=within.max(),
            max_between=between.max(), max_between_partner=closest.sample_b if closest is not None else None))
    out.files['evidence'] = write_table(ctx, 'result/similarity_groups/evidence.parquet',
                                      pd.DataFrame(evidence), tsv=True)
    out.facts['evidence'] = {}
    # Reading the matrix per sample: its most and least similar other samples, how far the first
    # leads the second, and the registered paired control (same batch) against the others of that condition.
    neighbors = []
    for sample in sorted(matrices):
        part = total.loc[total.sample_a.eq(sample)].sort_values('scc', ascending=False, kind='stable')
        ranked = part.loc[part.scc.notna()]
        top = ranked.iloc[0] if len(ranked) else None
        second = ranked.iloc[1] if len(ranked) > 1 else None
        last = ranked.iloc[-1] if len(ranked) else None
        paired = matrices[sample].facts.get('paired_control')
        paired_scc = others_mean = np.nan
        if paired in matrices:
            peers = part.loc[part.condition_b.eq(matrices[paired].facts['condition'])]
            paired_scc = peers.loc[peers.sample_b.eq(paired), 'scc'].mean()
            others_mean = peers.loc[peers.sample_b.ne(paired), 'scc'].mean()
        neighbors.append(dict(branch=branch, depth_seed=seed, sample=sample, condition=matrices[sample].facts['condition'],
            nearest=None if top is None else top.sample_b, nearest_scc=np.nan if top is None else top.scc,
            second=None if second is None else second.sample_b,
            second_scc=np.nan if second is None else second.scc,
            margin=np.nan if second is None else top.scc - second.scc,
            farthest=None if last is None else last.sample_b, farthest_scc=np.nan if last is None else last.scc,
            n_partners=len(ranked), paired_control=paired, paired_control_scc=paired_scc,
            other_controls_mean_scc=others_mean))
    out.files['neighbors'] = write_table(ctx, 'result/similarity_groups/neighbors.parquet',
        pd.DataFrame(neighbors, columns=NEIGHBOR_COLUMNS), tsv=True)
    out.facts['neighbors'] = {}
    (root / 'README.md').write_text(
        'Groups preserve registered experimental conditions and replicate identifiers. '
        f'SCC read: branch={branch}' + (f', depth_seed={seed}' if seed is not None else '') + ' (the equal-depth SCC '
        'when it was measured). SCC evidence (genome-wide chrom=ALL SCC) is descriptive: within_score/between_score are means over '
        'same-condition / other-condition partners; max_between is the highest SCC to any other-condition sample '
        'and max_between_partner that sample; within_min/within_max the range of same-condition partners (the within-condition '
        'noise scale); no partners gives NaN. '
        'neighbors.tsv ranks the other samples by genome-wide SCC: nearest, second, farthest, and margin = '
        'nearest minus second (how clearly the first leads). paired_control_scc is the SCC to the registered '
        'paired control, other_controls_mean_scc the mean SCC to the other samples of that control condition '
        '(a batch effect shows as the paired control being systematically closer). '
        'Optional clustering uses explicitly supplied k, average linkage and 1-SCC distance. '
        'All memberships are proposals for the user to confirm; where the similarity groups the samples otherwise '
        '(replicate_merge_check/labels.tsv gives the grouping by similarity and the merge check under it), check the '
        'sample labels first and compare both groupings.\n')
    return out
