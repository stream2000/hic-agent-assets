"""Average-linkage 1-SCC clustering; a proposal, independent of wet-lab groups."""
import numpy as np
from scipy.cluster.hierarchy import cut_tree, leaves_list, linkage
from scipy.spatial.distance import squareform
from ._common import one, output, read_table, short_of, write_json


def run(ctx, inputs, params):
    obj = one(inputs, 'scc')
    frame, _ = read_table(obj.path)
    frame = frame.loc[frame.chrom.eq('ALL')]
    samples = sorted(set(frame.sample_a))
    values = frame.pivot(index='sample_a', columns='sample_b', values='scc').loc[samples, samples].to_numpy()
    distance = np.clip(1 - (values + values.T) / 2, 0, 2)
    np.fill_diagonal(distance, 0)
    k = params['k']
    # fewer samples than clusters asked, or an SCC that was not computed (a distance with no value): no clustering, said
    # in words on the record (the same record, no groups), not a scipy error
    short = short_of(len(samples), max(2, k), 'samples', f'{k} clusters of 1 - SCC')
    if not short and not np.isfinite(distance).all():
        short = dict(n=len(samples), min_n=2, not_evaluable='the SCC of some pair was not computed (replicate_similarity says why): no distance to cluster')
    if short:
        record = dict(groups={}, status='not_evaluable', source_scc=obj.object_id, distance='1-SCC',
                      linkage_method=params['linkage_method'], k=k, order=[], **short)
        return output('grouping', write_json(ctx, 'grouping.json', record), facts=record,
                      stats={'n_samples': len(samples), 'k': k})
    z = linkage(squareform(distance), method=params['linkage_method'])
    labels = cut_tree(z, n_clusters=[k]).ravel()
    groups = {str(i + 1): [s for s, label in zip(samples, labels) if label == i]
              for i in range(k)}
    write_json(ctx, 'clusters.json', groups)
    record = dict(groups=groups, status='proposal', source_scc=obj.object_id,
                  distance='1-SCC', linkage_method=params['linkage_method'],
                  k=k, order=[samples[i] for i in leaves_list(z)])
    return output('grouping', write_json(ctx, 'grouping.json', record), facts=record,
                  stats={'n_samples': len(samples), 'k': params['k']})
