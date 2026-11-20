"""Average-linkage 1-SCC clustering; a proposal, independent of wet-lab groups."""
import numpy as np
from scipy.cluster.hierarchy import cut_tree, leaves_list, linkage
from scipy.spatial.distance import squareform
from ._common import one, output, read_table, write_json


def run(ctx, inputs, params):
    obj = one(inputs, 'scc')
    frame, _ = read_table(obj.path)
    frame = frame.loc[frame.chrom.eq('ALL')]
    samples = sorted(set(frame.sample_a))
    values = frame.pivot(index='sample_a', columns='sample_b', values='scc').loc[samples, samples].to_numpy()
    distance = np.clip(1 - (values + values.T) / 2, 0, 2)
    np.fill_diagonal(distance, 0)
    z = linkage(squareform(distance), method=params['linkage_method'])
    labels = cut_tree(z, n_clusters=[params['k']]).ravel()
    groups = {str(i + 1): [s for s, label in zip(samples, labels) if label == i]
              for i in range(params['k'])}
    write_json(ctx, 'clusters.json', groups)
    record = dict(groups=groups, status='proposal', source_scc=obj.object_id,
                  distance='1-SCC', linkage_method=params['linkage_method'],
                  k=params['k'], order=[samples[i] for i in leaves_list(z)])
    return output('grouping', write_json(ctx, 'grouping.json', record), facts=record,
                  stats={'n_samples': len(samples), 'k': params['k']})
