"""Descriptive sample/group clustering from selected-region cosine pairs."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import squareform
from ._common import one, outputs, read_table, write_table

def cluster_pairs(pairs, cluster_counts):
    columns = ['level', 'n_clusters', 'sample', 'cluster', 'n_segments', 'method']
    rows = []
    for level, part in pairs.groupby('level', sort=False):
        names = sorted(set(part.sample_a) | set(part.sample_b))
        if len(names) < 2:
            continue
        matrix = np.full((len(names), len(names)), np.nan)
        np.fill_diagonal(matrix, 0)
        for (a, b), group in part.groupby(['sample_a', 'sample_b']):
            finite = group.cosine.dropna()
            if len(finite):
                i, j = names.index(a), names.index(b)
                matrix[i, j] = matrix[j, i] = 1-float(finite.median())
        if not np.isfinite(matrix).all():
            continue
        tree = linkage(squareform(matrix), method='average')
        for count in cluster_counts:
            if count < 1 or count > len(names):
                raise ValueError('cluster_counts must be between 1 and the number of pairwise estimable samples/groups')
            labels = cut_tree(tree, n_clusters=[count])[:, 0]+1
            rows.extend(dict(level=level, n_clusters=count, sample=name, cluster=int(label),
                n_segments=part.segment_id.nunique(), method='average linkage on 1 - median segment cosine; descriptive')
                for name, label in zip(names, labels))
    return pd.DataFrame(rows, columns=columns)


def run(ctx, inputs, params):
    obj=one(inputs,'pairs'); pairs,meta=read_table(obj.path)
    frame=cluster_pairs(pairs,params['cluster_counts'])
    facts={**meta,**obj.facts,'cluster_counts':params['cluster_counts'],'grouping':'average linkage on 1-median segment cosine; descriptive only'}
    dest='result/reference_drf_grouping/'
    (ctx.staging/dest).mkdir(parents=True,exist_ok=True)
    path=write_table(ctx,dest+'groups.parquet',frame,facts,tsv=True)
    return outputs({'groups':path},facts={'groups':facts},stats={'clustering_status':'complete' if len(frame) else 'not_requested_or_incomplete_pairwise_support'})
