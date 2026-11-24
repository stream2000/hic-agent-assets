"""Anchor degrees and connected components of one or more loop lists."""
from collections import Counter

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ._common import outputs, read_table, write_table
from .overview_science import BEDPE


def anchor_bins(loops, resolution):
    anchors = []
    for side in (1, 2):
        chrom, start, end = (loops[f'{col}{side}'].to_numpy() for col in ('chrom', 'start', 'end'))
        if resolution:
            start = (start + end) // (2 * resolution) * resolution
            end = start + resolution
        anchors.append(list(zip(chrom.astype(str), start, end)))
    return anchors


def graph_tables(loops, resolution, tolerance):
    left, right = anchor_bins(loops, resolution)
    bins = sorted(set(left) | set(right))
    representatives = {}
    first = previous = None
    for anchor in bins:
        if (previous is None or not tolerance or anchor[0] != previous[0]
                or anchor[1] - previous[1] > tolerance):
            first = anchor
        representatives[anchor] = first
        previous = anchor

    nodes = sorted(set(representatives.values()))
    indexes = {node: i for i, node in enumerate(nodes)}
    a = np.array([indexes[representatives[anchor]] for anchor in left], dtype=int)
    b = np.array([indexes[representatives[anchor]] for anchor in right], dtype=int)
    adjacency = coo_matrix((np.ones(len(a), dtype=int), (a, b)), shape=(len(nodes), len(nodes)))
    _, labels = connected_components(adjacency, directed=False)
    # Number the components by the first genomic bin in each.
    ordered = np.unique(labels, return_index=True)[1].argsort()
    labels = ordered.argsort()[labels]
    sizes = np.bincount(labels)
    degree = np.bincount(np.r_[a, b[a != b]], minlength=len(nodes))
    anchor_table = pd.DataFrame(nodes, columns=['chrom', 'start', 'end']).assign(
        degree=degree, component_id=labels + 1, component_size=sizes[labels])
    components = pd.DataFrame(dict(component_id=np.arange(1, len(sizes) + 1), component_size=sizes,
                                   n_loops=np.bincount(labels[a], minlength=len(sizes))))
    distribution = pd.DataFrame(sorted(Counter(sizes).items()), columns=['component_size', 'n_components'])
    summary = pd.DataFrame([dict(n_anchors=len(nodes), n_components=len(sizes),
                                 median_degree=float(np.median(degree)) if len(nodes) else np.nan,
                                 largest_component=int(sizes.max()) if len(sizes) else 0)])
    loop_table = loops[BEDPE].assign(component_id=labels[a] + 1, component_size=sizes[labels[a]])
    return dict(anchors=anchor_table, components=components, distribution=distribution, loops=loop_table,
                summary=summary)


def run(ctx, inputs, params):
    tolerance = params['anchor_merge_tolerance_bp']
    if tolerance < 0:
        raise ValueError('anchor_merge_tolerance_bp must be nonnegative')
    collected = {}
    for obj in inputs['loops']:
        loops = read_table(obj.path)[0]
        if params['chroms']:
            loops = loops.loc[loops.chrom1.isin(params['chroms']) & loops.chrom2.isin(params['chroms'])]
        resolution = obj.facts.get('resolution')
        if not isinstance(resolution, int):
            resolution = None
        tables = graph_tables(loops, resolution, tolerance)
        for name, table in tables.items():
            collected.setdefault(name, []).append(table.assign(
                loop_set=obj.facts.get('sample') or obj.facts.get('name') or 'fixed',
                sample=obj.facts.get('sample') or '', condition=obj.facts.get('condition') or ''))
    metadata = dict(loop_sets=[obj.object_id for obj in inputs['loops']], anchor_merge_tolerance_bp=tolerance)
    return outputs({name: write_table(ctx, f'result/loop_anchor_networks/{name}.parquet',
                                     pd.concat(tables, ignore_index=True), metadata, tsv=True)
                    for name, tables in collected.items()}, {name: metadata for name in collected})
