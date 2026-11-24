"""Fixed-column HiCRep measurements, independent of grouping decisions."""

import numpy as np
import pandas as pd

from . import replicate_concordance
from ._common import read_table, with_identity, write_json, write_table


def run(ctx, inputs, params):
    out = replicate_concordance.run(ctx, inputs, params)
    frame, settings = read_table(out.files['scc'])
    matrices = {obj.facts['sample']: obj for obj in inputs['matrices']}
    # Equal-depth inputs (downsample_matrix draws) carry their sampling record; that run writes under depth/,
    # so the delivery merges both runs into one similarity.tsv told apart by branch.
    draws = {s: obj.facts['sampling'] for s, obj in matrices.items() if obj.facts.get('sampling')}
    where = 'result/replicate_similarity' + ('/depth' if draws else '')
    root = ctx.staging / where
    root.mkdir(parents=True)
    # A registry naming no conditions makes each sample its own group (Dataset.condition_annotated False): the
    # metadata records no condition then, so the check of replicates reads not_evaluable (no labels), not single samples
    settings['sample_metadata'] = {s: {k: obj.facts.get(k) for k in ('sample', 'condition', 'replicate', 'paired_control')}
                                   | ({'condition': None} if obj.facts.get('condition_annotated') is False else {})
                                   for s, obj in matrices.items()}
    if draws:
        depth = pd.DataFrame([dict(sample=s, scope=d['scope'], depth_seed=d['seed'], region_id=region,
                                   source_contacts=c['source'], target_contacts=c['target'],
                                   realized_contacts=c['realized'])
                              for s, d in sorted(draws.items()) for region, c in d['counts'].items()])
        settings['downsample'] = dict(scope=sorted({d['scope'] for d in draws.values()}),
                                      seed=sorted({d['seed'] for d in draws.values()}),
                                      target_contacts=sorted({c['target'] for d in draws.values() for c in d['counts'].values()}),
                                      method='cooltools.api.sample.sample binomial draw to the smallest compared depth, '
                                             'then rebalanced like the source matrix')
        write_table(ctx, where + '/depth.parquet', depth, settings, tsv=True)
    out.facts['scc'] = settings
    # chrom=ALL is the genome-wide value: SCC averaged over chromosomes weighted by chrom_length (full length, bp).
    # branch=main is SCC at each sample's own depth; branch=depth (with its seed) on the equal-depth draws.
    ident = dict(branch='depth', depth_seed=int(next(iter(draws.values()))['seed'])) if draws else dict(branch='main')
    table = with_identity(frame[['sample_a', 'sample_b', 'chrom', 'scc', 'chrom_length', 'n', 'n_unit', 'min_n', 'not_evaluable', 'left_out']].assign(
        aggregation=np.where(frame.chrom.eq('ALL'), 'genome: chromosome-length-weighted mean (weight chrom_length)',
                             'chromosome')), ident)
    out.files['scc'] = write_table(ctx, where + '/similarity.parquet', table, settings, tsv=True)
    aggregate = frame.loc[frame.chrom.eq('ALL')].set_index(['sample_a', 'sample_b']).scc
    # the chromosomes that were computed (a chromosome too short for the window has no value and is left out of ALL)
    computed = frame.loc[frame.chrom.ne('ALL') & frame.scc.notna()]
    weighted = computed.groupby(['sample_a', 'sample_b']).apply(
        lambda part: np.average(part.scc, weights=part.chrom_length), include_groups=False)
    write_json(ctx, where + '/validation.json', {
        'chromosome_weighted_max_abs_error': float((aggregate - weighted).abs().max()) if len(weighted) else None,
        'self_pair_max_abs_error': float((aggregate.loc[
            aggregate.index.get_level_values(0) == aggregate.index.get_level_values(1)] - 1).abs().max()) if len(weighted) else None})
    write_json(ctx, where + '/settings.json', settings)
    (root / 'README.md').write_text(
        'HiCRep SCC uses hicreppy smoothing; nonfinite balanced pixels become zero before smoothing. '
        'Rows with chrom=ALL are the genome-wide SCC: the per-chromosome SCC averaged with weight chrom_length '
        '(full chromosome length in bp), as the aggregation column says. Diagonal self pairs are 1 by convention. '
        'Clustering and membership decisions belong to similarity_groups; changing those parameters reuses SCC. '
        + ('Inputs were downsampled to one depth first; depth.tsv gives source, target and realized contacts and the seed.\n'
           if draws else 'Inputs were compared at their own depths.\n'))
    return out
