"""Standard verb: one loop set in which every loop appears once (loop deduplication), from one set or the union of several.

The input sets are read in order and concatenated; a loop is kept unless an already kept loop has the same
chromosomes and both anchor starts within match_tolerance_bins x bin_size (inclusive) -- the loop pairing rule of
match_loops and union_loops (interval_relations.loop_pairs). With one set this removes the duplicates the set
carries (an external loop list may list one loop several times); with several sets it is their union with each
loop kept once. Each kept loop records how many input sets have a loop within the tolerance (n_sets) and which
samples (samples). Only intra-chromosomal loops are kept (every loop measure here is cis)."""
import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table
from .interval_relations import loop_pairs
from .loop_detector import detector_of, joined, source_of
from .measure_features import feature_ids
from .overview_science import BEDPE


def dedup(frame, tolerance):
    """Rows of frame kept in order: a row is dropped when an earlier kept row lies within the tolerance."""
    pairs = loop_pairs(frame, frame, tolerance)
    pairs = pairs.loc[pairs.i < pairs.j]
    earlier = {}
    for i, j in zip(pairs.i, pairs.j):
        earlier.setdefault(int(j), []).append(int(i))
    kept = np.zeros(len(frame), bool)
    for row in range(len(frame)):
        kept[row] = not any(kept[i] for i in earlier.get(row, ()))
    return frame.loc[kept].reset_index(drop=True)


def run(ctx, inputs, params):
    tolerance = params['match_tolerance_bins'] * params['bin_size']
    tables = []
    for obj in inputs['sets']:
        frame = read_table(obj.path)[0][BEDPE].copy()
        frame[['chrom1', 'chrom2']] = frame[['chrom1', 'chrom2']].astype(str)
        frame = frame.loc[frame.chrom1.eq(frame.chrom2)].reset_index(drop=True)
        tables.append((obj.facts.get('sample'), frame))
    every = pd.concat([frame for _, frame in tables], ignore_index=True)
    every = every.astype({c: 'int64' for c in BEDPE if c.startswith(('start', 'end'))})
    kept = dedup(every, tolerance)
    found = [loop_pairs(kept, frame, tolerance) for _, frame in tables]
    kept['n_sets'] = [int(sum(np.isin(i, f['i']) for f in found)) for i in range(len(kept))]
    kept['samples'] = [','.join(str(s) for (s, _), f in zip(tables, found) if np.isin(i, f['i'])) for i in range(len(kept))]
    # Input order is kept (not sorted): measure_loops draws the shifted controls loop by loop in table order, so the
    # same set in the same order gives the same controls as the main library's measure_loops on the raw set.
    kept['feature_id'] = feature_ids(kept)
    first = inputs['sets'][0].facts
    single = len(inputs['sets']) == 1
    called_on = [c for o in inputs['sets'] for c in o.facts.get('called_on', [])]
    facts = dict(first if single else dict(sample='union', condition='union', reference=first.get('reference'),
                                          binning=first.get('binning')),
                 called_on=called_on, detector=joined(detector_of(o.facts) for o in inputs['sets']),
                 loop_source=joined(source_of(o.facts) for o in inputs['sets']),
                 derivation=dict(method='loops deduplicated' if single else 'union of loop sets, loops deduplicated',
                                 tolerance_bp=tolerance, n_input=len(every), n_kept=len(kept),
                                 sets=[s for s, _ in tables], source=first.get('derivation')))
    # One subdirectory per analysis, depth draw and (one input set) sample: the same step on several samples or
    # draws would otherwise write one file and the delivery would keep only the last.
    where = ('result/fixed_loops/' + (params['result_key'] + '/' if params['result_key'] else '')
             + (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else '')
             + (f"{first.get('sample') or 'set'}/" if single else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, where + 'loops.parquet', with_identity(kept, identity(params)), facts, tsv=True)
    kept[BEDPE].to_csv(ctx.staging / where / 'loops.bedpe', sep='\t', index=False, header=False)
    return outputs({'loops': path}, facts={'loops': facts},
                   stats={'n_input': len(every), 'n_loops': len(kept), 'n_duplicates': len(every) - len(kept)})
