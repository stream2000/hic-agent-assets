"""Standard verb: a sample's registered loop calls (the dataset's files.features.loop, e.g. Juicer HiCCUPS merged
loops) as a loop set, in place of calling loops on its matrix.

The file is read by _custardpy.registered_features, the one reader every verb uses for registered features (Juicer's
named header or six headerless columns; chromosome names follow the matrix; only intra-chromosomal loops on the
analysed chromosomes). Nothing is re-called or filtered by
score. The set carries the sample, its condition and the detector the registry names (features.loop.algorithm), so a
retention reads both sides' detectors from the sets themselves."""
import numpy as np
import pandas as pd

from ._common import one, outputs, write_table
from ._custardpy import registered_features
from .measure_features import feature_ids
from .overview_science import BEDPE


def run(ctx, inputs, params):
    obj = one(inputs, 'matrix')
    loops, feature, n_in_file = registered_features(
        obj, 'loop', params['chroms'],
        missing=f"{obj.facts['sample']}: no registered loop calls (files.features.loop); "
                "give registered_sample_loops: [] to call loops on this sample instead")
    loops = loops[BEDPE].copy()
    loops['feature_id'] = feature_ids(loops)
    detector = feature.get('algorithm') or 'registered loop calls (detector not registered)'
    facts = dict(sample=obj.facts['sample'], condition=obj.facts['condition'], source_matrix=obj.object_id,
                 detector=detector, resolution=feature.get('resolution'),
                 called_on=[dict(sample=obj.facts['sample'], condition=obj.facts['condition'], matrix=obj.object_id,
                                 members=obj.facts.get('members', [obj.facts['sample']]))],
                 derivation=dict(method='registered loop calls', detector=detector, path=feature['path'],
                                 sha256=feature.get('sha256'), n_in_file=n_in_file,
                                 coordinate_system='0-based half-open'))
    path = write_table(ctx, 'loops.parquet', loops, facts)
    loops[BEDPE].to_csv(ctx.staging / 'loops.bedpe', sep='\t', index=False, header=False)
    distances = (loops.start2 + loops.end2 - loops.start1 - loops.end1) / 2
    return outputs({'loops': path}, facts={'loops': facts},
                   stats={'n_loops': len(loops), 'n_in_file': n_in_file,
                          'loop_length_median_bp': float(distances.median()) if len(loops) else np.nan})
