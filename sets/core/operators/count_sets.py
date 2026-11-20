"""Standard verb count_features: how many intervals a set has, how long they are and how much they cover.

Sets of any interval kind (boundaries, loops, domains, TADs, peaks; the kind comes from the object's type) and
the features a matrix has registered (feature_kinds). Fixed long table: feature_kind, sample, condition,
region_id ('all', or each chromosome with group_by [chrom]), metric, value, numerator, denominator, n_features;
lengths also as a log-binned histogram. Counting is feature_summary.run's set part, unchanged."""
import shutil

from . import feature_summary
from ._common import identity, read_table, with_identity, write_table

KINDS = {'boundary_set': 'boundaries', 'loop_set': 'loops', 'domain_set': 'domains', 'tad_set': 'tads',
         'peak_set': 'peaks'}
UNUSED_SLOTS = ('relations', 'metrics', 'measurements', 'reference_set', 'calls', 'boundary_values')


def run(ctx, inputs, params):
    slots = {slot: [] for slot in KINDS.values()}
    for obj in inputs['sets']:
        slots[KINDS[obj.type]].append(obj)
    result = feature_summary.run(ctx, {'matrices': inputs['registered'], **slots, **{s: [] for s in UNUSED_SLOTS}},
                                 dict(params, label='counts'))
    window = f"w{params['window']}/" if params['window'] is not None else ''
    # A depth branch or a labelled analysis gets its own subdirectory and identity columns; the main result
    # keeps its path and columns.
    seed, key = params.get('depth_seed'), params.get('result_key') or ''
    branch = f"depth_seed{seed}/" if seed is not None else key + '/' if key else ''
    kinds = '+'.join(slot for slot, objects in [('matrices', inputs['registered'] if params['feature_kinds'] else []),
                                                *slots.items()] if objects)
    old, new = ctx.staging / 'result/feature_summary', ctx.staging / 'result/count_features' / (window + branch + kinds)
    new.parent.mkdir(parents=True, exist_ok=True)
    (old / window / 'counts' / kinds).rename(new)
    shutil.rmtree(old)
    result.files = {name: new / path.name for name, path in result.files.items()}
    if seed is not None or key:
        ident = identity(params)
        for path in result.files.values():
            if path.suffix == '.parquet':
                frame, meta = read_table(path)
                write_table(ctx, str(path.relative_to(ctx.staging)), with_identity(frame, ident), meta,
                            tsv=path.with_suffix('.tsv').exists())
    return result
