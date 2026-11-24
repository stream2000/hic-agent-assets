"""Select a condition and pool its raw counts with the regular replicate merge."""
from . import merge_replicates


def run(ctx, inputs, params):
    members = [obj for obj in inputs['matrices'] if obj.facts['condition'] == params['condition']]
    return merge_replicates.run(ctx, {**inputs, 'matrices': members}, params)
