"""Measurement verb: how well each sample's A/B sign is supported, one row per sample and region.

compartment_call phases E1 in every region (chromosome or arm) so that its Pearson correlation with GC is
positive, and records the correlations of E1 and E2 with GC in the track's facts (gc_correlation) and which
eigenvector its E1 column holds (eigvec_index: 1 with the default axis=E1; with axis=gc the eigenvector most
correlated with GC). This table publishes them: axis_index, r_e1_gc (after phasing, positive when the sign could be
set), r_e2_gc, and e2_stronger when |r(E2, GC)| > |r(E1, GC)| (there E1 may follow an arm-to-arm difference rather
than A/B; the pc1_orientation check stops the run there, user 2026-11-16). Nothing is recomputed."""
import pandas as pd

from ._common import identity, outputs, with_identity, write_table

COLUMNS = ['sample', 'condition', 'region', 'axis_index', 'r_e1_gc', 'r_e2_gc', 'sign_set', 'e2_stronger']


def run(ctx, inputs, params):
    rows = []
    for obj in inputs['tracks']:
        taken = obj.facts.get('eigvec_index') or {}
        for region, r in obj.facts['gc_correlation'].items():
            e1, e2 = r.get('E1'), r.get('E2')
            rows.append(dict(sample=obj.facts['sample'], condition=obj.facts['condition'], region=region,
                             axis_index=taken.get(region),
                             r_e1_gc=e1, r_e2_gc=e2, sign_set=e1 is not None and e1 > 0,
                             e2_stronger=e1 is not None and e2 is not None and abs(e2) > abs(e1)))
    frame = pd.DataFrame(rows, columns=COLUMNS).astype({'axis_index': 'Int64'})
    seed = params['depth_seed']
    # full depth and each depth seed write their own folder (same file name from several objects keeps only one)
    where = 'result/compartment_orientation/' + (f'depth_seed{seed}/' if seed is not None else '')
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, where + 'orientation.parquet', with_identity(frame, identity(params)), tsv=True)
    return outputs({'orientation': path}, stats={'n_e2_stronger_regions': int(frame.e2_stronger.sum()),
                                                  'n_sign_not_set': int((~frame.sign_set).sum())})
