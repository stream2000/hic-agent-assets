"""Measurement verb: the Spearman correlation of each compartment eigenvector with GC, per sample and region.

Reads compartment_call's tracks (columns E1..En, the view regions and eigvec_index in the facts) and the assembly's
GC table at the track's bin size, and gives, for every eigenvector in cooltools eigs_cis order (E1 = the first
computed), r with GC on the finite bin pairs of each region: the correlation compartment_call records for E1 and E2
(eigs_cis.gc_correlations, the same _spearman). With axis=gc the track holds the most GC-correlated eigenvector in
column E1 and the first computed one in its place (eigvec_index); the columns are mapped back, so `eigenvector` is
always the cooltools index. taken = the eigenvector the track uses as its compartment axis. Descriptive."""
import numpy as np
import pandas as pd

from ._common import COORDS, gc_track, outputs, read_table, require_bin_matches, short_of, write_table
from .eigs_cis import _in_region, _spearman

COLUMNS = ['sample', 'condition', 'region', 'eigenvector', 'r_gc', 'abs_r_gc', 'most_gc_correlated', 'taken', 'n_bins', 'min_n',
           'not_evaluable']


def run(ctx, inputs, params):
    rows = []
    covered, total = 0, 0
    for obj in inputs['tracks']:
        track, _ = read_table(obj.path)
        names = sorted((c for c in track.columns if c.startswith('E') and c[1:].isdigit()), key=lambda c: int(c[1:]))
        track = track.assign(chrom=track.chrom.astype(str))
        gc = gc_track(ctx, obj, track)
        frame = track.merge(gc, on=COORDS, validate='one_to_one')
        supported = int(np.isfinite(frame.GC).sum())
        require_bin_matches(track, gc, supported, 'GC table')
        covered += supported
        total += len(track)
        view = pd.DataFrame(obj.facts['regions']['regions'], columns=COORDS + ['name'])
        taken = obj.facts.get('eigvec_index') or {}
        for region in view.itertuples(index=False):
            part = frame.loc[_in_region(frame, region)]
            k = int(taken.get(str(region.name), 1))
            # column -> cooltools index: axis=gc swapped the first computed eigenvector with the k-th
            index = {name: i for i, name in enumerate(names, 1)}
            if k != 1:
                index['E1'], index[f'E{k}'] = k, 1
            found = []
            for name in names:
                r = _spearman(part[name], part.GC)
                n = int((part[name].notna() & part.GC.notna()).sum())
                found.append(dict(sample=obj.facts['sample'], condition=obj.facts.get('condition'), region=str(region.name),
                                  eigenvector=index[name], r_gc=r, abs_r_gc=None if r is None else abs(r),
                                  taken=index[name] == k, n_bins=n, min_n=2,
                                  not_evaluable=((short_of(n, 2, 'bins', 'a Spearman correlation') or {}).get('not_evaluable')
                                                 or 'the eigenvector or the GC track is constant on these bins')
                                  if r is None else None))
            best = max((x for x in found if x['abs_r_gc'] is not None), key=lambda x: (x['abs_r_gc'], -x['eigenvector']),
                       default=None)
            for x in found:
                x['most_gc_correlated'] = best is not None and x['eigenvector'] == best['eigenvector']
            rows += sorted(found, key=lambda x: x['eigenvector'])
    frame = pd.DataFrame(rows, columns=COLUMNS)
    (ctx.staging / 'result/eigenvector_gc_correlation').mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, 'result/eigenvector_gc_correlation/correlations.parquet', frame,
                       {'quantity': 'Spearman ρ of each eigenvector (cooltools order) with GC per region'}, tsv=True)
    return outputs({'correlations': path}, stats={'n_regions': int(frame[['sample', 'region']].drop_duplicates().shape[0]),
                          'fraction_covered': covered / total if total else None})
