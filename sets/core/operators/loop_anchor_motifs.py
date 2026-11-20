"""Measurement verb: the orientation of the motif (e.g. CTCF) at the two anchors of each loop, and how often a loop's
anchors are convergent (Rao et al. 2014; the lab's Juicer MotifFinder, call_MotifFinder.sh).

loops: loop sets (fixed loop positions, each sample's own calls). peaks: combined peaks (combine_peaks: condition,
definition columns); only the reference condition's peaks are used. motifs: one motif_set (coordinates, with the
strand in the import's annotation table). Each anchor (widened by flank_bins bins on both sides) takes the peaks it
overlaps and the motif sites overlapping those peaks. rule unanimous: all on '+' -> '+', all on '-' -> '-', both
strands -> 'both', none -> 'none'; rule best_score: the strand of the highest-scoring site (ties on both strands ->
'both'). A cis loop whose two anchors are each '+' or '-' is oriented: left '+' right '-' convergent, '-' '+'
divergent, '+' '+' tandem_forward, '-' '-' tandem_reverse (left = the lower anchor). Chance: the strands of all
oriented anchors of the set pooled and dealt at random to the left and right ends (random_draws times): the convergent
fraction expected if a motif's strand did not depend on which end of the loop it is at (about 1/4 when the two
strands are equally common)."""
from pathlib import Path

import bioframe
import numpy as np
import pandas as pd

from ._common import COORDS, identity, outputs, read_table, with_identity, write_table

CLASSES = {('+', '-'): 'convergent', ('-', '+'): 'divergent', ('+', '+'): 'tandem_forward', ('-', '-'): 'tandem_reverse'}


def orientation(found, rule):
    if not found:
        return 'none'
    if rule == 'best_score':
        top = max(score for _, score in found)
        found = [(strand, score) for strand, score in found if score == top]
    strands = {strand for strand, _ in found}
    return strands.pop() if len(strands) == 1 else 'both'


def anchor_orientation(anchors, peaks, sites_of_peak, rule):
    hits = bioframe.overlap(anchors, peaks, how='inner', return_index=True, return_input=False)
    found = {}
    for a, p in zip(hits['index'], hits['index_']):
        found.setdefault(a, set()).update(sites_of_peak.get(p, ()))
    return np.array([orientation(found.get(i, set()), rule) for i in range(len(anchors))], dtype=object)


def run(ctx, inputs, params):
    peaks = pd.concat([read_table(o.path)[0] for o in inputs['peaks']], ignore_index=True)
    peaks = peaks.loc[peaks.condition.eq(params['reference_condition']), COORDS].drop_duplicates().reset_index(drop=True)
    motif = inputs['motifs'][0]
    sites = read_table(motif.path)[0][COORDS].reset_index(drop=True)
    notes = read_table(Path(motif.path).with_name('annotations.parquet'))[0]
    sites['strand'] = notes[params['strand_column']].to_numpy()
    sites['score'] = notes[params['score_column']].to_numpy(float)
    inside = bioframe.overlap(peaks, sites, how='inner', return_index=True, return_input=False)
    sites_of_peak = {}
    for p, m in zip(inside['index'], inside['index_']):
        sites_of_peak.setdefault(p, set()).add((sites.strand.iat[m], sites.score.iat[m]))
    rng = np.random.default_rng(params['random_seed'])
    per_loop, summary = [], []
    for obj in inputs['loops']:
        loops = read_table(obj.path)[0]
        loops = loops.loc[loops.chrom1.eq(loops.chrom2)].reset_index(drop=True)
        label = dict(loop_set=obj.facts.get('sample') or 'fixed', sample=obj.facts.get('sample') or '',
                     condition=obj.facts.get('condition') or '')
        side = {}
        for s in ('1', '2'):
            anchors = loops[[f'chrom{s}', f'start{s}', f'end{s}']].set_axis(COORDS, axis=1)
            pad = (anchors.end - anchors.start) * params['flank_bins']
            anchors = anchors.assign(start=(anchors.start - pad).clip(lower=0), end=anchors.end + pad)
            side[s] = anchor_orientation(anchors, peaks, sites_of_peak, params['rule'])
        swap = loops.start1.to_numpy() > loops.start2.to_numpy()
        left, right = np.where(swap, side['2'], side['1']), np.where(swap, side['1'], side['2'])
        cls = np.array([CLASSES.get((a, b), 'not_oriented') for a, b in zip(left, right)], dtype=object)
        per_loop.append(loops[['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']].assign(
            **label, left_orientation=left, right_orientation=right, motif_class=cls))
        oriented = cls != 'not_oriented'
        lo, ro = left[oriented], right[oriented]
        frac = float((cls[oriented] == 'convergent').mean()) if oriented.any() else np.nan
        pooled = np.r_[lo, ro]
        chance = np.array([((d[:len(lo)] == '+') & (d[len(lo):] == '-')).mean()
                           for d in (rng.permutation(pooled) for _ in range(params['random_draws']))]) if oriented.any() else np.array([])
        row = dict(label, n_loops=len(loops), n_anchor_with_motif=int(np.isin(left, ['+', '-', 'both']).sum()
                                                                     + np.isin(right, ['+', '-', 'both']).sum()),
                   n_oriented=int(oriented.sum()), **{f'n_{c}': int((cls == c).sum()) for c in CLASSES.values()},
                   frac_convergent=frac, n_draws=len(chance),
                   random_mean=float(chance.mean()) if len(chance) else np.nan,
                   random_high=float(np.quantile(chance, 0.975)) if len(chance) else np.nan,
                   p_above_random=float((1 + (chance >= frac).sum()) / (1 + len(chance))) if len(chance) else np.nan)
        row['reading'] = ('not_evaluable' if not oriented.any() else 'convergent_beyond_random'
                          if frac > row['random_high'] else 'within_random')
        summary.append(row)
    seed = params['depth_seed']
    where = 'result/loop_anchor_motifs/' + (f'depth_seed{seed}/' if seed is not None else '')
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    ident = identity({'depth_seed': seed})
    facts = dict(motifs=motif.object_id, rule=params['rule'], peaks_condition=params['reference_condition'], flank_bins=params['flank_bins'],
                 random_draws=params['random_draws'], n_motif_sites_in_peaks=int(inside['index_'].nunique()),
                 n_peaks=len(peaks))
    files = {'loops': write_table(ctx, where + 'loops.parquet', with_identity(pd.concat(per_loop, ignore_index=True), ident),
                                  facts, tsv=True),
             'summary': write_table(ctx, where + 'summary.parquet', with_identity(pd.DataFrame(summary), ident), facts,
                                    tsv=True)}
    return outputs(files, facts={name: facts for name in files}, stats={'n_sets': len(summary)})
