"""Measurement verb: are genes of a set (e.g. differentially expressed genes of one comparison) more common near
the boundaries that changed than near boundaries drawn at random from all evaluable ones?

positions: boundary_classes positions (per boundary and across pair: feature_id chrom:start-end, condition_b,
class). genes: gene sets, each declaring the condition it belongs to; tested: the genes the sets were drawn from
(the denominator). For a gene set of condition c and a class k (weakened, strengthened), the test boundaries are
those of class k in every across pair of c; the background is every boundary evaluable in all those pairs. At each
flank d (0, step, ..., flank_max), every boundary interval is widened by d on both sides (start clipped at 0) and
the fraction = genes of the set overlapping any widened test boundary / tested genes overlapping any of them (a
gene counts once; overlap is half-open, as bedtools intersect -u). The chance curve: random_draws same-size draws
without replacement from the background, the same fraction on each; quantiles, the fold over the random mean and
the empirical p on each side ((1 + draws at or beyond) / (1 + draws)). Gene sets whose condition has no across pair
give no rows (listed in stats)."""
import bioframe
import numpy as np
import pandas as pd
from scipy import sparse

from ._common import align_chromosomes, identity, outputs, read_table, with_identity, write_table

CLASSES = ('weakened', 'strengthened')
QUANTILES = {'random_low': 0.025, 'random_q05': 0.05, 'random_q25': 0.25, 'random_q75': 0.75, 'random_q95': 0.95,
             'random_high': 0.975}


def intervals(feature_ids):
    parts = feature_ids.str.extract(r'^(?P<chrom>.+):(?P<start>\d+)-(?P<end>\d+)$')
    return parts.assign(start=parts.start.astype('int64'), end=parts.end.astype('int64'))


def incidence(boundaries, genes, flank):
    """Boundary x gene overlap matrix after widening every boundary by flank on both sides."""
    wide = boundaries.assign(start=np.maximum(boundaries.start - flank, 0), end=boundaries.end + flank)
    hits = bioframe.overlap(wide, genes, how='inner', return_index=True, return_input=False)
    rows, cols = hits['index'].to_numpy('int64'), hits['index_'].to_numpy('int64')
    return sparse.csr_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(len(wide), len(genes)))


def fraction(rows, in_set, in_tested):
    n_genes = len(np.unique(in_tested[rows].indices))
    return len(np.unique(in_set[rows].indices)) / n_genes if n_genes else np.nan, n_genes


def run(ctx, inputs, params):
    positions = pd.concat([read_table(o.path)[0] for o in inputs['positions']], ignore_index=True)
    window = int(positions.window_bp.iloc[0]) if 'window_bp' in positions else None
    tested = read_table(inputs['tested'][0].path)[0][['chrom', 'start', 'end']].reset_index(drop=True)
    flanks = list(range(0, int(params['flank_max']) + 1, int(params['flank_step'])))
    rng = np.random.default_rng(params['random_seed'])
    rows, unmatched = [], []
    for index, obj in enumerate(inputs['genes']):
        condition = obj.facts.get('condition')
        pairs = positions.loc[positions.condition_b.eq(condition)]
        if pairs.empty:
            unmatched.append(obj.object_id)
            continue
        cls = pairs.pivot_table(index='feature_id', columns=['sample_a', 'sample_b'], values='class', aggfunc='first')
        evaluable = cls.ne('not_evaluable').all(axis=1)
        background = intervals(pd.Series(cls.index[evaluable], dtype=str)).reset_index(drop=True)
        genes = read_table(obj.path)[0][['chrom', 'start', 'end']].reset_index(drop=True)
        genes_aligned = align_chromosomes(background, genes)
        tested_aligned = align_chromosomes(background, tested)
        matrices = {d: (incidence(background, genes_aligned, d), incidence(background, tested_aligned, d)) for d in flanks}
        for k in CLASSES:
            test = np.flatnonzero(cls.loc[evaluable].eq(k).all(axis=1).to_numpy())
            draws = [rng.choice(len(background), len(test), replace=False) for _ in range(int(params['random_draws']))]
            for d in flanks:
                in_set, in_tested = matrices[d]
                observed, n_genes = fraction(test, in_set, in_tested)
                chance = np.array([fraction(r, in_set, in_tested)[0] for r in draws]) if len(test) else np.array([])
                chance = chance[np.isfinite(chance)]
                # gene_set_id: the set's place among the inputs (genes0, genes1, ...), which the record maps to its object
                row = dict(gene_set=obj.facts.get('source'), gene_set_id=f'genes{index}', condition=condition,
                           boundary_class=k, flank_bp=d, n_test=len(test), n_background=len(background),
                           n_tested_genes=n_genes, n_set_genes=int(round(observed * n_genes)) if n_genes else 0,
                           observed=observed, n_draws=len(chance),
                           random_mean=float(chance.mean()) if len(chance) else np.nan)
                row.update({name: float(np.quantile(chance, q)) if len(chance) else np.nan
                            for name, q in QUANTILES.items()})
                row['fold_over_random'] = observed / row['random_mean'] if row['random_mean'] else np.nan
                row['p_above_random'] = (1 + (chance >= observed).sum()) / (1 + len(chance))
                row['p_below_random'] = (1 + (chance <= observed).sum()) / (1 + len(chance))
                rows.append(row)
    table = pd.DataFrame(rows)
    readings = []
    keys = ['gene_set', 'gene_set_id', 'condition', 'boundary_class']
    for (name, oid, condition, k), group in (table.groupby(keys, sort=False) if len(table) else []):
        valid = group.loc[group.observed.notna() & group.random_high.notna()]
        above = valid.loc[valid.observed > valid.random_high, 'flank_bp']
        below = valid.loc[valid.observed < valid.random_low, 'flank_bp']
        reading = ('not_evaluable' if valid.empty else 'above_random_at_every_flank' if len(above) == len(valid)
                   else 'below_random_at_every_flank' if len(below) == len(valid)
                   else 'within_random_at_every_flank' if above.empty and below.empty else 'mixed')
        readings.append(dict(gene_set=name, gene_set_id=oid, condition=condition, boundary_class=k,
                             n_test=int(group.n_test.iloc[0]), n_flanks=len(valid), n_above=len(above),
                             n_below=len(below), flanks_above=','.join(map(str, above)),
                             flanks_below=','.join(map(str, below)), reading=reading))
    where = 'result/boundary_gene_fraction/' + (f'window{window}/' if window is not None else '')
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    ident = identity({'depth_seed': None}, window_bp=window)
    meta = dict(flanks=flanks, random_draws=int(params['random_draws']), random_seed=params['random_seed'],
                tested=inputs['tested'][0].object_id, unmatched_gene_sets=unmatched)
    files = {'fractions': write_table(ctx, where + 'fractions.parquet', with_identity(table, ident), meta, tsv=True),
             'reading': write_table(ctx, where + 'reading.parquet', with_identity(pd.DataFrame(readings), ident),
                                    meta, tsv=True)}
    return outputs(files, facts={name: meta for name in files},
                   stats=dict(n_rows=len(table), unmatched_gene_sets=unmatched))
