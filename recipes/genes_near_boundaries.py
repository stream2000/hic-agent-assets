"""genes_near_boundaries: CustardPy's DEG_boundary_analysis (custardpy 0.9.2): the share of genes near a set of
boundaries that are test genes (DEGs), at every distance from 0 to max_distance, against the same share near random
draws of as many boundaries from a background set.

Inputs: boundaries (test boundaries) or boundary_sets (named test sets), background_boundaries, genes (all genes: GTF/GFF, gene BED or TSV), test_genes
(the genes to test: gene ids, or a BED).
Params: max_distance, step, n_permutations, seed, id_column, rotation_draws.
References: arms (the assembly's chromosome arms, for the rotation null).

As the script (set_border, calculate_ratio, back_function, permutation_test_ratio): at distance d every boundary is
widened to [max(start - d, 0), end + d); a gene is near when it overlaps a widened boundary by one base or more
(bedtools intersect -u); ratio = test genes near / genes near (0 when no gene is near). The null at d: n_permutations
draws of len(boundaries) background boundaries without replacement (pandas DataFrame.sample, numpy RandomState), the
ratio of each draw; the script's quantiles (0.25, 0.75, 0.05, 0.95, 0.025, 0.975, numpy linear). The draws follow
the script's order (all draws at 0, then at step, ...), so the script seeded with numpy.random.seed(seed) gives the
same draws. The script writes only its figure; the table here holds its values, with the null mean and the share of
draws at or above (below) the observed ratio as empirical one-sided p, (1 + count) / (1 + n_permutations).

Test genes are genes of the pool. An entry with an id (the id_column of a headed table, a BED's name column, a line of
an id list) is matched by id only (_genes.match_ids: the full id, else the id without its version suffix, one gene of
the pool either way); a BED row with no name (BED3, or name '.') by its chrom, start and end. Entries found nowhere or
naming several genes are left out and counted, and entries naming the same gene count once. Each gene is then read as
its body (the script's reading: profile, draws) and as its TSS (one base: start on +, end - 1 on -): by_gene_point.tsv
holds both, from the same boundary draws and rotations.

Gene-pool null (pool_* columns): the other question, whether the test genes sit nearer the boundaries than the other
genes of the pool: among the genes near, the test genes are a hypergeometric draw (pool of all genes, the matched test
genes in it, genes near drawn); pool_share is the test genes' share of the pool, pool_p_greater / pool_p_less the
exact one-sided tails (a one-sided Fisher test).

Rotation null (beside, rotation_* columns): the test boundaries found among the background boundaries (same chrom,
start, end) keep their number on each chromosome arm and their spacing along it; each draw turns the test labels
around the arm's background boundaries by a random offset (a circular shift of labels along the arm, as regioneR's
circular randomisation shifts regions; Gel et al. 2016) and reads the same ratio. Random background draws keep neither
the arm nor the clustering of changed boundaries.

boundary_sets: every set read as `boundaries` is, with the same genes and seed and the one background, or its own
(background_boundaries as named files with the same set names); each set's draws are those of a call on it alone. The
first set's tables are profile, draws and by_gene_point; by_set.tsv holds every set at each gene point (the columns
of every set; a set without a rotation null has those cells empty), each p adjusted across the sets at each gene
point and distance (Holm 1979).

Outputs: profile.tsv (one row per distance; the summary table), draws.tsv (each draw's ratio per distance),
by_gene_point.tsv (bodies and TSSs), by_set.tsv (boundary_sets)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

from _genes import match_ids, read_genes
from _hic import Timer, align_chroms, name_map, read_job, write_result
from _spatial import arm_blocks

QUANTILES = [('null_q25', 0.25), ('null_q75', 0.75), ('null_q05', 0.05), ('null_q95', 0.95), ('null_q025', 0.025),
             ('null_q975', 0.975)]
POINTS = ('body', 'tss')
HEADS = (['chrom', 'start', 'end'], ['chromosome', 'start', 'end'])


def read_table(path, names=()):
    """The rows of a tab-separated file as text, with the first row as the column names when it starts chrom (or
    chromosome), start, end or holds one of `names`, else columns 0, 1, 2 ...; and whether the first three columns
    are coordinates (so headed, or a headerless row whose second and third fields are integers)."""
    t = pd.read_csv(path, sep='\t', header=None, dtype=str, comment='#')
    if t.empty:
        raise ValueError(f'{path} holds no row')
    head = [str(x) for x in t.iloc[0]]
    if head[:3] in HEADS:
        return t.iloc[1:].set_axis(['chrom', *head[1:]], axis=1).reset_index(drop=True), True
    if set(names) & set(head):
        return t.iloc[1:].set_axis(head, axis=1).reset_index(drop=True), False
    return t, len(head) >= 3 and head[1].lstrip('-').isdigit() and head[2].lstrip('-').isdigit()


def keys(t):
    """(chrom, start, end) of every row of a table whose first three columns are coordinates."""
    return list(zip(t.iloc[:, 0].astype(str), t.iloc[:, 1].astype('int64'), t.iloc[:, 2].astype('int64')))


def read_intervals(path, what):
    t, coords = read_table(path)
    if not coords:
        raise ValueError(f'{what}: {path} is not a BED or a table headed chrom, start, end')
    return pd.DataFrame(keys(t), columns=['chrom', 'start', 'end'])


def as_points(genes):
    """{body: chrom start end of the genes, tss: their TSS as one base}, row for row."""
    t = genes.tss.astype('int64').to_numpy()
    return {'body': genes[['chrom', 'start', 'end']].reset_index(drop=True),
            'tss': pd.DataFrame({'chrom': genes.chrom.to_numpy(), 'start': t, 'end': t + 1})}


def test_members(path, genes, id_column):
    """The pool rows the test entries name, and the counts behind them: an entry with an id (id_column of a headed
    table, a headerless BED's name column, a line of an id list) by id (match_ids), a BED row with no name (BED3, or
    '.') by chrom, start and end; an entry naming one gene is matched, entries naming the same gene count once."""
    t, coords = read_table(path, names=[id_column])
    names = (t[id_column] if id_column in t.columns else t[3] if coords and 3 in t.columns
             else None if coords else t.iloc[:, 0])
    named = names.notna() & names.ne('.') if names is not None else pd.Series(False, index=t.index)
    hits = [[] for _ in range(len(t))]
    if named.any():
        if id_column not in genes.columns:
            raise ValueError(f'test_genes name genes by id but genes has no {id_column!r} column '
                             f'(columns {list(genes.columns)})')
        for i, h in zip(np.flatnonzero(named), match_ids(names[named], genes[id_column])):
            hits[i] = h
    if (~named).any():
        if not coords:
            raise ValueError(f'test_genes: {path} is neither gene ids nor a BED')
        pool = {}
        for j, key in enumerate(keys(genes[['chrom', 'start', 'end']])):
            pool.setdefault(key, []).append(j)
        entries = keys(t[~named.to_numpy()])
        mapping = name_map((c for c, _, _ in entries), genes.chrom.unique(), join=('test_genes', 'genes'))
        for i, (chrom, start, end) in zip(np.flatnonzero(~named), entries):
            hits[i] = pool.get((mapping.get(chrom, chrom), start, end), [])
    one = [h[0] for h in hits if len(h) == 1]
    rows = np.unique(np.array(one, dtype=int))
    return rows, {'given': len(t), 'by_id': int(named.sum()), 'by_coordinates': int((~named).sum()),
                  'genes': len(rows), 'missing': sum(not h for h in hits), 'ambiguous': sum(len(h) > 1 for h in hits),
                  'repeated': len(one) - len(rows)}


def incidence(bnd, genes, d):
    """Sparse boundaries x genes: the widened boundary [max(start - d, 0), end + d) overlaps the gene by >= 1 base."""
    rows, cols = [], []
    for chrom, gb in genes.groupby('chrom', sort=False):
        b = bnd.loc[bnd.chrom.eq(chrom)]
        if b.empty:
            continue
        order = np.argsort(gb.start.to_numpy(), kind='stable')
        gs, ge = gb.start.to_numpy()[order], gb.end.to_numpy()[order]
        gi = gb.index.to_numpy()[order]
        max_len = int((ge - gs).max())
        bs = np.maximum(b.start.to_numpy() - d, 0)
        be = b.end.to_numpy() + d
        for r, s, e in zip(b.index.to_numpy(), bs, be):
            lo = np.searchsorted(gs, s - max_len, side='left')
            hi = np.searchsorted(gs, e, side='left')
            hit = np.flatnonzero(ge[lo:hi] > s) + lo
            rows.extend([r] * len(hit))
            cols.extend(gi[hit].tolist())
    m = sparse.csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(len(bnd), len(genes)))
    return m


def near_count(m, rows, test):
    """(genes near, test genes near) of the boundaries `rows`: the genes any of them overlaps, counted once."""
    near = np.unique(m[rows].indices)
    return int(near.size), int(test[near].sum())


def rotation_labels(test, back, arms_path, notes):
    """Per arm, the background boundaries in genome order and which of them are test boundaries (same chrom, start,
    end): [(indices into back, bool labels)], and the number of test boundaries found."""
    tset = set(keys(test))
    label = np.array([k in tset for k in keys(back)])
    found = int(label.sum())
    if found < len(tset):
        notes.append(f'{len(tset) - found} of {len(tset)} test boundaries are not among the background boundaries '
                     f'(same chrom, start, end): the rotation null turns the {found} found')
    block, _, _ = arm_blocks(back.chrom.astype(str).to_numpy(), back.start.to_numpy(np.int64), arms_path, notes)
    groups = []
    for b in np.unique(block):
        idx = np.flatnonzero(block == b)
        idx = idx[np.argsort(back.start.to_numpy()[idx], kind='stable')]
        if label[idx].any():
            groups.append((idx, label[idx]))
    return groups, found


def rotate(groups, rng):
    """One draw: each arm's test labels turned by a random offset along its background boundaries."""
    return np.concatenate([idx[np.roll(lab, int(rng.integers(len(lab))))] for idx, lab in groups])


def distance(d):
    d = int(d)
    return f'{d / 1000:g} kb' if d >= 1000 else f'{d} bp'


def said(prof, k, name, point):
    """What this call's profile at one gene point says (facts on_these_data): the three levels at the nearest distance
    with genes near (the share near these boundaries, near random background boundaries, in the gene pool), the range of
    the two folds over the whole curve, at how many distances the share sits outside the 95 % band of random boundaries
    (and of the rotations), and the range of the pool p; the test set is named, as another set reads differently."""
    what = f'test genes near these {k} boundaries ({name}), genes read as their {"bodies" if point == "body" else "TSSs"}'
    near = prof[prof.n_genes_near > 0]
    if near.empty:
        return f'{what}: no gene is near them at any distance'
    r0 = near.iloc[0]                        # the nearest distance with genes near (TSSs at 1 bp sets: not 0)
    over = f'{distance(near.distance.min())} to {distance(near.distance.max())}'
    span = lambda x: f'{x.min():.3g} to {x.max():.3g}'
    fold = (near.ratio / near.null_mean.where(near.null_mean > 0)).dropna()
    above, below = prof.ratio > prof.null_q975, prof.ratio < prof.null_q025
    text = (f'{what}: at {distance(r0.distance)} a share of {r0.ratio:.3g} among the genes near, against '
            f'{r0.null_mean:.3g} near random background boundaries (mean) and {r0.pool_share:.3g} in the gene pool; over '
            f'{over} ' + (f'{span(fold)} times the background mean' if len(fold) else 'the background mean is 0')
            + f' and {span(near.ratio / r0.pool_share)} times the pool share; above the 95 % band of random background '
            f'boundaries at {int(above.sum())} of {len(prof)} distances, below it at {int(below.sum())}')
    if 'rotation_null_q975' in prof and prof.rotation_null_q975.notna().any():
        ra, rb = prof.ratio > prof.rotation_null_q975, prof.ratio < prof.rotation_null_q025
        text += (f'; against the test labels turned along each arm\'s background boundaries: above the 95 % band at '
                 f'{int(ra.sum())}, below it at {int(rb.sum())}')
    return text + f'; pool_p_greater {span(near.pool_p_greater)}, pool_p_less {span(near.pool_p_less)}'


def holm(p):
    """Holm's step-down adjustment of the p values of one family (NaN left out)."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok], kind='stable')]
    m = len(order)
    out[order] = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[order]), 1.0)
    return out


def profile(test, back, pts, members, p, arms, notes):
    """One test set's profile at every distance, one table per gene point, and the body draws. The same boundary
    draws and rotations read every gene point; the RandomState and the rotation generator are seeded afresh, so a set
    read among several gives the rows of a call on it alone."""
    k = len(test)
    if k > len(back):
        raise ValueError(f'{k} test boundaries but {len(back)} background boundaries: the script draws as many '
                         'background boundaries as there are test boundaries, without replacement')
    dmax, step, n = int(p['max_distance']), int(p['step']), int(p['n_permutations'])
    rs = np.random.RandomState(int(p['seed']))
    n_rot = int(p.get('rotation_draws', 1000))
    groups, n_rotated = rotation_labels(test, back, arms, notes) if n_rot else ([], 0)
    rng = np.random.default_rng(int(p['seed']))
    n_pool, n_test = len(members), int(members.sum())

    def share(m, rows):
        a, g = near_count(m, rows, members)
        return g / a if a else 0

    rows, draws = {pt: [] for pt in pts}, {}
    for d in range(0, dmax + 1, step):
        picks = [rs.choice(len(back), size=k, replace=False) for _ in range(n)]
        turns = [rotate(groups, rng) for _ in range(n_rot)] if groups else []
        for pt, genes in pts.items():
            m_back = incidence(back, genes, d)
            n_all, n_deg = near_count(incidence(test, genes, d), np.arange(k), members)
            ratio = n_deg / n_all if n_all else 0
            null = np.array([share(m_back, x) for x in picks])
            if pt == 'body':
                draws[d] = null
            row = {'distance': d, 'n_genes_near': n_all, 'n_test_genes_near': n_deg, 'ratio': ratio}
            row.update({name: float(np.quantile(null, q)) for name, q in QUANTILES})
            row.update({'null_mean': float(null.mean()), 'p_greater': (1 + int((null >= ratio).sum())) / (1 + n),
                        'p_less': (1 + int((null <= ratio).sum())) / (1 + n)})
            # n_deg of the n_all genes near, drawn from n_pool genes of which n_test are test genes
            row.update({'pool_share': n_test / n_pool,
                        'pool_p_greater': float(stats.hypergeom.sf(n_deg - 1, n_pool, n_test, n_all)),
                        'pool_p_less': float(stats.hypergeom.cdf(n_deg, n_pool, n_test, n_all))})
            if groups:
                rot = np.array([share(m_back, x) for x in turns])
                row.update({'rotation_null_mean': float(rot.mean()), 'rotation_null_q025': float(np.quantile(rot, 0.025)),
                            'rotation_null_q975': float(np.quantile(rot, 0.975)),
                            'rotation_p_greater': (1 + int((rot >= ratio).sum())) / (1 + n_rot),
                            'rotation_p_less': (1 + int((rot <= ratio).sum())) / (1 + n_rot)})
            rows[pt].append(row)
    if groups:
        notes.append(f'rotation null: {n_rotated} test boundaries turned along {len(groups)} arms, {n_rot} draws per '
                     'distance')
    elif n_rot:
        notes.append('no rotation null: no test boundary is among the background boundaries (same chrom, start, end)')
    return ({pt: pd.DataFrame(r) for pt, r in rows.items()}, draws,
            {'n_test_boundaries': k, 'n_test_rotated': n_rotated, 'n_arms_rotated': len(groups)})


PS = ['p_greater', 'p_less', 'pool_p_greater', 'pool_p_less', 'rotation_p_greater', 'rotation_p_less']


def write(frame, path):
    frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
    return path


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    ins = job['inputs']
    if bool(ins.get('boundaries')) == bool(ins.get('boundary_sets')):
        raise ValueError('give boundaries (one test set) or boundary_sets (named test sets), not both or neither')
    sets = ({str(k): v for k, v in ins['boundary_sets'].items()} if ins.get('boundary_sets')
            else {Path(ins['boundaries']).name: ins['boundaries']})
    given = ins['background_boundaries']
    if isinstance(given, dict) and set(map(str, given)) != set(sets):
        raise ValueError(f'background_boundaries as named files must name the same sets as boundary_sets: '
                         f'{sorted(map(str, given))} against {sorted(sets)}')
    backs = ({str(k): read_intervals(v, f'background_boundaries of {k}') for k, v in given.items()}
             if isinstance(given, dict) else dict.fromkeys(sets, read_intervals(given, 'background_boundaries')))
    genes = read_genes(ins['genes']).reset_index(drop=True)
    genes['chrom'] = genes.chrom.astype(str)
    chroms = genes.chrom.unique()
    rows, entries = test_members(ins['test_genes'], genes, p['id_column'])
    matched = (f'{entries["given"]} test entries ({entries["by_id"]} named by {p["id_column"]}, '
               f'{entries["by_coordinates"]} by chrom, start, end): {entries["genes"]} genes of the {len(genes)} matched, '
               f'{entries["missing"]} found nowhere, {entries["ambiguous"]} naming several genes, '
               f'{entries["repeated"]} naming a gene again')
    if not len(rows):
        raise ValueError(f'no test gene matched: {matched}; give ids of genes (id_column {p["id_column"]!r}) or the '
                         'genes\' own intervals')
    members = np.zeros(len(genes), dtype=bool)
    members[rows] = True
    pts = as_points(genes)
    dmax, step, n = int(p['max_distance']), int(p['step']), int(p['n_permutations'])
    if step <= 0 or dmax < 0 or n < 1:
        raise ValueError('step > 0, max_distance >= 0 and n_permutations >= 1')
    arms = (job.get('references') or {}).get('arms')
    profiles, said_lines, per_set, notes = {}, [], {}, []
    for name, path in sets.items():
        test = read_intervals(path, f'boundary set {name}' if len(sets) > 1 else 'boundaries')
        test = align_chroms(test, chroms, (f'boundaries {name}', 'genes'))
        back = align_chroms(backs[name], chroms, (f'background_boundaries {name}', 'genes'))
        own = []
        for label, frame in [('test', test), ('background', back)]:
            missing = (~frame.chrom.isin(chroms)).sum()
            if missing:
                own.append(f'{missing} of {len(frame)} {label} boundaries are on chromosomes absent from the gene '
                           'table. They stay in the set and have no gene hits.')
        profs, draws, counts = profile(test, back, pts, members, p, arms, own)
        notes += [f'{name}: {x}' for x in own] if len(sets) > 1 else own
        profiles[name] = profs
        per_set[name] = dict(counts, n_background_boundaries=int(len(backs[name])))
        said_lines += [said(profs[pt], counts['n_test_boundaries'], name, pt) for pt in POINTS]
        if len(profiles) == 1:
            first, first_draws, first_counts = profs, draws, counts
    said_lines[0] = f'{matched}; {said_lines[0]}'
    tables = {'profile': write(first['body'], out / 'profile.tsv'),
              'draws': write(pd.DataFrame(first_draws).rename(columns=lambda d: f'ratio_{d}').rename_axis('draw')
                             .reset_index(), out / 'draws.tsv'),
              'by_gene_point': write(pd.concat([first[pt].assign(gene_point=pt) for pt in POINTS], ignore_index=True)
                                     .pipe(lambda t: t[['gene_point', *first['body'].columns]]), out / 'by_gene_point.tsv')}
    tail = ('The distances share genes (a gene near at one distance is near at every larger one), so the counts of '
            'distances are not separate tests; each distance is a row of ')
    if len(sets) > 1:
        by = pd.concat([profs[pt].assign(boundary_set=name, n_test_boundaries=per_set[name]['n_test_boundaries'],
                                         gene_point=pt)
                        for name, profs in profiles.items() for pt in POINTS], ignore_index=True)
        lead = ['boundary_set', 'n_test_boundaries', 'gene_point']
        by = by[lead + [c for c in by.columns if c not in lead]]       # every set's columns, empty where a set has none
        for col in PS:
            if col in by:
                by[f'{col}_holm'] = by.groupby(['gene_point', 'distance'])[col].transform(
                    lambda x: pd.Series(holm(x), index=x.index))
        tables['by_set'] = write(by, out / 'by_set.tsv')
        said_lines.append(f'{tail}by_set.tsv for every set at each gene point, each p also adjusted across the '
                          f'{len(sets)} sets at each gene point and distance (Holm, *_holm); the sets are read with the '
                          'same genes and seed')
    else:
        said_lines.append(f'{tail}profile.tsv (by_gene_point.tsv for TSSs)')
    k, back = first_counts['n_test_boundaries'], backs[next(iter(sets))]
    notes += [f'{k} test boundaries against draws of {k} from {len(back)} background boundaries, {n} draws per distance '
              f'(seed {int(p["seed"])}); p_greater / p_less count draws of boundaries, not biological replicates, and '
              'the distances share genes (no correction over distances).',
              f'{matched}; ratio = test genes near / genes near, each gene read as its body (by_gene_point.tsv: and as '
              'its TSS).']
    facts = {'on_these_data': said_lines, **first_counts, 'n_background_boundaries': int(len(back)),
             'n_genes': int(len(genes)), 'n_test_genes': int(len(rows)), 'test_entries': entries,
             'max_distance': dmax, 'step': step, 'n_permutations': n, 'seed': int(p['seed']),
             'seconds': timer.seconds(),
             'tool': 'custardpy 0.9.2 DEG_boundary_analysis (set_border, calculate_ratio, back_function), ported with '
                     'sparse overlaps and a seeded numpy RandomState; scipy.stats.hypergeom for the gene-pool null'}
    if len(sets) > 1:
        facts['boundary_sets'] = per_set
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
