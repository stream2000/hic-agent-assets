"""genes_near_boundaries: CustardPy's DEG_boundary_analysis (custardpy 0.9.2): the share of genes near a set of
boundaries that are test genes (DEGs), at every distance from 0 to max_distance, against the same share near random
draws of as many boundaries from a background set.

Inputs: boundaries (test boundaries) or boundary_sets (named test sets), background_boundaries, genes (all genes: GTF/GFF, gene BED or TSV), test_genes
(the genes to test: gene ids, or a BED matched to genes).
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

Test genes are genes of the pool: their members are settled first, by gene id (ids, or the name column of a BED whose
names are ids of genes), else a BED's intervals matched to genes by chrom, start and end; an entry found nowhere, given
twice or matching several genes is counted (facts), and only genes matched once are test genes. Each gene is then read
as its body (the script's reading: profile, summary, draws, by_set) and as its TSS (one base: start on +, end - 1 on
-): by_gene_point.tsv holds both, from the same boundary draws and rotations.

Gene-pool null (pool_* columns): the other question, whether the test genes sit nearer the boundaries than the other
genes of the pool: among the genes near, the test genes are a hypergeometric draw (pool of all genes, test genes in
it, genes near drawn); pool_share is the test genes' share of the pool, pool_p_greater / pool_p_less the exact
one-sided tails (a one-sided Fisher test). Empty, with the reason in pool_why_empty, when a test entry is not matched
once to the pool (the pool does not settle the denominator).

Rotation null (beside, rotation_* columns): the test boundaries found among the background boundaries (same chrom,
start, end) keep their number on each chromosome arm and their spacing along it; each draw turns the test labels
around the arm's background boundaries by a random offset (a circular shift of labels along the arm, as regioneR's
circular randomisation shifts regions; Gel et al. 2016) and reads the same ratio. Random background draws keep neither
the arm nor the clustering of changed boundaries.

boundary_sets: every set read as `boundaries` is, with the same genes and seed and the one background, or its own
(background_boundaries as named files with the same set names); each set's draws are those of a call on it alone; the first set's tables are profile, draws, summary and by_gene_point; by_set.tsv holds
every set's profile at each gene point with each p adjusted across the sets at each gene point and distance (Holm
1979), for a claim that rests on one of the sets.

Outputs: profile.tsv (one row per distance), draws.tsv (each draw's ratio per distance), summary.tsv (= profile),
by_gene_point.tsv (bodies and TSSs), by_set.tsv (boundary_sets: every set, bodies and TSSs)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

from _genes import read_genes
from _hic import Timer, read_job, write_result
from _spatial import arm_blocks

QUANTILES = [('null_q25', 0.25), ('null_q75', 0.75), ('null_q05', 0.05), ('null_q95', 0.95), ('null_q025', 0.025),
             ('null_q975', 0.975)]


def read_intervals(path, what):
    path = Path(path)
    first = path.read_text().splitlines()[:1]
    cols = first[0].split('\t') if first else []
    if cols[:3] in (['chrom', 'start', 'end'], ['chromosome', 'start', 'end']):
        t = pd.read_csv(path, sep='\t').iloc[:, :3]
    else:
        t = pd.read_csv(path, sep='\t', header=None, comment='#').iloc[:, :3]
    t.columns = ['chrom', 'start', 'end']
    if t.empty:
        raise ValueError(f'{what}: {path} holds no interval')
    t['chrom'] = t.chrom.astype(str)
    return t.astype({'start': 'int64', 'end': 'int64'}).reset_index(drop=True)


POINTS = ('body', 'tss')


def as_points(genes):
    """{body: chrom start end of the genes, tss: their TSS as one base}, row for row."""
    t = genes.tss.astype('int64').to_numpy()
    return {'body': genes[['chrom', 'start', 'end']].reset_index(drop=True),
            'tss': pd.DataFrame({'chrom': genes.chrom.to_numpy(), 'start': t, 'end': t + 1})}


def match(given, pool):
    """Each given key (one per entry) against the pool's keys, row for row: (indices of the pool rows matched once,
    counts of the entries found nowhere, given again, matching several pool rows)."""
    hits = {}
    for i, key in enumerate(pool):
        hits.setdefault(key, []).append(i)
    unique = list(dict.fromkeys(given))
    found = [hits.get(key, []) for key in unique]
    return (np.array(sorted(f[0] for f in found if len(f) == 1), dtype=int),
            {'missing': sum(not f for f in found), 'repeated': len(given) - len(unique),
             'ambiguous': sum(len(f) > 1 for f in found)})


def test_members(path, genes, id_column):
    """The pool rows that are test genes, settled by id: gene ids (one per line, or a headed table with id_column), or
    a BED whose name column holds ids of genes; a BED without such names is matched to genes by chrom, start and end.
    Returns (row indices matched once, how matched, entries, counts of entries left out)."""
    path = Path(path)
    head = path.read_text().splitlines()[:1]
    cols = head[0].split('\t') if head else []
    ids = genes[id_column].astype(str) if id_column in genes.columns else None
    if len(cols) >= 3 and (cols[:3] in (['chrom', 'start', 'end'], ['chromosome', 'start', 'end'])
                           or (cols[1].lstrip('-').isdigit() and cols[2].lstrip('-').isdigit())):
        headed = cols[:3] in (['chrom', 'start', 'end'], ['chromosome', 'start', 'end'])
        t = pd.read_csv(path, sep='\t', header=0 if headed else None, comment='#')
        if t.empty:
            raise ValueError(f'test_genes: {path} holds no interval')
        name = t[id_column] if headed and id_column in t.columns else (t.iloc[:, 3] if t.shape[1] > 3 else None)
        if name is not None and ids is not None and name.astype(str).isin(set(ids)).any():
            rows, left = match(list(name.astype(str)), list(ids))
            return rows, f'BED names as {id_column}', len(t), left
        box = lambda f: list(zip(f.iloc[:, 0].astype(str), f.iloc[:, 1].astype('int64'), f.iloc[:, 2].astype('int64')))
        rows, left = match(box(t), box(genes[['chrom', 'start', 'end']]))
        return rows, 'BED intervals by chrom, start, end', len(t), left
    if ids is None:
        raise ValueError(f'test_genes are ids but genes has no {id_column!r} column (columns {list(genes.columns)})')
    t = pd.read_csv(path, sep='\t')
    given = t[id_column] if id_column in t.columns else pd.read_csv(path, sep='\t', header=None)[0]
    rows, left = match(list(given.astype(str)), list(ids))
    return rows, id_column, len(given), left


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
    key = lambda t: list(zip(t.chrom.astype(str), t.start.astype('int64'), t.end.astype('int64')))
    tset = set(key(test))
    label = np.array([k in tset for k in key(back)])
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


def said(prof, k, name, point):
    """What this call's profile at one gene point says (facts on_these_data): the three levels at the nearest distance
    with genes near (the share near these boundaries, near random background boundaries, in the gene pool), the range of
    the two folds over the whole curve, at how many distances the share sits outside the 95 % band of random boundaries
    (and of the rotations), and the range of the pool p; the test set is named, as another set reads differently."""
    what = f'test genes near these {k} boundaries ({name}), genes read as their {"bodies" if point == "body" else "TSSs"}'
    near = prof[prof.n_genes_near > 0]
    if near.empty:
        return f'{what}: no gene is near them at any distance'
    kb = lambda d: f'{int(d) // 1000} kb'
    r0 = near.iloc[0]                        # the nearest distance with genes near (TSSs at 1 bp sets: not 0)
    fold = (near.ratio / near.null_mean.where(near.null_mean > 0)).dropna()
    above, below = prof.ratio > prof.null_q975, prof.ratio < prof.null_q025
    run, best, start = 0, (0, None, None), None
    for d, a in zip(prof.distance, above):
        run, start = (run + 1, start if run else d) if a else (0, None)
        if run > best[0]:
            best = (run, start, d)
    rng = lambda x: f'{x.min():.3g} to {x.max():.3g}'
    pool = near.pool_share.notna().all()
    text = (f'{what}: at {kb(r0.distance)} a share of {r0.ratio:.3g} among the genes near, against {r0.null_mean:.3g} '
            f'near random background boundaries (mean)'
            + (f' and {r0.pool_share:.3g} in the gene pool' if pool else '')
            + f'; over {int(near.distance.min()) // 1000} to {kb(near.distance.max())} {rng(fold)} times the background mean'
            + (f' and {rng(near.ratio / r0.pool_share)} times the pool share' if pool else '')
            + f'; above the 95 % band of random background boundaries at {int(above.sum())} of {len(prof)} distances'
            + (f' (longest run {int(best[1]) // 1000} to {kb(best[2])})' if best[0] else '')
            + f', below it at {int(below.sum())}')
    if 'rotation_null_q975' in prof and prof.rotation_null_q975.notna().any():
        ra, rb = prof.ratio > prof.rotation_null_q975, prof.ratio < prof.rotation_null_q025
        text += (f'; against the test labels turned along each arm\'s background boundaries: above the 95 % band at '
                 f'{int(ra.sum())}, below it at {int(rb.sum())}')
    text += (f'; pool_p_greater {rng(near.pool_p_greater)}, pool_p_less {rng(near.pool_p_less)}' if pool else
             f'; no gene-pool reading: {near.pool_why_empty.iloc[0]}')
    return text


def holm(p):
    """Holm's step-down adjustment of the p values of one family (NaN left out)."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok], kind='stable')]
    m = len(order)
    out[order] = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[order]), 1.0)
    return out


def profile(test, back, pts, members, pool_why, p, arms, notes):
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
            if pool_why:
                row.update({'pool_share': np.nan, 'pool_p_greater': np.nan, 'pool_p_less': np.nan,
                            'pool_why_empty': pool_why})
            else:      # n_deg of the n_all genes near, drawn from n_pool genes of which n_test are test genes
                row.update({'pool_share': n_test / n_pool,
                            'pool_p_greater': float(stats.hypergeom.sf(n_deg - 1, n_pool, n_test, n_all)),
                            'pool_p_less': float(stats.hypergeom.cdf(n_deg, n_pool, n_test, n_all)),
                            'pool_why_empty': ''})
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
    rows, how, n_entries, left = test_members(ins['test_genes'], genes, p['id_column'])
    if not len(rows):
        raise ValueError(f'no test gene is matched once to genes ({how}): {left["missing"]} of {n_entries} entries '
                         f'found nowhere, {left["ambiguous"]} matching several genes; give ids of genes '
                         f'(id_column {p["id_column"]!r}) or the genes\' own intervals')
    members = np.zeros(len(genes), dtype=bool)
    members[rows] = True
    pts = as_points(genes)
    pool_why = (f'{left["missing"]} test entries found nowhere in genes and {left["ambiguous"]} matching several '
                'genes: the pool does not settle the denominator; give genes that hold every test gene once'
                if left['missing'] or left['ambiguous'] else '')
    dmax, step, n = int(p['max_distance']), int(p['step']), int(p['n_permutations'])
    if step <= 0 or dmax < 0 or n < 1:
        raise ValueError('step > 0, max_distance >= 0 and n_permutations >= 1')
    arms = (job.get('references') or {}).get('arms')
    profiles, said_lines, per_set = {}, [], {}
    for i, (name, path) in enumerate(sets.items()):
        test = read_intervals(path, f'boundary set {name}' if len(sets) > 1 else 'boundaries')
        own = []
        profs, draws, counts = profile(test, backs[name], pts, members, pool_why, p, arms, own)
        notes_set = [f'{name}: {x}' for x in own] if len(sets) > 1 else own
        profiles[name] = profs
        per_set[name] = dict(counts, n_background_boundaries=int(len(backs[name])))
        said_lines += [said(profs[pt], counts['n_test_boundaries'], name, pt) for pt in POINTS]
        if i == 0:
            first, first_draws, first_counts, notes = profs['body'], draws, counts, notes_set
        else:
            notes += notes_set
    first.to_csv(out / 'profile.tsv', sep='\t', index=False, float_format='%.17g')
    first.to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    pd.DataFrame(first_draws).rename(columns=lambda d: f'ratio_{d}').rename_axis('draw').reset_index().to_csv(
        out / 'draws.tsv', sep='\t', index=False, float_format='%.17g')
    several = len(sets) > 1
    by_point = pd.concat([profiles[next(iter(sets))][pt].assign(gene_point=pt) for pt in POINTS], ignore_index=True)
    by_point[['gene_point'] + list(first.columns)].to_csv(out / 'by_gene_point.tsv', sep='\t', index=False,
                                                          float_format='%.17g')
    tables = {'profile': out / 'profile.tsv', 'draws': out / 'draws.tsv', 'summary': out / 'summary.tsv',
              'by_gene_point': out / 'by_gene_point.tsv'}
    tail = ('The distances share genes (a gene near at one distance is near at every larger one), so the counts of '
            'distances are not separate tests; a distance the question names is its row of profile.tsv '
            '(by_gene_point.tsv for TSSs).')
    if several:
        by = pd.concat([profs[pt].assign(boundary_set=name, n_test_boundaries=per_set[name]['n_test_boundaries'],
                                         gene_point=pt)
                        for name, profs in profiles.items() for pt in POINTS], ignore_index=True)
        by = by[['boundary_set', 'n_test_boundaries', 'gene_point'] + list(first.columns)]
        for col in PS:
            if col in by:
                by[f'{col}_holm'] = by.groupby(['gene_point', 'distance'])[col].transform(
                    lambda x: pd.Series(holm(x), index=x.index))
        by.to_csv(out / 'by_set.tsv', sep='\t', index=False, float_format='%.17g')
        tables['by_set'] = out / 'by_set.tsv'
        said_lines.append(f'{tail} {len(sets)} test sets read with the same genes and seed; by_set.tsv gives each set '
                          'at each gene point with each p adjusted across the sets at each gene point and distance '
                          '(Holm, *_holm): read a claim that rests on one of several sets on its adjusted p')
    else:
        said_lines.append(f'{tail} The test set is one choice of changed boundaries: a set from another rule can pass '
                          'where this one does not, so give the sets read together (boundary_sets)')
    k, back = first_counts['n_test_boundaries'], backs[next(iter(sets))]
    notes += [f'{k} test boundaries against draws of {k} from {len(back)} background boundaries, {n} draws per distance '
              f'(seed {int(p["seed"])}); p_greater / p_less count draws of boundaries, not biological replicates, and '
              'the distances share genes (no correction over distances).',
              f'{n_entries} test entries ({how}): {len(rows)} genes of the {len(genes)} genes, {left["missing"]} found '
              f'nowhere, {left["repeated"]} given again, {left["ambiguous"]} matching several genes (left out); '
              'ratio = test genes near / genes near, each gene read as its body (by_gene_point.tsv: and as its TSS).']
    if pool_why:
        notes.append(f'no gene-pool null (pool_* empty): {pool_why}')
    facts = {'on_these_data': said_lines, **first_counts, 'n_background_boundaries': int(len(back)),
             'n_genes': int(len(genes)), 'n_test_genes': int(len(rows)), 'test_genes_from': how,
             'test_entries': {'given': int(n_entries), **{x: int(v) for x, v in left.items()}},
             'max_distance': dmax, 'step': step, 'n_permutations': n, 'seed': int(p['seed']),
             'seconds': timer.seconds(),
             'tool': 'custardpy 0.9.2 DEG_boundary_analysis (set_border, calculate_ratio, back_function), ported with '
                     'sparse overlaps and a seeded numpy RandomState; scipy.stats.hypergeom for the gene-pool null'}
    if several:
        facts['boundary_sets'] = per_set
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
