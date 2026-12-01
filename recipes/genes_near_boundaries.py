"""genes_near_boundaries: CustardPy's DEG_boundary_analysis (custardpy 0.9.2): the share of genes near a set of
boundaries that are test genes (DEGs), at every distance from 0 to max_distance, against the same share near random
draws of as many boundaries from a background set.

Inputs: boundaries (test boundaries) or boundary_sets (named test sets), background_boundaries, genes (all genes: GTF/GFF, gene BED or TSV), test_genes
(the genes to test: a BED, as the script's --gene_test, or a table / list of gene ids found in genes).
Params: max_distance, step, n_permutations, seed, id_column, gene_point (body | tss), rotation_draws.
References: arms (the assembly's chromosome arms, for the rotation null).

As the script (set_border, calculate_ratio, back_function, permutation_test_ratio): at distance d every boundary is
widened to [max(start - d, 0), end + d); a gene is near when it overlaps a widened boundary by one base or more
(bedtools intersect -u); ratio = test genes near / genes near (0 when no gene is near). The null at d: n_permutations
draws of len(boundaries) background boundaries without replacement (pandas DataFrame.sample, numpy RandomState), the
ratio of each draw; the script's quantiles (0.25, 0.75, 0.05, 0.95, 0.025, 0.975, numpy linear). The draws follow
the script's order (all draws at 0, then at step, ...), so the script seeded with numpy.random.seed(seed) gives the
same draws. The script writes only its figure; the table here holds its values, with the null mean and the share of
draws at or above (below) the observed ratio as empirical one-sided p, (1 + count) / (1 + n_permutations).

gene_point tss reads each gene as its TSS (one base) instead of its body, in genes and test genes alike.

Rotation null (beside, rotation_* columns): the test boundaries found among the background boundaries (same chrom,
start, end) keep their number on each chromosome arm and their spacing along it; each draw turns the test labels
around the arm's background boundaries by a random offset (a circular shift of labels along the arm, as regioneR's
circular randomisation shifts regions; Gel et al. 2016) and reads the same ratio. Random background draws keep neither
the arm nor the clustering of changed boundaries.

boundary_sets: every set read as `boundaries` is, with the same genes and seed and the one background, or its own
(background_boundaries as named files with the same set names); each set's draws are those of a call on it alone; the first set's tables are profile, draws and summary; by_set.tsv holds every set's
profile with each p adjusted across the sets at each distance (Holm 1979), for a claim that rests on one of the sets.

Outputs: profile.tsv (one row per distance), draws.tsv (each draw's ratio per distance), summary.tsv (= profile),
by_set.tsv (boundary_sets)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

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


def as_points(table, genes, point):
    """chrom start end of genes (or test genes) as their bodies, or as their TSS (one base) with gene_point tss; a
    test gene given as a BED interval takes the TSS of the gene with the same coordinates (left as its body when none).
    Returns (table, intervals left as bodies)."""
    if point != 'tss':
        return table[['chrom', 'start', 'end']].reset_index(drop=True), 0
    if 'tss' not in table.columns:
        key = genes.drop_duplicates(['chrom', 'start', 'end']).set_index(['chrom', 'start', 'end']).tss
        tss = pd.Series(pd.MultiIndex.from_frame(table[['chrom', 'start', 'end']]).map(key))
        left = int(tss.isna().sum())
        start = np.where(tss.isna(), table.start, tss.fillna(0)).astype('int64')
        end = np.where(tss.isna(), table.end, start + 1).astype('int64')
        return pd.DataFrame({'chrom': table.chrom.to_numpy(), 'start': start, 'end': end}), left
    t = table.tss.astype('int64').to_numpy()
    return pd.DataFrame({'chrom': table.chrom.to_numpy(), 'start': t, 'end': t + 1}), 0


def test_gene_table(path, genes, id_column):
    """A BED (chrom start end ...) as the script reads it, or gene ids (one per line, or a headed table with
    id_column) looked up in genes (their rows, with tss)."""
    path = Path(path)
    head = path.read_text().splitlines()[:1]
    cols = head[0].split('\t') if head else []
    if len(cols) >= 3 and (cols[:3] in (['chrom', 'start', 'end'], ['chromosome', 'start', 'end'])
                           or (cols[1].lstrip('-').isdigit() and cols[2].lstrip('-').isdigit())):
        return read_intervals(path, 'test_genes'), 'bed', 0
    t = pd.read_csv(path, sep='\t')
    ids = t[id_column] if id_column in t.columns else pd.read_csv(path, sep='\t', header=None)[0]
    ids = set(ids.astype(str))
    if id_column not in genes.columns:
        raise ValueError(f'test_genes are ids but genes has no {id_column!r} column (columns {list(genes.columns)})')
    sel = genes.loc[genes[id_column].astype(str).isin(ids), ['chrom', 'start', 'end', 'tss']].reset_index(drop=True)
    return sel, 'ids', len(ids - set(genes[id_column].astype(str)))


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


def near_count(m, rows):
    sub = m[rows]
    return int(np.unique(sub.indices).size)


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


def said(prof, k, name, alone=True):
    """What this call's profile says (facts on_these_data): at how many distances the observed share sits outside the
    95 % band of random boundaries, the longest run of them, and the fold over the null mean at the nearest distance;
    the test set is named, as another set of changed boundaries reads differently."""
    above, below = prof.ratio > prof.null_q975, prof.ratio < prof.null_q025
    run, best, start = 0, (0, None, None), None
    for d, a in zip(prof.distance, above):
        run, start = (run + 1, start if run else d) if a else (0, None)
        if run > best[0]:
            best = (run, start, d)
    near = prof[prof.n_genes_near > 0]
    r0 = near.iloc[0] if len(near) else prof.iloc[0]       # the nearest distance with genes near (TSSs at 1 bp sets: not 0)
    fold = r0.ratio / r0.null_mean if r0.null_mean else float('nan')
    rot = ''
    if 'rotation_null_q975' in prof and prof.rotation_null_q975.notna().any():
        ra, rb = prof.ratio > prof.rotation_null_q975, prof.ratio < prof.rotation_null_q025
        rot = (f'; against the test labels turned along each arm\'s background boundaries: above the 95 % band at '
               f'{int(ra.sum())} of {len(prof)} distances, below it at {int(rb.sum())} (at {int(r0.distance) // 1000} kb '
               f'p_greater {r0.rotation_p_greater:.3g})')
    return [f'test genes near these {k} boundaries ({name}): above the 95 % band of random background boundaries at '
            f'{int(above.sum())} of {len(prof)} distances'
            + (f' (longest run {best[1] // 1000} to {best[2] // 1000} kb)' if best[0] else '')
            + f', below it at {int(below.sum())}; at {int(r0.distance) // 1000} kb {r0.ratio:.3g} against a null mean of '
            f'{r0.null_mean:.3g} ({fold:.2f} times, p_greater {r0.p_greater:.3g}){rot}'
            + ('. The test set is one choice of changed boundaries: a set from another rule can pass where this one does '
               'not, so give the sets read together (boundary_sets)' if alone else '')]


def holm(p):
    """Holm's step-down adjustment of the p values of one family (NaN left out)."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok], kind='stable')]
    m = len(order)
    out[order] = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[order]), 1.0)
    return out


def profile(test, back, allg, tg, p, arms, notes):
    """One test set's profile at every distance and its draws (the RandomState and the rotation generator seeded
    afresh, so a set read among several gives the rows of a call on it alone)."""
    k = len(test)
    if k > len(back):
        raise ValueError(f'{k} test boundaries but {len(back)} background boundaries: the script draws as many '
                         'background boundaries as there are test boundaries, without replacement')
    dmax, step, n = int(p['max_distance']), int(p['step']), int(p['n_permutations'])
    rs = np.random.RandomState(int(p['seed']))
    n_rot = int(p.get('rotation_draws', 1000))
    groups, n_rotated = rotation_labels(test, back, arms, notes) if n_rot else ([], 0)
    rng = np.random.default_rng(int(p['seed']))
    rows, draws = [], {}
    for d in range(0, dmax + 1, step):
        all_test, deg_test = incidence(test, allg, d), incidence(test, tg, d)
        everyone = np.arange(len(test))
        n_all, n_deg = near_count(all_test, everyone), near_count(deg_test, everyone)
        ratio = n_deg / n_all if n_all != 0 else 0
        all_back, deg_back = incidence(back, allg, d), incidence(back, tg, d)
        null = np.empty(n)
        for j in range(n):
            pick = rs.choice(len(back), size=k, replace=False)
            a, g = near_count(all_back, pick), near_count(deg_back, pick)
            null[j] = g / a if a != 0 else 0
        draws[d] = null
        row = {'distance': d, 'n_genes_near': n_all, 'n_test_genes_near': n_deg, 'ratio': ratio}
        row.update({name: float(np.quantile(null, q)) for name, q in QUANTILES})
        row.update({'null_mean': float(null.mean()), 'p_greater': (1 + int((null >= ratio).sum())) / (1 + n),
                    'p_less': (1 + int((null <= ratio).sum())) / (1 + n)})
        if groups:
            rot = np.empty(n_rot)
            for j in range(n_rot):
                pick = rotate(groups, rng)
                a, g = near_count(all_back, pick), near_count(deg_back, pick)
                rot[j] = g / a if a != 0 else 0
            row.update({'rotation_null_mean': float(rot.mean()), 'rotation_null_q025': float(np.quantile(rot, 0.025)),
                        'rotation_null_q975': float(np.quantile(rot, 0.975)),
                        'rotation_p_greater': (1 + int((rot >= ratio).sum())) / (1 + n_rot),
                        'rotation_p_less': (1 + int((rot <= ratio).sum())) / (1 + n_rot)})
        rows.append(row)
    if groups:
        notes.append(f'rotation null: {n_rotated} test boundaries turned along {len(groups)} arms, {n_rot} draws per '
                     'distance')
    elif n_rot:
        notes.append('no rotation null: no test boundary is among the background boundaries (same chrom, start, end)')
    return pd.DataFrame(rows), draws, {'n_test_boundaries': k, 'n_test_rotated': n_rotated, 'n_arms_rotated': len(groups)}


PS = ['p_greater', 'p_less', 'rotation_p_greater', 'rotation_p_less']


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
    tg, tg_kind, tg_unknown = test_gene_table(ins['test_genes'], genes, p['id_column'])
    point = p.get('gene_point', 'body')
    if point not in ('body', 'tss'):
        raise ValueError(f"gene_point is body or tss, not {point!r}")
    allg, _ = as_points(genes, genes, point)
    tg, tg_bodies = as_points(tg.reset_index(drop=True), genes, point)
    notes = []
    if tg_bodies:
        notes.append(f'{tg_bodies} test genes given as intervals match no gene of genes and are read as their bodies, '
                     'not their TSS')
    dmax, step, n = int(p['max_distance']), int(p['step']), int(p['n_permutations'])
    if step <= 0 or dmax < 0 or n < 1:
        raise ValueError('step > 0, max_distance >= 0 and n_permutations >= 1')
    arms = (job.get('references') or {}).get('arms')
    profiles, said_lines, per_set = {}, [], {}
    for i, (name, path) in enumerate(sets.items()):
        test = read_intervals(path, f'boundary set {name}' if len(sets) > 1 else 'boundaries')
        own = []
        prof, draws, counts = profile(test, backs[name], allg, tg, p, arms, own)
        notes += [f'{name}: {x}' for x in own] if len(sets) > 1 else own
        profiles[name] = prof
        per_set[name] = dict(counts, n_background_boundaries=int(len(backs[name])))
        said_lines += said(prof, counts['n_test_boundaries'], name, len(sets) == 1)
        if i == 0:
            first, first_draws, first_counts = prof, draws, counts
    first.to_csv(out / 'profile.tsv', sep='\t', index=False, float_format='%.17g')
    first.to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    pd.DataFrame(first_draws).rename(columns=lambda d: f'ratio_{d}').rename_axis('draw').reset_index().to_csv(
        out / 'draws.tsv', sep='\t', index=False, float_format='%.17g')
    tables = {'profile': out / 'profile.tsv', 'draws': out / 'draws.tsv', 'summary': out / 'summary.tsv'}
    if len(sets) > 1:
        by = pd.concat([prof.assign(boundary_set=name, n_test_boundaries=per_set[name]['n_test_boundaries'])
                        for name, prof in profiles.items()], ignore_index=True)
        by = by[['boundary_set', 'n_test_boundaries'] + [c for c in by.columns if c not in ('boundary_set', 'n_test_boundaries')]]
        for col in PS:
            if col in by:
                by[f'{col}_holm'] = by.groupby('distance')[col].transform(lambda x: pd.Series(holm(x), index=x.index))
        by.to_csv(out / 'by_set.tsv', sep='\t', index=False, float_format='%.17g')
        tables['by_set'] = out / 'by_set.tsv'
        said_lines.append(f'{len(sets)} test sets read with the same genes and seed; by_set.tsv gives '
                          'each p adjusted across the sets at each distance (Holm, *_holm): read a claim that rests on '
                          'one of several sets on its adjusted p')
    k, back = first_counts['n_test_boundaries'], backs[next(iter(sets))]
    notes += [f'{k} test boundaries against draws of {k} from {len(back)} background boundaries, {n} draws per distance '
              f'(seed {int(p["seed"])}); p_greater / p_less count draws of boundaries, not biological replicates, and '
              'the distances share genes (no correction over distances).',
              f'{len(tg)} test genes ({tg_kind}), {len(allg)} genes, each read as its {"TSS" if point == "tss" else "body"}; '
              'ratio = test genes near / genes near, as DEG_boundary_analysis counts them (each set intersected on its own).']
    if tg_unknown:
        notes.append(f'{tg_unknown} test gene ids are not in genes and are left out')
    tset = set(map(tuple, tg.to_numpy().tolist()))
    in_back = len(tset & set(map(tuple, allg.to_numpy().tolist())))
    if len(tset) and in_back < len(tset):
        notes.append(f'{len(tset) - in_back} test genes are not among genes (by coordinates): the ratio can exceed '
                     'the share among genes near')
    facts = {'on_these_data': said_lines, **first_counts, 'n_background_boundaries': int(len(back)),
             'n_genes': int(len(allg)), 'n_test_genes': int(len(tg)), 'test_genes_from': tg_kind, 'max_distance': dmax,
             'step': step, 'n_permutations': n, 'seed': int(p['seed']), 'gene_point': point, 'seconds': timer.seconds(),
             'tool': 'custardpy 0.9.2 DEG_boundary_analysis (set_border, calculate_ratio, back_function), ported with '
                     'sparse overlaps and a seeded numpy RandomState'}
    if len(sets) > 1:
        facts['boundary_sets'] = per_set
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
