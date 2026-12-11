"""compartment_baseline: the GC-phased E1 of one condition's maps taken together (the fixed A/B baseline every sample is
read against).

Inputs: maps: [{label, path, group}] cooler URIs of the members at one resolution. References: gc, arms.
Params: as compartment_eigenvector (chroms, view, weight, n_eigs, axis, ignore_diags, clip_percentile), baseline_build,
max_iters.

baseline_build, how two or more members become one baseline (one member is read on its own map and weights, the same
under every build):
- mean_balanced (default): per view region, the members' balanced cis matrices (each read with `weight`, the call's
  balancing) averaged pixel by pixel over the members with a value there (a bin a member masks is left out of that
  member only), then the eigenvector as for one sample (_compartment.eigenvector with matrix_of). Each member weighs
  the same; nothing is merged, thinned or balanced again. The first member gives the bins, the GC phasing and the
  ignore_diags.
- merged: the raw counts of the members summed (a row-block merge over nproc processes for integer symmetric coolers,
  hictk merge with one process, cooler.merge_coolers otherwise; members whose chromosome lists differ are pooled over
  the chromosomes all of them have, limited to chroms, with a note; members of two or more conditions are first
  thinned so every condition holds the cis contacts of the one with the fewest: _hic.pool_maps equal_groups) and the
  sum ICE-balanced again with the balancing parameters stored on the first member's weight column (cooler defaults
  for a stored Juicer vector; mad_max, min_nnz, min_count, ignore_diags, cis_only, tol), as `cooler balance` would,
  starting from the geometric mean of the members' converged weights. ICE reads an uncompressed working copy (cis
  pixels only for cis-only ICE); the output cooler holds every pooled pixel.
- mean_e1: each member's own E1 (as compartment_eigenvector), averaged bin by bin where two or more members have a
  value (compartment_track_mean's rule); axes.tsv gives each member's vectors (member column).

Outputs: reference.tsv (chrom start end E1 E1_raw.. GC), axes.tsv, summary.tsv, parts.tsv; merged also pooled.cool."""
import json

import cooler
import numpy as np
import pandas as pd

from _compartment import _summary, axis_table, eigenvector
from _hic import Timer, chromosome_parts, pool_maps, read_job, read_weights, select_chroms, write_result

BUILDS = ('mean_balanced', 'merged', 'mean_e1')
MEAN_E1_MIN = 2        # compartment_track_mean min_samples


def shared_chroms(clrs, labels, spec):
    """The chosen chromosomes (select_chroms on the first member), refused unless every member has each at the same
    length and bin size: the members' matrices are averaged pixel by pixel."""
    first = clrs[0]
    chroms = select_chroms(first, spec)
    for clr, label in zip(clrs[1:], labels[1:]):
        if clr.binsize != first.binsize:
            raise ValueError(f'{label} has bins of {clr.binsize} bp and {labels[0]} of {first.binsize} bp; the members '
                             'of a baseline need one bin size')
        off = [c for c in chroms if c not in clr.chromsizes.index or int(clr.chromsizes[c]) != int(first.chromsizes[c])]
        if off:
            raise ValueError(f'{label} does not have {", ".join(off[:6])} at the length {labels[0]} has; choose '
                             'chromosomes every member has (chroms=...), or baseline_build=merged')
    return chroms


def mean_matrix(clrs, weight):
    """matrix_of(span): the members' balanced matrices of the span averaged pixel by pixel over the members with a
    finite value there (NaN where none has one)."""
    def matrix_of(span):
        total = count = None
        for clr in clrs:
            A = np.asarray(clr.matrix(balance=weight).fetch(span), float)
            ok = np.isfinite(A)
            if total is None:
                total, count = np.zeros_like(A), np.zeros(A.shape, np.int16)
            total[ok] += A[ok]
            count += ok
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(count > 0, total / count, np.nan)
    return matrix_of


def member_weights(clrs, labels, weight, chroms):
    """(nonconverged chromosomes of any member, notes): each member's weights as map_weights left them."""
    bad, notes = set(), []
    for clr, label in zip(clrs, labels):
        b, n = read_weights(clr, weight, chroms)
        bad |= set(b)
        notes += [f'{label}: {x}' for x in n]
    return sorted(bad, key=chroms.index), notes


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    members = job['inputs']['maps']
    if not members:
        raise ValueError('compartment_baseline needs at least one map (samples=...)')
    build = str(p.get('baseline_build') or 'mean_balanced')
    if build not in BUILDS:
        raise ValueError(f'baseline_build is one of {BUILDS}, got {build!r}')
    refs, genes = job['references'], job['inputs'].get('genes')
    files, balance, notes = {}, {'pooled': False, 'build': build, 'members': [m['label'] for m in members]}, []
    if len(members) == 1 or build == 'merged':
        uri, balance, notes = pool_maps(members, out / 'pooled.cool', p['weight'], int(p['max_iters']),
                                        nproc=int(job.get('nproc', 1)), initialize_from_members=True,
                                        chroms=p['chroms'], equal_groups=True)
        balance['build'] = build if len(members) > 1 else 'one member'
        if balance['pooled']:
            if p['weight'] != 'weight':
                notes.append(f'the members are read with {p["weight"]!r}, but the merged map is ICE-balanced into "weight"')
            p['weight'] = 'weight'
            files['pooled_map'] = out / 'pooled.cool'
        clr = cooler.Cooler(uri)
        chroms = select_chroms(clr, p['chroms'])
        bad, weight_notes = read_weights(clr, p['weight'], chroms)
        table, facts, e_notes, _ = eigenvector(clr, p, refs, genes, bad_chroms=bad)
        regions = facts['regions']
        axes = axis_table(regions, [f'E{i + 1}' for i in range(int(p['n_eigs']))])
    else:
        labels = [m['label'] for m in members]
        clrs = [cooler.Cooler(m['path']) for m in members]
        clr = clrs[0]
        raw = [f'E{i + 1}' for i in range(int(p['n_eigs']))]
        if build == 'mean_balanced':
            chroms = shared_chroms(clrs, labels, p['chroms'])
            bad, weight_notes = member_weights(clrs, labels, p['weight'], chroms)
            table, facts, e_notes, _ = eigenvector(clr, p, refs, genes, bad_chroms=bad,
                                                   matrix_of=mean_matrix(clrs, p['weight']))
            regions = facts['regions']
            axes = axis_table(regions, raw)
            notes.append(f'the baseline is the eigenvector of the mean of the {len(clrs)} members\' balanced matrices '
                         f'({p["weight"]!r}), each member weighing the same (baseline_build mean_balanced)')
        else:
            tables, regions, parts, e_notes, weight_notes, facts = [], [], [], [], [], None
            chroms = select_chroms(clr, p['chroms'])
            for one, label in zip(clrs, labels):
                bad, w_notes = member_weights([one], [label], p['weight'], select_chroms(one, p['chroms']))
                weight_notes += w_notes
                t, f, n, _ = eigenvector(one, p, refs, genes, bad_chroms=bad)
                tables.append(t.set_index(['chrom', 'start', 'end']))
                regions += f['regions']
                parts.append(axis_table(f['regions'], raw).assign(member=label))
                e_notes += [f'{label}: {x}' for x in n]
                facts = facts or f
            values = pd.concat([t['E1'].rename(k) for k, t in enumerate(tables)], axis=1)
            values = values.reindex(tables[0].index)        # the first member's bins, as the other builds
            n = values.notna().sum(axis=1)
            table = tables[0].copy()
            table['E1'] = values.mean(axis=1, skipna=True).where(n >= MEAN_E1_MIN)
            table['members_with_E1'] = n
            table[[f'{c}_raw' for c in raw if f'{c}_raw' in table]] = np.nan
            table = table.reset_index()
            facts = dict(facts, regions=regions)
            axes = pd.concat(parts, ignore_index=True)
            notes.append(f'the baseline is the mean of the {len(clrs)} members\' own E1, bin by bin where at least '
                         f'{MEAN_E1_MIN} have a value (baseline_build mean_e1); axes.tsv gives each member\'s vectors')
    facts['weight_used'] = p['weight']
    facts['build'] = build if len(members) > 1 else 'one member'
    # the conditions pooled, on the track itself: a job reading it is bound this file alone (compartment_strength
    # names its grouping from it)
    table['pooled_conditions'] = ' | '.join(sorted({str(m.get('group') or '') for m in members} - {''}))
    table.to_csv(out / 'reference.tsv', sep='\t', index=False, float_format='%.10g')
    axes.to_csv(out / 'axes.tsv', sep='\t', index=False, float_format='%.6g')
    parts = chromosome_parts(chroms, map_names=clr.chromnames) or {'all selected contigs': chroms}
    contacts = int(sum(int(cooler.Cooler(m['path']).info.get('sum', 0)) for m in members)) if not balance['pooled'] \
        else int(cooler.Cooler(str(out / 'pooled.cool')).info.get('sum', 0))
    summaries = []
    for name, part in parts.items():
        one = table[table.chrom.isin(part)]
        by_region = [r for r in regions if r['chrom'] in part]
        summaries.append({'part': name, 'chroms': ', '.join(part),
                          **_summary(one, by_region),
                          'regions_opposite_on_check_track': sum(r.get('check_rho', 0) < 0 for r in by_region),
                          'E1_min': one.E1.min(), 'E1_max': one.E1.max(), 'members': len(members),
                          'pooled_contacts': contacts})
    pd.DataFrame(summaries[:1]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(summaries).to_csv(out / 'parts.tsv', sep='\t', index=False, float_format='%.6g')
    (out / 'balance.json').write_text(json.dumps(balance, indent=1, default=str))
    facts.update({'pooling': balance, 'seconds': timer.seconds()})
    write_result(job, tables={'reference': out / 'reference.tsv', 'axes': out / 'axes.tsv', 'summary': out / 'summary.tsv',
                              'parts': out / 'parts.tsv'}, files=files,
                 facts=facts, notes=weight_notes + notes + e_notes)


if __name__ == '__main__':
    main()
