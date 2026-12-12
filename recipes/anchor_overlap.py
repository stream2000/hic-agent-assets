"""anchor_overlap: how many sites of each set lie at loop anchors (sites_at_anchors), or how many loops of each set
have an anchor on a set of intervals (loops_at_sites), with Fisher's exact test between every two sets.
Each shares row also names the counted set and its two counts in one spelling for both directions (counted_set,
n_counted, n_items), so the rows of one target set can be set against each other the same way.

Overlap is bedtools intersect's: at least 1 bp in common between half-open intervals (bedtools intersect -u;
bedtools pairtobed -type either / both for loops). Anchors can be widened by anchor_flank_bp on each side. Between
two item sets the 2x2 table is (overlapping, not) x (set a, set b), tested with scipy fisher_exact (two-sided, the
sample odds ratio). When every item of set a is also in set b (same coordinates), a is compared with the rest of b.
With against=<set>, that set is taken first, so its pairs with every other set are the first rows of tests.tsv.

Inputs: sites (named files {set: BED}), loops (a per-sample loop result, {name: BEDPE} or one BEDPE path).
"""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from _hic import Timer, _bare, name_map, joined_chroms, joined_left_out, read_job, write_result
from _loops import loop_inputs, read_calls
from _stats import difference_columns
from _set_overlap import membership


def read_bed(path):
    head = pd.read_csv(path, sep='\t', nrows=1, header=None, comment='#')
    has_header = not str(head.iloc[0, 1]).lstrip('-').isdigit()
    frame = pd.read_csv(path, sep='\t', header=0 if has_header else None, comment='#')
    if has_header:
        frame.columns = [str(c).lower() for c in frame.columns]
        out = frame[['chrom', 'start', 'end']].copy()
        out['name'] = frame['name'].astype(str) if 'name' in frame.columns else ''
    else:
        out = frame.iloc[:, :3].copy()
        out.columns = ['chrom', 'start', 'end']
        out['name'] = frame[3].astype(str) if frame.shape[1] > 3 else ''
    out['chrom'] = out.chrom.astype(str)
    out[['start', 'end']] = out[['start', 'end']].astype(np.int64)
    return out.reset_index(drop=True)


def align_set(frame, columns, label, names):
    """Allow aliases across sets, but require one spelling per chromosome within a BED or both BEDPE ends."""
    seen = {}
    for column in columns:
        for chrom in frame[column].unique():
            key = _bare(chrom)
            if key in seen and seen[key] != chrom:
                raise ValueError(f'{label} has two spellings of one chromosome: {seen[key]!r} and {chrom!r}')
            seen[key] = chrom
    matched = name_map(seen.values(), names)
    spelling = {c: matched.get(c, c) for c in seen.values()}
    names.update(spelling.values())
    for column in columns:
        frame[column] = frame[column].map(spelling)


class Union:
    """The union of a set of intervals per chromosome, for 'does an interval touch any of them' (>= 1 bp)."""

    def __init__(self, chrom, start, end):
        self.by = {}
        frame = pd.DataFrame({'chrom': chrom, 'start': start, 'end': end})
        for c, part in frame.groupby('chrom', sort=False):
            part = part.sort_values('start')
            s, e = part.start.to_numpy(np.int64), part.end.to_numpy(np.int64)
            run_end = np.maximum.accumulate(e)
            new = np.concatenate([[True], s[1:] >= run_end[:-1]])  # touching (s == previous end) is not overlap
            group = np.cumsum(new) - 1
            ms = s[new]
            me = np.zeros(len(ms), np.int64)
            np.maximum.at(me, group, e)
            self.by[c] = (ms, me)

    def hits(self, chrom, start, end):
        out = np.zeros(len(start), bool)
        mapping = name_map(np.unique(chrom), self.by, join=('intervals', 'overlap targets'))
        chrom = np.array([mapping.get(c, c) for c in chrom])
        start, end = np.asarray(start, np.int64), np.asarray(end, np.int64)
        for c in np.unique(chrom):
            if c not in self.by:
                continue
            ms, me = self.by[c]
            rows = np.flatnonzero(chrom == c)
            i = np.searchsorted(me, start[rows], side='right')   # first union interval ending after the start
            ok = i < len(ms)
            out[rows[ok]] = ms[i[ok]] < end[rows[ok]]
        return out


def anchors(loops, flank):
    a1 = (loops.chrom1.to_numpy(str), np.maximum(loops.start1.to_numpy(np.int64) - flank, 0), loops.end1.to_numpy(np.int64) + flank)
    a2 = (loops.chrom2.to_numpy(str), np.maximum(loops.start2.to_numpy(np.int64) - flank, 0), loops.end2.to_numpy(np.int64) + flank)
    return a1, a2


def key_of(frame, cols):
    return frame[cols].astype(str).agg('\t'.join, axis=1)


def first(names, against):
    """The set names with `against` (the set the question reads every other one against) first, the rest in order."""
    if against is not None and against not in names:
        raise ValueError(f'against={against!r} is not a set of this call ({", ".join(names)})')
    return sorted(names, key=lambda n: n != against)


def tests(shares, items, blocks, set_order, target_col):
    """Fisher's exact test for every two item sets, per target set; a set nested in another (all its coordinates in
    the other) is compared with the rest of the larger set, and two sets that share some items but each hold items of
    their own are compared on the items each holds alone (the shared ones in neither, so the two sides of the table do
    not hold the same items). Each row has the share difference with its interval over chromosome draws (`blocks`:
    each item's chromosome; the chromosomes holding items of either set drawn, _stats.difference_columns)."""
    rows = []
    for target in shares[target_col].unique():
        hit = {s: items[(s, target)] for s in set_order}
        where = {s: blocks[(s, target)] for s in set_order}
        for i, a in enumerate(set_order):
            for b in set_order[i + 1:]:
                ka, kb = hit[a].index, hit[b].index
                if ka.isin(kb).all() and len(ka) < len(kb):
                    first, second, keep_a, keep_b = a, b, ka.isin(ka), ~kb.isin(ka)
                    comparison = f'{a} vs the rest of {b}'
                elif kb.isin(ka).all() and len(kb) < len(ka):
                    first, second, keep_a, keep_b = b, a, kb.isin(kb), ~ka.isin(kb)
                    comparison = f'{b} vs the rest of {a}'
                elif ka.isin(kb).any() and not ka.isin(kb).all():
                    first, second, keep_a, keep_b = a, b, ~ka.isin(kb), ~kb.isin(ka)
                    comparison = f'{a} vs {b}, each on the items it holds alone ({int(ka.isin(kb).sum())} shared left out)'
                else:
                    first, second, keep_a, keep_b = a, b, ka.isin(ka), kb.isin(kb)
                    comparison = f'{a} vs {b}'
                va, vb = hit[first].loc[keep_a], hit[second].loc[keep_b]
                ba, bb = where[first].loc[keep_a], where[second].loc[keep_b]
                spread = difference_columns('share_difference', ba.astype(str), va.to_numpy(), bb.astype(str),
                                            vb.to_numpy())
                a_in, a_out = int(va.sum()), int((~va).sum())
                b_in, b_out = int(vb.sum()), int((~vb).sum())
                if min(a_in + a_out, b_in + b_out) == 0:
                    odds, pv = np.nan, np.nan
                else:
                    odds, pv = fisher_exact([[a_in, a_out], [b_in, b_out]], alternative='two-sided')
                rows.append({target_col: target, 'set_a': first, 'set_b': second, 'comparison': comparison,
                             'a_overlapping': a_in, 'a_not': a_out, 'b_overlapping': b_in, 'b_not': b_out,
                             'share_a': a_in / (a_in + a_out) if a_in + a_out else np.nan,
                             'share_b': b_in / (b_in + b_out) if b_in + b_out else np.nan,
                             'odds_ratio': float(odds), 'p': float(pv), **spread})
    frame = pd.DataFrame(rows)
    if len(frame):
        p = frame.p.to_numpy(float)
        ok = np.isfinite(p)
        q = np.full(len(p), np.nan)
        if ok.any():
            order = np.argsort(p[ok])
            ranked = p[ok][order] * ok.sum() / np.arange(1, ok.sum() + 1)
            ranked = np.minimum.accumulate(ranked[::-1])[::-1]
            qq = np.empty(ok.sum())
            qq[order] = np.minimum(ranked, 1.0)
            q[ok] = qq
        frame['q'] = q
    return frame


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    flank = int(p['anchor_flank_bp'])
    if flank < 0:
        raise ValueError('anchor_flank_bp must be 0 or more')
    site_sets = job['inputs']['sites']
    if not isinstance(site_sets, dict) or not site_sets:
        raise ValueError('sites takes named files {set name: BED}')
    sites = {name: read_bed(path) for name, path in site_sets.items()}
    loops = {}
    for label, _, path in loop_inputs(job, 'loops'):
        loops[label] = read_calls(path).reset_index(drop=True)
    # Align before filtering so a second spelling cannot be hidden by the chromosome scope.
    names = set()
    for label, frame in sites.items():
        align_set(frame, ('chrom',), f'sites {label}', names)
    for label, frame in loops.items():
        align_set(frame, ('chrom1', 'chrom2'), f'loops {label}', names)
    # the chromosomes both inputs cover: a site where the loops were not called is not apart from them
    kept, joined = joined_chroms(job, {**{f'sites {k}': v.chrom for k, v in sites.items()},
                                       **{f'loops {k}': (v.chrom1, v.chrom2) for k, v in loops.items()}})
    # per counted set: its items left out (the row's chroms_left_out, printed beside the share)
    left_out = {**{('sites', k): joined_left_out(v.chrom, kept[f'sites {k}'], 'sites', job) for k, v in sites.items()},
                **{('loops', k): joined_left_out(v.chrom1, kept[f'loops {k}'], 'loops', job) for k, v in loops.items()}}
    sites = {k: v[kept[f'sites {k}']].reset_index(drop=True) for k, v in sites.items()}
    loops = {k: v[kept[f'loops {k}']].reset_index(drop=True) for k, v in loops.items()}
    direction = p['direction']
    share_rows, per_item, items, blocks = [], [], {}, {}
    notes = []
    if direction == 'sites_at_anchors':
        unions = {}
        for name, frame in loops.items():
            (c1, s1, e1), (c2, s2, e2) = anchors(frame, flank)
            unions[name] = Union(np.concatenate([c1, c2]), np.concatenate([s1, s2]), np.concatenate([e1, e2]))
        for sname, sframe in sites.items():
            key = key_of(sframe, ['chrom', 'start', 'end'])
            for lname, union in unions.items():
                hit = union.hits(sframe.chrom.to_numpy(str), sframe.start.to_numpy(), sframe.end.to_numpy())
                items[(sname, lname)] = pd.Series(hit, index=key.to_numpy())
                blocks[(sname, lname)] = pd.Series(sframe.chrom.to_numpy(str), index=key.to_numpy())
                share_rows.append(dict(site_set=sname, loop_set=lname, n_sites=len(sframe), n_at_anchor=int(hit.sum()),
                                       share=float(hit.mean()) if len(hit) else np.nan, n_loops=len(loops[lname]),
                                       counted_set=sname, n_counted=int(hit.sum()), n_items=len(sframe),
                                       chroms_left_out=left_out['sites', sname]))
                per_item.append(sframe.assign(site_set=sname, loop_set=lname, at_anchor=hit))
        shares = pd.DataFrame(share_rows)
        test = tests(shares, items, blocks, first(list(sites), p.get('against')), 'loop_set')
        per = pd.concat(per_item, ignore_index=True)[['site_set', 'loop_set', 'chrom', 'start', 'end', 'name', 'at_anchor']]
    elif direction == 'loops_at_sites':
        rule = p['loop_rule']
        if rule not in ('either', 'both'):
            raise ValueError(f"loop_rule is 'either' or 'both', got {rule!r}")
        for sname, sframe in sites.items():
            union = Union(sframe.chrom.to_numpy(str), sframe.start.to_numpy(), sframe.end.to_numpy())
            for lname, lframe in loops.items():
                (c1, s1, e1), (c2, s2, e2) = anchors(lframe, flank)
                hits = union.hits(np.concatenate([c1, c2]), np.concatenate([s1, s2]), np.concatenate([e1, e2]))
                h1, h2 = np.split(hits, 2)
                hit = (h1 | h2) if rule == 'either' else (h1 & h2)
                key = key_of(lframe, ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2'])
                items[(lname, sname)] = pd.Series(hit, index=key.to_numpy())
                blocks[(lname, sname)] = pd.Series(lframe.chrom1.to_numpy(str), index=key.to_numpy())
                share_rows.append(dict(loop_set=lname, site_set=sname, n_loops=len(lframe), n_overlapping=int(hit.sum()),
                                       n_either=int((h1 | h2).sum()), n_both=int((h1 & h2).sum()),
                                       share=float(hit.mean()) if len(hit) else np.nan, loop_rule=rule,
                                       counted_set=lname, n_counted=int(hit.sum()), n_items=len(lframe),
                                       chroms_left_out=left_out['loops', lname]))
                per_item.append(lframe[['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']].assign(
                    loop_set=lname, site_set=sname, anchor1_overlaps=h1, anchor2_overlaps=h2, overlapping=hit))
        shares = pd.DataFrame(share_rows)
        test = tests(shares, items, blocks, first(list(loops), p.get('against')), 'site_set')
        per = pd.concat(per_item, ignore_index=True)
    else:
        raise ValueError(f"direction is 'sites_at_anchors' or 'loops_at_sites', got {direction!r}")
    for r in test.itertuples():
        if 'the rest of' in r.comparison:
            notes.append(f'{r.comparison}: every item of {r.set_a} is also in {r.set_b}, so {r.set_a} is tested against '
                         f'the rest of {r.set_b} (a background that contains the class is not a comparison)')
    tables = {}
    for name, frame in [('shares', shares), ('tests', test), ('per_item', per)]:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    facts = dict(direction=direction, anchor_flank_bp=flank, site_sets={k: len(v) for k, v in sites.items()},
                 loop_sets={k: len(v) for k, v in loops.items()}, seconds=timer.seconds(),
                 **joined, tool='interval overlap of >= 1 bp as bedtools intersect -u / pairtobed; scipy.stats.fisher_exact two-sided')
    if p.get('against') is not None:
        count_loops = direction == 'loops_at_sites'
        facts['on_these_data'] = membership(loops if count_loops else sites, [p['against']], loops=count_loops)
    write_result(job, tables=tables, facts=facts, notes=sorted(set(notes)))


if __name__ == '__main__':
    main()
