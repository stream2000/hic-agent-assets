"""Checking verb: a loop list read from outside (an external loop set, or each sample's registered loop calls) is
looked at before anything is measured on it, and what is odd about it is said, not dropped.

Three checks, each on what the list itself carries:
- resolutions: the anchor widths the list holds. A list merging calls at several resolutions (Juicer HiCCUPS merged
  5/10/25 kb lists: Rao 2014, Durand 2016) is measured at one bin size from the anchor midpoints; when the lists
  hold the resolutions in different shares, a difference of loop count or length between samples can come from
  the mix (each resolution finds loops of its own typical length; the table gives each resolution's median length).
- long: loops longer than the measured range (max_distance; they are not measured), and loops longer than the
  search range of cooltools dots (max_loci_separation, 10 Mb by default): far beyond cohesin loops; such a
  call that recurs at the same coordinate in several samples, even of different cell lines, is first suspected to be a
  false point from the reference genome or the alignment.
- every sample: among the long loops of per-sample lists, the ones every sample's list holds (both ends within the
  match tolerance): a call present whatever the condition, and that long, is more likely a false point from the
  reference genome or the alignment than a loop.
Nothing is removed: the measures read the lists as before; the card puts these lines on the first screen."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import outputs, read_table, write_table
from .interval_relations import loop_anchor_widths, loop_match_options, loop_matching_reading, loop_pairs
from .overview_science import BEDPE

# cooltools 0.7.0 api/dotfinder.py dots(): max_loci_separation=10_000_000
CALLER_RANGE = 10_000_000
CHECKS = ['check', 'list', 'sample', 'condition', 'n_loops', 'n_flagged', 'detail', 'line']
FLAGGED = ['check', 'list', 'sample', 'chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2', 'span_bp', 'n_lists']


def kb(bp):
    return f'{bp / 1000:g} kb'


def mb(bp):
    return f'{bp / 1e6:.1f} Mb'


def where(r):
    return f"{r.chrom1}:{int(r.start1):,}-{int(r.end2):,}"


def lists_of(inputs):
    out = []
    for obj in inputs['sets']:
        frame = read_table(obj.path)[0][BEDPE].copy()
        frame[['chrom1', 'chrom2']] = frame[['chrom1', 'chrom2']].astype(str)
        frame = frame.loc[frame.chrom1.eq(frame.chrom2)].reset_index(drop=True)
        frame = frame.astype({c: 'int64' for c in BEDPE if c.startswith(('start', 'end'))})
        frame['span_bp'] = (frame.start2 + frame.end2 - frame.start1 - frame.end1) / 2
        frame['width'] = frame.end1 - frame.start1
        # a list of no sample, name or set is named by the hash of its file, never by its object id
        name = (obj.facts.get('sample') or obj.facts.get('name') or obj.facts.get('set')
                or hashlib.sha256(Path(obj.path).read_bytes()).hexdigest()[:12])
        out.append(dict(name=str(name), sample=obj.facts.get('sample') or '', condition=obj.facts.get('condition') or '',
                        frame=frame))
    return out


def joined(words):
    return words[0] if len(words) == 1 else ', '.join(words[:-1]) + ' and ' + words[-1]


def run(ctx, inputs, params):
    """One row per list and check (detail, no sentence), and one row per check over all lists carrying the sentence
    the first screen prints (line): the card says each kind of finding once, the table keeps every list's."""
    lists = lists_of(inputs)
    limit = params['max_distance']
    longest = limit if limit is not None else CALLER_RANGE
    rows, flagged = [], []
    # resolutions: the anchor widths of each list, each width's share and median length
    mixes = {}
    for l in lists:
        f = l['frame']
        counts = f.width.value_counts().sort_index()
        mixes[l['name']] = (counts / counts.sum()) if len(f) else counts
        if len(counts) > 1:
            parts = ', '.join(f"{kb(w)} {n} (median length {mb(f.span_bp[f.width == w].median())})" for w, n in counts.items())
            rows.append(dict(check='resolutions', list=l['name'], sample=l['sample'], condition=l['condition'],
                             n_loops=len(f), n_flagged=int(len(counts)), detail=parts, line=''))
    mixed = [r for r in rows if r['check'] == 'resolutions']
    if mixed:
        every = pd.concat([l['frame'] for l in lists])
        widths = sorted(every.width.unique())
        text = (f"{len(mixed)} of {len(lists)} lists merge calls with anchors of {joined([kb(w) for w in widths])} "
                f"(median lengths {joined([mb(every.span_bp[every.width == w].median()) for w in widths])}, all lists "
                f"together), measured here at {kb(params['bin_size'])} from the anchor midpoints")
        spread = {w: {n: float(m.get(w, 0.0)) for n, m in mixes.items()} for w in widths}
        span = {w: max(v.values()) - min(v.values()) for w, v in spread.items()}
        w = max(span, key=span.get)
        # library choice [A708]
        if len(lists) > 1 and span[w] > 0:
            # said when the lists differ in their mix, read off the shares (no threshold)
            lo, hi = min(spread[w], key=spread[w].get), max(spread[w], key=spread[w].get)
            text += (f"; the shares differ between the lists ({kb(w)} calls: {lo} {spread[w][lo]:.0%} to {hi} "
                     f"{spread[w][hi]:.0%}), so a difference of loop count or length between samples can come from "
                     "the mix, each resolution finding loops of its own typical length")
        rows.append(dict(check='resolutions', list='', sample='', condition='', n_loops=len(every),
                         n_flagged=len(mixed), detail='; '.join(r['list'] + ': ' + r['detail'] for r in mixed),
                         line='Resolutions: ' + text + '.'))
    # long loops
    out_lists = []
    for l in lists:
        f = l['frame']
        out = f.loc[f.span_bp > longest]
        if len(out):
            top = out.loc[out.span_bp.idxmax()]
            far = int((out.span_bp > CALLER_RANGE).sum())
            out_lists.append((l, out, far))
            rows.append(dict(check='long', list=l['name'], sample=l['sample'], condition=l['condition'], n_loops=len(f),
                             n_flagged=len(out), detail=f"longest {mb(top.span_bp)} at {where(top)}; {far} above {mb(CALLER_RANGE)}",
                             line=''))
            flagged += [dict(check='long', list=l['name'], sample=l['sample'], **{c: r[c] for c in BEDPE},
                             span_bp=r.span_bp, n_lists=1) for _, r in out.iterrows()]
    if out_lists:
        n = [len(o) for _, o, _ in out_lists]
        far = sum(x for _, _, x in out_lists)
        top = max((o.loc[o.span_bp.idxmax()] for _, o, _ in out_lists), key=lambda r: r.span_bp)
        text = (f"Long loops: {sum(n)} listed loops in {len(out_lists)} of {len(lists)} lists "
                f"({min(n)}-{max(n)} per list) exceed "
                f"{'the measured range' if limit is not None else 'the caller search range'} ({mb(longest)}). "
                f"The longest is {mb(top.span_bp)} at {where(top)}")
        if far:
            text += (f"; {far} are longer than the {mb(CALLER_RANGE)} cooltools dots searches, far beyond cohesin loops: "
                     "such a call, above all one that recurs at the same coordinate in several samples or cell lines, "
                     "is first suspected to be a false point from the reference genome or the alignment")
        rows.append(dict(check='long', list='', sample='', condition='', n_loops=sum(len(l['frame']) for l in lists),
                         n_flagged=sum(n), detail=f"{far} above {mb(CALLER_RANGE)}", line=text + '.'))
    # the same long loop in every per-sample list
    per_sample = [l for l in lists if l['sample']]
    matching = {}
    if len(per_sample) > 1:
        match = loop_match_options(params)
        first = per_sample[0]['frame']
        candidates = first.loc[first.span_bp > longest].reset_index(drop=True)
        if len(candidates):
            matching = {'Loop matching': loop_matching_reading(loop_anchor_widths(l['frame'] for l in per_sample), **match)}
            found = np.zeros(len(candidates), dtype=int)
            for l in per_sample:
                pairs = loop_pairs(candidates, l['frame'], **match)
                found += np.isin(np.arange(len(candidates)), pairs['i']).astype(int)
            shared = candidates.loc[found == len(per_sample)]
            for _, r in shared.iterrows():
                rows.append(dict(check='every_sample', list='', sample='', condition='', n_loops=len(per_sample),
                                 n_flagged=len(per_sample), detail=f"{where(r)} ({mb(r.span_bp)})",
                                 line=f"Same loop everywhere: the {mb(r.span_bp)} loop at {where(r)} is in every sample's list "
                                      f"({len(per_sample)} of {len(per_sample)}): a call present whatever the "
                                      "condition, and this long, is first suspected to be a false point from "
                                      "the reference genome or the alignment, not a loop."))
                flagged.append(dict(check='every_sample', list='', sample='', **{c: r[c] for c in BEDPE},
                                    span_bp=r.span_bp, n_lists=len(per_sample)))
    checks = pd.DataFrame(rows, columns=CHECKS)
    marked = pd.DataFrame(flagged, columns=FLAGGED)
    facts = dict(quantity='what is odd about the loop lists read from outside', lists=[l['name'] for l in lists],
                 measured_range_bp=longest, caller_range_bp=CALLER_RANGE)
    (ctx.staging / 'result/loop_list_check').mkdir(parents=True, exist_ok=True)
    files = {'checks': write_table(ctx, 'result/loop_list_check/checks.parquet', checks, facts, tsv=True),
             'flagged': write_table(ctx, 'result/loop_list_check/flagged.parquet', marked, facts, tsv=True)}
    return outputs(files, facts={k: facts for k in files},
                   stats={'n_lists': len(lists), 'n_findings': len(checks), **({'settings': matching} if matching else {})})
