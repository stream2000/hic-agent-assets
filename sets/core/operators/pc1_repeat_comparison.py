"""Coordinate-aligned Pearson r and A/B switching, with explicit zero policy."""
from itertools import combinations

import numpy as np
import pandas as pd

from ._common import COORDS, align_chromosomes, output, read_table, require_bin_matches, write_json, write_table
from ._limits import DataUnavailable


def withheld_regions(facts, chroms):
    """{region: reason} of the track's e1_withheld (eigs_cis, e1_on_mismatch=withhold) on the given chromosomes."""
    chrom_of = {str(r[3]): str(r[0]) for r in (facts or {}).get('regions', {}).get('regions', []) if len(r) > 3}
    return {name: v.get('reason', '') for name, v in ((facts or {}).get('e1_withheld') or {}).items()
            if chrom_of.get(str(name), str(name)) in chroms}


def too_few_text(frame, a, b, who):
    """Why a pair has fewer than 3 jointly finite E1 bins: per sample its finite bins on the compared chromosomes and
    the regions where E1 was withheld, with the ways to keep or replace E1 there."""
    chroms = list(dict.fromkeys(frame.chrom.astype(str)))
    text = (f"PC1 pair {who[0][0]} / {who[1][0]} on {', '.join(chroms[:8])}{' …' if len(chroms) > 8 else ''} cannot be "
            f"compared: {int((np.isfinite(frame.E1_a) & np.isfinite(frame.E1_b)).sum())} bins have a finite E1 in both "
            "(need at least 3)")
    parts, any_withheld = [], False
    for (sample, facts), track in zip(who, (a, b)):
        finite = int(np.isfinite(track.loc[track.chrom.astype(str).isin(chroms), 'E1']).sum())
        withheld = withheld_regions(facts, chroms)
        any_withheld = any_withheld or bool(withheld)
        parts.append(f"{sample}: {finite} finite E1 bins" + (
            '; E1 withheld on ' + '; '.join(f'{name} ({reason})' for name, reason in withheld.items()) if withheld else ''))
    return (text + ': ' + '. '.join(parts)
            + ('. To keep E1 where it was withheld pass accept=["pc1_orientation"], take the eigenvector most correlated '
               'with the orientation track with compartment_axis="gc", or compare more chromosomes (chroms)'
               if any_withheld else '. Compare more chromosomes (chroms) or check the tracks of these samples'))


def compare(a, b, zero='A', who=None):
    """who: ((sample, facts), (sample, facts)) of a and b, which a refusal names; without it the refusal is generic."""
    lengths_a, lengths_b = (dict((facts.get('reference') or {}).get('chroms') or ()) for _, facts in who) \
        if who else ({}, {})
    right = align_chromosomes(a, b[COORDS + ['E1']], lengths_a, lengths_b)
    frame = a[COORDS + ['E1']].assign(chrom=a.chrom.astype(str)).merge(
        right, on=COORDS, suffixes=('_a', '_b'), validate='one_to_one')
    try:
        require_bin_matches(a, b, len(frame), 'PC1 track' if who is None else f'PC1 track of {who[1][0]}')
    except ValueError as error:
        if who:
            raise DataUnavailable(str(error)) from None
        raise
    valid = np.isfinite(frame.E1_a) & np.isfinite(frame.E1_b)
    if zero == 'exclude':
        valid &= frame.E1_a.ne(0) & frame.E1_b.ne(0)
    elif zero not in ('A', 'B'):
        raise ValueError('zero must be A, B or exclude')
    if valid.sum() < 3:
        if who:
            # a limit of the data (E1 withheld or missing on every compared bin of a sample), said in full and not a fault
            raise DataUnavailable(too_few_text(frame, a, right, who))
        raise ValueError('Insufficient common PC1 bins (need at least 3)')
    x, y = frame.loc[valid, 'E1_a'].to_numpy(), frame.loc[valid, 'E1_b'].to_numpy()
    labels = (lambda v: v >= 0) if zero == 'A' else (lambda v: v > 0)
    r = float(np.corrcoef(x, y)[0, 1])
    if not np.isfinite(r):
        raise ValueError('Pearson r is undefined on constant PC1 tracks')
    return dict(r=r, label_difference=float(np.mean(labels(x) != labels(y))), n_valid=int(valid.sum()))


def run(ctx, inputs, params):
    tracks = {obj.facts['sample']: read_table(obj.path)[0] for obj in inputs['tracks']}
    facts_of = {obj.facts['sample']: obj.facts for obj in inputs['tracks']}
    if params['chroms']:
        tracks = {s: t.loc[t.chrom.isin(params['chroms'])] for s, t in tracks.items()}
    membership = {s: g for g, members in params['groups'].items() for s in members}
    rows = []
    for a, b in combinations(tracks, 2):
        replicate = a in membership and b in membership and membership[a] == membership[b]
        rows.append(dict(sample_a=a, sample_b=b, replicate=replicate,
                         **compare(tracks[a], tracks[b], params['zero'], ((a, facts_of[a]), (b, facts_of[b])))))
    frame = pd.DataFrame(rows)
    repeats = frame.loc[frame.replicate]
    limits = dict(min_r=float(repeats.r.min()), max_label_difference=float(repeats.label_difference.max())) if len(repeats) else None
    frame['within_replicate_limits'] = pd.Series(pd.NA, index=frame.index, dtype='boolean')
    if limits:
        select = ~frame.replicate
        frame.loc[select, 'within_replicate_limits'] = (frame.loc[select, 'r'] >= limits['min_r']) & (frame.loc[select, 'label_difference'] <= limits['max_label_difference'])
    facts = dict(replicate_limits=limits, zero=params['zero'], groups=params['groups'],
                 sources={obj.facts['sample']: obj.object_id for obj in inputs['tracks']},
                 missing_policy='exact shared coordinates; jointly finite PC1',
                 baseline_status='available' if limits else 'no_replicate_pairs')
    write_json(ctx, 'summary.json', facts)
    return output('comparison', write_table(ctx, 'pc1_comparison.parquet', frame, facts, tsv=True), facts=facts)
