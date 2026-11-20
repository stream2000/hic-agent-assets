"""First-screen warning for the "does this position carry a peak" measures: an empty or one-sided group is said with
its reason clues, never delivered as a quiet empty table.

Why (Rao mini 2026-11-16, six engine answers): every loop landed in "no peak at either end" and the card said
nothing; the agents found the reason by hand (peak flank 0, two unrelated peak sets read as replicates). What the
reader needs on the first screen is the peak count, how many survived the combining rule, the extension actually
used, how many anchors carry a peak and which of the given peak sets was read.

Registry (measures/*.yaml) `peak_support: {kind, table, ...}`:
  split   split_by_flags/support.tsv: one row per group (both / one / none), constants repeated on each row.
  rates   pair_status_rates/rates.tsv: per sample pair and flagged (both / any), fractions of retained and lost loops.
  overlap overlap_intervals/summary.tsv: per sample and right set, n_left and frac_with_relation.
  annotation  any table with a right_condition column (the boundary side: group_rates/rates.tsv): which peak sets are read as
          the control's (operators/right_choice.py, the judgement the splits and cards.py's reference filter share).
cards.py calls lines(m, items, root, reference, sample_conditions) and puts the result under the numbers on both layers, like the other Warning lines.
"""
import csv
import importlib.util
import math
from pathlib import Path

# a share of exactly 0 or 1 is the extreme; no threshold between them (there is no basis for one)


def _rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def _num(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def _int(value):
    x = _num(value)
    return None if x is None else int(x)


def _bp(value):
    x = _int(value)
    return None if x is None else f'{x:,} bp'


def _clues(row):
    """The reason clues of one row: peaks given / kept by the combining rule / extension / anchors with a peak."""
    out = []
    if row.get('right_condition_note'):
        out.append(row['right_condition_note'])
    n_in, n = _int(row.get('n_right_input')), _int(row.get('n_right'))
    name = row.get('right_definition') or ''
    if n is not None:
        peaks = f"{n} peak{'s' if n != 1 else ''}" + (f' of {n_in} given' if n_in is not None and n_in != n else '')
        out.append(f"the peak set read{f' ({name})' if name else ''} has {peaks}"
                   + (' after the replicate rule' if n_in is not None and n_in != n else ''))
    if _int(row.get('flank_bp')) is not None:
        out.append(f"each anchor was extended by {_bp(row['flank_bp'])} on each side")
    n_a, k_a = _int(row.get('n_anchors')), _int(row.get('n_anchors_with_peak'))
    if n_a:
        out.append(f'{k_a} of {n_a} anchors have a peak ({k_a / n_a:.0%})')
    return out


def _unused(row):
    others = [d for d in (row.get('definitions_not_used') or '').split('; ') if d]
    if not others:
        return None
    return (f"the peak sets given were not all read: this reads {row.get('right_definition') or 'the first'}, not "
            f"{', '.join(others)} (one peak set per split; give peak_sets with only the one you want, or right_definition)")


def _split(spec, rows, root):
    """One line always (what the split rests on: group sizes, the peak set read, its peaks, the extension, the anchors with a
    peak), a Warning in front of it when a group is empty or holds every position, and a line for the peak sets given but not read."""
    unit = spec.get('unit', 'positions')
    one = unit[:-1] if unit.endswith('s') else unit
    names = spec.get('names', {})
    out, sizes, clues = [], [], None
    for key in dict.fromkeys(r['analysis'] for r in rows):
        part = [r for r in rows if r['analysis'] == key]
        clues = clues or part[0]
        total = sum(_int(r['n_positions']) or 0 for r in part)
        for r in part:
            n, share = _int(r['n_positions']), _num(r['fraction'])
            label = names.get(r['group'], r['group'])
            sizes.append(f'{label} {n}')
            if n == 0:
                out.append(f'{label}: no {unit} ({n} of {total})')
            elif share is not None and share >= 1:
                out.append(f'{label}: every {one} ({n} of {total})')
        sizes.append(f'of {total}')
    line = f"{'Warning: ' + '; '.join(out) + ': a group with none or all of the ' + unit + ' has no contrast to read. ' if out else ''}" \
           f"Peak split rests on: {unit} per group {', '.join(sizes[:-1])} {sizes[-1]}; " + '; '.join(_clues(clues))
    # (a Warning leads only when a group is extreme; the same clues follow either way)
    lines = [line + '.']
    return lines + ([f'Note: {_unused(clues)}'] if _unused(clues) else [])


def _rates(spec, rows, root):
    both = [r for r in rows if r.get('flagged') == 'both'] or rows
    if not both:
        return []
    fracs = [_num(r.get('frac_retained')) for r in both] + [_num(r.get('frac_lost')) for r in both]
    fracs = [f for f in fracs if f is not None]
    out = []
    if fracs and all(f == 0 for f in fracs):
        out.append('no loop of the retained or the lost group has a peak at both ends')
    elif fracs and all(f >= 1 for f in fracs):
        out.append('every loop of the retained and the lost group has a peak at both ends')
    lines = []
    if out:
        lines.append('Warning: ' + '; '.join(out) + ': the retained-minus-lost difference is 0 by construction. Reason clues: '
                     + '; '.join(_clues(both[0])) + '.')
    return lines + ([f'Warning: {_unused(both[0])}'] if _unused(both[0]) else [])


def _overlap(spec, rows, root):
    rows = [r for r in rows if _int(r.get('n_left'))]
    if not rows:
        return []
    shares = [_num(r.get('frac_with_relation')) for r in rows]
    shares = [s for s in shares if s is not None]
    if not shares or not (all(s == 0 for s in shares) or all(s >= 1 for s in shares)):
        return []
    word = 'no anchor of any sample overlaps a peak' if shares[0] == 0 else 'every anchor of every sample overlaps a peak'
    row = rows[0]
    return ['Warning: ' + word + '. Reason clues: ' + '; '.join(_clues(row)) + '.']


def _choice():
    spec = importlib.util.spec_from_file_location('layered_right_choice_for_peak_support',
                                                  Path(__file__).resolve().parents[1] / 'operators' / 'right_choice.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _annotation(spec, rows, root, reference=None, sample_conditions=()):
    """Which peak sets the control's-peaks lines (rows whose right_condition is the control condition) read, said on the
    first screen: sets that declare no sample condition are read for every condition (a Note); no set declaring the
    control condition while some declare another condition of the samples is a Warning (those lines have no rows)."""
    if reference is None or not rows or 'right_condition' not in rows[0]:
        return []
    have = list(dict.fromkeys(r['right_condition'] or '' for r in rows))
    samples = {str(r[c]) for r in rows for c in ('condition', 'condition_a', 'condition_b') if r.get(c)} | set(map(str, sample_conditions))
    if reference in have:
        return []
    names = ', '.join(map(repr, have))
    if _choice().as_annotation(have, reference, samples | {str(reference)}):
        return [f"Note: the peak sets read declare {names}, which is no condition of these samples ({reference} is the control): "
                f"they are read as annotations that hold for every condition, so the lines on the peaks of the control "
                f"condition use all of them."]
    return [f"Warning: no peak set declares the control condition {reference!r} (the peak sets declare {names}): the lines "
            "that read the control's peaks have no rows; give peaks of the control condition, or peak sets that declare no "
            "sample condition."]


KINDS = {'split': _split, 'rates': _rates, 'overlap': _overlap, 'annotation': _annotation}


def lines(m, items, root, reference=None, sample_conditions=()):
    """The warning lines of one measure card, or [] (no registry `peak_support`, the table not delivered, nothing extreme)."""
    spec = m.get('peak_support')
    if not spec:
        return []
    item = next((i for i in items if i['table'].endswith(spec['table'])), None)
    if not item or not (Path(root) / item['path']).is_file():
        return []
    rows = _rows(Path(root) / item['path'])
    if spec.get('where'):
        rows = [r for r in rows if all(r.get(k) == v for k, v in spec['where'].items())]
    if not rows:
        return []
    return KINDS[spec['kind']](spec, rows, root, reference, sample_conditions) if spec['kind'] == 'annotation' \
        else KINDS[spec['kind']](spec, rows, root)
