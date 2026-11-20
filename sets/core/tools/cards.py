"""Verdict cards: the first layer of a run's answer for this set, one card per delivered measure, generated from the
measure registry (measures/*.yaml) and the run's delivered tables. Nothing on a card is written by hand: the verdict
words map the verdict columns, the numbers are the verdict table's own cells, the limits are the registry's limits
whose condition this run meets, the table list is the receipt's.

The engine calls cards(receipt, query, conditions, root) when assetset.yaml names this file (`cards:`); root is the
directory the receipt's delivered paths are relative to. Tables, the full limits, parameters and per-file notes stay
behind detail(): section="table" (path=…), "limits", "methodology", "deliverables".

Every card's head says which depth branches the measure's own delivered rows carry (_depth: full depth + same depth
(N seeds), full depth only, ...; from the tables, never from the registry alone). A measure's own numbers (registry card_value, one
spec or a list: each condition's or sample's value; _value_lines) follow its verdict or readings, and its limits marked
`card: true` stand on the card.

A card, for a measure judged by a table (verdict by pair_contrast or a combined verdict, render.combined): one line per condition and
analysis (window, tolerance, distance band…) on the measure's main branch (same depth when the registry makes it the
main reading and it ran; else full depth), from the verdict table's rows of the measure (the delivered item's `where`, else analysis = the verdict's
result_key; a line names the analysis when the rows carry several):
- pair_contrast: the verdict; the cross-condition values and the within-condition ranges (across_min–across_max,
  within_reference_min–max, within_condition_min–max; on the same-depth branch the lowest min and highest max over
  the seeds' rows, the merged row's cells being empty); the margin; the number of seeds and the margin span over them
  (margin–margin_max) and whether they agree; the other branch's verdict;
- a combined verdict: the class (its glossary words); each of its two verdicts with its margin; whether the seeds' rows give the same class;
  the other branch's class.
A measure judged per log distance bin (registry `runs`, decay_ratio) keeps one line per bin on the full card; its first
screen joins adjacent bins with the same verdict and direction into distance ranges (_runs: more / fewer contacts than
the control, within replicate variation).
Then the registry limits whose `when` this run meets (a parameter value, or `replicates`: some condition of the run
has that many replicates; limits with no condition stay behind section="limits"), and a note when analyses, branches
or seeds disagree or same depth did not run. A measure judged by a written rule gets its machine verdict when the
registry makes the rule a column (verdict.reading; _reading_lines: per line clear / not clear and the counts, or the reading
in words), else one line saying the rule is to be read off the tables; a measure
not judged (a reference object, a description) gets one line saying so, then its core numbers when the registry
gives `card_value` (which delivered table, rows and column; _value_lines). A measure with signed numbers (registry
`sign`) gets one line "Direction: positive = …" under them. The tables of all measures are listed once, at the end."""
import csv
import functools
import json
import importlib.util
import math
import re
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent


@functools.lru_cache(maxsize=None)
def _render():
    spec = importlib.util.spec_from_file_location('layered_render_for_cards', HERE / 'render.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COMBINED = _render().combined_verdicts()   # {operator: glossary entry verdict.<operator>} (render.combined)
JUDGED_BY = ('pair_contrast', *COMBINED)   # verdicts read against the control replicates (render.judged)

# verdict words of a table written before the strength rule (no strength column), and of the other branch's verdict
# every replicate-variation judgment with a single sample on a side it needs (replicate_noise.NO_REPLICATES): the
# numbers stand, the variation is not estimated -- one wording on every card
NO_REPLICATES = {'no_replicates': 'weak evidence, no replicates: the variation between replicates cannot be seen'}
# per-position classes a card line counts without naming them (replicate_noise.classify); a class the registry does
# not name and this table does not explain gets OTHER_CLASS, so the parts of a count line always add up to its total
UNNAMED_CLASSES = {'no_noise_bound': 'not classed (no noise bound)', 'not_evaluable': 'not evaluable',
                   '': 'no class given'}
OTHER_CLASS = '{v} (a class this card does not name; see the table)'
# a value the table leaves empty (NaN) is never printed as a number, least of all 0: the card says it cannot be
# estimated and why, from the row's own reason (a not_evaluable column) when the table gives one
MISSING = 'cannot be estimated'
HALVES_BEYOND_WORDS = 'weak evidence: beyond split-half noise only (counting noise, not replicate variation)'
HALVES_WITHIN_WORDS = 'within split-half noise (no difference beyond counting noise)'
NO_BOUND = 'no replicates, so the noise cannot be estimated and positions are not classed'   # replicate_noise
PAIR = {'beyond_replicate_variation': 'beyond replicate variation', 'within_replicate_variation': 'within replicate variation',
        'beyond_split_half_noise': HALVES_BEYOND_WORDS, 'within_split_half_noise': HALVES_WITHIN_WORDS,
        'uncertain': 'not clear (the depth seeds disagree)', 'not_evaluable': 'not evaluable', **NO_REPLICATES}
BEYOND, WITHIN = 'beyond_replicate_variation', 'within_replicate_variation'
# the same rule on the split halves alone (pair_contrast: no real replicate pair in the threshold): what was exceeded is
# counting noise, so the line never says replicate variation or clear, and the grade is at most weak evidence
BEYOND_HALVES, WITHIN_HALVES = 'beyond_split_half_noise', 'within_split_half_noise'
BEYONDS, WITHINS = (BEYOND, BEYOND_HALVES), (WITHIN, WITHIN_HALVES)
# how clear a replicate-variation verdict is (pair_contrast `strength`, the rule in measures/replicate_rule.yaml):
# the card says it in these words so that the reader copies them instead of reading the margin
# a combined verdict's classes in the card's words (its glossary entry), and the statuses every such verdict shares
CLASS_EN = {**{k: w for e in COMBINED.values() for k, w in e['classes'].items()},
               'uncertain': 'not clear (the depth seeds disagree)', 'not_evaluable': 'not evaluable', **NO_REPLICATES}
SHAPE = {'monotonic': 'monotonic', 'plateau': 'plateau', 'non_monotonic': 'non-monotonic', 'no_change': 'no change',
         'not_evaluable': 'not evaluable'}
REPEAT = 200   # a limit longer than this, already stated in full on an earlier card, is named on later cards, not repeated
SEEDS = 3   # same-depth seeds the rule asks for whenever same depth runs (measures/same_depth.yaml default)
FEW = 30   # fewer features than this per sample: the n >= 30 convention for a normal approximation of a mean
LABELS = {'window_bp': 'window ', 'tolerance_bp': 'tolerance ', 'flank_bp': 'flank ', 'annotation_resolution_bp': 'at '}
LEGEND = ('Verdict: beyond replicate variation when every cross-condition pair (across) is further apart than every replicate '
          'pair (within control, within treated); how clear (clear change / marginal / no clear change / not clear / '
          'depth branches disagree / not evaluable) compares the margin (positive = beyond) with the spread of the replicate pairs (the '
          "largest minus the smallest replicate pair: how much they disagree with each other, not how close the replicates are; "
          "column noise of pair_contrast/contrast.tsv; measures/replicate_rule.yaml); both are on the scale the card's Scale line names, which is not the scale of "
          'the listed numbers when it is a log ratio. Within replicate variation means only that the strict gate above was not passed: '
          'it does not say the quantity did not change (a line whose cross pairs average more than the replicate pairs, or whose paired '
          'changes all point one way, says so). A condition mean is the mean of its samples; the lowest and highest beside it are single samples, '
          'never the condition\'s number. ' + ''.join(e['legend'] + ' ' for e in COMBINED.values()) + 'On a same-depth line the ranges are over '
          'all seeds; with one seed a clear change is said to rest on one depth draw. Depth branches disagree: full depth '
          'and same depth both ran and give opposite verdicts. Unavailable: the data could not give that branch at all '
          '(e.g. a same-depth draw too shallow to balance), said at the top of the page. Weak evidence: a condition has a '
          'single sample, the verdict is judged against the other side\'s replicate pairs and its own replicate variation is not '
          'seen. Beyond / within split-half noise: no side has replicates, the ruler is the difference between two random '
          'halves of a sample\'s reads (counting noise only, usually far below replicate variation), so the verdict is weak '
          'evidence at most, never a clear change (HiCRep, Yang et al. 2017; Yardimci et al. 2019). No replicates: no side the judgment needs has two samples (the numbers are given, nothing to judge them against).')


def counted(n, word):
    """'1 seed', '2 seeds'."""
    return f'{n} {word}' if n == 1 else f'{n} {word}s'


def _science():
    """tools/science.py: the science-question readings (per-chromosome consistency)."""
    spec = importlib.util.spec_from_file_location('layered_science_for_cards', HERE / 'science.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _peak_support():
    """tools/peak_support.py: the first-screen warning of an empty or one-sided peak split (registry `peak_support`)."""
    spec = importlib.util.spec_from_file_location('layered_peak_support_for_cards', HERE / 'peak_support.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _right_choice():
    """operators/right_choice.py: which peak sets count as the control's (the judgement the splits use, shared)."""
    spec = importlib.util.spec_from_file_location('layered_right_choice_for_cards', HERE.parent / 'operators' / 'right_choice.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sample_conditions(rows, params, reference):
    """The conditions of the run's samples: the tables' own condition columns, the run's conditions and its reference."""
    out = {str(r[c]) for r in rows for c in ('condition', 'condition_a', 'condition_b') if r.get(c)}
    for key in ('conditions', 'condition_order'):
        value = (params or {}).get(key)
        out |= {str(c) for c in (value if isinstance(value, (list, tuple)) else [value] if value else [])}
    return out | {str(reference)}


def _by_reference(rows, roles, reference, params):
    """The rows a registry `reference` ({column: same | other}) keeps: same = the run's reference condition. The column
    right_condition is the condition a peak set declares: when no set declares the reference condition nor any condition of
    the samples (an external annotation list), the sets are read for every condition and the filter keeps them all, as the
    splits read them (operators/right_choice.py), not an empty table the card says nothing about."""
    roles = dict(roles)
    if roles.get('right_condition') == 'same' and rows:
        have = {r.get('right_condition') or '' for r in rows}
        if _right_choice().as_annotation(have, reference, _sample_conditions(rows, params, reference)):
            del roles['right_condition']
    return [r for r in rows if all((r.get(c) == reference) == (role == 'same') for c, role in roles.items())]


def _resolution_mix():
    """tools/resolution_mix.py: the resolution mix of each sample's loop calls (registry `resolution_mix`)."""
    spec = importlib.util.spec_from_file_location('layered_resolution_mix_for_cards', HERE / 'resolution_mix.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def _empty(value):
    return value is None or value == '' or value.lower() == 'nan'


def _missing(rows, column=None):
    """'cannot be estimated (<why>)' for rows whose value is empty: the reasons the rows give (not_evaluable), else
    that the table gives no value (and which column)."""
    reasons = list(dict.fromkeys(re.sub(rf'{MISSING}:\s*', '', r['not_evaluable'])
                                 for r in rows if not _empty(r.get('not_evaluable'))))
    why = '; '.join(reasons) or (f'{column} is empty in the table' if column else 'the table gives no value')
    return f'{MISSING} ({why})'


def num(value):
    """A table cell as printed on a card: 3 significant digits, as the cell rounds."""
    if _empty(value):
        return '—'
    x = float(value)
    if not math.isfinite(x):
        return str(value)
    if re.fullmatch(r'-?\d+', str(value).strip()):   # an integer cell (a count) as written: 0, 1379, not 0.0, 1.38e+03
        return str(int(value))
    if x == 0:
        return str(x)
    return f'{x:.3g}'


def span(lo, hi):
    a, b = num(lo), num(hi)
    return a if a == b else f'{a}–{b}'


def bp(value):
    if '/' in str(value):   # several sizes (a call merged over 5000/10000/25000)
        return '/'.join(bp(v) for v in str(value).split('/'))
    n = int(float(value))
    return f'{n / 1e6:g}Mb' if n % 1_000_000 == 0 else f'{n / 1e3:g}kb' if n % 1000 == 0 else f'{n}bp'


def ident(row):
    """The analysis a row belongs to, as printed: window 200kb, tolerance 20kb, distance band 100kb–1Mb."""
    parts = [f'{label}{bp(row[k])}' for k, label in LABELS.items() if k in row and not _empty(row[k])]
    if not _empty(row.get('low_bp')) or not _empty(row.get('high_bp')):
        # a band with no upper end has high_bp -1 (distance_bands): distance >= low
        open_end = not _empty(row.get('high_bp')) and float(row['high_bp']) < 0
        parts.append(f"distance ≥{bp(row['low_bp'])}" if open_end else f"distance {bp(row['low_bp'])}–{bp(row['high_bp'])}")
    elif row.get('range_label'):
        parts.append(row['range_label'])   # a row with no band, named by its measure (verdict unbanded_label)
    return ' '.join(parts)


def _same(a, b):
    return a.get('analysis') == b.get('analysis') and a['condition'] == b['condition'] and ident(a) == ident(b)


def _who(r, several):
    """How a line names its row: the condition, the analysis label when the measure's rows carry several (e.g.
    loop_strength and loop_strength_union), the window, tolerance or distance band."""
    return ' '.join(x for x in (r['condition'], r['analysis'] if several else '', ident(r)) if x)


def _picked(rows, where, key):
    """The verdict table's rows of a measure: the delivered item's `where` (as the registry's delivers give it),
    else analysis == the verdict's result_key."""
    return [r for r in rows if _matches(r, where or {'analysis': key})]


def _combined(rows, branch):
    """The rows a branch is judged on: depth -> the merged row over seeds (depth_seed empty), or the one seed's row
    when only one seed ran; main -> its rows."""
    mine = [r for r in rows if r.get('branch') == branch]
    if branch != 'depth':
        return mine
    merged = [r for r in mine if _empty(r.get('depth_seed'))]
    return merged or mine


def _seeds(rows, r):
    return [s for s in rows if s.get('branch') == 'depth' and not _empty(s.get('depth_seed')) and _same(s, r)]


ONE_DRAW = ('clear change on one depth draw (the draw-to-draw variation is not measured; '
            'the default depth_seeds=[0, 1, 2] measures it)')


def _one_draw(rows, r):
    """The same-depth verdict rests on one subsampling seed (no n_seeds above 1, at most one seed row)."""
    n = r.get('n_seeds')
    return (_empty(n) or float(n) <= 1) and len(_seeds(rows, r)) <= 1


def _lo_hi(src, a, b):
    los = [str(x[a]) for x in src if not _empty(x.get(a))]      # the cells as written, so num() sees a count as one
    his = [str(x[b]) for x in src if not _empty(x.get(b))]
    return span(min(los, key=float) if los else '', max(his, key=float) if his else '')


def _lo_hi_bp(src, column):
    """The range of a size column as sizes: 20000 -> 20kb, 20kb–100kb (registry card_value `bp`; a float cell such as
    20000.0 next to an empty one would otherwise print 2e+04)."""
    cells = [str(x[column]) for x in src if not _empty(x.get(column))]
    lo, hi = (bp(min(cells, key=float)), bp(max(cells, key=float))) if cells else ('', '')
    return lo if lo == hi else f'{lo}–{hi}'


def _graded(r):
    """Whether a verdict row carries the strength rule (tables written before it do not)."""
    return 'strength' in r and not _empty(r.get('strength'))


def _tier(r):
    """A pair_contrast row's verdict in the card's words: clear change / marginal / no clear change / not clear /
    not evaluable, from its verdict and strength (pair_contrast)."""
    said = _tier_words(r)
    # a side with a single sample (pair_contrast `evidence`): the verdict stands on the other side's replicates
    if r['verdict'] not in (*NO_REPLICATES, BEYOND_HALVES, WITHIN_HALVES) and r.get('strength') != 'weak' \
            and not _empty(r.get('evidence')):
        said += ' (weak evidence)'   # why: once per card, in the notes (_contrast)
    return said


def _tier_words(r):
    v, s = r['verdict'], r.get('strength')
    if v == 'not_evaluable':   # which pairs have no value and why (pair_contrast `missing`), when the table says
        return 'not evaluable' + ('' if _empty(r.get('missing')) else f" ({r['missing']})")
    if v in NO_REPLICATES:
        return NO_REPLICATES[v]
    if v == 'uncertain':
        return 'not clear (the depth seeds disagree)'
    if v in (BEYOND_HALVES, WITHIN_HALVES):   # at most weak (pair_contrast): the ruler is counting noise only
        if s == 'marginal':
            return ('marginal: just beyond split-half noise (counting noise only), not a change' if v == BEYOND_HALVES
                    else 'marginal: just inside split-half noise (counting noise only)')
        return HALVES_BEYOND_WORDS if v == BEYOND_HALVES else HALVES_WITHIN_WORDS
    if v == BEYOND and (s == 'weak' or (s == 'clear' and _singles(r))):
        # a side has one sample (pair_contrast single_sides; an older table: its evidence): weak at most, never clear
        return f"weak evidence: beyond replicate variation on one side only ({_one_side(r)})"
    if s == 'marginal':
        return ('marginal: just beyond replicate variation, not a clear change' if v == BEYOND
                else 'marginal: just inside replicate variation, no clear change')
    if v == BEYOND:
        return 'clear change' + (' (not graded: one within-condition replicate pair)' if _empty(r.get('noise')) else '')
    return 'no clear change (within replicate variation)'


def _names(text):
    return [x.strip() for x in str(text or '').split(',') if x.strip()]


def _singles(r):
    """The sides of a verdict row with one sample: pair_contrast single_sides, else (an older table) its evidence."""
    if _names(r.get('single_sides')):
        return _names(r.get('single_sides'))
    hit = re.match(r'^weak: (.+?) (?:has|have) a single sample', str(r.get('evidence') or ''))
    return hit.group(1).split(' and ') if hit else []


def _one_side(r):
    """'<side> has replicates; <side> is one sample[, split-half noise only]' for a verdict with a single-sample side."""
    single, split = _singles(r), _names(r.get('split_sides'))
    reps = [c for c in (r.get('reference_condition'), r.get('condition')) if c and c not in single]
    said = '; '.join(f"{c} is one sample" + (', split-half noise only' if c in split else '') for c in single)
    return (f"{' and '.join(reps)} {'has' if len(reps) == 1 else 'have'} replicates; " if reps else '') + said


def _range_word(r):
    """What the noise is the range of: the replicate pairs, or on the split halves alone the half pairs."""
    return 'split-half spread' if r.get('verdict') in (BEYOND_HALVES, WITHIN_HALVES) else 'replicate-pair spread'


def _margin_text(r):
    """(margin m; replicate pairs lo–hi, spread n): the margin, the values of the replicate pairs themselves (on the pair
    scale: how far apart the replicates are) and their spread (noise, the largest minus the smallest replicate pair: how
    much the replicate pairs disagree with each other). N4 11-19: "replicate-pair range 0.00113" alone was read as "the
    replicates are almost identical" where they differed by 0.0599 and 0.061."""
    if _empty(r.get('margin')):
        return ''
    lows = [float(r[c]) for c in ('within_reference_min', 'within_condition_min') if not _empty(r.get(c))]
    highs = [float(r[c]) for c in ('within_reference_max', 'within_condition_max') if not _empty(r.get(c))]
    pairs = ('split halves' if r.get('verdict') in (BEYOND_HALVES, WITHIN_HALVES) else 'replicate pairs')
    values = f"; {pairs} {span(str(min(lows)), str(max(highs)))}" if lows and highs else ''
    noise = '' if _empty(r.get('noise')) else (f", spread {num(r['noise'])}" if values else f"; {_range_word(r)} {num(r['noise'])}")
    return f"margin {num(r['margin'])}{values}{noise}"


NO_NUMBERS = ('class', 'verdict')   # a measure whose unit is a class or a verdict lists no number of its own


def _scale_line(m, rows, render):
    """One line saying which scale the margin, the replicate-pair spread and the across / within values are in (registry
    pair_value) and which scale the numbers listed below them are in (registry unit), and that the two differ when they
    do: the numbers of a ratio-valued measure are linear O/E or counts while the ruler is a log2 ratio, and a plain
    difference of the listed numbers set against that ruler reads wrong (the Nakato 2023 time course, two engine answers). A
    kind of scale that is a log2 ratio also says what the largest range of the card is as a factor."""
    kind = render.pair_scale(m)
    if kind is None:
        return []
    pair, unit = m['pair_value'], str(m.get('unit') or '')
    noise = [float(r['noise']) for r in rows if not _empty(r.get('noise')) and _finite(r['noise'])]
    listed = '' if unit.split(' ')[0].rstrip(',;') in NO_NUMBERS else f' The numbers listed below are {unit}.'
    if kind == 'log2':
        factor = f"; the largest replicate-pair spread here, {num(str(max(noise)))}, is a factor of {2 ** max(noise):.2f}" if noise else ''
        return [f"Scale: margin, replicate-pair spread and the across / within values are on one scale, the {pair} "
                f"(0 = equal, 1 = twofold{factor}).{listed} They are not on that scale: to put a change of the "
                f"listed numbers against the ruler take |log2(b / a)| of the two values (or compare the ratio b / a "
                f"with the factor), never their plain difference b - a"]
    same = {'difference': 'a plain difference in the unit of the numbers listed below, so a difference of two of those '
                          'numbers can be set against it directly',
            'fraction': 'a fraction between 0 and 1 (a share, not a ratio)',
            'correlation': 'a correlation coefficient (-1 to 1, higher = more alike), not a ratio'}[kind]
    return [f"Scale: margin, replicate-pair spread and the across / within values are the {pair}: {same}.{listed}"]


def _finite(x):
    try:
        return float(x) not in (float('inf'), float('-inf')) and float(x) == float(x)
    except (TypeError, ValueError):
        return False


def _condition_levels(m, items, root, render, params, rows_by):
    """({analysis label: {condition: mean over its samples of each sample's mean}}, value spec) of a measure whose
    card value is one number per sample per condition (registry card_value, rows_by ending in condition), on the
    branch the card reads; ({}, None) when it is not, or the table was not delivered. The same numbers the Numbers
    lines list as condition means."""
    if not _specs(m):
        return {}, None
    cv = _specs(m)[0]
    if cv.get('rows_by') not in rows_by or not isinstance(cv.get('value'), str) or cv.get('unpair') or cv.get('pairs'):
        return {}, None
    item = next((i for i in items if i['table'] == cv['table']), None)
    if not item or not (Path(root) / item['path']).is_file():
        return {}, None
    found = _branches(dict(cv, where=cv.get('where') or item.get('where') or {}), item, root, params, lambda rows: rows)
    rows = [r for _, rs in found for r in rs]
    if not rows:
        return {}, None
    branch = _branch_of(m, rows, render) if 'branch' in rows[0] else None
    means = {}
    for r in rows:
        if branch is not None and (r.get('branch') or 'main') != branch:
            continue
        if _empty(r.get(cv['value'])) or not _finite(r[cv['value']]) or _empty(r.get('sample')):
            continue
        means.setdefault(ident(r), {}).setdefault(r['condition'], {}).setdefault(r['sample'], []).append(float(r[cv['value']]))
    return {g: {c: sum(sum(v) / len(v) for v in samples.values()) / len(samples) for c, samples in by.items()}
            for g, by in means.items()}, cv


def _ratio_lines(m, items, root, render, params, ruler):
    """For a measure whose ruler is a log2 ratio: the listed condition means put on the ruler's scale, so that the
    value and the ruler are compared as the same kind of number: |log2 ratio| of each condition's mean against the
    reference's, between neighbours in the order the caller gave (condition_order), and the replicate-pair
    ranges beside it (the Nakato 2023 time course, 2026-11-16: a plain difference of 0.60 set against a log2 range of 0.18).
    Only for a value that is one number per sample per condition (rows_by condition, or window and condition)."""
    reference = _reference(params)
    if render.pair_scale(m) != 'log2' or reference is None:
        return []
    levels, _ = _condition_levels(m, items, root, render, params, (['condition'], ['window_bp', 'condition']))
    key = m['verdict'].get('result_key') if isinstance(m.get('verdict'), dict) else None
    order = [str(c) for c in params.get('condition_order') or []]
    out = []
    for group, level in levels.items():
        if reference not in level or level[reference] <= 0:
            continue
        log2 = lambda a, b: f"{abs(math.log2(level[b] / level[a])):.3g}" if level[a] > 0 and level[b] > 0 else 'n/a'
        against = [f"{c} {log2(reference, c)}" for c in level if c != reference]
        steps = [f"{a} -> {b} {log2(a, b)}" for a, b in zip(order, order[1:]) if a in level and b in level]
        noise = (ruler or {}).get((key, group))
        out.append(f"- On the ruler's scale{' (' + group + ')' if group else ''}, |log2 ratio| of the condition means listed above: "
                   f"against {reference}: {', '.join(against)}"
                   + (f"; between neighbours in the order given: {', '.join(steps)}" if steps else '')
                   + (f"; the replicate-pair spreads of the verdict lines are {span(str(min(noise)), str(max(noise)))}" if noise else ''))
    return out


def _direction_lines(m, items, root, render, params):
    """The way a level moved, in words: for a measure whose registry `direction_words` ({higher, lower}) says what a
    higher and a lower level are called, each condition's mean against the reference's with the word. The pair
    differences of the verdict lines are absolute (no direction), and a level that is itself negative reads the
    other way round from its sign of change: a slope going from -1.07 to -0.88 has a positive change and is
    shallower, not steeper (engine trunk re-run of the overview chain, 2026-11-16: "+0.16 to +0.21, steeper")."""
    words = m.get('direction_words')
    reference = _reference(params)
    if not words or reference is None:
        return []
    levels, _ = _condition_levels(m, items, root, render, params,
                                  (['condition'], ['window_bp', 'condition'], [['low_bp', 'high_bp'], 'condition']))
    out = []
    for group, level in levels.items():
        if reference not in level:
            continue
        said = []
        for c, v in level.items():
            if c == reference:
                continue
            d = v - level[reference]
            said.append(f"{c} {num(str(level[reference]))} -> {num(str(v))} "
                        f"({'+' if d >= 0 else '-'}{num(str(abs(d)))}: " + (words['higher'] if d > 0 else words['lower'] if d < 0 else 'no change') + ')')
        if said:
            out.append(f"- Direction in words{' (' + group + ')' if group else ''}, condition mean against {reference} "
                       f"(the pair differences above are absolute and carry no direction; {words['says']}): {'; '.join(said)}")
    return out


def _gate_note(r, src):
    """For a verdict of within replicate variation: the gate it names (every cross-condition pair beyond every
    replicate pair) was not passed, which is not a finding that the quantity did not change. When the cross pairs
    average more than the replicate pairs' largest, or the declared pairs' changes all point one way, the line says so
    with the numbers (pair_contrast across_mean, within_*_max, paired_direction), so that a change that is there but
    smaller than the replicate pair that overlaps it is not read as no change (Nora, two engine answers read "within
    replicate variation" as "no change", 2026-11-16). '' when the verdict is beyond, or the numbers do not say it."""
    if r['verdict'] not in WITHINS:
        return ''
    means = [float(x['across_mean']) for x in src if not _empty(x.get('across_mean')) and _finite(x['across_mean'])]
    tops = [float(x[c]) for x in src for c in ('within_reference_max', 'within_condition_max')
            if not _empty(x.get(c)) and _finite(x[c])]
    said = []
    if means and tops and sum(means) / len(means) > max(tops):
        said.append(f"the cross-condition pairs average {num(str(sum(means) / len(means)))}, more than the replicate pairs' "
                    f"largest {num(str(max(tops)))}")
    way = (r.get('paired_direction') or '').removeprefix('all ')
    n = len([p for p in str(r.get('paired_change') or '').split('; ') if p])
    if way in ('up', 'down') and n >= 2:
        said.append(f"all {n} paired changes point {way}")
    return ("the gate was not passed (not every cross-condition pair is beyond every replicate pair), which is not "
            "\"no change\": " + '; '.join(said)) if said else ''


def _ruler(rows):
    """{(analysis, window or band): [replicate-pair spreads]} of a pair_contrast measure's verdict rows (the ruler a course's steps read
    beside)."""
    out = {}
    for r in rows:
        if not _empty(r.get('noise')) and _finite(r['noise']):
            out.setdefault((r['analysis'], ident(r)), []).append(float(r['noise']))
    return out


def _contradicts(a, b):
    side = lambda v: 'beyond' if v in BEYONDS else 'within' if v in WITHINS else v
    return {side(a['verdict']), side(b['verdict'])} == {'beyond', 'within'}


def _read_branch(branch, other, why):
    """Which branch is the main read when both ran (the plan's choice, measures/same_depth.yaml: the main number reads
    the branch the plan chose, the other beside it) and why: said inside every depth-disagreement line, so that two
    verdicts are not left side by side with no word on which one the card reads (Rao, 2026-11-16)."""
    return (f"the plan's main read is {BRANCH_EN[branch]}{f' ({why})' if why else ''}, {BRANCH_EN[other]} stands beside it, "
            f"so neither is a settled answer")


def _contradiction(r, twin, branch, other, why=None):
    return (f"{DISAGREE}: {BRANCH_EN[branch]} {_tier(r)}, {_margin_text(r)}; {BRANCH_EN[other]} {_tier(twin)}, "
            f"{_margin_text(twin)}; the verdict depends on sequencing depth; {_read_branch(branch, other, why)}")


def position_source(params):
    """The card line (registry card_position_source: true) naming where this run's boundary positions came from, read
    from the run's own parameters (registered_sample_boundaries, registered_boundary_source): K8 asked for "the control
    TAD boundaries" and could not tell which positions the numbers stand on."""
    registered = bool(params.get('registered_sample_boundaries'))
    if registered and params.get('registered_boundary_source') == 'domain_ends':
        return ('Positions in this run: the ends of the registered domain calls (files.features.tad, e.g. Juicer '
                'Arrowhead TADs that come with the data), not boundaries called here: each control replicate its own '
                'domain ends, the control boundaries the union of the control replicates\' domain ends.')
    if registered:
        return ('Positions in this run: each sample\'s registered boundary calls (files.boundaries) at full depth when '
                'same depth does not run (called here otherwise); the control boundaries on the pooled control map '
                'called here (cooltools insulation, threshold rule).')
    return ('Positions in this run: boundaries called here (cooltools insulation, threshold rule) on each sample and '
            'on the pooled control map; the registered domain ends (e.g. Arrowhead) are used only with '
            'registered_sample_boundaries [enabled] and registered_boundary_source domain_ends.')


def depth_per_measure(render):
    """The card line (registry card_depth_table: true) that answers "should I downsample?": which measures the plan's
    depth rule compares at equal depth, read from each measure's registry (depth_sensitive, equal_depth_definition)."""
    sensitive, insensitive, defined, full = [], [], [], []
    for name, m in sorted(render.registry().items()):
        if m.get('kind', 'measure') != 'measure':
            continue
        if m.get('equal_depth_definition'):
            defined.append(name)
        elif (m.get('depth_sensitive') or {}).get('sensitive'):
            sensitive.append(name)
        elif m.get('depth_sensitive'):
            insensitive.append(name)
        else:
            full.append(name)
    return ('Depth per measure (the engine decides, per measure, no downsampling by hand): declared depth-sensitive, '
            'compared at equal depth (three seeds) when the plan\'s depth rule finds the depth differences of the compared '
            'pairs beyond those of the replicates, else at full depth: ' + ', '.join(sensitive)
            + '; declared not depth-sensitive (read at full depth; the equal-depth number beside it when a depth-sensitive '
            'measure of its family makes the plan draw): ' + ', '.join(insensitive)
            + '; computed at equal depth by definition, whatever the depths: ' + ', '.join(defined)
            + '; full depth only (no equal-depth reading): ' + ', '.join(full) + '.')


def _active_limits(limits, params, replicates):
    """The limits whose condition this run meets (a limit with no condition is a standing one: not listed)."""
    active = []
    for x in limits or []:
        when = x.get('when') or {}
        if not when:
            continue
        if all((v in replicates) if k == 'replicates' else params.get(k, object()) == v for k, v in when.items()):
            active.append(x['text'])
    return active


def _marginal_twin(r, twin):
    """True when the other depth branch gives the same verdict as marginal and this branch does not: the verdict line
    then says the weaker grade (marginal) of the two."""
    return bool(twin) and twin[0]['verdict'] == r['verdict'] and twin[0].get('strength') == 'marginal' \
        and r.get('strength') != 'marginal'


def _contrast(rows, branch, other, directions=None, why=None, unit='', ruler_notes=None):
    """(full lines, brief lines, notes) of a pair_contrast measure on its main branch. A graded table (strength
    column) says each line in the card's words (_tier): clear change, marginal, no clear change, not clear; it says
    unavailable when the other depth branch gives the opposite verdict (_contradiction), and not clear when the
    measure's statistics move in opposite directions for that condition (directions: {condition: text})."""
    lines, brief, notes, weak = [], [], set(), []
    several = len({r['analysis'] for r in rows}) > 1
    directions = directions or {}
    for r in _combined(rows, branch):
        seeds = _seeds(rows, r) if branch == 'depth' else []
        src = seeds if seeds and _empty(r.get('across_min')) else [r]
        within = f"within control {_lo_hi(src, 'within_reference_min', 'within_reference_max')}"
        if r.get('within') != 'reference':
            within += f"; within treated {_lo_hi(src, 'within_condition_min', 'within_condition_max')}"
        twin = [o for o in _combined(rows, other) if _same(o, r)]
        graded = _graded(r)
        said = _tier(r) if graded else PAIR.get(r['verdict'], r['verdict'])
        if graded and twin and _contradicts(r, twin[0]):
            said = _contradiction(r, twin[0], branch, other, why)
        elif graded and _marginal_twin(r, twin):
            said = _tier(twin[0]) + f" (marginal on {BRANCH_EN[other]})"
        if graded and r['verdict'] in BEYONDS and directions.get(r['condition']) and not said.startswith(DISAGREE):
            said = f"not clear: {directions[r['condition']]}"
        # one depth draw: the strength rule's second term (the spread of the seed margins) is not measured, so a
        # clear change there is said to rest on one draw (agent check 11-15: 1 seed read clear, 3 seeds disagreed)
        if graded and branch == 'depth' and said == 'clear change' and _one_draw(rows, r):
            said = ONE_DRAW
        line = (f"- {_who(r, several)}: {said} | across {_lo_hi(src, 'across_min', 'across_max')}; {within}"
                f" | margin {num(r['margin'])}" + ('' if _empty(r.get('noise')) else f", {_range_word(r)} {num(r['noise'])}"))
        # one seed: nothing to agree on, so nothing said
        if branch == 'depth' and not _empty(r.get('n_seeds')) and float(r['n_seeds']) > 1:
            agree = r['verdict'] != 'uncertain'
            line += f" ({int(float(r['n_seeds']))} seeds {span(r['margin'], r['margin_max'])}, {'agree' if agree else 'disagree'})"
            if not agree:
                notes.add('the depth seeds disagree')
        if twin:
            same = twin[0]['verdict'] == r['verdict']
            word = _tier(twin[0]) if _graded(twin[0]) else PAIR.get(twin[0]['verdict'], twin[0]['verdict'])
            line += (f" | {BRANCH_EN[other]} {'the same' if same else word}"
                     + ('' if _empty(twin[0].get('margin')) else f" (margin {num(twin[0]['margin'])})"))
            if not same:
                notes.add('the two depth branches give different verdicts')
        # declared treated/control pairs (pair_contrast paired): the verdict reads them, the all-pairs one beside it
        if not _empty(r.get('evidence')):
            weak.append(r['evidence'])
        # the other branch's ruler too (split halves are at full depth, the twin when same depth leads)
        if twin and not _empty(twin[0].get('evidence')):
            weak.append(twin[0]['evidence'])
        effect = _effect(r, seeds if branch == 'depth' else (), unit)
        if effect:
            line += f" | effect {effect}"
        mismatch = (ruler_notes or {}).get(r['condition']) if r.get('within') != 'reference' else None
        if mismatch:
            line += f" | {mismatch[0]}"
        pairing = _pairing(r)
        if pairing:
            line += f" | {pairing}"
        gate = _gate_note(r, src)
        if gate:
            line += f" | {gate}"
        # pairs without a value (pair_contrast n_missing): the verdict is over the others, said on both layers
        partial = (f"{r['missing']}; judged on the others" if r['verdict'] not in ('not_evaluable',) + tuple(NO_REPLICATES)
                   and not _empty(r.get('missing')) else '')
        if partial:
            line += f" | {partial}"
        lines.append(line)
        if graded:
            extra = [] if said.startswith(DISAGREE) or _empty(r.get('margin')) else [_margin_text(r)]
            # the numbers are given (on the same-depth branch the seeds' rows hold them, the merged row leaves them empty)
            if r['verdict'] in NO_REPLICATES and any(not _empty(x.get('across_min')) for x in src):
                extra.append(f"across {_lo_hi(src, 'across_min', 'across_max')}")
            if pairing:
                extra.append(pairing)
            if gate:
                extra.append(gate)
            extra += [partial] if partial else []
            if branch == 'depth' and r['verdict'] == 'uncertain' and not _empty(r.get('margin_max')):
                extra = [f"{int(float(r['n_seeds']))} seeds, margin {span(r['margin'], r['margin_max'])}"]
            if twin and twin[0]['verdict'] != r['verdict'] and not said.startswith(DISAGREE):
                extra.append(f"{BRANCH_EN[other]} {_tier(twin[0])}")
            extra += [mismatch[1]] if mismatch else []
            brief.append((r, (f'{effect} ' if effect else '') + said + (f" ({'; '.join(extra)})" if extra else '')))
            continue
        extra = [] if _empty(r.get('margin')) else [f"margin {num(r['margin'])}"]
        if branch == 'depth' and r['verdict'] == 'uncertain' and not _empty(r.get('margin_max')):
            extra[-1:] = [f"{extra[-1] if extra else 'margin'}, {int(float(r['n_seeds']))} seeds {span(r['margin'], r['margin_max'])}"]
        if twin and twin[0]['verdict'] != r['verdict']:
            extra.append(f"{BRANCH_EN[other]} {PAIR.get(twin[0]['verdict'], twin[0]['verdict'])}")
        brief.append((r, (f'{effect} ' if effect else '') + PAIR.get(r['verdict'], r['verdict']) + (f" ({'; '.join(extra)})" if extra else '')))
    if any(str(r.get(c, '')).lstrip('-').lower() in ('inf', 'infinity') for r in rows
           for c in ('across_min', 'across_max', 'within_reference_max', 'within_condition_max', 'margin')):
        notes.add('inf is a log ratio against a count of 0 (one sample of the pair has none: every one lost or gained)')
    by_condition = {}
    for r in _combined(rows, branch):
        by_condition.setdefault((r['analysis'], r['condition']), set()).add(r['verdict'])
    if any(len(v) > 1 for v in by_condition.values()):
        notes.add('the windows or distance bands of one condition give different verdicts')
    notes |= set(_weak_note(weak))
    if _pairing_note(rows):
        notes.add(_pairing_note(rows))
    return lines, _by_condition(brief, several), notes


def _dist(x):
    """A log-bin edge as printed: 126kb, 1Mb, 2.51Mb (edges of fixed log bins are not round numbers)."""
    x = float(x)
    return f'{x / 1e6:.3g}Mb' if x >= 1e6 else f'{x / 1e3:.3g}kb' if x >= 1e3 else f'{x:.3g}bp'


RUN_WORDS = {'more': 'more contacts than the control', 'less': 'fewer contacts than the control'}


def _runs(m, rows, items, root, branch):
    """First-screen lines of a measure judged per log distance bin (registry `runs`: decay_ratio): per condition, the
    adjacent bins with the same verdict and direction joined into one distance range, so the card says at which
    distances the condition has more contacts than the control, at which fewer, and where it stays within replicate
    variation. Direction: the sign of the condition's log2 ratio (registry runs.ratios table, sample empty; against the
    paired control when the verdict row judged declared pairs, else the control mean; on same depth the mean over the
    seeds). A bin beyond variation counts toward a range whether clear or marginal, the line says how many of each;
    with no replicates the ranges follow the sign of the ratio alone and say so."""
    item = _item(items, m['runs']['ratios'])
    ratios = _rows(Path(root) / item['path']) if item else []
    lines = ['declared pair not used: ' + reason for reason in dict.fromkeys(
        x['not_evaluable'] for x in ratios if not _empty(x.get('not_evaluable'))
        and (x.get('branch') or 'main') == branch)]
    for condition in dict.fromkeys(r['condition'] for r in _combined(rows, branch)):
        bins = sorted((r for r in _combined(rows, branch) if r['condition'] == condition), key=lambda r: float(r['low_bp']))
        runs = []
        for r in bins:
            against = 'paired' if r.get('paired') == 'paired' else 'control_mean'
            own = [float(x['log2_ratio']) for x in ratios if x['condition'] == condition and _empty(x.get('sample'))
                   and x.get('against') == against and (x.get('branch') or 'main') == branch
                   and float(x['low_bp']) == float(r['low_bp']) and not _empty(x.get('log2_ratio'))]
            ratio = sum(own) / len(own) if own else float('nan')
            way = 'more' if ratio > 0 else 'less' if ratio < 0 else ''
            v = r['verdict']
            if v == BEYOND and way and (r.get('strength') == 'weak' or _singles(r)):
                kind = way + ' (one side single)'
            elif v == BEYOND and way:
                kind = way
            elif v == BEYOND_HALVES and way:
                kind = way + ' (split halves)'
            elif v in NO_REPLICATES and way:
                kind = way + ' (no replicates)'
            elif v == WITHIN:
                kind = 'within'
            elif v == WITHIN_HALVES:
                kind = 'within (split halves)'
            else:
                kind = _tier_words(r)
            if runs and runs[-1]['kind'] == kind:
                runs[-1]['bins'].append((r, ratio))
            else:
                runs.append(dict(kind=kind, bins=[(r, ratio)]))
        parts = []
        for run in runs:
            where = f"{_dist(run['bins'][0][0]['low_bp'])}–{_dist(run['bins'][-1][0]['high_bp'])}"
            n = len(run['bins'])
            values = [x for _, x in run['bins'] if math.isfinite(x)]
            ratio = f", log2 ratio {span(f'{min(values):.3g}', f'{max(values):.3g}')}" if values else ''
            kind = run['kind']
            if kind in RUN_WORDS:
                clear = sum(1 for r, _ in run['bins'] if r.get('strength') != 'marginal')
                said = (RUN_WORDS[kind] if clear else f"marginally {RUN_WORDS[kind]} (not a clear change)")
                grade = (f"; {clear} clear, {n - clear} marginal" if clear and clear < n else '')
                parts.append(f"{said} at {where} ({n} bin{'s' if n > 1 else ''}{ratio}{grade})")
            elif kind.endswith(' (split halves)') and kind.split()[0] in RUN_WORDS:
                # beyond split-half noise only: counting noise, never a clear change (pair_contrast)
                parts.append(f"weak evidence: {RUN_WORDS[kind.split()[0]]} at {where}, beyond split-half noise only "
                             f"(counting noise, not replicate variation; {n} bin{'s' if n > 1 else ''}{ratio})")
            elif kind.endswith(' (one side single)'):
                # beyond the replicates of one side, the other one sample: weak at most (pair_contrast)
                parts.append(f"weak evidence: {RUN_WORDS[kind.split()[0]]} at {where} "
                             f"({_one_side(run['bins'][0][0])}; {n} bin{'s' if n > 1 else ''}{ratio})")
            elif kind == 'within (split halves)':
                parts.append(f"within split-half noise at {where} ({n} bin{'s' if n > 1 else ''})")
            elif kind.endswith('(no replicates)'):
                parts.append(f"{RUN_WORDS[kind.split()[0]]} at {where}, no replicates to judge it against "
                             f"({n} bin{'s' if n > 1 else ''}{ratio})")
            elif kind == 'within':
                parts.append(f"within replicate variation at {where} ({n} bin{'s' if n > 1 else ''})")
            else:
                parts.append(f"{kind} at {where} ({n} bin{'s' if n > 1 else ''})")
        lines.append(f"- {condition}: " + '; '.join(parts))
    return lines


def _num_key(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def _main_tolerance(rows, items, root):
    """(main tolerance_bp, every tolerance_bp in order) of a verdict table read at several match tolerances
    (replicate_retention tolerance_sweep_bins): the main one is the one its pair table marks main_tolerance, else the
    first the verdict table lists (the pair table writes the main tolerance first). (None, [..]) with one tolerance."""
    tols = list(dict.fromkeys(_num_key(r['tolerance_bp']) for r in rows if not _empty(r.get('tolerance_bp'))))
    if len(tols) < 2:
        return None, tols
    for item in items:
        path = Path(root) / item['path']
        if not path.is_file():
            continue
        with open(path, newline='') as f:
            reader = csv.DictReader(f, delimiter='\t')
            if not {'tolerance_bp', 'main_tolerance'} <= set(reader.fieldnames or []):
                continue
            marked = {_num_key(r['tolerance_bp']) for r in reader if str(r['main_tolerance']).lower() in ('true', '1')}
        if len(marked) == 1:
            return marked.pop(), tols
    return tols[0], tols


def _pair_rows(items, root):
    """The pair table rows of a measure read at several tolerances (the table with main_tolerance), and its chance
    baseline rows (chance_baseline/... with random_mean), [] when the measure delivers none."""
    pairs, chance = [], []
    for item in items:
        path = Path(root) / item['path']
        if not path.is_file():
            continue
        rows = _rows(path)
        if not rows:
            continue
        if 'main_tolerance' in rows[0] and not pairs:
            pairs = rows
        elif 'random_mean' in rows[0] and 'tolerance_bp' in rows[0] and not chance:
            chance = [r for r in rows if _matches(r, item.get('where') or {})]
    return pairs, chance


def _tolerance_lines(rows, branch, main, tols, pairs, chance):
    """How a verdict read at several match tolerances moves with the tolerance, on both layers: one line per condition
    and the other analysis dimensions (window), each tolerance (narrowest first) with its verdict, the cross-condition values and, when
    the measure delivers it, the chance level of the same pairs at that tolerance (random_mean: chance retention rises
    with the tolerance). Returns (lines, notes)."""
    lines, notes, groups = [], set(), {}
    for r in _combined(rows, branch):
        key = (r.get('analysis'), r['condition'], *(r.get(k) for k in ('window_bp', 'flank_bp', 'low_bp', 'high_bp')))
        groups.setdefault(key, []).append(r)
    several = len({r['analysis'] for r in rows}) > 1
    for key, members in groups.items():
        members.sort(key=lambda r: float(r['tolerance_bp']))   # from the narrowest tolerance up
        first = members[0]
        rest = {k: v for k, v in first.items() if k != 'tolerance_bp'}
        who = ' '.join(x for x in (first['condition'], first['analysis'] if several else '', ident(rest)) if x)
        words = [_tier(r) if _graded(r) else PAIR.get(r['verdict'], r['verdict']) for r in members]
        same = len(set(words)) == 1   # the same words at every tolerance: said once, after the numbers
        parts = []
        for r, said in zip(members, words):
            seeds = _seeds(rows, r) if branch == 'depth' else []
            src = seeds if seeds and _empty(r.get('across_min')) else [r]
            text = (f"{bp(r['tolerance_bp'])}{' (main)' if _num_key(r['tolerance_bp']) == main else ''}"
                    + ('' if same else f" {said},") + f" across {_lo_hi(src, 'across_min', 'across_max')}")
            if chance and pairs:
                across = {(p['sample_a'], p['sample_b']) for p in pairs
                          if p.get('condition_a') == r.get('reference_condition') and p.get('condition_b') == r['condition']}
                level = [c for c in chance if (c.get('sample_a'), c.get('sample_b')) in across
                         and c.get('branch', 'main') == branch and _same_cell(c.get('tolerance_bp'), r['tolerance_bp'])
                         and all(_same_cell(c.get(k), r.get(k)) for k in ('window_bp',) if not _empty(r.get(k)))]
                if level:
                    text += f", chance {_lo_hi(level, 'random_mean', 'random_mean')}"
            parts.append(text)
        verdicts = {r['verdict'] for r in members}
        tail = (f'every tolerance: {words[0]}' if same else
                'the same verdict at every tolerance, not equally clear' if len(verdicts) == 1 else
                'the verdict changes with the tolerance')
        if len(verdicts) > 1:
            notes.add('the verdict depends on the match tolerance (the tolerance lines give each one)')
        lines.append(f"- {who}: " + '; '.join(parts) + f" ({tail})")
    head = (f"By match tolerance (main reading {bp(main)}; the others, tolerance_sweep_bins, beside it; "
            'across = the cross-condition pairs' + ('; chance = the same pairs at random positions' if chance else '') + '):')
    return [head] + lines, notes


def _pairing(r):
    """What a line adds about pairing (pair_contrast paired): the all-pairs verdict where it differs from the paired
    one, the pairs' direction when they disagree, a condition left unpaired; '' otherwise (that the verdicts are
    paired is said once, in the card's note: _pairing_note)."""
    paired = r.get('paired') or ''
    if paired.startswith('unpaired'):
        return paired + ', judged on every pair'
    if paired != 'paired':
        return ''
    other, said = r.get('unpaired_verdict') or '', []
    if r.get('paired_direction') == 'mixed':
        said.append('the pairs change in different directions')
    if other and other != r['verdict']:
        said.append(f"on every pair (unpaired): {PAIR.get(other, other)}"
                    + ('' if _empty(r.get('unpaired_margin')) else f", margin {num(r['unpaired_margin'])}"))
    return '; '.join(said)


def _paired_numbers(text):
    """The numbers of a pair_contrast paired_change / paired_log2_ratio cell ('S1 +0.5; S2 -0.2'): [0.5, -0.2]."""
    out = []
    for part in str(text or '').split('; '):
        try:
            out.append(float(part.rsplit(' ', 1)[-1]))
        except ValueError:
            pass
    return out


def _effect(r, seeds=(), unit=''):
    """Which way and how far a condition moved, from the declared pairs of its verdict row (pair_contrast
    paired_change: each treated sample minus its own control, in the measure's unit, and paired_log2_ratio): '↑1.9× (+4.8
    O/E ratio, 3 of 3 pairs up)', '↓0.52× …', '↕ the pairs differ (…)' when they point both ways. A row without them (no
    declared pairs, or a same-depth row that only its seeds carry) reads its seeds'; '' when none has them. The verdict
    line gave only the strength rule's words, which an agent read as "no change" for a fivefold change (11-16)."""
    rows = [x for x in (r, *seeds) if _paired_numbers(x.get('paired_change'))]
    if not rows:
        return ''
    changes = [_paired_numbers(x['paired_change']) for x in rows]
    mean = sum(sum(c) / len(c) for c in changes) / len(changes)
    logs = [_paired_numbers(x.get('paired_log2_ratio')) for x in rows]
    fold = 2 ** (sum(sum(l) / len(l) for l in logs) / len(logs)) if all(logs) else None
    flat = [x for c in changes for x in c]
    suffix = f' {unit}' if unit else ''
    if any(x > 0 for x in flat) and any(x < 0 for x in flat):
        return f"↕ the pairs change in different directions ({', '.join(f'{x:+.3g}' for x in changes[0])}{suffix})"
    up = mean > 0
    return (f"{'↑' if up else '↓'}{f'{fold:.2g}×' if fold else ''} ({mean:+.3g}{suffix}, "
            f"all {len(changes[0])} pair{'s' if len(changes[0]) > 1 else ''} {'up' if up else 'down'})")


def _pair_depth_ratios(depths, samples):
    """[(a, b, deeper / shallower)] of every pair of the samples whose depth is known."""
    have = [x for x in samples if depths.get(x)]
    return [(a, b, max(depths[a], depths[b]) / min(depths[a], depths[b])) for i, a in enumerate(have) for b in have[i + 1:]]


def _ruler_depth_notes(receipt, conditions, reference):
    """{condition: (note, short note)} for a condition whose own replicate pairs are in the ruler (within: both) and
    differ in depth by more than the reference's replicate pairs do (the depth rule's baseline, receipt depth_plan
    depths): the ruler then holds a depth mismatch that widens it, and a change read against it can look like none
    (overview, Auxin R1/R2 at 7.68× against control pairs at 1.30×). {} when the plan has no depths or no reference."""
    plan = receipt.get('depth_plan') or {}
    depths = next((p['depths'] for p in plan.values() if isinstance(p, dict) and p.get('depths')), {})
    used = set((receipt.get('how') or {}).get('samples', {}).get('matrices') or [])
    if not depths or not reference:
        return {}
    by = {}
    for sample, condition in conditions.items():
        if sample in used and condition:
            by.setdefault(condition, []).append(sample)
    base = [x[2] for x in _pair_depth_ratios(depths, by.get(reference, []))]
    if not base:
        return {}
    out = {}
    for condition, samples in by.items():
        over = [x for x in _pair_depth_ratios(depths, samples) if condition != reference and x[2] > max(base)]
        if over:
            names = ', '.join(f'{a}–{b} {ratio:.2f}×' for a, b, ratio in over)
            out[condition] = (f"the ruler holds {condition}'s own replicate pair{'s' if len(over) > 1 else ''} {names}, deeper apart "
                              f"than the control's replicate pairs (up to {max(base):.2f}×): a depth mismatch that widens the ruler, "
                              f"so a change read against it can look smaller",
                              f"ruler has a depth-mismatched pair ({max(x[2] for x in over):.2f}× vs control ≤{max(base):.2f}×)")
    return out


def _pairing_note(rows):
    """One note per card: the verdicts read each sample against its own control, and which pairs."""
    pairs = list(dict.fromkeys(p for r in rows if r.get('paired') == 'paired' and not _empty(r.get('pairs'))
                               for p in r['pairs'].split('; ')))
    left = list(dict.fromkeys(r['paired'].split(' for ', 1)[1] for r in rows
                              if str(r.get('paired') or '').startswith('unpaired: no pair by replicate number for ')))
    if any(r.get('pair_by') == 'replicate' for r in rows) and (pairs or left):
        # pairs made from the replicate numbers (pair_by=replicate): an assumption, said as one, with who was left out
        return ("paired by replicate number, an assumption: the registry gives no pairing, so each compared sample is "
                "judged against the control sample of the same replicate number (parameter pair_by=replicate)"
                + (f": {', '.join(pairs)}" if pairs else '')
                + (f"; not paired (no control sample of the same replicate number), so judged on every pair: "
                   f"{', '.join(left)}" if left else ''))
    if not pairs:
        return ''
    return ("paired: each compared sample is judged against its own control (registry paired_control or batch, "
            f"parameter paired_controls; {{}} compares every pair): {', '.join(pairs)}")


# measures that compare the sample labels with the maps (sample_grouping's labels line, condition_separation)
LABEL_CHECKS = ('sample_grouping', 'condition_separation')


def _labels_unchecked(made, names, n_conditions):
    """One line on top of the page when every judged comparison reads no clear change and nothing in the run compares
    the sample labels with the maps: a wrong label gives that page too (11-15: two samples swapped between control and
    treated read within replicate variation on every boundary card; the SCC label check named the swap on the run
    that had it). A state of the run, said; nothing is withheld."""
    judged = [n for n in names if made[n].get('within_only') is not None]
    if n_conditions < 2 or not judged or not all(made[n]['within_only'] for n in judged) \
            or any(n in names for n in LABEL_CHECKS):
        return []
    return [f"Labels not checked this run: all {len(judged)} judged measures read no clear change, and no measure here "
            "compares the sample labels with the maps. A wrong label reads the same way (the mislabelled sample widens "
            "the replicate pairs); sample_grouping checks the labels on the same samples (its labels line).", '']


# the labels line's statuses that put a line on top of the page: a relabelling every SCC reading agrees on, or sample
# names naming another condition. Not groups_differ or labels_unsettled (conditions alike on the map, or a grouping
# that follows the draw): a cross-condition question whose answer is "no clear change" reads that way too, and saying
# "check the labels" there would be a false alarm (11-15 replay: the conditions of one experiment, labels right)
LABELS_IN_DOUBT = ('labels_disagree', 'names_disagree')


def _labels_in_doubt(delivered, names, root):
    """One line on top of the page when the label check (sample_grouping's labels line, named or carried by the plan's
    label rule) says on its primary reading (equal depth when it ran, else the maps as they are) that the labels may
    be wrong: every change card below rests on them, and a swapped label reads as replicate variation."""
    if 'sample_grouping' not in names:
        return []
    item = next((i for i in delivered.get('sample_grouping') or [] if i['table'].endswith('replicate_merge_check/labels.tsv')), None)
    path = Path(root) / item['path'] if item else None
    if not path or not path.is_file():
        return []
    rows = [r for r in _rows(path) if r.get('level') == 'dataset']
    primary = [r for r in rows if r.get('branch') == 'depth'] or [r for r in rows if r.get('branch') == 'main'] or rows
    hit = [r for r in primary if r.get('status') in LABELS_IN_DOUBT]
    if not hit:
        return []
    detail = '; '.join(dict.fromkeys(r['swap'] for r in hit if not _empty(r.get('swap'))))
    return [f"Labels may be wrong (sample_grouping, labels line: {hit[0]['status']}): {detail}. Every change between "
            "conditions below is read on these labels, and a swapped label reads as replicate variation: check the "
            "sample labels first, then read the change cards.", '']


def _shared_group_note(row):
    """A Note (not a warning) when a library group holds two or more conditions and none of the control's samples
    (library_batches, columns note_*): those conditions' differences from the control may carry a difference in how the
    libraries were made. Describes; it does not call it a batch, the composition cannot tell batch from biology."""
    if _empty(row.get('note_groups')) or _empty(row.get('note_reference_group')):
        return []
    groups = [g.split(': ', 1) for g in row['note_groups'].split(' | ')]
    held = '; '.join(f"{c} are in library group {g}" for g, c in groups)
    return [f"Note (library_batches): by cis fraction and distance-band shares {held}, while the control is in {row['note_reference_group']}"
            + (f" (largest differences: {row['note_features']})" if not _empty(row.get('note_features')) else '')
            + (f"; the library groups are at least {num(row['min_across'])} apart (share of cis contacts), every pair inside a group at most "
               f"{num(row['max_within'])}" if not _empty(row.get('min_across')) and not _empty(row.get('max_within')) else '')
            + ". The differences of these conditions from the control may therefore mix a difference in how the libraries were made with "
            "the effect of the treatment; the library composition alone cannot tell a batch from a biological effect. Where a batch "
            "register or sequencing batch is given for the samples, compare it with these groups before reading the differences as treatment effects.", '']


def _batch_structure(delivered, names, root):
    """One line on top of the page when the samples fall into library groups (cis fraction and distance-band shares of
    their matrices) that cut across a condition (library_batches, status possible_batch_structure): the groups, which
    condition is split (and which group holds several conditions), and the features that differ most between the groups. Only on that measured mismatch; a hint to check how the libraries were made, not a verdict."""
    if 'library_batches' not in names:
        return []
    found = {Path(i['table']).name: Path(root) / i['path'] for i in delivered.get('library_batches') or []}
    path = found.get('library_batches.tsv')
    if not path or not path.is_file():
        return []
    dataset = [r for r in _rows(path) if r.get('level') == 'dataset']
    note = _shared_group_note(dataset[0]) if dataset else []
    rows = [r for r in dataset if r.get('status') == 'possible_batch_structure']
    if not rows:
        return note
    hit = rows[0]
    by_feature = {}
    table = found.get('group_features.tsv')
    for r in _rows(table) if table and table.is_file() else []:
        if not _empty(r.get('mean')):
            by_feature.setdefault(r['feature'], {})[r['library_group']] = float(r['mean'])
    spread = sorted(((max(v.values()) - min(v.values()), f) for f, v in by_feature.items() if len(v) > 1), reverse=True)[:3]
    features = '; '.join(f"{f} " + ' vs '.join(f"{g} {num(str(x))}" for g, x in sorted(by_feature[f].items())) for _, f in spread)
    ruler = (f" The groups are at least {num(hit['min_across'])} apart (share of cis contacts) and no sample is farther than "
             f"{num(hit['max_within'])} from the others of its group" + (f", while two samples of one condition are up to "
             f"{num(hit['max_replicate'])} apart" if not _empty(hit.get('max_replicate')) else '') + '.')
    return [f"Batch structure may be present (library_batches): by cis fraction and distance-band shares the samples fall into "
            f"library groups that split a condition (its replicates differ in how they were made as much as the groups do): {hit['groups']}; {hit['detail']}."
            + (f" Largest differences between the groups: {features}." if features else '') + ruler
            + " A different composition can be the treatment itself or a batch (how the libraries were made): check the "
            "sample sheet before reading the change cards as an effect of the treatment.", ''] + note


def _weak_note(texts):
    """The single-sample notes of a card in one sentence (pair_contrast evidence)."""
    names, split, other = [], [], []
    for t in texts:
        hit = re.match(r'^weak: (.+?) (?:has|have) a single sample', t)
        names += hit.group(1).split(' and ') if hit else []
        ruler = re.search(r'the noise ruler of (.+?) is the difference between two random halves', t)
        split += ruler.group(1).split(' and ') if ruler else []
        other += [] if hit else [t]
    names, split = list(dict.fromkeys(names)), list(dict.fromkeys(split))
    said = ([f"weak evidence: {', '.join(names)} {'has' if len(names) == 1 else 'each have'} a single sample, so the "
             "variation between its replicates is not seen" + ('' if len(names) == 1 else ' (for each)')] if names else [])
    said += ([f"split halves: the noise ruler of {', '.join(split)} is the difference between two random halves of "
              f"{'its' if len(split) == 1 else 'each'} sample's reads (split-half pseudoreplicates: half depth, counting "
              "noise only, not the variation between biological replicates, which is usually larger). Where no real "
              "replicate pair is in the threshold the verdict is against that counting noise and is weak evidence at "
              "most: pseudoreplicates reflect sampling variation only and are the most reproducible pairs there are, "
              "an upper bound of reproducibility, not a stand-in for biological replicates (HiCRep, Yang et al. 2017 "
              "Genome Res 27:1939; Yardimci et al. 2019 Genome Biol 20:57)"] if split else [])
    return said + other


def _by_condition(brief, several):
    """Brief verdict lines: one per condition (and analysis label when the measure's rows carry several), its
    windows, tolerances or distance bands side by side:
    `- T: window 200kb beyond replicate variation (margin 0.2); window 500kb …`."""
    groups = {}
    for r, said in brief:
        groups.setdefault(' '.join(x for x in (r['condition'], r['analysis'] if several else '') if x), []).append((ident(r), said))
    return [f"- {who}: " + '; '.join(f'{i} {said}' if i else said for i, said in parts) for who, parts in groups.items()]


def _classed(rows, branch, other, why=None):
    lines, brief, notes, weak_texts = [], [], set(), []
    several = len({r['analysis'] for r in rows}) > 1
    for r in _combined(rows, branch):
        line = (f"- {_who(r, several)}: {CLASS_EN.get(r['status'], r['status'])} | vs reference {PAIR.get(r['verdict_to_reference'], r['verdict_to_reference'])}"
                f" (margin {num(r['margin_to_reference'])}); vs treated {PAIR.get(r['verdict_to_treated'], r['verdict_to_treated'])}"
                f" (margin {num(r['margin_to_treated'])})")
        seeds = _seeds(rows, r) if branch == 'depth' else []
        if len(seeds) > 1:
            same = all(s['status'] == r['status'] for s in seeds)
            line += f" ({len(seeds)} seeds, class {'the same' if same else 'differs'})"
            if not same:
                notes.add('the depth seeds disagree')
        twin = [o for o in _combined(rows, other) if _same(o, r)]
        if twin:
            same = twin[0]['status'] == r['status']
            line += f" | {BRANCH_EN[other]} {'the same' if same else CLASS_EN.get(twin[0]['status'], twin[0]['status'])}"
            if not same:
                notes.add('the two depth branches give different classes')
        weak = '' if _empty(r.get('evidence')) else ' (weak evidence)'
        weak_texts += [r['evidence']] if weak else []
        lines.append(line + weak)
        if 'strength' in r and not _empty(r.get('strength')):
            brief.append((r, _class_said(r, twin[0] if twin else None, branch, other, why) + weak))
            continue
        said = (f"{CLASS_EN.get(r['status'], r['status'])} (vs reference {PAIR.get(r['verdict_to_reference'], r['verdict_to_reference'])}"
                f", vs treated {PAIR.get(r['verdict_to_treated'], r['verdict_to_treated'])}")
        if twin and twin[0]['status'] != r['status']:
            said += f"; {BRANCH_EN[other]} {CLASS_EN.get(twin[0]['status'], twin[0]['status'])}"
        brief.append((r, said + ')'))
    notes |= set(_weak_note(weak_texts))
    return lines, _by_condition(brief, several), notes


NOT_A_CLASS = ('uncertain', 'not_evaluable', 'no_replicates')   # statuses that give no class


def _class_said(r, twin, branch, other, why=None):
    """A combined verdict's class in the card's words with how clear it is (its `strength`): clear, or marginal
    naming the marginal verdict. When the other depth branch gives another class: both classes with what each rests on
    (its verdicts against the reference and against the treated condition) and which branch the plan reads
    (_read_branch); when one of the two gives no class at all (no replicates: nothing to judge against), it is said so
    and is not called a disagreement (Rao, 2026-11-16: a same-depth "weak evidence, no replicates" beside a full-depth
    class was read as two opposing verdicts)."""
    v = lambda x, side: {BEYOND: 'beyond', WITHIN: 'within', BEYOND_HALVES: 'beyond split-half noise only',
                         WITHIN_HALVES: 'within split-half noise'}.get(x[f'verdict_to_{side}'], x[f'verdict_to_{side}'].replace('_', ' '))
    basis = lambda x: (f"vs reference {v(x, 'reference')}, margin {num(x['margin_to_reference'])}; "
                       f"vs treated {v(x, 'treated')}, margin {num(x['margin_to_treated'])}")
    parts = basis(r)
    cls = CLASS_EN.get(r['status'], r['status'])
    if r['strength'] == 'marginal':
        which = ' and '.join(x for x, side in (('vs reference', 'reference'), ('vs treated', 'treated'))
                             if r.get(f'strength_to_{side}') == 'marginal')
        base = f"{cls}, marginal: the verdict {which} is within its replicate-pair spread, so the class could change ({parts})"
    elif r['strength'] == 'clear':
        base = f"{cls}, clear ({parts})"
    elif r['strength'] == 'weak':   # a verdict with a single-sample side on its split halves: never clear
        base = f"{cls}, weak evidence: a side has a single sample ({parts})"
    else:
        base = f"{cls} ({parts})"
    if twin is None or twin['status'] == r['status']:
        return base
    cls2 = CLASS_EN.get(twin['status'], twin['status'])
    mine, theirs = r['status'] not in NOT_A_CLASS, twin['status'] not in NOT_A_CLASS
    if mine and theirs:
        return (f"{DISAGREE}: {BRANCH_EN[branch]} says {cls} ({parts}); {BRANCH_EN[other]} says {cls2} ({basis(twin)}); "
                f"the class depends on sequencing depth; {_read_branch(branch, other, why)}")
    read = f"the plan's main read is {BRANCH_EN[branch]}" + (f" ({why})" if why else '')
    if mine:   # the other branch gives no class: nothing to disagree with
        return (f"{base}; {read}; {BRANCH_EN[other]} beside it gives no class ({cls2}), which is not a disagreement: "
                f"it has nothing to judge against")
    if theirs:   # the plan's branch gives no class, the other does
        return (f"{base}; {read}, so the class is not given; {BRANCH_EN[other]} beside it says {cls2} ({basis(twin)}), which "
                f"the plan did not choose: it describes the samples at their own sequencing depth, not the main answer, and it "
                f"does not contradict the branch that gives no class")
    return base


# The tool's full name as the agent has it: the MCP server is registered as "hicagent" (bench/harness/chain_run.py), so a
# bare detail(...) copied from a card is reported as "no such tool".
DETAIL_TOOL = 'mcp__hicagent__detail'
VALUE_LINES = 12   # a descriptive measure's card shows at most this many lines of its number; the rest by name of table


def _matches(row, where):
    """A where of a delivered item or a card_value: column -> value or list of values; {not: value or list} excludes."""
    def ok(cell, v):
        if isinstance(v, dict) and 'not' in v:
            return not ok(cell, v['not'])
        return any(_same_cell(cell, x) for x in (v if isinstance(v, list) else [v]))
    return all(ok(row.get(k), v) for k, v in where.items())


def _same_cell(cell, value):
    """The same text, or the same number however written (where window_bp: 200000 picks a row written 200000.0)."""
    if str(cell) == str(value):
        return True
    if isinstance(value, bool) or cell is None:
        return False
    try:
        return float(cell) == float(value)
    except (TypeError, ValueError):
        return False


def _reference(params):
    """The run's reference condition: the one value of its parameters named reference_condition or
    <family>_reference_condition; None when there is none or they differ."""
    values = {str(v) for k, v in params.items() if k == 'reference_condition' or k.endswith('_reference_condition')}
    return values.pop() if len(values) == 1 else None


def _select(m, spec, item, root, render, params, prune=lambda rows: rows):
    """(branch, rows) of a card_value or a rule reading: the delivered table's rows the spec's where picks (default
    the delivered item's where; {column: {not: value}} excludes), its `reference` keeps ({column: same}) or leaves out
    ({column: other}) the rows of the run's reference condition (no filter when the run has none), prune drops more;
    rows with a branch column are read on the measure's main branch as judged cards are (same depth when the registry
    makes it the main reading and it ran, else full depth; an empty branch is full depth: a merged table's full-depth
    part may lack the column)."""
    rows = [r for r in _rows(Path(root) / item['path']) if _matches(r, spec.get('where') or item.get('where') or {})]
    reference = _reference(params)
    if spec.get('reference') and reference is not None:
        rows = _by_reference(rows, spec['reference'], reference, params)
    rows = prune(rows)
    branch = None
    if rows and 'branch' in rows[0]:
        branch = _branch_of(m, rows, render)
        rows = [r for r in rows if (r['branch'] or 'main') == branch]
    return branch, rows


def _planned(m, chosen=None):
    """The branch the plan chose for the measure's main number (receipt depth_reads, carried on m as depth_read by
    cards()); with no choice recorded (a template without a depth rule): equal depth for a measure defined there
    (registry equal_depth_definition), else full depth. Never the registry's wording of a "primary" branch."""
    c = chosen or m.get('depth_read') or {}
    return c.get('branch') or ('depth' if m.get('equal_depth_definition') else 'main')


def _branch_of(m, rows, render, chosen=None):
    """The branch a measure's card reads, the same for every reading of it (verdict lines, values, course, grade
    comparisons): the plan's choice (_planned); when the run has no rows on that branch (a composed run may compute a
    measure on one branch only), the branch it has. An empty branch cell is full depth."""
    have = {r.get('branch') or 'main' for r in rows}
    want = _planned(m, chosen)
    return want if want in have or not have else sorted(have)[0]


def _grouped(spec, rows):
    """Rows by the spec's rows_by: [(who, rows)]. A rows_by entry is a column (window_bp etc. printed as on judged
    cards; names maps a column's values to words) or a pair of columns printed a→b (e.g. a step; two *_bp columns
    print as a distance band, distance band 100kb–1Mb)."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(tuple(r.get(x, '') for x in c) if isinstance(c, list) else r.get(c, '')
                                for c in spec['rows_by']), []).append(r)
    names = spec.get('names') or {}

    def who(key):
        parts = []
        for c, v in zip(spec['rows_by'], key):
            if isinstance(c, list) and all(x.endswith('_bp') for x in c) and not any(_empty(x) for x in v):
                parts.append(f'distance ≥{bp(v[0])}' if len(v) == 2 and float(v[1]) < 0   # high_bp -1: no upper end
                             else 'distance ' + '–'.join(bp(x) for x in v))
            elif isinstance(c, list):
                parts.append('→'.join(x for x in v if not _empty(x)))
            elif c in LABELS and not _empty(v):
                parts.append(f'{LABELS[c]}{bp(v)}')
            elif c in (spec.get('bp') or []) and not _empty(v):   # a size column named by the spec: 20000 -> 20kb
                parts.append(bp(v))
            elif not _empty(v):
                parts.append(str((names.get(c) or {}).get(v, v)))
        return ' '.join(x for x in parts if x)
    return [(who(key), rs) for key, rs in groups.items()]


def _capped(lines, table):
    return lines[:VALUE_LINES] + [f"- … {len(lines) - VALUE_LINES} more lines, see {table}"] if len(lines) > VALUE_LINES else lines


def _specs(m):
    """The registry card_value as a list (one spec or several)."""
    cv = m.get('card_value')
    return [] if not cv else cv if isinstance(cv, list) else [cv]


def _unpaired(rows, how, keys):
    """A table of sample pairs as one row per sample: unpair {sample: [a, b], condition: [a, b], value: [a, b]}
    gives each pair row two rows (sample, condition, value of a; of b) with the other columns kept, each sample once
    per branch, seed and the line's own columns (keys: the card's rows_by)."""
    pair_columns = {c for cols in how.values() for c in cols}
    seen, out = set(), []
    for r in rows:
        rest = {k: v for k, v in r.items() if k not in pair_columns}
        for i in (0, 1):
            new = dict(rest, **{name: r.get(cols[i], '') for name, cols in how.items()})
            key = tuple(new.get(c) for c in [next(iter(how)), 'branch', 'depth_seed', *keys])
            if key not in seen:
                seen.add(key)
                out.append(new)
    return out


def _shared_support(support):
    """The support text every line of a value spec has, when they all have the same one (then it is said once beside
    the table, not on each line); '' when the lines differ or have none."""
    texts = set(support.values())
    return texts.pop().strip() if len(texts) == 1 and next(iter(texts)) else ''


def _support_rows(cv, rows):
    """The rows a value line counts its features from: the line's own sample rows (a count-valued line has none)."""
    return [] if isinstance(cv['value'], dict) else rows


def _trans_skipped(rows):
    """interval_class_contacts with class_trans: the chromosome pairs a sample's trans sums leave out (no finite positive trans
    expected), from the table's trans_pairs_skipped column; '' when none, or when the table has no such column."""
    counts = [int(float(r['trans_pairs_skipped'])) for r in rows if not _empty(r.get('trans_pairs_skipped'))]
    if not counts or not max(counts):
        return ''
    few, many = min(counts), max(counts)
    return (f" [trans: {span(str(few), str(many))} chromosome pair(s) per sample left out of the trans sums, no trans expected "
            f"for them]")


def _support(rows, params):
    """What a number is the mean over, from the table's own columns: n_eligible of n_features candidate features, and the
    common_support_id when the table has one (the same features in every sample); for a centre readout the window it
    averages (the run's center_window). A card that lists a loop or domain strength without it reads as a measurement
    on every object of the external table (Nora, Rao, the Nakato 2023 time course: 177 candidate pairs, 165 measurable in
    every sample; 118 candidates, 115 in the common support). '' when the table does not count its features."""
    left_out = _trans_skipped(rows)
    if not rows or not all(c in rows[0] for c in ('n_features', 'n_eligible')):
        return left_out
    have = [r for r in rows if not _empty(r.get('n_features')) and not _empty(r.get('n_eligible'))]
    if not have:
        return ''
    eligible = span(str(min(float(r['n_eligible']) for r in have)), str(max(float(r['n_eligible']) for r in have)))
    candidates = span(str(min(float(r['n_features']) for r in have)), str(max(float(r['n_features']) for r in have)))
    ids = list(dict.fromkeys(r['common_support_id'] for r in have if not _empty(r.get('common_support_id'))))
    centre = ''
    w = params.get('center_window')
    if any('center' in str(r.get('metric', '')) for r in have) and w not in (None, '', []):
        centre = f"; centre = the {w}x{w} central pixels of each feature, averaged, not one pixel"
    which = (f"the same features in every sample, common support {', '.join(i[:8] for i in ids)}" if ids
             else 'features with a finite value, counted per sample')
    return f" [over {eligible} of {candidates} candidate features ({which}){centre}]" + left_out


def _value_lines(m, items, root, render, params=None, dataset=None):
    """A measure's core numbers (registry card_value, one spec or a list; on a judged card they follow the
    verdict lines, on a rule card the readings, on a descriptive card they are the card):
    card_value: {table, where?, reference?, unpair?, rows_by, value, label, names?, bp?, pairs?, each?, of?, mean?,
    baseline?, baseline_range?, baseline_label?, interval?, interval_label?, also?, against?}
    - table: one of the measure's delivered tables; where, reference, rows_by, names: as _select and _grouped read them;
    - unpair: a table of sample pairs read per sample (_unpaired; e.g. value_a/value_b of sample_pair_difference);
    - value: a column, or {share: column, equals: value} (the share of the line's rows with that value, k/n),
      {count: rows} (how many rows) or {counts: column, names: {value: label}} (how many rows have each value, in
      the order of names, and the total; several seeds: each count's range over the seeds) or, when the table
      already counts, {counts: {column: label}, total: column, other: label?} (each class's column, the rest of the
      total as `other`, and the total); rows with the column empty are left out;
    - each: the column (or columns, printed a→b) naming a line's rows, each row's value after its name (default
      sample, when the table has it and rows_by does not); several seeds of one name give their range;
    - of: [numerator column, denominator column], printed after the value (0.385 (95/247));
    - mean: true adds the mean over the named rows (a condition's replicates, equal weight; two names or more);
    - pairs: [column a, column b]: a table of sample pairs, each unordered pair once and no sample with itself;
    - baseline: a column of the same rows (e.g. random_mean), baseline_range: [low column, high column];
    - interval: [low column, high column] of the same rows, printed after the value as (interval_label low to high),
      e.g. a bootstrap interval; also: [[label, column], ...], other numbers of the same rows, each after its label;
    - bp: columns whose values are sizes in bp (a value column or a rows_by column), printed as 20kb / 1Mb;
    - against: another measure's numbers for the same line, after it, and where each side's loops come from (_against).
    A table with a branch column gives each line both depth branches (full depth …; same depth …), once when they read
    the same.
    Returns (source, lines)."""
    sources, lines = [], []
    for cv in _specs(m):
        source, own, _ = _value_spec(m, cv, items, root, render, params or {}, dataset=dataset)
        if source and source not in sources:
            sources.append(source)
        lines += [x for x in own if x not in lines]   # several specs on one undelivered table say it once
    return '; '.join(sources) or None, lines


def _is_reference(who, reference):
    """A brief line's name (a condition, maybe after a window or band) is the run's reference condition's."""
    return bool(reference) and (who == reference or who.endswith(' ' + reference))


# a number that stands alone: not the 48 of NIPBLKD_48h or the 2 of Mau2KD (a condition's name is part of the cell)
FIRST_NUMBER = re.compile(r'(?<![\w.])-?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:–-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)?(?![\w])')
SIZE = re.compile(r'(?<![\w.])\d+(?:\.\d+)?(?:kb|Mb|bp)(?!\w)')   # a size as card_value `bp` prints it: 20kb, 1.5Mb


def _brief_values(m, items, root, render, params, dataset=None):
    """The first screen's numbers of a measure: every card_value spec on the measure's main branch only (as its
    verdict is read), the specs' values for one line group (window × condition …) on one line, each after its label.
    The other branch, the per-sample values that a condition mean or a condition row stands for, stay on the full
    card. The lines of the reference (control) condition come after the others: the treated conditions' numbers are
    the answer, the control's only the ruler of them (a card whose first line was the control's gave the control as the
    card's reading, 11-16). Returns (source, lines, heads): heads = [(name, first numeric reading, its table)],
    the treated ones first, for the headline."""
    sources, merged, empty, cells = [], {}, [], {}
    reference = _reference(params or {})
    for cv in _specs(m):
        source, _, entries = _value_spec(m, cv, items, root, render, params or {}, brief=True, dataset=dataset)
        if source and source not in sources:
            sources.append(source)
        if not entries and not cv.get('optional') and cv['table'] not in {e[0] for e in empty}:
            empty.append((cv['table'], f"- {cv['table']} has no rows of this measure" if source else f"- {cv['table']} was not delivered this time"))
        for who, text, cell in entries:
            merged.setdefault(who, []).append(text)
            if cv.get('bp') and SIZE.search(cell):   # a size column's number is the size (20kb), not a stray number of a reason beside it
                cells.setdefault(who, (SIZE.search(cell).group(), cv['table']))
            elif FIRST_NUMBER.search(cell):
                cells.setdefault(who, (cell, cv['table']))
    order = sorted(merged, key=lambda who: _is_reference(who, reference))   # stable: the table's order inside each side
    lines = [f"- {who + ': ' if who else ''}{'; '.join(merged[who])}" for who in order]
    heads = [(who, *cells[who]) for who in order if who in cells]
    return '; '.join(sources) or None, _capped(lines, 'the full card') + [e[1] for e in empty], heads


BRANCH_EN = {'main': 'full depth', 'depth': 'same depth'}
# full depth and same depth both ran and give opposite verdicts (or classes of a combined verdict): the item is not read either way.
# Not "unavailable", which is kept for a branch the data could not give at all (receipt["unavailable"])
DISAGREE = 'depth branches disagree'


def _branches(spec, item, root, params, prune):
    """[(branch, rows)] of a card_value: the rows the spec picks (as _select), split by depth branch (full depth
    first; an empty branch is full depth), or [(None, rows)] for a table without a branch column."""
    rows = [r for r in _rows(Path(root) / item['path']) if _matches(r, spec.get('where') or {})]
    reference = _reference(params)
    if spec.get('reference') and reference is not None:
        rows = _by_reference(rows, spec['reference'], reference, params)
    rows = prune(rows)
    if not rows or 'branch' not in rows[0]:
        return [(None, rows)]
    on = lambda r: r['branch'] or 'main'
    return [(b, [r for r in rows if on(r) == b]) for b in ('main', 'depth') if any(on(r) == b for r in rows)]


def _label(cv, rows):
    """A card_value's label for one line, its {column} fields filled from the line's own rows (registry `words`:
    {column: {value: text}}; several values joined by ' / '): what the line reads is said from the table this run
    wrote, not fixed in the registry (a set called on the pooled control map or on each replicate, 11-15)."""
    def fill(match):
        column = match.group(1)
        values = list(dict.fromkeys(r.get(column, '') for r in rows if not _empty(r.get(column))))
        words = (cv.get('words') or {}).get(column) or {}
        return ' / '.join(str(words.get(v, v)) for v in values) or f'{column} not given'
    return re.sub(r'\{(\w+)\}', fill, cv['label'])


def _whole(x):
    return str(int(x)) if float(x).is_integer() else num(str(x))


def _cell(cv, rows, brief=False):
    """One name's value (or an unnamed line's): the cell, its range over several rows (seeds: 'N seeds'), the
    numerator and denominator after it."""
    spec = cv['value']
    have = [r for r in rows if not _empty(r.get(spec))]
    if not have:
        return _missing(rows, spec)
    gone = [r for r in rows if _empty(r.get(spec))]
    rows = have
    cells = [r.get(spec, '') for r in rows]
    try:
        text = _lo_hi_bp(rows, spec) if spec in (cv.get('bp') or []) else _lo_hi([{'v': c} for c in cells], 'v', 'v')
    except ValueError:
        return ', '.join(dict.fromkeys(cells))
    seeds = {r.get('depth_seed') for r in rows if not _empty(r.get('depth_seed'))}
    if len(set(cells)) > 1:
        text += f' ({len(seeds)} seeds)' if len(seeds) > 1 else f' ({len(rows)} rows)'
    if gone:   # e.g. one depth seed without a value: the range above is over the others
        text += f"; {len(gone)} more {'rows' if len(gone) > 1 else 'row'} {_missing(gone, spec)}"
    if cv.get('of'):
        a, b = cv['of']
        frac = lambda c: '–'.join(dict.fromkeys(_whole(float(r[c])) for r in rows if not _empty(r.get(c))))
        if frac(a) and frac(b):
            text += f' ({frac(a)}/{frac(b)})'
    if cv.get('interval'):   # the value's interval from two columns of the same rows (a bootstrap interval)
        low, high = cv['interval']
        ends = _lo_hi(rows, low, low), _lo_hi(rows, high, high)
        if all(e != '—' for e in ends):
            text += f" ({cv.get('interval_label', 'interval')} {ends[0]} to {ends[1]})"
    for label, column in cv.get('also') or []:   # other numbers of the same rows, each after its label
        text += f'; {label} {_lo_hi(rows, column, column)}'
    if cv.get('baseline'):
        low_high = None if brief else cv.get('baseline_range')   # the first screen: the baseline's mean; its range on the full card
        span_ = f", {_lo_hi(rows, *low_high)}" if low_high else ''
        text += f" ({cv.get('baseline_label', 'random')} {_lo_hi(rows, cv['baseline'], cv['baseline'])}{span_})"
    return text


def _said(cv, rows, keys, brief=False):
    """A line's value on one branch: named rows (each) one by one, else the cell of all of them; brief with `mean`:
    the mean over the names and their range (each name's value on the full card)."""
    spec = cv['value']
    if isinstance(spec, dict) and 'count' in spec:
        return str(len(rows))
    if isinstance(spec, dict) and 'counts' in spec:
        by_seed = {}
        for r in rows:
            by_seed.setdefault(r.get('depth_seed', ''), []).append(r)
        rng = lambda counts: '–'.join(str(c) for c in sorted(set(counts)))
        gone = ''
        if isinstance(spec['counts'], dict):
            # a table that already holds one count per class (a column each) and the total: the line's row per seed.
            # A seed whose counts are empty (NaN: e.g. no noise bound, so nothing is classed) is not a seed of
            # zeros: it is said to be unestimable, with the table's reason (pair_classes, 11-15 variant runs)
            columns = [*spec['counts'], spec['total']]
            full = {k: rs for k, rs in by_seed.items() if all(not _empty(r.get(c)) for r in rs for c in columns)}
            empty = [r for k, rs in by_seed.items() if k not in full for r in rs]
            if not full:
                return _missing(empty)
            if empty:
                gone = f"; {len(by_seed) - len(full)} seeds {_missing(empty)}"
            by_seed = full
            per_seed = {k: {c: sum(int(float(r[c])) for r in rs) for c in columns} for k, rs in by_seed.items()}
            parts = [f"{label} {rng([v[c] for v in per_seed.values()])}" for c, label in spec['counts'].items()]
            if spec.get('other'):
                parts.append(f"{spec['other']} {rng([v[spec['total']] - sum(v[c] for c in spec['counts']) for v in per_seed.values()])}")
            totals = [v[spec['total']] for v in per_seed.values()]
        else:
            present = list(dict.fromkeys(r[spec['counts']] for r in rows))
            names = dict(spec.get('names') or {v: v for v in present})
            if not any(str(v) in present for v in names):
                names = {}   # none of the named classes occurs (e.g. every position no_noise_bound): no row of zeros
            # a value the line does not name is counted in a bucket of its own, its meaning said, so the parts add
            # up to the total (one control replicate made every position no_noise_bound and the line read
            # "weakened 0, within noise 0, strengthened 0")
            names.update({v: UNNAMED_CLASSES.get(v, OTHER_CLASS.format(v=v)) for v in present
                          if v not in {str(k) for k in names}})
            parts = [f"{label} {rng([sum(r[spec['counts']] == str(v) for r in rs) for rs in by_seed.values()])}"
                     for v, label in names.items()]
            totals = [len(rs) for rs in by_seed.values()]
        return (', '.join(parts) + f" (total {rng(totals)}" + (f', {len(by_seed)} seeds)' if len(by_seed) > 1 else ')')
                + gone)
    if isinstance(spec, dict):
        # a share over the rows that have the column: an empty cell is neither the value nor another one
        have = [r for r in rows if not _empty(r.get(spec['share']))]
        if not have:
            return _missing(rows, spec['share'])
        k = sum(r.get(spec['share']) == str(spec['equals']) for r in have)
        gone = [r for r in rows if _empty(r.get(spec['share']))]
        return f'{num(str(k / len(have)))} ({k}/{len(have)})' + (f'; {len(gone)} more {_missing(gone, spec["share"])}' if gone else '')
    each = cv.get('each', 'sample')
    cols = (each if isinstance(each, list) else [each]) if each else []
    name = lambda r: '→'.join(str(r.get(c, '')) for c in cols if not _empty(r.get(c)))
    if not cols or any(c in keys or c not in rows[0] for c in cols) or not any(name(r) for r in rows):
        return _cell(cv, rows, brief)
    named = {}
    for r in rows:
        named.setdefault(name(r), []).append(r)
    # a name whose rows have no value (e.g. a sample's loop length with 0 loops) is said, never dropped: the mean
    # and range are over the names that have one
    value_of = lambda rs: [float(r[spec]) for r in rs if not _empty(r.get(spec))]
    gone = {n: rs for n, rs in named.items() if not value_of(rs)}
    unsaid = '; '.join(f'{n} {_missing(rs, spec)}' for n, rs in gone.items())
    valued = {n: rs for n, rs in named.items() if n not in gone}
    if brief and len(valued) > 1 and all(c.startswith('sample') for c in cols):
        # names that are samples (or sample pairs) are the line's replicates: the condition's level is their mean
        # (registry mean) or their range, each sample on the full card; other names (e.g. a peak set's condition)
        # are what the line compares and stay
        means = [sum(value_of(rs)) / len(value_of(rs)) for rs in valued.values()]
        show = bp if spec in (cv.get('bp') or []) else (lambda x: num(str(x)))   # card_value bp: sizes as 20kb
        lo_hi = (lambda a, b: a if a == b else f'{a}–{b}')(show(min(means)), show(max(means)))
        # the condition mean is the number of the condition; the two numbers beside it are single samples (an engine run
        # quoted the lowest sample, 5.19, as the Control mean 5.66, 2026-11-16)
        text = (f"condition mean {show(sum(means) / len(means))} ({len(valued)} samples; lowest "
                f"{show(min(means))}, highest {show(max(means))})" if cv.get('mean')
                else f"{lo_hi} ({len(valued)} samples)")
        return text + (f'; {unsaid}' if unsaid else '')
    text = ', '.join(f'{n} {_cell(cv, rs, brief)}' for n, rs in named.items())
    if cv.get('mean') and len(valued) > 1:
        means = [sum(value_of(rs)) / len(value_of(rs)) for rs in valued.values()]
        show = bp if spec in (cv.get('bp') or []) else (lambda x: num(str(x)))
        text += f'; condition mean {show(sum(means) / len(means))}' + (f' (without {", ".join(gone)})' if gone else '')
    return text


NOT_QC_TAG = ' [not a QC reading here]'


def _assembly_chroms(assembly):
    """The chromosomes a whole-genome reading needs: every autosome and X of the assembly's chromosome table
    (references/assemblies/<assembly>.yaml), written without the chr prefix; None when the assembly is not registered."""
    import yaml
    path = HERE.parent / 'references' / 'assemblies' / f'{assembly}.yaml'
    table = yaml.safe_load(path.read_text()) if path.is_file() else None
    if not table or not table.get('chromsizes'):
        return None
    sizes = table['chromsizes']
    sizes = sizes.get('chromsizes', sizes) if isinstance(sizes, dict) else {}
    return {str(c).removeprefix('chr') for c in sizes} - {'Y', 'M', 'MT'}


def _not_qc(cv, items, root, dataset):
    """For a number that is only a quality reading on the whole genome (registry card_value `whole_genome_only`:
    {table, where, column, why}): the words that go behind each of its lines when the matrices lack chromosomes of the
    assembly, else None. The cis fraction is the case: with only some chromosomes in the file most contacts are cis
    by construction (registry bias of sample_qc, `why` quotes it)."""
    spec = cv.get('whole_genome_only')
    assembly = (getattr(dataset, 'raw', None) or {}).get('assembly')
    item = next((i for i in items if spec and i['table'] == spec['table']), None)
    needed = _assembly_chroms(assembly) if assembly else None
    path = Path(root) / item['path'] if item else None
    if not needed or not path or not path.is_file():
        return None
    held = {r[spec['column']].removeprefix('chr') for r in _rows(path) if _matches(r, spec.get('where') or {})}
    if needed <= held:
        return None
    order = lambda c: (not c.isdigit(), int(c) if c.isdigit() else 0, c)
    return (f"NOT a QC reading here: the matrices hold only chr{', chr'.join(sorted(held & needed, key=order)) or '(none)'} "
            f"of the {assembly} genome's {len(needed)} chromosomes (without Y and the mitochondrial one); {spec['why']}")


def _against(m, cv, rows, root):
    """What follows a line's own number (registry card_value `against`, only on a line that has one): where it comes
    from, then another measure's numbers for the same rows_by key, with where those come from.
    against: {measure, table, where, value, label, difference, spread, source}; source on the card_value and on
    `against` is the table column naming the loop source (detector and resolution) a number is a count of, which is
    printed after the numbers. Then: each of that measure's samples by name, on the branch of the line's own rows (an
    empty branch is full depth); this number minus their mean, only when both sides are the same source (a count read from
    registered HiCCUPS calls at several resolutions is not a count of the same thing as one cooltools dots calls on a
    merged map at the analysis resolution, so their difference is not given); and how far apart those samples are
    themselves (max − min, |log2| of max / min). The loop count on a condition's merged map beside each replicate's own
    count: how many more the merged map calls when it is the same kind of count, against how much the replicates
    already differ."""
    a = cv['against']
    sources = lambda rs, spec: list(dict.fromkeys(r[spec['source']] for r in rs
                                                  if spec.get('source') and not _empty(r.get(spec['source']))))
    own_source = sources(rows, cv)
    head = f" ({' + '.join(own_source)})" if own_source else ''
    item = next((i for i in (m.get('borrowed') or {}).get(a['measure'], []) if i['table'] == a['table']), None)
    if not item:
        return f"{head}; {a['label']}: not computed this run"
    keys = [c for c in cv['rows_by'] if isinstance(c, str)]
    on = lambda r: r.get('branch') or 'main'
    branches = {on(r) for r in rows}
    key = {c: rows[0].get(c) for c in keys}
    theirs = [r for r in _rows(Path(root) / item['path']) if _matches(r, a.get('where') or {})
              and all(r.get(c) == v for c, v in key.items()) and on(r) in branches and _empty(r.get('depth_seed'))]
    named = {}
    for r in theirs:
        if not _empty(r.get(a['value'])):
            named.setdefault(r.get('sample', ''), float(r[a['value']]))
    if not named:
        return f"{head}; {a['label']}: no value for this line"
    their_source = sources([r for r in theirs if r.get('sample', '') in named], a)
    own = [float(r[cv['value']]) for r in rows if not _empty(r.get(cv['value']))]
    text = head + f"; {a['label']} " + ', '.join(f'{n} {num(str(v))}' for n, v in named.items())
    text += f" ({' + '.join(their_source)})" if their_source else ''
    if len(own) == 1 and own_source and own_source == their_source:
        mean = sum(named.values()) / len(named)
        text += f"; {a['difference']} {'+' if own[0] - mean > 0 else ''}{num(str(own[0] - mean))}"
    elif len(own) == 1:
        text += '; not subtracted: the two counts are not from the same loop source'
    lo, hi = min(named.values()), max(named.values())
    if len(named) > 1:
        ratio = 'one count is 0' if lo == 0 < hi else f"|log2| {num(str(math.log2(hi / lo)))}" if lo > 0 else 'both 0'
        text += f"; {a['spread']} {num(str(hi - lo))} ({ratio})"
    else:
        text += '; one sample, no spread'
    return text


def _value_spec(m, cv, items, root, render, params, brief=False, dataset=None):
    """(source, full lines, brief entries [(who, text)]) of one card_value spec; brief reads the measure's main
    branch only and a named line with `mean` as the mean and its range (the names on the full card)."""
    item = next((i for i in items if i['table'] == cv['table']), None)
    if not item:
        return None, [f"- {cv['table']} was not delivered this time"], []
    keys = [x for c in cv['rows_by'] for x in (c if isinstance(c, list) else [c])]

    def prune(rows):
        if cv.get('unpair'):
            rows = _unpaired(rows, cv['unpair'], keys)
        if isinstance(cv['value'], str) and cv.get('optional'):
            rows = [r for r in rows if not _empty(r.get(cv['value']))]   # an optional reading without values: no line
        if cv.get('pairs'):
            a, b = cv['pairs']
            seen, kept = set(), []
            for r in rows:
                key = frozenset((r[a], r[b]))
                if r[a] != r[b] and (key, r.get('branch'), r.get('depth_seed')) not in seen:
                    seen.add((key, r.get('branch'), r.get('depth_seed')))
                    kept.append(r)
            rows = kept
        return rows
    tag = NOT_QC_TAG if _not_qc(cv, items, root, dataset) else ''   # a whole-genome-only number on a partial genome
    where = cv.get('where') or item.get('where') or {}
    if cv.get('unpair'):   # the where reads the table's own columns, before unpairing
        where = {k: v for k, v in where.items() if k not in cv['unpair']}
    parts = _branches(dict(cv, where=where), item, root, params, prune)
    if brief:
        # the main branch first (the plan's choice), the other only when it reads
        # differently; each line at the condition's level (_said brief)
        if _planned(m) == 'depth':
            parts = sorted(parts, key=lambda x: x[0] != 'depth')
        said_by, rows_by = {}, {}
        for b, rows in parts:
            for who, rs in _grouped(cv, rows):
                said_by.setdefault(who, {})[b] = _said(cv, rs, keys, brief=True)
                rows_by.setdefault(who, []).extend(rs)
        entries = []
        support = {who: _support(_support_rows(cv, rows_by[who]), params) for who in said_by}
        shared = _shared_support(support)   # one support for every line: said once, beside the table, not on each line
        for who, said in said_by.items():
            texts = list(dict.fromkeys(said.values()))
            beside = _against(m, cv, rows_by[who], root) if cv.get('against') else ''
            entries.append((who, _label(cv, rows_by[who]) + ' ' + (('both branches ' if len(said) > 1 else '') + texts[0]
                            if len(texts) == 1 else '; '.join(f'{BRANCH_EN[b]} {t}' for b, t in said.items())) + beside + tag
                            + ('' if shared else support[who]), next(iter(said.values()))))
        branches = ' + '.join(BRANCH_EN[b] for b, _ in parts if b)
        return ' | '.join(x for x in (branches, cv['table'] + (f' {shared}' if shared else '')) if x), [], entries
    lines_by, rows_by = {}, {}
    for branch, rows in parts:
        for who, rs in _grouped(cv, rows):
            lines_by.setdefault(who, {})[branch] = _said(cv, rs, keys)
            rows_by.setdefault(who, []).extend(rs)
    lines = []
    support = {who: _support(_support_rows(cv, rows_by[who]), params) for who in lines_by}
    shared = _shared_support(support)
    for who, said in lines_by.items():
        texts = list(dict.fromkeys(said.values()))
        if len(texts) == 1:
            text = ('full depth = same depth ' if len(said) > 1 else '') + texts[0]
        else:
            text = '; '.join(f'{BRANCH_EN[b]} {t}' for b, t in said.items())
        beside = _against(m, cv, rows_by[who], root) if cv.get('against') else ''
        lines.append(f"- {who + ': ' if who else ''}{_label(cv, rows_by[who])} {text}{beside}{tag}"
                     f"{'' if shared else support[who]}")
    if not lines and not cv.get('optional'):
        lines = [f"- {cv['table']} has no rows of this measure"]
    branches = ' + '.join(BRANCH_EN[b] for b, _ in parts if b)
    return ' | '.join(x for x in (branches, cv['table'] + (f' {shared}' if shared else '')) if x), _capped(lines, cv['table']), []


def _reading_lines(m, items, root, render, params):
    """A rule-judged measure's machine verdict (registry verdict.reading: the rule made a column of a delivered table,
    one entry per rule): [{label, table, column, words, where?, reference?, rows_by, names?, clear?}].
    One line per rows_by group: with `clear` (the column value the rule asks of every row, e.g. every treated
    replicate above random), clear when every row of the line has it, else not clear, then how many rows read what;
    without it, the line's reading in words (several rows, e.g. seeds: whether they agree and the counts).
    Returns (source, lines, notes)."""
    lines, notes, sources = [], set(), []
    for spec in m['verdict'].get('reading') or []:
        item = next((i for i in items if i['table'] == spec['table']), None)
        if not item:
            lines.append(f"- {spec['label']}: {spec['table']} was not delivered this time")
            continue
        # rows without a reading stay: they are counted as unestimable, never dropped from the n of a tally
        branch, rows = _select(m, spec, item, root, render, params,
                               (lambda rows: [r for r in rows if not _empty(r.get(spec['column']))]) if spec.get('optional')
                               else (lambda rows: rows))
        source = ' | '.join(x for x in ('reads ' + BRANCH_EN[branch] if branch in BRANCH_EN else '', spec['table']) if x)
        if source not in sources:
            sources.append(source)
        words = {**NO_REPLICATES, **(spec.get('words') or {})}
        own, clear_any, same = [], False, []   # same: (who, said) of lines without details, to join when all read alike
        for who, rs in _grouped(spec, rows):
            counts = {}
            for r in rs:
                word = MISSING if _empty(r.get(spec['column'])) else words.get(r[spec['column']], r[spec['column']])
                counts[word] = counts.get(word, 0) + 1
            n = len(rs)
            tally = ', '.join(f'{w} {k}/{n}' for w, k in counts.items())
            seeds = len({r.get('depth_seed') for r in rs if not _empty(r.get('depth_seed'))})
            if all(_empty(r.get(spec['column'])) for r in rs):
                said = _missing(rs, spec['column'])
            elif 'clear' in spec and all(r[spec['column']] in NO_REPLICATES for r in rs):
                said = NO_REPLICATES['no_replicates']
            elif 'clear' in spec:
                clear = all(r[spec['column']] == str(spec['clear']) for r in rs)
                said = f"{'clear' if clear else 'not clear'} ({tally})"
            elif len(counts) == 1:
                said = next(iter(counts)) + (f' ({seeds} seeds agree)' if seeds > 1 else f' ({n} rows agree)' if n > 1 else '')
            else:
                said = f"not consistent ({tally})"
                notes.add('the depth seeds disagree' if seeds > 1 else 'the rows of one line read differently')
            details = list(dict.fromkeys(r[spec['detail']] for r in rs if spec.get('detail') and not _empty(r.get(spec['detail']))))
            # the pairs a bar is set by (registry `bars`: [[label, pair column, value column]]): which pair of samples
            # the threshold of the verdict comes from, with its value, so "not separable" is read against that pair
            for label, pair_column, value_column in spec.get('bars') or []:
                shown = list(dict.fromkeys(f"{r[pair_column]} ({num(r[value_column])})" for r in rs
                                           if not _empty(r.get(pair_column)) and not _empty(r.get(value_column))))
                if shown:
                    details.append(f"{label} {', '.join(shown)}")
            own.append(f"- {who + ': ' if who else ''}{spec['label']} {said}" + (f" ({'; '.join(details)})" if details else ''))
            same.append((who, said) if who and not details else None)
            clear_any = clear_any or ('clear' in spec and all(r[spec['column']] == str(spec['clear']) for r in rs))
        if not own and spec.get('optional'):   # a reading the registry marks optional: no rows, no line
            continue
        if len(own) > 2 and None not in same and len({said for _, said in same}) == 1:
            # every group reads the same (e.g. each time point "only one sample"): one line naming them all
            own = [f"- {spec['label']} {same[0][1]}, all {len(same)}: {', '.join(who for who, _ in same)}"]
        lines += _capped(own, spec['table']) if own else [f"- {spec['label']}: {spec['table']} has no rows of this measure"]
        # a reading the field expects to be clear (registry `expected`): when no line of it is, the inputs are the
        # likelier cause, said on the card
        if own and (spec.get('expected') or {}).get('when_none_clear') and not clear_any:
            lines.append('- ' + spec['expected']['when_none_clear'])
    # a table named once: a reading without rows (optional) has no branch of its own, the other reading of it says it
    sources = [x for x in sources if not any(y != x and y.endswith(' | ' + x) for y in sources)]
    return '; '.join(sources), lines, notes


def _item(items, table):
    return next((i for i in items if i['table'] == table or i['table'].endswith('/' + table)), None)


def _main_rows(m, rows, render):
    """The rows a card reads: the measure's main branch (_branch_of) and, with several seeds, the merged row."""
    if rows and 'branch' in rows[0]:
        branch = _branch_of(m, rows, render)
        rows = [r for r in rows if (r.get('branch') or 'main') == branch]
        merged = [r for r in rows if _empty(r.get('depth_seed'))]
        if branch == 'depth' and merged:
            rows = merged
    return rows


def _course_lines(m, items, root, render, ruler=None):
    """The measure's time course on its main branch (trajectory_steps summary, when condition_order was given): one
    line per analysis, its shape (monotonic / plateau / non-monotonic / no change) and how clear it is."""
    item = _item(items, 'trajectory_steps/summary.tsv')
    path = Path(root) / item['path'] if item else None
    if not path or not path.is_file():
        return []
    # every course of a run shares trajectory_steps' tables, one analysis each: the delivered item's where, else
    # the analysis of the measure's verdict (or of the measure its course is, course_of)
    key = m.get('course_of') or (m['verdict'].get('result_key') if isinstance(m.get('verdict'), dict) else None)
    where = item.get('where') or ({'analysis': key} if key else {})
    rows = [r for r in _rows(path) if _matches(r, {k: v for k, v in where.items() if k in r or k != 'analysis'})]
    if not rows or 'shape' not in rows[0]:
        return []
    out = []
    for r in _main_rows(m, rows, render):
        calls = r['calls'].split()
        moving = [c for c in calls if c in ('up', 'down')]
        shape = SHAPE.get(r['shape'], r['shape'])
        if r['shape'] in ('monotonic', 'plateau') and moving:
            shape += (' increase' if moving[0] == 'up' else ' decrease') if r['shape'] == 'monotonic' else \
                f" ({'rises' if moving[0] == 'up' else 'falls'} on some steps, holds on the others)"
        tier = {'clear': 'clear', 'marginal': 'marginal: a step that decides the shape is within its replicate-pair '
                'range, so the shape could change', 'not_clear': 'not clear',
                'weak': 'weak evidence: a step has a condition with a single sample'}.get(r['strength'], r['strength'])
        who = ident(r)
        out.append(f"- Trend{' ' + who if who else ''} over {r['order']}: {shape}, {tier} (steps: {', '.join(calls)})")
    return out + _step_lines(m, items, root, render, where, ruler or {})


def _between_lines(m, items, root, render, chosen=None):
    """Two conditions compared with each other (pair_contrast between.tsv, switch between_conditions), one line per pair
    and analysis, in the words of the verdict against the control: the table of the same rule, ruler and strength, its
    reference_condition the first of the two named. Nothing without the table or rows of this measure."""
    v = m.get('verdict')
    item = next((i for i in items if i['table'].endswith('pair_contrast/between.tsv')), None)
    if not (isinstance(v, dict) and v.get('by') == 'pair_contrast' and item):
        return []
    path = Path(root) / item['path']
    rows = _picked(_rows(path), item.get('where'), v['result_key']) if path.is_file() else []
    if not rows:
        return []
    branch = _branch_of(m, rows, render, chosen)
    several = len({r['analysis'] for r in rows}) > 1
    out = ['Two conditions compared with each other (the rule, ruler and words of the verdict against the control):']
    for r in _combined(rows, branch):
        said = _tier(r) if _graded(r) else PAIR.get(r['verdict'], r['verdict'])
        within = f"within {r['reference_condition']} {_lo_hi([r], 'within_reference_min', 'within_reference_max')}"
        if r.get('within') != 'reference':
            within += f"; within {r['condition']} {_lo_hi([r], 'within_condition_min', 'within_condition_max')}"
        noise = '' if _empty(r.get('noise')) else f", {_range_word(r)} {num(r['noise'])}"
        out.append(f"- {r['reference_condition']} against {_who(r, several)}: {said} | across {_lo_hi([r], 'across_min', 'across_max')}; "
                   f"{within} | margin {num(r['margin'])}{noise}"
                   + (f" | {r['evidence']}" if not _empty(r.get('evidence')) else ''))
    return out if len(out) > 1 else []


def _step_lines(m, items, root, render, where, ruler):
    """One line per course (analysis, window ...): each step's two condition means, the step on the scale of the
    ruler (registry pair_value: |log2 ratio| when that is a log2 ratio, else the difference) beside the plain
    difference of the means, and the replicate-pair spreads of the verdict lines on the same scale. A step whose
    conditions have a single sample has no ruler of its own (trajectory_steps says no_replicates): the range is then
    named as the reference condition's, for orientation, not a verdict. The listed numbers (means) and the ruler are
    on different scales for a ratio-valued measure, and a reader sets the plain difference against the log2 ruler
    unless the card gives both (the Nakato 2023 time course, 2026-11-16)."""
    item = _item(items, 'trajectory_steps/steps.tsv')
    path = Path(root) / item['path'] if item else None
    kind = render.pair_scale(m)
    if not path or not path.is_file() or kind is None:
        return []
    rows = [r for r in _rows(path) if _matches(r, {k: v for k, v in where.items() if k in r or k != 'analysis'})]
    out = []
    for group in dict.fromkeys(ident(r) for r in rows):
        steps = [r for r in _main_rows(m, [r for r in rows if ident(r) == group], render) if not _empty(r.get('mean_from'))]
        if not steps:
            continue
        said = []
        for r in steps:
            a, b = float(r['mean_from']), float(r['mean_to'])
            ratio = f"|log2 ratio| {num(str(abs(math.log2(b / a))))}, " if kind == 'log2' and a > 0 and b > 0 else ''
            said.append(f"{r['from_condition']} -> {r['to_condition']} {num(r['mean_from'])} -> {num(r['mean_to'])} "
                        f"({ratio}difference {num(r['change'])})")
        noise = ruler.get((steps[0]['analysis'], group)) or []
        beside = (f"; the replicate-pair spreads of the verdict lines, on the ruler's scale, are {span(str(min(noise)), str(max(noise)))}"
                  + ('; steps between single samples have no ruler of their own, the range is for orientation, not a verdict'
                     if any(r.get('verdict') in NO_REPLICATES for r in steps) else '')) if noise else ''
        out.append(f"- Steps{' ' + group if group else ''} (condition means, then the step in the ruler's scale and as a plain "
                   f"difference): {'; '.join(said)}{beside}")
    return out


def _directions(m, items, root, render, params):
    """{condition: text} where the measure's statistics of the same per-sample quantity (registry `statistics`:
    {table, key, value, names: {key value: name}}) move in opposite directions against the reference condition
    (condition mean of each statistic minus the reference's): a change of the judged one is then not clear."""
    spec = m.get('statistics')
    item = _item(items, spec['table']) if spec else None
    reference = _reference(params)
    if not item or reference is None or not (Path(root) / item['path']).is_file():
        return {}
    rows = [r for r in _rows(Path(root) / item['path']) if r.get(spec['key']) in spec['names']
            and not _empty(r.get(spec['value']))]
    rows = _main_rows(m, rows, render)
    means = {}
    for r in rows:
        means.setdefault((r['condition'], r[spec['key']]), []).append(float(r[spec['value']]))
    mean = {k: sum(v) / len(v) for k, v in means.items()}
    out = {}
    for condition in {c for c, _ in mean} - {reference}:
        signs = {}
        for key, name in spec['names'].items():
            if (condition, key) in mean and (reference, key) in mean:
                d = mean[condition, key] - mean[reference, key]
                if d:
                    signs.setdefault('down' if d < 0 else 'up', []).append(name)
        if len(signs) == 2:
            out[condition] = (f"the statistics move in opposite directions against {reference} ("
                              + '; '.join(f"{' and '.join(v)} {k}" for k, v in signs.items()) + ')')
    return out


def _reading_means(m, spec, items, root, render):
    """{(analysis label, condition): mean} of one reading (registry `readings`: {table, where, value, name, unpair?}) on the
    measure's main branch (all seeds' rows), or None when its table was not delivered. The label is ident() of the
    row (e.g. the distance band of a per-range reading), '' for one number per sample."""
    item = _item(items, spec['table'])
    if not item or not (Path(root) / item['path']).is_file():
        return None
    rows = [r for r in _rows(Path(root) / item['path']) if _matches(r, spec.get('where') or {})]
    if spec.get('unpair'):   # a pair table read as one row per sample, as card_value's unpair
        rows = _unpaired(rows, spec['unpair'], [])
    rows = [r for r in rows if not _empty(r.get('sample')) and not _empty(r.get(spec['value']))]
    by = {}
    for r in _main_rows(m, rows, render):
        by.setdefault((ident(r), r['condition']), []).append(float(r[spec['value']]))
    return {c: sum(v) / len(v) for c, v in by.items()}


def _track_samples(spec, samples, rows, reference):
    """The samples whose map the grouping track of a reading is called on (registry readings.<k>.track or e1_used.track:
    {step?, inputs?}): the receipt's samples (how.samples) of the template inputs named in `inputs` (the control
    matrices the pooled map is merged from, e.g. reference_matrices) or of the steps whose id ends with `step`, else the
    reference condition's samples in the reading's own table; None when the reading has no shared track."""
    track = spec.get('track')
    if not track:
        return None
    named = sorted({s for k, v in samples.items() if k in (track.get('inputs') or [])
                    or (track.get('step') and (k == track['step'] or k.endswith('.' + track['step']))) for s in v})
    if named:
        return named
    return sorted({r['sample'] for r in rows if r.get('condition') == reference and not _empty(r.get('sample'))})


def _whose(members, reference):
    """Whose map a shared track is called on, in words: "one map pooled from A, B (control condition C)"."""
    if not members:
        return 'the pooled control map' + (f" (control condition {reference})" if reference else '')
    whose = (f"{members[0]}'s map" if len(members) == 1 else f"one map pooled from {', '.join(members)}")
    return whose + (f" (control condition {reference})" if reference else '')


def _reading_name(spec, samples, rows, reference):
    """A reading's name on the card, with the samples whose E1 groups the bins when it is one shared track."""
    members = _track_samples(spec, samples, rows, reference)
    if members is None:
        return spec['name']
    return f"{spec['name']} = {_whose(members, reference)}"


def _e1_line(m, items, root, params, samples):
    """Which E1 track the measure's numbers and verdict read (registry `e1_used`: {says, track?, table?}): one line
    "E1 used: …", the shared track's samples filled into {pooled} (_track_samples; `table` gives the fallback rows),
    so every compartment card says whether it reads each sample's own E1 or one pooled control map's."""
    spec = m.get('e1_used')
    if not spec:
        return []
    reference = _reference(params)
    item = _item(items, spec['table']) if spec.get('table') else None
    rows = _rows(Path(root) / item['path']) if item and (Path(root) / item['path']).is_file() else []
    members = _track_samples(spec, samples or {}, rows, reference) if spec.get('track') else None
    return ['E1 used: ' + spec['says'].replace('{pooled}', _whose(members, reference))]


def _secondaries(spec):
    """The secondary readings of a registry `readings` entry: one spec, or a list of them (loop strength: the centre
    O/E with two readings over the loop's local background)."""
    second = spec.get('secondary')
    return second if isinstance(second, list) else [second] if second else []


def _readings(m, items, root, render, params, samples=None):
    """Lines of a measure read several ways (registry `readings: {primary: spec, secondary: spec or [spec, ...]}`,
    each spec {table, where, value, name, short?, track?, why?}): one line naming the primary reading (with the
    samples whose E1 groups the bins, `track`), why it is primary and the delivered secondaries, then for each secondary and condition one line
    when it and the primary move in opposite directions against the reference condition (the conclusion then depends
    on the reading; not said when both are within replicate variation), and one when the two are graded differently
    by the replicate rule (_reading_grades). Nothing when the primary table was not delivered."""
    spec = m.get('readings')
    if not spec:
        return []
    primary = _reading_means(m, spec['primary'], items, root, render)
    # the verdict lines above it are the primary reading's: said in so many words, so the two are not mixed up
    said = 'Readings (the verdict lines above are the primary)' if isinstance(m.get('verdict'), dict) else 'Readings'
    if primary is None:
        return []
    delivered = [(o, means) for o in _secondaries(spec)
                 for means in [_reading_means(m, o, items, root, render)] if means is not None]
    reference = _reference(params)
    item = _item(items, spec['primary']['table'])
    rows = _rows(Path(root) / item['path'])
    first = _reading_name(spec['primary'], samples or {}, rows, reference)
    why = f". Primary because {spec['primary']['why']}" if spec['primary'].get('why') else ''
    if not delivered:
        return [f"{said}: {first} ({spec['primary']['table']}); the secondary was not delivered{why}"]
    lines = [f"{said}: {first} ({spec['primary']['table']}); "
             + '; '.join(f"{o['name']} ({o['table']})" for o, _ in delivered) + why]
    word = lambda d: 'up' if d > 0 else 'down'
    quiet = _both_within(m, spec, items, root, render)
    name = lambda x: x.get('short') or x['name']
    same, graded_all = [], True
    for second, secondary in delivered:
        # readings of two different quantities (e.g. a slope and a contact share) have no common direction: only
        # their grades are compared (registry readings.compare_direction false)
        pairs = sorted(k for k in set(primary) & set(secondary) if k[1] != reference
                       and (k[0], reference) in primary and (k[0], reference) in secondary) \
            if reference is not None and spec.get('compare_direction', True) else []
        for label, condition in pairs:
            ref = (label, reference)
            a, b = primary[(label, condition)] - primary[ref], secondary[(label, condition)] - secondary[ref]
            if a and b and (a > 0) == (b > 0):
                same.append(f"{' '.join(x for x in (condition, label) if x)} {word(a)}")
            # two readings both within replicate variation have no direction to disagree on (seen 11-15 on loop
            # strength: centre O/E 3.75 -> 3.73 against P2LL 1.81 -> 1.82, both no clear change)
            if a and b and (a > 0) != (b > 0) and (label, condition) not in quiet.get(second.get('contrast'), set()):
                who = ' '.join(x for x in (condition, label) if x)
                lines.append(f"- {who}: the two readings move in opposite directions against {reference} "
                             f"({name(spec['primary'])}: {word(a)}, mean {num(str(primary[ref]))} -> "
                             f"{num(str(primary[(label, condition)]))}; {name(second)}: {word(b)}, mean "
                             f"{num(str(secondary[ref]))} -> {num(str(secondary[(label, condition)]))}); whether {m['title'].lower()} "
                             f"rose or fell depends on the reading")
        lines += _reading_grades(m, spec, items, root, render, second=second)
        graded_all = graded_all and bool(_reading_grades(m, spec, items, root, render, every=True, second=second))
    # where the readings disagree, how to report it (registry readings.disagree): both, each with its own words, the
    # primary first; where they agree on every judged condition, one line saying so
    if len(lines) > 1 and spec.get('disagree'):
        lines.append(f"- How to report it: {spec['disagree']}")
    elif len(lines) == 1 and spec.get('agree') and graded_all:
        lines.append(f"- {spec['agree']}")
    elif len(lines) == 1 and same and len(delivered) == 1:   # no grade to compare (no replicates): only the direction
        lines.append(f"- The two readings move the same way against {reference} ({'; '.join(same)} on both); "
                     "no grade to compare (see the verdict lines)")
    return lines


def _both_within(m, spec, items, root, render):
    """{secondary contrast key: {(label, condition)}} where the primary and that secondary reading are both judged
    within replicate variation on the primary's branch (registry readings.<k>.contrast); empty without the verdicts."""
    item = next((i for i in items if i['table'].endswith('pair_contrast/contrast.tsv')), None)
    key = spec['primary'].get('contrast')
    if not key or not item or not (Path(root) / item['path']).is_file():
        return {}
    rows = _rows(Path(root) / item['path'])
    primary = [r for r in rows if r.get('analysis') == key]
    branch = _branch_of(m, primary, render)
    within = lambda rs: {(ident(r), r['condition']) for r in _combined(rs, branch) if r.get('verdict') in WITHINS}
    base = within(primary)
    return {o.get('contrast'): base & within([r for r in rows if r.get('analysis') == o.get('contrast')])
            for o in _secondaries(spec) if o.get('contrast')}


def _reading_grades(m, spec, items, root, render, every=False, second=None):
    """The primary and one secondary reading (`second`, by default the registry's only one), each judged against its
    own replicate variation by the same rule (registry readings.<k>.contrast: the result_key of its pair_contrast
    verdict, measures/replicate_rule.yaml strength): for each condition, when the two readings' grades differ (e.g.
    clear change and marginal), one line saying so with both margins and ranges; the same grade with a different size
    is not said (the lead 11-15: no ratio threshold, the range rule decides), nor two grades both within replicate
    variation; a grade is the one its verdict line says (the weaker depth branch, _marginal_twin). every: the
    conditions both readings grade instead (to say that they agree)."""
    second = second or (_secondaries(spec) or [{}])[0]
    keys = [spec['primary'].get('contrast'), second.get('contrast')]
    item = next((i for i in items if i['table'].endswith('pair_contrast/contrast.tsv')), None)
    if not all(keys) or not item or not (Path(root) / item['path']).is_file():
        return []
    rows = _rows(Path(root) / item['path'])
    own = [[r for r in rows if r.get('analysis') == k] for k in keys]
    if not own[1]:
        return []
    branch = _branch_of(m, own[0], render)
    graded = [{(ident(r), r['condition']): r for r in _combined(o, branch)
               if _graded(r) or r['verdict'] in ('uncertain', 'not_evaluable')} for o in own]
    if every:   # rows with a grade on both readings (a side without replicates has none)
        return sorted(k for k in set(graded[0]) & set(graded[1])
                      if graded[0][k]['verdict'] not in NO_REPLICATES and graded[1][k]['verdict'] not in NO_REPLICATES)
    # each reading graded as its verdict line says it: the weaker of the two depth branches when both give the same
    # verdict (_contrast; seen 11-15: the centre O/E line said marginal from same depth, its grade comparison clear)
    other = 'main' if branch == 'depth' else 'depth'
    twins = [{(ident(r), r['condition']): r for r in _combined(o, other)} for o in own]
    weaker = lambda r, k, i: _marginal_twin(r, [twins[i][k]] if k in twins[i] else [])
    tier = lambda r, k, i: _tier(twins[i][k]) if weaker(r, k, i) else _tier(r)
    out = []
    for label, condition in sorted(set(graded[0]) & set(graded[1])):
        k = (label, condition)
        a, b = graded[0][k], graded[1][k]
        ta, tb = tier(a, k, 0), tier(b, k, 1)
        # both within replicate variation (marginal inside and within alike): both say no clear change, nothing to
        # report two ways (as the direction lines, _readings quiet)
        if ta != tb and not (a['verdict'] in WITHINS and b['verdict'] in WITHINS):
            ta, tb = [t + (f" (marginal on {BRANCH_EN[other]})" if weaker(r, k, i) else '')
                      for i, (t, r) in enumerate(((ta, a), (tb, b)))]
            who = ' '.join(x for x in (condition, label) if x)
            out.append(f"- {who}: the two readings are graded differently ({BRANCH_EN[branch]}; "
                       f"{spec['primary'].get('short') or spec['primary']['name'].split(',')[0]}: {ta}, {_margin_text(a)}; "
                       f"{second.get('short') or second['name'].split(',')[0]}: {tb}, {_margin_text(b)})")
    return out


def _few(m, items, root, render):
    """A note when some sample's statistic rests on few features (registry `features`: {table, where, value, what}):
    fewer than FEW (the n >= 30 convention for a normal approximation of a mean) on the branch the card reads."""
    spec = m.get('features')
    item = _item(items, spec['table']) if spec else None
    if not item or not (Path(root) / item['path']).is_file():
        return None
    rows = [r for r in _rows(Path(root) / item['path']) if _matches(r, spec.get('where') or {})]
    rows = _main_rows(m, rows, render)
    # a sample whose count is empty has no count (said as such), not 0 features
    few = sorted({(r['sample'], int(float(r[spec['value']]))) for r in rows
                  if not _empty(r.get(spec['value'])) and float(r[spec['value']]) < FEW}, key=lambda x: (x[1], x[0]))
    none = sorted({r['sample'] for r in rows if _empty(r.get(spec['value']))})
    if not few and not none:
        return None
    if not few:
        return f"No count of {spec['what']}: {', '.join(none)} ({MISSING}; see {spec['table']})"
    return (f"Few features: {', '.join([f'{s} {n}' for s, n in few] + [f'{s} without a count' for s in none])} {spec['what']}, fewer than {FEW}: a per-sample "
            f"median, mean or share from so few {spec['what']} is unstable (the usual n >= {FEW} for a normal "
            f"approximation of a mean); read changes of this measure as indicative")


FULL_ONLY = 'full depth only'
NOT_RUN = 'full depth only this time (same depth did not run)'
UNAVAILABLE = 'full depth only this time (same depth unavailable, the reason is at the top of the page)'
BOTH = 'full depth + same depth'
DEPTH_ONLY = 'same depth only this time'


def _own_rows(item, root):
    """The rows of a delivered table that belong to this measure: the delivered item's `where` on the columns the
    table has (a table several measures share, e.g. pair_contrast/contrast.tsv, keeps only this measure's rows)."""
    path = Path(root) / item['path']
    if not path.is_file() or path.suffix != '.tsv':
        return None
    with open(path, newline='') as f:
        reader = csv.DictReader(f, delimiter='\t')
        if 'branch' not in (reader.fieldnames or []):
            return None
        where = {k: v for k, v in (item.get('where') or {}).items() if k in reader.fieldnames}
        return [r for r in reader if _matches(r, where)]


def _depth(m, items, root, render, unavailable=False):
    """Which depth branches this measure's own delivered rows carry, for the card head: what the tables hold, never
    what the registry expects (findings3 no. 5: a QC card said full depth only beside a same-depth SCC). From every
    delivered table with a branch column, the measure's own rows (_own_rows): full depth + same depth (N seeds) /
    same depth only this time (N seeds; full depth did not run) / full depth only this time (same depth did not run,
    or unavailable: steps of this run were unavailable because of the data, receipt["unavailable"]) when the measure
    has a same-depth reading; full depth only when it has none and the tables carry no same-depth rows. The registry
    only decides which branch the card reads (_branch_of)."""
    seeds, main = set(), False
    for item in items:
        rows = _own_rows(item, root)
        for r in rows or []:
            # a table with no branch column of a measure defined at equal depth (depth_difference): its seeds are draws
            drawn = 'branch' not in r and m.get('equal_depth_definition') and not _empty(r.get('depth_seed'))
            if r.get('branch') == 'depth' or drawn:   # the merged row across seeds has depth_seed empty (NaN): not a seed
                seeds.add('?' if _empty(r.get('depth_seed')) else str(int(float(r['depth_seed']))))
            else:
                main = True
    n = len(seeds - {'?'}) or 1
    if seeds and not main:
        return f'{DEPTH_ONLY} ({n} seed{"s" if n > 1 else ""}; full depth did not run)'
    if seeds:
        return f'{BOTH} ({n} seed{"s" if n > 1 else ""})'
    if not render.depth_reading(m) and not m.get('equal_depth_definition'):
        return FULL_ONLY
    return UNAVAILABLE if unavailable else NOT_RUN


def defined_depth(depth, reason):
    """The head of a measure computed at equal depth as part of its definition (receipt depth_reads `definition`):
    what it is computed on and how many draws its rows hold, not a same-depth check of a comparison."""
    drawn = re.search(r'\((\d+) seeds?', depth)
    n = int(drawn.group(1)) if drawn else 0
    if not n:
        return f'{reason}; no equal-depth rows this time'
    return (f"{reason} ({n} draw{'s' if n > 1 else ''}" + ('; full depth beside it)' if depth.startswith(BOTH) else ')'))


POSITION_COLUMNS = ({'chrom', 'start'}, {'chrom1', 'start1'}, {'feature_id'})


def _positions(m, items, root):
    """The measure's delivered tables with a row per genomic position (coordinate columns chrom/start, chrom1/start1
    or feature_id): where the request 'which boundaries / loops / bins changed' is answered row by row."""
    out = []
    for item in items:
        path = Path(root) / item['path']
        if not path.is_file() or item['table'].startswith('plots/'):
            continue
        with open(path, newline='') as f:
            first = next(csv.DictReader(f, delimiter='\t'), None) or {}
        # a summary table may carry the columns empty (e.g. a common-support region); a position table fills them
        if any(cols <= first.keys() and not any(_empty(first[c]) for c in cols) for cols in POSITION_COLUMNS) \
                and item['table'] not in out:
            out.append(item['table'] + _levels(path, first))
    return out


def _levels(path, first):
    """What a position table's rows are when it holds both levels: rows of a condition (the `sample` cell empty: the
    condition's own row, e.g. retained in all / any replicate) and rows of a sample (the `sample` cell filled), the
    same position repeated at each level. Said by the card so that a count over every row is not read as a count of
    positions, which counted each position once per level (Nora, 2026-11-16: a boundary set built from every row, noticed
    only afterwards). '' when the table has one level."""
    if not {'sample', 'condition'} <= first.keys():
        return ''
    with open(path, newline='') as f:
        cells = [_empty(r.get('sample')) for r in csv.DictReader(f, delimiter='\t')]
    if all(cells) or not any(cells):
        return ''
    return (f" [two levels of row: {sum(cells)} condition rows (`sample` empty: the condition's own row) and {len(cells) - sum(cells)} "
            f"sample rows (`sample` filled{'; the `level` column says which' if 'level' in first else ''}), each position repeated at each "
            f"level: count or filter one level, not both]")


def _why(m, branch, render, chosen=None):
    """Why the card reads this branch when both ran: the plan's reason (receipt["depth_reads"][measure]["reason"], e.g.
    the depth difference is within replicate variation); else (no plan choice, or the plan's branch has no rows) that
    it is the only branch with rows, or that the measure is defined there."""
    c = chosen or m.get('depth_read') or {}
    if c.get('reason') and (c.get('branch') or branch) == branch:
        return c['reason']
    if branch == 'depth' and m.get('equal_depth_definition'):
        return 'computed at equal depth, as the measure is defined'
    return 'the only branch with rows of this measure' if c.get('branch') else 'no depth plan recorded; full depth by default'



def _read_tag(m, depth, branch=None, why=None):
    """The brief card's depth word: which branch its lines read and why, and whether the other one ran."""
    if not depth.startswith(BOTH):
        return depth
    if branch:
        return ('reads same depth (full depth also computed' if branch == 'depth' else
                'reads full depth (same depth also computed') + depth[len(BOTH) + 1:].replace('(', ', ', 1)[:-1] \
            + (f'; why: {why})' if why else ')')
    return depth


CHECK_COORDINATES = 'Check the coordinates and the genome assembly first'


def _input_check_lines(registry, delivered, root, render, params):
    """The coordinate checks the registry hangs on delivered rows (a measure's input_check: a row whose random or
    shifted floor checks the inputs, e.g. the control's own boundaries against the control's peaks, or the fixed
    loops' centre O/E over their shifted control in the control samples). Read wherever the table is delivered (any
    measure or none). One line per rows_by group with a row off: its reading is not `expect`, or its value is at most
    `at_most`; with the observed values, the floor when the row carries it, and the registered basis. Rows not
    evaluable say nothing."""
    lines = []
    for m in registry.values():
        for spec in m.get('input_check') or []:
            item = next((i for i in delivered if i['table'] == spec['table']), None)
            if not item:
                continue
            _, rows = _select(m, spec, item, root, render, params,
                              lambda rows: [r for r in rows if not _empty(r.get(spec['column']))
                                            and r[spec['column']] != 'not_evaluable'])
            for who, rs in _grouped(spec, rows):
                off = [r for r in rs if (r[spec['column']] != spec['expect'] if 'expect' in spec
                                         else float(r[spec['column']]) <= spec['at_most'])]
                if not off:
                    continue
                values = ', '.join(
                    (f"{r[spec['each']]} " if spec.get('each') else '') + num(r[spec['value']])
                    + (f" (random {num(r[spec['baseline']])}, 95% upper bound {num(r[spec['baseline_high']])})" if spec.get('baseline') else '')
                    for r in off)
                lines.append(f"- {who + ' ' if who else ''}{spec['label']} {values}: {spec['says_off']}. {spec['basis']}")
    return lines


def _list_check_lines(registry, receipt, root):
    """The checks of input lists the registry names (a measure's list_check: {table, column, label}, e.g. the loop
    lists read from outside, operators/loop_list_check.py): each row's ready sentence under the label, read from the
    delivery folder whether or not the measure that registers it was asked (every measure reading the lists serves
    the table). No table or no row: nothing said."""
    folder, lines, seen = receipt.get('delivery_folder'), [], set()
    for m in registry.values():
        spec = m.get('list_check')
        if not spec or not folder or spec['table'] in seen:
            continue
        seen.add(spec['table'])
        path = Path(root) / folder / spec['table']
        said = [r[spec['column']] for r in (_rows(path) if path.exists() else []) if not _empty(r.get(spec['column']))]
        if said:
            lines += [f"{spec['label']}:"] + [f'- {x}' for x in dict.fromkeys(said)] + ['']
    return lines


def _source_lines(receipt):
    """Where the positions come from (receipt position_sources): each step that called positions, with what it is
    (its registered name, e.g. cooltools dots or the registered loop calls), on which samples, computed in this run
    or reused from an earlier run by id; each registered or declared set by name and the steps reading it. Said
    whenever a run has positions: a reused call read as a new one, or a call read as registered calls, changes what
    a count is a count of (R4/R5 11-19)."""
    rows = receipt.get('position_sources') or []
    if not rows:
        return []
    out = []
    for r in rows:
        if 'set' in r:
            out.append(f"- registered set {r['set']} ({r['type']}), read as given by {', '.join(r['read_by'][:3])}"
                       + (f" and {len(r['read_by']) - 3} more steps" if len(r['read_by']) > 3 else ''))
            continue
        on = f" on {', '.join(r['samples'])}" if r['samples'] else ''
        when = (f"reused from {', '.join(r['reused_from'])} (the same step on the same inputs, not computed again)"
                if r['reused_from'] else 'computed in this run')
        out.append(f"- {r['step']}: {r['named']}{on}, {when}")
    return ['Where the positions come from:'] + out + ['']


def _filter_lines(receipt):
    """Positions a step was given and left out by a rule or a parameter before measuring (receipt steps[].filtered:
    before, each rule with the parameter and value it reads and how many it removed, after; e.g. measure_loops leaves
    out loops longer than max_distance): one line per step and outcome, only when something was left out (R5 11-19:
    127 positions became "120 candidates" with no word of the 7 longer than 2 Mb)."""
    seen = {}
    for job in receipt.get('steps') or []:
        f = job.get('filtered')
        if f and any(r['removed'] for r in f['by']):
            seen.setdefault(json.dumps(f, sort_keys=True), (f, []))[1].append(job['id'])
    lines = []
    for f, steps in seen.values():
        steps = list(dict.fromkeys(steps))
        def rule(r):
            value = r.get('value')
            said = (f" {r['parameter']} {num(str(value))}" if isinstance(value, (int, float)) and not isinstance(value, bool)
                    else f" ({r['parameter']})" if r.get('parameter') else '')
            return f"{r['removed']} {r['rule']}{said} left out"
        by = '; '.join(rule(r) for r in f['by'] if r['removed'])
        lines.append(f"- {', '.join(steps[:3])}{f' and {len(steps) - 3} more' if len(steps) > 3 else ''}: "
                     f"{f['before']} {f['what']} given; {by}; {f['after']} measured")
    return ['Positions left out before measuring (by a rule or a parameter of the step; change the parameter to keep them):'] \
        + lines + [''] if lines else []


def _side_evidence_lines(registry, names):
    """One line naming the standard side evidence (registry side_evidence) of this run's measures that the run did not
    compute: what it is and that naming it beside them computes it."""
    missing = {}
    for n in names:
        for s in (registry.get(n) or {}).get('side_evidence') or []:
            if s not in names and s in registry:
                missing.setdefault(s, []).append(registry[n].get('title') or n)
    return [f"Side evidence not computed: {registry[s].get('title') or s} ({s}), read beside "
            f"{', '.join(who[:3])}{f' and {len(who) - 3} more' if len(who) > 3 else ''}; name {s} with them to compute it."
            for s, who in missing.items()] + ([''] if missing else [])


def card(m, entry, items, root, params, replicates, render, shared, depth=None, chosen=None, samples=None, dataset=None, seen=None,
         ruler_notes=None):
    """{'brief': first-screen lines, 'full': the whole card} of one measure. Both start from the same head; the brief
    one keeps the verdict per condition with its margin, the measure's numbers on its main branch, the figures, the
    position tables, the limits this run meets and the notes; the full one adds the ranges, seeds, the other branch,
    each sample's values, every limit the measure registers and its delivered tables."""
    seen = {} if seen is None else seen
    depth = depth or _depth(m, items, root, render)
    name = f"== {m['measure']} {m['title']}" + (' (primary)' if entry.get('primary') else '') + \
           (' (side evidence, computed by default)' if entry.get('side') else '') + \
           (f" (switch {entry['when']})" if entry.get('when') else '')
    head = name + f" | {depth}"
    v = m.get('verdict')
    grouping_note = ''
    if m['measure'] == 'compartment_strength':
        groupings = params.get('saddle_groupings', ['shared', 'own'])
        if groupings == ['shared']:
            grouping_note = 'Cis saddle used the shared pooled control E1 only.'
            m = dict(m, readings=None, card_value=m['card_value'][:1])
        elif groupings == ['own']:
            grouping_note = 'Cis saddle used each sample’s own E1 only.'
            own_value = dict(m['card_value'][1], label='Compartment strength grouped by each sample’s own E1')
            m = dict(m, readings=None, card_value=[own_value], verdict=v['own_e1'], per_chromosome=[])
            v = m['verdict']
    within_only = None   # a pair_contrast measure: True when no line of it reads a change (for the page's labels line)
    ruler_text = ''      # a pair_contrast measure: the control's replicate pairs, for the opening lines of the page
    brief_values = _brief_values(m, items, root, render, params, dataset)
    # whose E1 the measure reads (registry `e1_used`) and a measure read two ways (registry `readings`): both named,
    # and where they disagree, right under the verdict lines on both layers, before the numbers
    readings = _e1_line(m, items, root, params, samples) + _readings(m, items, root, render, params, samples or {})
    if grouping_note:
        readings = [grouping_note, *readings]
    verdict_lines = []   # the verdict lines of the first screen, for the page's index
    if isinstance(v, dict) and v.get('by') in JUDGED_BY:
        # the verdict step's own table (split_by_flags also writes a contrast.tsv); a combined verdict writes status.tsv
        table = 'pair_contrast/contrast.tsv' if v['by'] == 'pair_contrast' else f"{v['by']}/status.tsv"
        item = next((i for i in items if i['table'].endswith(table)), None)
        rows = _picked(_rows(Path(root) / item['path']), item.get('where'), v['result_key']) if item else []
        labels = sorted({r['analysis'] for r in rows}) or [v['result_key']]
        branch = _branch_of(m, rows, render, chosen)
        source = f"{item['table'] if item else '—'} analysis={', '.join(labels)}"
        why = _why(m, branch, render, chosen) if depth.startswith(BOTH) else None
        lines = [head + f" | reads {BRANCH_EN[branch]}" + (f' (why: {why})' if why else '') + f" | {source}"]
        brief = [name + f" | {_read_tag(m, depth, branch, why)} | {source}"]
        if not rows:
            lines.append('- the verdict table has no rows of this measure')
            brief.append(lines[-1])
            notes = set()
        else:
            other = 'main' if branch == 'depth' else 'depth'
            # a verdict read at several match tolerances (tolerance_sweep_bins): the main tolerance's rows are the
            # verdict lines, the others are said on one line per condition beside them
            main, tols = _main_tolerance(rows, items, root) if v['by'] == 'pair_contrast' else (None, [])
            judged = [r for r in rows if main is None or _num_key(r.get('tolerance_bp')) == main]
            if v.get('unbanded_label'):
                # a table with distance bands whose rows without one are another range (interval_class_contacts:
                # trans): those rows are named by the measure's label
                judged = [dict(r, range_label=v['unbanded_label']) if 'low_bp' in r and _empty(r.get('low_bp'))
                          and _empty(r.get('high_bp')) else r for r in judged]
            ruler_text = _ruler_text(m, _combined(judged, branch))
            full_, brief_, notes = (_contrast(judged, branch, other, _directions(m, items, root, render, params), why,
                                                m.get('sample_unit') or '', ruler_notes)
                                    if v['by'] == 'pair_contrast' else _classed(rows, branch, other, why))
            if m.get('runs') and v['by'] == 'pair_contrast':
                # judged per log distance bin: the first screen joins the bins into distance ranges (_runs); the
                # whole card keeps one line per bin
                brief_ = _runs(m, rows, items, root, branch)
            lines += full_
            brief += brief_
            verdict_lines = brief_
            if main is not None:
                tol_lines, tol_notes = _tolerance_lines(rows, branch, main, tols, *_pair_rows(items, root))
                lines += tol_lines
                brief += tol_lines
                notes |= tol_notes
            if v['by'] == 'pair_contrast':
                within_only = all(r['verdict'] not in BEYONDS for r in _combined(judged, branch))
        # the scale of the margin and the range against the scale of the numbers below (registry pair_value, unit)
        scale = _scale_line(m, rows, render) if rows else []
        lines += readings
        brief += readings
        lines += scale
        brief += scale
        # the plan chose same depth but the run has no same-depth rows of this measure: said (the lines read full depth)
        if _planned(m, chosen) == 'depth' and branch != 'depth':
            notes.add('no same-depth result this time; the lines read full depth')
        source, values = _value_lines(m, items, root, render, params, dataset)
        if values:
            lines += ['Values of each condition' + (f' ({source})' if source else '') + ':'] + values
        if brief_values[1]:
            brief += ['Numbers' + (f' ({brief_values[0]})' if brief_values[0] else '') + ':'] + brief_values[1]
        # the same numbers on the ruler's scale (log2 ruler only), right after them on both layers
        ratios = _ratio_lines(m, items, root, render, params, _ruler(judged)) if rows and v['by'] == 'pair_contrast' else []
        lines += ratios
        brief += ratios
        # which way a level moved, in words (registry direction_words), after the numbers it is computed from
        way = _direction_lines(m, items, root, render, params) if rows else []
        lines += way
        brief += way
    elif isinstance(v, dict) and v.get('by') == 'rule':
        source, values, notes = _reading_lines(m, items, root, render, params) if v.get('reading') else (None, [], set())
        top = (head + f" | judged by rule (verdict of measures/{m['measure']}.yaml)" + (f' | {source}' if source else '')
               if v.get('reading') else head + f" | the verdict is a written rule (verdict of measures/{m['measure']}.yaml), read it off the tables")
        lines = [top] + values + readings
        brief = [name + f" | {depth} | {'judged by rule' if v.get('reading') else 'the verdict is a written rule, read it off the tables'}" + (f' | {source}' if source else '')] + values + readings
        source, more = _value_lines(m, items, root, render, params, dataset)
        if more:
            lines += ['Numbers' + (f' ({source})' if source else '') + ':'] + more
        if brief_values[1]:
            brief += ['Numbers' + (f' ({brief_values[0]})' if brief_values[0] else '') + ':'] + brief_values[1]
    else:
        # a descriptive measure's own numbers, each sample's included, are its answer: the brief card keeps them
        source, values = _value_lines(m, items, root, render, params, dataset)
        lines, notes = [head + ' | not judged (a position set, an intermediate or a description)' + (f' | {source}' if source else '')] + readings + values, set()
        brief = list(lines)
    # what the measure computes (registry `computes`), right under the head on both layers, so a neighbouring
    # quantity is never read as the one asked (e.g. the genome-wide saddle for a local boundary sharpness)
    if m.get('computes'):
        lines.insert(1, f"Computes: {m['computes']}")
        brief.insert(1, lines[1])
    # a number that is a quality reading only on the whole genome (registry card_value `whole_genome_only`), read on
    # matrices that hold only some chromosomes: said plainly under the numbers, with the registry's own bias
    for cv in _specs(m):
        why = _not_qc(cv, items, root, dataset)
        if why:
            lines.append(f"Warning: {why}. Registry bias of this measure: {m['bias']}")
            brief.append(lines[-1])
    # a peak split with an empty or one-sided group (registry `peak_support`): said with the reason clues, on both layers;
    # the resolution mix of loop calls read per sample (registry `resolution_mix`), the same way
    for line in _peak_support().lines(m, items, root, _reference(params), _sample_conditions([], params, _reference(params))) + _resolution_mix().lines(m, items, root):
        lines.append(line)
        brief.append(line)
    # the same number on each chromosome, counted by direction against the genome-wide change (registry
    # per_chromosome, reading measures/per_chromosome.yaml): on both layers, the first screen shortened
    # the first screen only under a verdict of change (science.changed_keys); every line on the full card
    changed = (_science().changed_keys(types.SimpleNamespace(**globals()), rows, branch)
               if isinstance(v, dict) and v.get('by') == 'pair_contrast' and rows else None)
    chrom_full, chrom_brief = _science().chrom_consistency_lines(types.SimpleNamespace(**globals()), m, items, root, render, params, changed)
    lines += chrom_full
    brief += chrom_brief
    # the time course (condition_order given): its shape and how clear, on both layers
    course = _course_lines(m, items, root, render, _ruler(rows if isinstance(v, dict) and v.get('by') == 'pair_contrast' and rows else []))
    if course:
        lines += course
        brief += course
    # two conditions compared with each other, neither the control (between_conditions): the same words and ruler
    between = _between_lines(m, items, root, render, chosen)
    if between:
        lines += between
        brief += between
    # which way a signed number points (registry `sign`, required: render.sign_problems), right under the numbers,
    # on both layers (the first screen keeps the numbers, so it keeps their direction)
    described = _no_bound_lines(items, root)
    lines += described
    brief += described
    # a measure whose judged number is the complement of what its title names (registry `reads`): the card says which
    # way the number points, so that a lower retained fraction under a title "Gained ..." is not read as fewer gained
    if m.get('reads'):
        lines.append(f"Numbers: {m['reads']}")
        brief.append(lines[-1])
    sign = m.get('sign')
    if isinstance(sign, dict):
        lines.append(f"Direction: positive = {sign['positive']} ({', '.join(sign['of'])})")
        brief.append(lines[-1])
    tail = []
    # figures (registry `plots:`, drawn when the caller gave plots): the image beside each delivered plot table
    # with what the figure shows when the registry says it (plots[].says, e.g. whose E1 groups a saddle's bins); the
    # step names are tools/plots.py figures(): plot_<measure>, later ones plot_<measure>_<name or verb>
    says = {f"plot_{m['measure']}" + (f"_{p.get('name') or p['operator'].removeprefix('plot_')}" if k else ''): p['says']
            for k, p in enumerate(m.get('plots') or []) if p.get('says')}
    figures = [i['path'].removesuffix('.tsv') + '.png' + (f" ({says[Path(i['table']).stem]})" if Path(i['table']).stem in says else '')
               for i in items if i['table'].startswith('plots/')]
    if figures:
        tail.append('Figures: ' + '; '.join(figures))
    positions = _positions(m, items, root)
    if positions:
        tail.append('Tables by position: ' + '; '.join(positions))
    if m.get('card_depth_table'):
        tail.append(depth_per_measure(render))
    if m.get('card_position_source'):
        tail.append(position_source(params))
    own = _card_limits(m, params, replicates, shared, chosen, render)
    full_limits = ('Limits: ' + _sentences(own)) if own else None
    if own:
        # a long limit already stated on an earlier card of this page is named, not repeated (full text there, and on
        # this card's full version): five loop cards would otherwise carry the same 600 characters five times
        said = [x if x not in seen or len(x) <= REPEAT else f'(also holds here: "{x[:60].rstrip()}…", in full on {seen[x]})'
                for x in own]
        for x in own:
            seen.setdefault(x, m['measure'])
        tail.append('Limits: ' + _sentences(said))
    few = _few(m, items, root, render)
    if few:
        tail.append(few)
    # the same-depth rule: when same depth runs, three seeds at least (measures/same_depth.yaml); fewer is said
    drawn = re.search(r'\((\d+) seeds?', depth)
    if drawn and int(drawn.group(1)) < SEEDS:
        notes.add(f"same depth drew {drawn.group(1)} seed{'s' if int(drawn.group(1)) > 1 else ''}, fewer than the "
                  f"{SEEDS} the rule asks for: how much the draw moves a verdict is not measured well")
    if drawn and int(drawn.group(1)) > 1:
        notes.add(SEEDS_SAY)
    many = re.search(r'\((\d+) draws', depth)   # a measure defined at equal depth whose table holds several draws
    if many:
        notes.add(SEEDS_SAY)
    notes |= _detector_notes(items, root)
    if notes:
        tail.append('Note: ' + '; '.join(sorted(notes)))
    full = lines + [full_limits if t.startswith('Limits: ') and full_limits else t for t in tail]
    full.append('Delivered tables: ' + '; '.join(i['table'] + (f" ({i['quantity']})" if i.get('quantity') else '')
                                                 for i in items if not i['table'].startswith('plots/')))
    reading = (brief_values[1] or [''])[0] if isinstance(v, dict) and v.get('by') in JUDGED_BY \
        else next((x for x in brief if x.startswith('- ')), '')
    is_judged = isinstance(v, dict) and v.get('by') in (*JUDGED_BY, 'rule')
    headline = _headline(m, brief_values, _reference(params), verdict_lines, ruler_text)
    # the index line's reading is the treated conditions' numbers (the control's after them) where the card has any: the
    # first 2,000 characters of a saved page then hold a number for every measure, not the first line of its card
    # (user 11-16: the first screen read "control row" as the reading; 11-17: six questions, one number)
    said = (headline['numbers'] + (f" [{headline['unit']}]" if headline['unit'] else '')) if headline else reading.removeprefix('- ')
    if grouping_note:
        said = f'{grouping_note} {said}'.rstrip()
    return {'brief': brief + tail, 'full': full, 'within_only': within_only, 'limits': len(own),
            'headline': headline,
            'index': (_verdict_words(verdict_lines) if verdict_lines else 'by rule' if is_judged else 'not judged', said)}


def _card_limits(m, params, replicates, shared, chosen, render):
    """The limits a measure's card states this run: the ones whose condition the run meets, the ones registered for
    its card (`card: true`), its family's same-depth limit when same depth is off, and every limit with no condition."""
    # a limit on depth_seeds reads the measure's own family's seeds (a composition renames them: qc_depth_seeds)
    fam = render.family_seeds(render._family_of_measure(m['measure'], render.registry()) + '-family', 'depth_seeds')
    own = [x for x in _active_limits(m.get('limits'), {**params, 'depth_seeds': params.get(fam, params.get('depth_seeds'))},
                                     replicates) if x not in shared]
    own += [x['text'] for x in m.get('limits') or [] if x.get('card') and x['text'] not in own + shared]
    # its family's same-depth check off this run (the family's seeds parameter, by default depth_seeds, is []); when
    # the plan's depth rule left it off, the head already says why (chosen reason), and "can reflect depth" would
    # contradict a reason such as "depths are covered" or "not declared depth-sensitive"
    # (a call that turned same depth off itself, depth_seeds: [], meets the limit: it is said)
    if not (chosen or {}).get('reason') or chosen['reason'].startswith('the call turned same depth off'):
        own += [x for x in render.depth_off_limits(m['measure'], params) if x not in own]
    # every limit with no condition stands on its first-screen card too: the card is what the reader sees, and a limit
    # left behind detail() reads as no limit (audit 11-15, 4 questions). A limit whose condition this run does not meet
    # is not a limit of this run (R4 11-19: "each sample's loops are its registered loop calls" stood on a card whose
    # loops cooltools dots had called, with registered_sample_loops [])
    return own + [x['text'] for x in m.get('limits') or [] if not x.get('when') and x['text'] not in own + shared]


def _ruler_text(m, rows):
    """The control's replicate pairs as the ruler of a pair_contrast measure's verdicts: 'ruler: the control's replicate
    pairs differ by up to 0.57 (absolute log2 ratio …)', the largest over the verdict rows, in the scale the margins
    are in (registry pair_value). '' when no row has a control replicate pair."""
    tops = [float(r['within_reference_max']) for r in rows if _finite(r.get('within_reference_max'))]
    if not tops:
        return ''
    return (f"ruler: the control's replicate pairs differ by up to {num(str(max(tops)))}"
            + (f" ({m['pair_value']})" if m.get('pair_value') else ''))


HEADLINE_GROUPS = 6   # conditions (× windows or bands) one opening line gives; the card has the rest


def _headline(m, brief_values, reference, verdict_lines, ruler_text):
    """One line of a measure for the page's opening block: the treated conditions' main-branch numbers first, the
    control's after them as the reference, the unit, the verdict words and the ruler. None when the card has no
    number to give (the opening block then says so)."""
    _, _, heads = brief_values
    first = lambda c: (FIRST_NUMBER.search(c) or SIZE.search(c)).group()
    treated = [(w, first(c), table) for w, c, table in heads if not _is_reference(w, reference)]
    control = [(w, first(c), table) for w, c, table in heads if _is_reference(w, reference)]
    if not treated and not control:
        return None
    unit = m.get('sample_unit') or ''
    shown = treated[:HEADLINE_GROUPS]
    said = ', '.join(f'{w} {x}' if w else x for w, x, _ in shown)
    if len(treated) > len(shown):
        said += f', … {len(treated) - len(shown)} more (on the card)'
    if control:
        said += (f" (control {control[0][1]})" if len(control) == 1 and not control[0][0].replace(reference or '', '').strip()
                 else ' (control ' + ', '.join(f'{w} {x}' for w, x, _ in control) + ')')
    tables = '; '.join(dict.fromkeys(table for _, _, table in shown + control))
    return {'numbers': said, 'unit': unit, 'verdicts': _verdict_words(verdict_lines) if verdict_lines else '',
            'ruler': ruler_text, 'table': tables}


# what agreeing depth seeds say and do not say (coach 11-15 18:3x: an agent read three seeds giving the same value as
# evidence that a change is not noise, a second time): said on every card whose same depth drew several seeds
SEEDS_SAY = ('the depth seeds are random draws of the same samples down to the shallowest depth, not replicates: '
             'seeds that agree say only that the draw barely moves this number at this depth, not that the '
             'difference between conditions is beyond replicate variation (that is the verdict, from replicate pairs)')

SHORT_LEGEND = ('Verdict words (copy them as written): clear change = every cross-condition pair is further apart than '
                'every replicate pair, by more than the spread of the replicate pairs themselves; marginal = the margin '
                'is smaller than that spread, just beyond or just inside (one more replicate pair could flip it): not a '
                'clear change; no clear change = within replicate variation, that is the strict gate was not passed, which is not a finding that nothing changed (where the cross pairs average more than the replicate pairs\' largest, or the paired changes all point one way, the line says so); not clear = the statistics of the measure '
                'move in opposite directions; not evaluable = pairs missing; paired with each sample\'s own control = across '
                'is only the declared treated/control pairs (registry paired_control or batch), the verdict on every pair '
                'named where it differs; (weak evidence) = a condition has a single sample, judged against the other side\'s '
                'replicates only, its own replicate variation is not seen (named in the note), or against the two random halves of its sample (split halves, named in the note); beyond / within split-half noise = '
                'no side has replicates and the ruler is the split halves alone (counting noise only): weak evidence at most, '
                'never a clear change; weak evidence, no replicates = no side the '
                'judgment needs has two samples (the numbers are given, there is no threshold to judge them against). '
                + ''.join(e['short_legend'] + ' ' for e in COMBINED.values()) + 'Trends: monotonic / plateau / non-monotonic / no '
                'change. Unavailable (said at the top) = the data could not give a result. In brackets: the margin '
                '(positive = beyond), the replicate pairs\' own values, lowest to highest, on the pair scale (how far apart the replicates are; '
                'the split halves when judged on split halves alone), and their spread, the largest minus the smallest replicate pair '
                '(how much the replicate pairs disagree with each other, not how close the replicates are).')
# said on the first screen only when this run computed same depth (a card's head says which branch its lines read)
SHORT_LEGEND_SAME_DEPTH = (' Same depth: clear change on one depth draw = clear on the one subsample drawn, its draw-to-draw '
                           'variation not measured; not clear also = the depth seeds disagree; depth branches disagree = full '
                           'depth and same depth both ran and give opposite verdicts; unavailable also = a depth branch the '
                           'data could not give. The other depth branch is named only where it differs. Each card head says '
                           'which depth branch its lines read and why; same depth draws three seeds, set by the plan (a measure '
                           'defined at equal depth, such as replicate SCC, draws once as part of its definition). Seeds agreeing '
                           'is not evidence of a change: they are draws of the same samples, not replicates.')


def _no_bound_lines(items, root):
    """A per-position classification with no noise bound (one reference replicate: replicate_noise.describe, the
    lead 11-15) is described, not classed: per pair (across pairs only) how many positions went up and down
    (bound 0, direction alone) and the change's median and quartiles, with why there are no classes. The full-depth
    rows only; the tables keep every branch and seed."""
    lines, scales = [], []
    for item in items:
        path = Path(root) / item['path']
        if not path.is_file():
            continue
        rows = _rows(path)
        if not rows or not {'n_increased', 'noise_cutoff'} <= rows[0].keys():
            continue
        picked = [r for r in rows if _empty(r.get('noise_cutoff')) and r.get('pair', 'across') == 'across'
                  and r.get('branch', 'main') in ('main', '') and not r.get('sample', '')
                  and not (r['n_increased'] == r['n_decreased'] == '0' and num(r['delta_median']) == '0')]  # the reference itself
        for r in picked:
            who = (f"{r['sample_a']} → {r['sample_b']}" if r.get('sample_b') else r.get('condition', ''))
            who += ''.join(f" {LABELS[k]}{bp(r[k])}" for k in LABELS if not _empty(r.get(k)))
            lines.append(f"- {who}: up {r['n_increased']}, down {r['n_decreased']} (of {r.get('n_evaluable', '?')}); "
                         f"change median {num(r['delta_median'])} (quartiles {num(r['delta_q25'])} to {num(r['delta_q75'])})")
            if r['delta_scale'] not in scales:
                scales.append(r['delta_scale'])
        if picked:
            head = (f"Described, not classed ({NO_BOUND}): counts by direction of the change "
                    f"({'; '.join(scales)}), bound 0, the direction alone ({item['table']}):")
            return [head] + _capped(lines, item['table'])
    return []


def _detector_notes(items, root):
    """A table that pairs two loop sets names both sides' detectors (reference_detector, query_detector, from the sets'
    own facts): when they differ the card says so, since part of such a retention is the detectors' difference
    (coach 11-15; measures loop_length_retention, reference_loops `fixed: detector`)."""
    out = set()
    for item in items:
        path = Path(root) / item['path']
        if not path.is_file():
            continue
        with open(path, newline='') as f:
            reader = csv.DictReader(f, delimiter='\t')
            fields = set(reader.fieldnames or [])
            if {'detector_a', 'detector_b', 'branch'} <= fields:
                # a table of called sets per branch (boundary calls): which source each branch read (coach 11-15:
                # registered calls at full depth, called here at same depth; a reader must see what the branches share)
                rows = list(reader)
                out |= _sources_line(rows)
                continue
            if not {'reference_detector', 'query_detector'} <= fields:
                continue
            pairs = {(r['reference_detector'], r['query_detector']) for r in reader}
        for ref, query in sorted(p for p in pairs if p[0] != p[1]):
            out.add(f'the reference positions and the samples\' loops come from different detectors (reference: {ref}; '
                    f'samples: {query}); part of this retention can be the detectors\' difference, not the samples\'')
    return out


def _sources_line(rows):
    """{one note}: the boundary calls each branch of a delivered pair table read (detector_a / detector_b of its rows;
    the rows read beside under analysis=registered_calls named so), or nothing when no row names a detector."""
    by = {}
    for r in rows:
        where = ('read beside (analysis=registered_calls)' if r.get('analysis') == 'registered_calls'
                 else BRANCH_EN.get(r.get('branch') or 'main', r.get('branch')))
        by.setdefault(where, set()).update(d for d in (r['detector_a'], r['detector_b']) if d)
    if not any(by.values()):
        return set()
    return {'boundary calls by branch: ' + '; '.join(f"{where}: {' / '.join(sorted(ds))}" for where, ds in by.items() if ds)}


def _lab_reports(dataset, receipt, names):
    """The reports the lab already has for this run's samples, as the dataset registry declares them (registry
    `alignment_stats`: alignment / pair statistics of the library, read-only, not recomputed): one line, the file
    layout once when every sample's reports sit alike (a whole path component equal to the sample name replaced by {sample}; a name that is only part of a component stays as written, so every printed path exists); a sample without any is
    named; a dataset that registers none says why (registry `alignment_stats_note`). Only registered facts are listed:
    no other lab quality report is registered as a dataset field, so none is named."""
    if dataset is None:
        return []
    chosen = {n for v in ((receipt.get('how') or {}).get('samples') or {}).values() if isinstance(v, list)
              for n in v if isinstance(n, str)}
    samples = {n: r for n, r in dataset.samples.items() if not chosen or n in chosen}
    found = {}
    for name, record in samples.items():
        stats = record.get('alignment_stats')
        stats = [] if not stats else stats if isinstance(stats, list) else [stats]
        found[name] = [f if isinstance(f, str) else f['path'] for f in stats]
    layouts = {}
    for name, paths in found.items():
        layouts.setdefault(tuple('/'.join('{sample}' if part == name else part for part in p.split('/')) for p in paths), []).append(name)
    has = {k: v for k, v in layouts.items() if k}
    reader = ('read by measure library_qc (mapped, duplicated, cis shares of the library)' if 'library_qc' in names
              else 'not read in this run: ask for library_qc to get the mapped, duplicated and cis shares of the library')
    if not has:
        note = (dataset.raw.get('alignment_stats_note') or '').strip()
        return ['Lab reports: no alignment statistics are registered for these samples' + (f': {note}' if note else '') , '']
    lines = [f"Lab reports already made for these samples (registered alignment / pair statistics of the library, "
             f"{sum(len(v) for v in has.values())} of {len(samples)} samples; the lab's own numbers, not recomputed; {reader}):"]
    for paths, who in has.items():
        lines.append(f"- {', '.join(paths)} ({'all samples' if len(who) == len(samples) else ', '.join(who)})")
    bare = layouts.get((), [])
    if bare:
        lines.append(f"- none registered for: {', '.join(bare)}")
    notes = {f['note'] for n, r in samples.items() for f in (r.get('alignment_stats') or []) if isinstance(f, dict) and f.get('note')}
    if notes:
        lines.append('Source: ' + '; '.join(sorted(notes)))
    return lines + ['']


VERDICT_WORDS = re.compile('|'.join(re.escape(w) for w in (
    'depth branches disagree', 'no clear change', 'clear change on one depth draw', 'clear change', 'marginal', 'not clear',
    'not evaluable', 'no replicates', 'beyond split-half noise', 'within split-half noise', 'beyond replicate variation on one side only',
    'beyond replicate variation', 'within replicate variation',
    *(w.split(' (')[0] for e in COMBINED.values() for w in e['classes'].values()))))
INDEX_LIMIT = 2000   # characters of the index at the top of the page: a client that saves a long reply as a file shows the first 2,000


def _verdict_words(lines):
    """The verdicts a judged card says, counted: 'marginal 2, no clear change 1'. The words are read back from the
    card's own verdict lines (one per condition, windows or distance bands side by side), in the order they appear."""
    counted = {}
    for line in lines:
        for part in line.split(': ', 1)[-1].split('; '):
            found = VERDICT_WORDS.search(part)
            if found:
                counted[found.group()] = counted.get(found.group(), 0) + 1
    return ', '.join(f'{w} {n}' if n > 1 else w for w, n in counted.items()) or 'see the card'


def _endpoint_lines(names, registry, delivered, root, render):
    """The first screen of a template that asks where the time courses end (the delivered trajectory_steps
    endpoint_summary / endpoints / sample_values tables, render.course_delivers `endpoints`): one line per judgment over
    every quantity that has them. Each is read on two scales, the linear difference (the quantity's own unit) and the
    log2 ratio, the change and the control's replicate pairs always on the same one: a conclusion about a count or a
    ratio near zero can flip with the scale, and where the two disagree the line says "depends on the scale" and gives
    both numbers, choosing neither. Then where the tables are. [] when no card delivered them."""
    got = []
    for n in names:
        item = _item(delivered.get(n) or [], 'trajectory_steps/endpoint_summary.tsv')
        points = _item(delivered.get(n) or [], 'trajectory_steps/endpoints.tsv')
        samples = _item(delivered.get(n) or [], 'trajectory_steps/sample_values.tsv')
        if not item or not points or not (Path(root) / item['path']).is_file() or not (Path(root) / points['path']).is_file():
            continue
        m = registry[n]
        key = m.get('course_of') or (m['verdict'].get('result_key') if isinstance(m.get('verdict'), dict) else None)
        where = item.get('where') or ({'analysis': key} if key else {})
        pick = lambda path: _main_rows(m, [r for r in _rows(Path(root) / path)
                                           if _matches(r, {k: v for k, v in where.items() if k in r or k != 'analysis'})], render)
        summary, rows = pick(item['path']), pick(points['path'])
        unit = m.get('sample_unit') or ''
        # one analysis per window / distance band; its rows are one per scale (summary) and per time point and scale
        for analysis in dict.fromkeys(ident(r) for r in summary):
            mine = {r.get('scale') or 'linear': r for r in summary if ident(r) == analysis}
            pts = {sc: [x for x in rows if ident(x) == analysis and (x.get('scale') or 'linear') == sc] for sc in mine}
            got.append((m['title'] + (f' [{analysis}]' if analysis else ''), mine, pts, unit, item['path'], points['path'],
                        samples['path'] if samples else None))
    if not got:
        return []
    first = next(iter(got[0][1].values()))
    weak = lambda r, key: str(r.get(key, '')).startswith('weak')
    every = all(weak(r, 'evidence') for _, rr, _, _, _, _, _ in got for r in rr.values())
    mark = lambda r, key: '' if every or not weak(r, key) else ' [weak]'
    onset, fraction, last, effect = [], [], [], []
    for title, rr, pts, unit, *_ in got:
        lin, log = rr.get('linear'), rr.get('log2')
        r = lin or log
        say = lambda x: 'none' if x == 'none' else 'not judged (no control replicate pair)' if x == 'no_ruler' else x
        if log is None:
            onset.append(f"{title} {say(lin['onset'])} (linear only: log2 needs positive values; threshold {num(lin['onset_threshold'])})"
                         + mark(lin, 'onset_evidence'))
        elif lin['onset_agreement'] == 'depends_on_scale':
            onset.append(f"{title} DEPENDS ON THE SCALE: linear {say(lin['onset'])} (threshold {num(lin['onset_threshold'])}), "
                         f"log2 {say(log['onset'])} (threshold {num(log['onset_threshold'])})" + mark(lin, 'onset_evidence'))
        else:
            onset.append(f"{title} {say(lin['onset'])} (both scales)" + mark(lin, 'onset_evidence'))
        status = lambda x: {'unreliable': ' [ratio unreliable: the endpoint effect is within the control fluctuation]',
                            'no_ruler': ' [not judged: no control replicate pair]'}.get(x['fraction_status'], '')
        text = lambda sc: ', '.join(f"{x['time_point']} {num(x['fraction_of_endpoint'])}" for x in pts[sc][:-1])
        if log is None:
            fraction.append(f"{title} {text('linear')} (linear only){status(lin)}")
        elif lin['fraction_agreement'] == 'depends_on_scale':
            fraction.append(f"{title} DEPENDS ON THE SCALE: linear {text('linear')}{status(lin) or ' [reliable]'}; "
                            f"log2 {text('log2')}{status(log) or ' [reliable]'}")
        else:
            fraction.append(f"{title} linear {text('linear')}; log2 {text('log2')}{status(lin)}")
        word = {'beyond_ruler_pairs': 'beyond (still moving)', 'within_ruler_pairs': 'within (levelled off)'}
        one = lambda x, label: (f"{label} {num(x['last_step_difference'])} vs {num(x['ruler_max'])}: "
                                f"{word.get(x['last_step_vs_ruler'], 'not judged')}")
        if log is None:
            last.append(f"{title} {one(lin, 'linear')} (linear only)" + mark(lin, 'evidence'))
        elif lin['last_step_agreement'] == 'depends_on_scale':
            last.append(f"{title} DEPENDS ON THE SCALE: {one(lin, 'linear')}; {one(log, 'log2')}" + mark(lin, 'evidence'))
        else:
            nums = lambda x: f"{num(x['last_step_difference'])} vs {num(x['ruler_max'])}"
            last.append(f"{title} {word.get(lin['last_step_vs_ruler'], 'not judged')} on both scales (linear {nums(lin)}; log2 {nums(log)})"
                        + mark(lin, 'evidence'))
        effect.append(f"{title} {num(lin['endpoint_effect'])}" + (f" {unit}" if unit else '')
                      + (f" (log2 {num(log['endpoint_effect'])})" if log else ''))
    units = ("linear: absolute difference (|b − a|) in each quantity's own unit, named in the tables; "
             "log2: absolute log2 ratio (|log2(b/a)|, unitless)")
    tables = ', '.join(dict.fromkeys(p for g in got for p in g[4:7] if p))
    return [f"Time course against the control {first['reference_condition']}; the control's replicate pairs are the ruler, on the same scale "
            "as the change; each judgment on two scales, and where they disagree the line says so and gives both numbers"
            + ('; every time point has a single sample: weak evidence' if every else '') + f" (scales: {units}):",
            '- Onset (first time point whose effect is larger than every control pair): ' + '; '.join(onset),
            f"- Fraction of the endpoint {first['endpoint']} effect (ratio of effects, (t − control) / (endpoint − control); ranges in the table): "
            + '; '.join(fraction),
            f"- Last step {first['last_step']} vs the largest control pair: " + '; '.join(last),
            f"- Effect at {first['endpoint']} (mean − control mean, in the quantity's unit; log2 ratio beside): " + '; '.join(effect),
            f"Tables: {tables}", '']


def _combine_cards():
    """[(module path, [(table, result path)])] of the comparison recipes that combine several measures and name a
    first-screen reader (`combine.card`, a Python file beside the recipe), in recipe order; none in a library without
    such a recipe. The reader knows its operator's tables; this writer only finds and calls it."""
    import yaml
    out = []
    for p in sorted((HERE.parent / 'comparisons').glob('*.yaml')):
        spec = (yaml.safe_load(p.read_text()) or {}).get('combine')
        if isinstance(spec, dict) and spec.get('card'):
            out.append((p.parent / spec['card'], [(t, f"{spec['operator']}/{t}.tsv") for t in spec['outputs']]))
    return out


COMBINE_CARDS = _combine_cards()


def _combine_lines(delivered, root, params):
    """The first screen of a question that combines several measures through a comparison recipe: what each recipe's
    card reader (`combine.card: lines(delivered, root, params, tables, helpers)`) says from the delivered tables; []
    when no such table was delivered."""
    helpers = types.SimpleNamespace(item=_item, rows=_rows, empty=_empty, num=num)
    out = []
    for path, tables in COMBINE_CARDS:
        spec = importlib.util.spec_from_file_location(f'layered_combine_card_{path.stem}', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        out += module.lines(delivered, root, params, tables, helpers)
    return out


def _index(listed, path, total, reserve=0):
    """The index at the top of the page, at most INDEX_LIMIT characters: a line per card (measure, verdicts, the main
    reading as far as it fits), then the head sentence on what follows and where the whole page is saved.
    listed: [(measure, verdicts, reading)]."""
    head = (f"Index of the {len(listed)} cards below (each card: verdict lines, numbers, then its limits and notes; "
            f"{total:,} characters in all, the whole page is also saved as {path}):")
    # reserve: characters above the index (the labels in doubt) that the first 2,000 also show
    room = INDEX_LIMIT - reserve - len(head) - 1 - 40   # 40: the line that counts cards left out
    # what the page gives up first, in this order (B21: the doubt above took the room and the one card that answers the
    # request lost its verdict while the optional cards kept their names): the readings, then the optional cards' name
    # lines (they collapse into "… and N more cards"), and only then the verdicts, cut inside the verdict
    optional = [i for i, (n, _, _) in enumerate(listed) if n.endswith(' (optional)')]
    direct = [i for i in range(len(listed)) if i not in optional]
    full = {i: f'- {listed[i][0]}: {listed[i][1]}' for i in direct}
    room = max(room, min(sum(len(x) + 1 for x in full.values()), 1000))   # the doubt above may take the 2,000: the verdicts stay
    shown = {}   # index in listed -> its line
    # 1. the direct cards' lines: the verdict whole while the room allows, else cut inside it (its first word stays)
    keep = {i: len(f'- {listed[i][0]}: ') + len((listed[i][1].split() or [''])[0]) for i in direct}
    left, todo = room, sorted(direct, key=lambda i: len(full[i]))
    for k, i in enumerate(todo):
        fair = left // (len(todo) - k) - 1
        width = len(full[i]) if len(full[i]) <= fair else max(fair, keep[i])
        shown[i] = full[i] if len(full[i]) <= width else full[i][:width - 1].rstrip() + '…'
        left -= len(shown[i]) + 1
    # 2. the optional cards' name lines, as many as fit after the verdicts
    for i in optional:
        line = f'- {listed[i][0]}'
        if left >= len(line) + 1:
            shown[i] = line
            left -= len(line) + 1
        else:
            break   # the rest collapse into the count line
    # 3. the readings, from what is left once every optional name has its line
    if len(shown) == len(listed) and direct and left >= 15 * len(direct):
        extra = left // len(direct)
        for i in direct:
            reading = listed[i][2]
            if reading and extra - 3 >= 15 and len(shown[i]) == len(full[i]):
                room_for = extra - 3
                shown[i] += ' | ' + (reading if len(reading) <= room_for else reading[:room_for - 1].rstrip() + '…')
    lines = [shown[i] for i in range(len(listed)) if i in shown]
    while lines and sum(len(x) + 1 for x in lines) > room:   # room too small for even a short line: drop from the end
        lines.pop()
    if len(lines) < len(listed):
        lines.append(f'… and {len(listed) - len(lines)} more cards')
    return [head, *lines, '']


def cards(receipt, query, conditions, root, dataset=None):
    """{'page': the run's first screen, 'measures': {measure: its full card}} of a completed run, or None when the
    run delivered no registered measure. conditions: {sample: condition} of the dataset (the replicates a
    `replicates` limit counts). The engine answers the run with page and gives the full cards on
    detail(section="cards", measure=…)."""
    render = _render()
    # the plan's choice of branch per measure (receipt depth_reads: {measure: {branch, reason, definition?}}): the one
    # source every reading of a card takes its branch from (_branch_of), carried on the measure as depth_read (flows
    # review 11-15 #2: the verdict line read the plan's branch, the course, group means and grade comparison the
    # registry's)
    chosen = receipt.get('depth_reads') or {}
    registry = {n: dict(m, depth_read=chosen[n]) if n in chosen else m for n, m in render.registry().items()}
    params = {p['name']: p['value'] for p in (receipt.get('how') or {}).get('params', [])}
    # a switch left empty by the dataset (its default read from the registry, which gives nothing for it): the
    # measure under it does not apply to this data, so it is not said unavailable with a way to turn it on
    by_data = {p['name'] for p in (receipt.get('how') or {}).get('params', []) if p.get('from') == 'data' and not p['value']}
    used = set((receipt.get('how') or {}).get('samples', {}).get('matrices') or [])
    counts = {}
    for sample, condition in conditions.items():
        if sample in used:
            counts[condition] = counts.get(condition, 0) + 1
    replicates = {n for n in counts.values() if n}
    entries = {e['measure']: e for e in query.get('measures') or []}
    delivered = {}
    for item in receipt.get('delivers') or []:
        delivered.setdefault(item.get('measure'), []).append(item)
    # a number read against another measure's (registry card_value `against`): that measure's delivered tables,
    # carried on the measure as borrowed (_against)
    for n, m in list(registry.items()):
        named = {cv['against']['measure'] for cv in _specs(m) if cv.get('against')}
        if named:
            registry[n] = dict(m, borrowed={x: delivered.get(x, []) for x in named})
    # measures the plan left out because a step they read was skipped (a precondition declared otherwise: skip):
    # one line saying they are unavailable, why and what gives them, instead of a card reading empty tables
    left_out = {}
    for s in receipt.get('skipped') or []:
        for n in s['unavailable']:
            switch = f" (switch {', '.join(s['switches'])})" if s.get('switches') else ''
            left_out.setdefault(n, f"== {n} unavailable: {s['item']} was skipped, it needs {s['needs']} "
                                   f"and has {s['has']}; to get it: {s['fix']}{switch}")
    # measures a step of theirs failed by an internal fault of the engine (receipt failed_steps, failure.py): no card;
    # said apart from the data's limits, first on the page
    from hicagent.failure import grouped
    failed = grouped(receipt.get('failed_steps'))
    for f in failed:
        for n in f['measures']:
            left_out[n] = (f"== {n} FAILED by an internal fault of the engine (not a limit of the data, not an input of "
                           f"the call); its tables are not in this delivery: step {f['steps'][0]}: {f['error']}")
    # measures of this template whose switch (`when`, comma-separated) is off this run: no table, so no card;
    # one line per set of switches saying so and how to turn them on, instead of the measure going unmentioned
    concepts = {**{c['list']: c for c in render.VOCAB['concepts'] if c.get('list')},
                **{c['name']: c for c in render.VOCAB['concepts']}}
    # measures the call did not ask for (params.measures): not computed; the plan page gave each one's time
    left = [r['measure'] for r in receipt.get('left_out_measures') or [] if r.get('produced')]
    switched = {}
    for n, e in entries.items():
        if n in delivered or n in left_out or n in left:
            continue
        closed = [g for g in (w.strip() for w in str(e.get('when') or '').split(',')) if g and g in params and not params[g]]
        if closed and not set(closed) & by_data:
            switched.setdefault(tuple(closed), []).append(n)
    turn_on = lambda g: (f'{g}=["enabled"]' if (concepts.get(g) or {}).get('unit') == 'switch' else
                         f"{g}=[...] ({(concepts.get(g) or {}).get('means', 'its values').removeprefix('Switch: ').split('; ')[0]})")
    switch_off = {}
    for gates, off in switched.items():
        line = (f"== {', '.join(off)} unavailable: switch {', '.join(gates)} is off this run; to get "
                f"{'them' if len(off) > 1 else 'it'}: give {'; '.join(turn_on(g) for g in gates)}")
        for n in off:
            left_out[n] = line
            switch_off[n] = gates
    # a measure whose switch is off is no card: not in the index, not counted in the first screen's budget, said on
    # one trailing line (the other left-out measures, skipped or failed, stay cards: they are not a choice of the call)
    unavailable = list(dict.fromkeys(left_out[n] for n in entries if left_out.get(n) and n not in switch_off))
    not_computed = _not_computed_line(switched, turn_on)
    if left:
        unavailable.append('== Not asked, not computed (name them in measures to get them): ' + ', '.join(left))
    names = [n for n in entries if n in delivered and n in registry and n not in left_out]
    if not names and not unavailable:
        return None
    # which cards answer the request and which are computed alongside (presentation only, nothing is computed or left out
    # because of it): the measures the caller named (compose / run measures=...), else the template's primary ones; a wide
    # request otherwise reads as 40 cards of equal rank (Nora, 2026-11-16: the agent read side checks to the end, then set
    # them aside)
    direct, optional = _roles(names, entries, params)
    names = direct + optional
    folder = receipt.get('delivery_folder') or ''
    # limits every judged measure shares (the replicate rule, its qualifiers, the vocabulary): once, on top
    judged = [n for n in names if isinstance(registry[n].get('verdict'), dict)
              and registry[n]['verdict'].get('by') in JUDGED_BY]
    sources = [registry['replicate_rule']] if judged else []
    quals = {q for n in names for q in render.qualifier_names(registry[n])}
    sources += [registry[q] for q in sorted(quals) if q in registry]
    sources += [c for c in render.VOCAB['concepts'] if c['name'] in params]
    shared = []
    for source in sources:
        # a per-family limit (same_depth: no same-depth check) goes on the cards of that family's measures
        limits = [x for x in source.get('limits') or [] if not x.get('per_family')]
        shared += [x for x in _active_limits(limits, params, replicates) if x not in shared]
    # steps the data could not give (the engine's receipt["unavailable"]; the ones without `because` are where it
    # started): said once on top, and the cards whose same-depth branch is missing say so in their head
    started = [u for u in receipt.get('unavailable') or [] if not u.get('because')]
    # a same-depth step (its path runs through a depth branch) vs any other step the data could not give (a plot of
    # an empty table, 11-15 replay: the APA plot of 0 loops read as "same depth unavailable" on decay_slope)
    on_depth = lambda u: bool(re.search(r'(^|[._])depth([._]|$)', str(u.get('step', ''))))
    gone = [u for u in started if on_depth(u)]
    other = [u for u in started if not on_depth(u)]
    reasons = list(dict.fromkeys(u['reason'] for u in gone))
    depths = {n: _depth(registry[n], delivered[n], root, render, bool(gone)) for n in names}
    for n, choice in (receipt.get('depth_reads') or {}).items():
        if choice.get('definition') and n in depths:
            # depth as part of the measure's definition (registry equal_depth_definition), not a same-depth check
            depths[n] = defined_depth(depths[n], choice['reason'])
            continue
        # the plan left same depth out for a reason (e.g. the depth difference is within replicate variation)
        if depths.get(n) == NOT_RUN and choice.get('reason'):
            depths[n] = f"full depth only this time (same depth not computed: {choice['reason']})"
    said = {}   # limit text -> the measure whose card states it in full (a long limit is stated once per page)
    ruler_notes = _ruler_depth_notes(receipt, conditions, _reference(params))
    made = {n: card(registry[n], entries[n], delivered[n], root, params, replicates, render, shared, depths[n],
                    chosen.get(n), (receipt.get('how') or {}).get('samples') or {}, dataset, said,
                    ruler_notes) for n in names}
    # a declared table of a measure the call did not select (in_selection false) is in the receipt, not on this page
    said_checks = [c for c in receipt.get('checks') or [] if c.get('in_selection', True)]
    checks = {}
    for c in said_checks:
        checks[c['result']] = checks.get(c['result'], 0) + 1
    odd = list(dict.fromkeys(f"{c['check']}: {c.get('line') or c['result']}" for c in said_checks
                             if c['result'] == 'mismatch'))
    # declared tables this run did not deliver (the engine's delivered_tables check): a card that would read them is
    # missing or short, so they are said on top
    missing = list(dict.fromkeys(c.get('line') or c['key'] for c in said_checks if c['result'] == 'missing'))
    rid = receipt['run_id']
    trust = ['Run-time checks: ' + (', '.join(f'{k} {v}' for k, v in sorted(checks.items())) or 'none recorded')
             + (' (why some were unchecked: section="methodology")' if checks.get('unchecked') else '')
             + ('; mismatches: ' + '; '.join(odd) if odd else '')
             + ('; declared but not delivered: ' + '; '.join(missing) if missing else '')]
    trust += ['Diagonal mask: ' + source for source in dict.fromkeys(
        (job.get('settings') or {}).get('diagonal mask source', '') for job in receipt.get('steps') or [])
        if 'ignore_diags missing' in source]
    agreed = [n for n in (receipt.get('how') or {}).get('coordinates') or [] if n.get('agrees')]
    if agreed:
        trust.append('Assembly read from the coordinates (not declared in the registration): ' + '; '.join(
            f"{n['set']} ({n['note']})" for n in {n['set']: n for n in agreed}.values()))
    contacts = receipt.get('sample_contacts') or {}
    if contacts:
        lo, hi = min(contacts, key=contacts.get), max(contacts, key=contacts.get)
        trust.append(f'Contacts per sample: most {hi} {contacts[hi]:,}, fewest {lo} {contacts[lo]:,}, {contacts[hi] / contacts[lo]:.2f}-fold apart')
    trust.append(_coverage(depths, [n for n, c in (receipt.get('depth_reads') or {}).items()
                                    if c.get('definition') and n in depths]))
    on_cards = sum(made[n]['limits'] for n in names)
    trust.append(('Limits that hold on every card: ' + _sentences(shared) + ' ' if shared else '')
                 + f"Each card below lists its own limits: {on_cards} in all"
                 + f" (this template registers {len(receipt['query'].get('limits') or [])} limits in all, see section=\"limits\")")
    first = names[0] if names else next(iter(left_out))
    more = [f'Details: {DETAIL_TOOL}(run_id={rid!r}, section="cards", measure="{first}") gives the full card of one or several '
            'measures (the cross-condition and within-condition ranges of the verdict, each seed, the other depth branch, '
            "each sample's values with numerators and denominators, all limits of the measure, its delivered tables; "
            'without measure, every one); a table: section="table", path=…, columns=[…], where={…}; '
            f'index of delivered tables {_indexes(receipt)}; all limits section="limits"; methods and parameters section="methodology".',
            _software(render)]
    ran = any(d.startswith((BOTH, DEPTH_ONLY)) for d in depths.values())
    page = [f"Verdict cards: {len(names)} measures. {SHORT_LEGEND}{SHORT_LEGEND_SAME_DEPTH if ran else ''}", '']
    # the engine's notes on imported sets whose coordinates may not be the matrices' (how.coordinates): on top
    # agrees: not declared and read as the matrices' assembly from the coordinates, said under Trust instead
    noted = [n for n in (receipt.get('how') or {}).get('coordinates') or [] if not n.get('agrees')]
    if noted:
        page += [f'{CHECK_COORDINATES} (results given as usual): ' + '; '.join(
            f"{s} ({'; '.join(dict.fromkeys(n['note'] for n in noted if n['set'] == s))})"
            for s in dict.fromkeys(n['set'] for n in noted)), '']
    # the delivered rows whose floor checks the inputs (registry input_check), wherever they are delivered
    checked = _input_check_lines(registry, receipt.get('delivers') or [], root, render, params)
    if checked:
        page += [f"{CHECK_COORDINATES}: the overlap with the matrices' own structure fell to the random level (a set on "
                 "another assembly: lift it with UCSC liftOver or CrossMap and declare it again)"] + checked + ['']
    page += _list_check_lines(registry, receipt, root)
    page += _source_lines(receipt) + _filter_lines(receipt)
    page += _side_evidence_lines(registry, names)
    hit = [n for n in names if depths[n] == UNAVAILABLE]
    # a table the cards read that this run did not write: the delivery kept a file of an earlier delivery in the
    # folder (receipt delivery_info.preserved_files; seen 11-15 when two workspaces delivered into one folder)
    kept = set((receipt.get('delivery_info') or {}).get('preserved_files') or [])
    stale = sorted({i['path'] for n in names for i in delivered[n] if i['path'] in kept})
    if stale:
        page += [f"Warning: {len(stale)} tables these cards read were not written by this run (the delivery folder kept "
                 f"files of an earlier delivery): {', '.join(stale[:5])}{' …' if len(stale) > 5 else ''}. The cards "
                 "may not match this run's parameters; run again with an empty delivery folder.", '']
    if other:
        page += ['Not available, a limit of the data, not an error (the rest as usual):']
        page += [f"- {u['step']}: {u['reason']}" for u in other] + ['']
    # the same-depth steps not computed: where it started and the steps that needed them
    lost = sum(1 for u in receipt.get('unavailable') or [] if on_depth(u) or u.get('because') in {g['step'] for g in gone})
    if gone:
        page += [f"Same depth unavailable: a limit of the data, not an error ({lost} steps not computed, "
                 f"{len(hit)} measures affected: {', '.join(hit) or 'none'}; full depth and the other measures as usual). "
                 "Reason: " + '; '.join(reasons), '']
    page += _lab_reports(dataset, receipt, names)
    # the conditions of the samples the run read, whatever its inputs are named (boundary_matrices, matrices, ...)
    read = {x for v in ((receipt.get('how') or {}).get('samples') or {}).values() if isinstance(v, list) for x in v if x}
    page += _labels_unchecked(made, names, len({conditions[x] for x in read if x in conditions}))
    # the labels in doubt go above the index: every card below is read on them; above them, the checks that measured a
    # mismatch and were accepted (user 2026-11-16: the warning must be put in front of the agent, not only under Trust)
    from hicagent.asset_api import accepted_lines
    doubt = accepted_lines(receipt.get('checks')) + _labels_in_doubt(delivered, names, root) \
        + _batch_structure(delivered, names, root)
    factor = _combine_lines(delivered, root, params)
    # a question that compares conditions reads the endpoint tables as each condition against the control; the time-course
    # judgments (onset, fraction of an endpoint, last step) do not apply to them
    doubt += factor or _endpoint_lines(names, registry, delivered, root, render)
    # registered inputs on chromosomes the run's chroms left out (how.chroms_excluded): the results speak only for the
    # chromosomes analysed; said on top of the page, as the plan page said it
    from hicagent.asset_api import chrom_scope_lines, standard_default_lines
    scope = standard_default_lines((receipt.get('how') or {}).get('standard_defaults')) \
        + chrom_scope_lines((receipt.get('how') or {}).get('chroms_excluded'))
    scope.extend(p['basis'] for p in (receipt.get('how') or {}).get('params', [])
                 if p.get('basis') and not p.get('unused'))
    doubt = (scope + ['']) + doubt if scope else doubt
    if failed:
        doubt = ([f"PARTIAL RUN: {sum(len(f['steps']) for f in failed)} step(s) failed by an internal fault of the engine; "
                  f"{', '.join(dict.fromkeys(m for f in failed for m in f['measures']))} are NOT in this "
                  f"delivery (no card, no table): their absence is not a result. The other cards are complete."
                  + (f" The same request without them: {receipt['without']}" if receipt.get('without') else ''), ''] + doubt)
    if optional:
        page += [f"Answers the request: {', '.join(direct)}. Optional, computed alongside (quality checks, side evidence, other "
                 f"measures of the template; read them to check the answer, or when a card above points at them): "
                 f"{', '.join(optional)}. The optional cards come after the others and are marked in the index.", '']
    for n in names:
        page += made[n]['brief']
    page += unavailable
    if not_computed:
        page += ['', not_computed]
    page += ['', 'Trust:'] + trust + [''] + more
    # the index goes on top: a client that saves a long reply as a file shows only its first 2,000 characters
    listed = [(n + (' (optional)' if n in optional else ''), *made[n]['index']) for n in names] \
        + [(n, 'not computed', '') for n in entries if n in left_out and n not in switch_off]
    total = len('\n'.join(page))
    opening = _opening(direct if optional else [n for n in names if entries[n].get('primary') or not any(
        entries[x].get('primary') for x in names)], made, registry, entries, params, left_out, folder)
    for _ in range(3):   # the number of characters the index states includes the index
        index = _index(listed, f'{folder}/cards.md', total, reserve=len('\n'.join(doubt)))
        total = len('\n'.join(doubt + index + opening + page))
    # the index stays the first block of the page (the first 2,000 characters of a saved file); the opening block with
    # the numbers follows it, inside the head the first screen keeps whole
    page = doubt + index + opening + page
    # one structured line per card for pages that show only the headline (the engine's run README): the verdict
    # words and the reading of the index line, the card's main table, whether the measure is primary
    headlines = {n: dict(verdict=made[n]['index'][0], reading=made[n]['index'][1],
                         table=(made[n]['headline'] or {}).get('table') or None,
                         judged=made[n]['index'][0] != 'not judged', primary=bool(entries[n].get('primary')))
                 for n in names}
    return {'page': '\n'.join(page), 'measures': {**{n: '\n'.join(made[n]['full']) for n in names},
                                                 **{n: left_out[n] for n in entries if left_out.get(n)}},
            'headlines': headlines, 'legend': LEGEND}


OPENING_LINES = 12   # measures the opening block names at most; the index has the rest


def _not_computed_line(switched, turn_on):
    """One line for every measure whose switch is off this run: the names, and the switch to give for each set. Said
    apart from the cards (a switch left off is the call's choice, not a limit of the data)."""
    if not switched:
        return ''
    parts = []
    for gates, off in switched.items():
        way = '; '.join(re.sub(r' \((.{40}).*\)$', r' (\1…)', turn_on(g)) for g in gates)
        parts.append(f"{', '.join(off)} (give {way})")
    return ('Not computed this run, their switch is off, nothing failed (give the switch to get them): '
            + '; '.join(parts))


def _opening(direct, made, registry, entries, params, left_out, folder):
    """The page's opening block: one line per measure that answers the request (the named ones, else the template's
    primary ones), with the treated conditions' numbers, the unit, the verdict words, the control's replicate pairs as
    the ruler and the table; a measure that has no card (skipped, failed, its switch off) says it cannot answer. Placed
    above the index and inside the head the first screen keeps whole, so a cut card cannot take the numbers with it."""
    asked = [str(x) for x in params.get('measures') or []]
    missing = [n for n in (asked or [n for n, e in entries.items() if e.get('primary')]) if n not in direct and n in left_out]
    lines = []
    for n in direct[:OPENING_LINES]:
        h = made[n].get('headline')
        title = registry[n]['title']
        if not h:
            lines.append(f"- {title} ({n}): no single number; read its card")
            continue
        lines.append(f"- {title} ({n}): {h['numbers']}" + (f" [{h['unit']}]" if h['unit'] else '')
                     + (f"; verdicts: {h['verdicts']}" if h['verdicts'] else '') + (f"; {h['ruler']}" if h['ruler'] else '')
                     + (f"; table {h['table']}" if h['table'] else ''))
    if len(direct) > OPENING_LINES:
        lines.append(f"- … and {len(direct) - OPENING_LINES} more measures, in the index below")
    for n in missing:
        lines.append(f"- {registry[n]['title'] if n in registry else n} ({n}): cannot answer this run, "
                     + left_out[n].split(' unavailable: ', 1)[-1].removeprefix(f'== {n} ').split('; to get')[0][:160])
    if not lines:
        return []
    return [f'What answers the request (per measure: the treated conditions\' numbers, then the control\'s; the verdict '
            f'words; the ruler = how far the control\'s own replicate pairs differ; the table, under {folder}/; each card below '
            'has the rest):'] + lines + ['']


def _roles(names, entries, params):
    """(answering, optional): the cards that answer the request, the rest in their own order. The request is answered
    by the measures the caller named (params measures), else by the ones the template marks primary; with neither, or
    when all of them answer, nothing is split."""
    asked = {str(x) for x in params.get('measures') or []}
    direct = [n for n in names if (n in asked if asked else entries[n].get('primary'))]
    optional = [n for n in names if n not in direct]
    return (direct, optional) if direct and optional else (list(names), [])


def _sentences(texts):
    """Registry limits one after another: sentences joined by a space, other phrases by a semicolon."""
    return ''.join(x + ('' if i == len(texts) - 1 else ' ' if x.rstrip().endswith(('.', ')')) else '; ')
                   for i, x in enumerate(texts))


def _coverage(depths, defined=()):
    """One trust line from the cards' depth tags: how many measures ran at full and same depth; by name only the
    ones at full depth only (by registry, or because same depth did not run this time or was unavailable) or at same
    depth only, and those computed at equal depth as they are defined (defined: receipt depth_reads `definition`; their
    tag is the definition's, not a same-depth check that could have run)."""
    both = [n for n, d in depths.items() if d.startswith(BOTH) and n not in defined]
    seeds = sorted({d[len(BOTH):] for n, d in depths.items() if n in both})
    only = [n for n, d in depths.items() if d == FULL_ONLY]
    alone = [n for n, d in depths.items() if d.startswith(DEPTH_ONLY)]
    gone = [n for n, d in depths.items() if d == UNAVAILABLE]
    skipped = [n for n in depths if n not in both + only + alone + gone + list(defined)]
    if not (both or alone or gone or skipped or defined):
        return 'Depth: full depth only this time (same depth did not run)'
    parts = [f"{len(both)} measures at full and same depth{''.join(seeds)}",
             f"full depth only ({len(only)}): {', '.join(only) or 'none'}"]
    if defined:
        parts.append(f"computed at equal depth as defined ({len(defined)}): {', '.join(defined)}")
    if alone:
        parts.append(f"same depth only, full depth did not run ({len(alone)}): {', '.join(alone)}")
    if skipped:
        parts.append(f"could run at same depth but did not this time ({len(skipped)}): {', '.join(skipped)}")
    if gone:
        parts.append(f"same depth unavailable ({len(gone)}): {', '.join(gone)}")
    return 'Same-depth coverage: ' + '; '.join(parts)


def _indexes(receipt):
    """The index.json files this run wrote (one per delivery directory: the step directories, and the run's folder when
    tables sit directly in it), as the run's relative paths; not a name guessed from the run's folder."""
    listed = (receipt.get('delivery_info') or {}).get('indexes') or []
    return ', '.join(listed[:3]) + (f' and {len(listed) - 3} more' if len(listed) > 3 else '') if listed else 'in each delivery directory (index.json)'


def _software(render):
    """The versions of the packages the asset set declares (environment.yml), as installed where this run computed."""
    import platform
    import re
    from importlib import metadata
    env = render.load(HERE.parent / 'environment.yml') or {}
    deps = [d for d in env.get('dependencies') or [] if isinstance(d, str)]
    deps += [d for x in env.get('dependencies') or [] if isinstance(x, dict) for d in x.get('pip') or []]
    out = []
    for d in deps:
        name = re.split(r'[=<>!~ ]', d.strip())[0]
        if name == 'pip':
            continue
        if name == 'python':
            out.append(f'python {platform.python_version()}')
            continue
        try:
            out.append(f'{name} {metadata.version(name)}')
        except metadata.PackageNotFoundError:
            out.append(f'{name} not installed')
    return "Software versions (this run's environment, the packages the asset set's environment.yml lists): " + ', '.join(out)
