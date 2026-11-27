"""Verdict cards: the first layer of a run's answer for this set, one card per delivered measure. Nothing on a card is
written by hand, and no number on it is computed here: every number a card prints is a cell of the measure's summary
(operators/measure_summary.py: `<measure>_summary_levels/levels.tsv`, `<measure>_summary_contrasts/contrasts.tsv`), each
block of lines naming the summary table and the row key it reads (`details: <path> measure=… reading=… quantity=…`). The
verdict words map the summary's `today_*` cells (the verdict pair_contrast writes), the validity flags of a summary row
stand on the line of its number (not converged, orientation unchecked, n too small to test, not computable, …; a flagged
line also names the raw table its row was read from), the limits are the registry's limits whose condition this run meets,
the table list is the receipt's, and a "Not shown here" line names the measure's other delivered tables.

The engine calls cards(receipt, query, conditions, root) when assetset.yaml names this file (`cards:`); root is the
directory the receipt's delivered paths are relative to. Tables, the full limits, parameters and per-file notes stay
behind detail(): section="table" (path=…), "limits", "methodology", "deliverables".

A card: the head (title, the depth branches the summary rows carry and the one the card reads, the summary tables), what
the measure computes, its parameters, then
- a measure judged by pair_contrast: one verdict line per primary contrast row that carries today's verdict (its words,
  margin and spread, the design-matched test: effect with its interval, test and unit, p with its floor, q, n per side, the
  depth seeds as spans and whether they agree, the other branch's verdict);
- a combined verdict (catalog.combined) or a written rule (verdict.reading): its class or tally from the verdict step's own
  table, as before the summaries (the summary does not carry them);
- what the readings rest on (the plan's how.readings, the summary's reading flags; the receipt's quality check rows);
- the declared headline (summary.headline: the order of the levels, the extremes), the levels of each quantity, the tests
  without a verdict, the companion readings, the tests beside the default and the leave-outs, each a block naming its table;
- one line for a summary table that was not delivered (an empty summary, no second condition), with the summary's reason.
Then the limits, the notes and, on the full card, the delivered tables."""
import csv
import functools
import json
import importlib.util
import math
import re
import types
from collections import defaultdict
from contextvars import ContextVar
from pathlib import Path

HERE = Path(__file__).resolve().parent


@functools.lru_cache(maxsize=None)
def _catalog():
    """The engine's catalog of this set (hicagent.asset_api.measure_index): the registry, the vocabulary, the families'
    depth words, the combined verdicts and the verdict operator, read from the set's files by the engine."""
    from hicagent.asset_api import measure_index
    return measure_index(HERE.parent)


@functools.lru_cache(maxsize=None)
def _pair_scale():
    spec = importlib.util.spec_from_file_location('layered_pair_scale_for_cards', HERE / 'pair_scale.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.pair_scale


COMBINED = _catalog().combined_verdicts()   # {operator: glossary entry verdict.<operator>} (catalog.combined)
JUDGED_BY = (_catalog().verdict_by, *COMBINED)   # verdicts read against the control replicates (catalog.judged)

# verdict words of a table written before the strength rule (no strength column), and of the other branch's verdict
# every replicate-variation judgment with a single sample on a side it needs (replicate_noise.NO_REPLICATES): the
# numbers stand, the variation is not estimated -- one wording on every card
NO_REPLICATES = {'no_replicates': 'no replicate pairs [n too small to test]: the variation between replicates cannot be seen'}
# a value the table leaves empty (NaN) is never printed as a number, least of all 0: the card says it cannot be
# estimated and why, from the row's own reason (a not_evaluable column) when the table gives one
MISSING = 'cannot be estimated'
# pair_contrast's codes for the split halves alone (no real replicate pair in the threshold): the card gives them their
# own described line (split-half counting noise), never on the comparison line
BEYOND_HALVES, WITHIN_HALVES = 'beyond_split_half_noise', 'within_split_half_noise'
REPEAT = 200   # a limit longer than this, already stated in full on an earlier card, is named on later cards, not repeated
LABELS = {'window_bp': 'window ', 'tolerance_bp': 'tolerance ', 'flank_bp': 'flank ', 'annotation_resolution_bp': 'at '}
LEGEND = ('Each contrast line gives first the design-matched test (the effect, its interval, the test over its unit, p with its '
          'floor and the BH q, each unit\'s direction), then the described reading condition separation (measures/replicate_rule.yaml; '
          'columns cross_closest, within_farthest, margin, noise of pair_contrast/contrast.tsv): the closest cross-condition pair and '
          'the farthest within-condition pair (within control, within treated), their margin (positive = every cross-condition '
          'pair is further apart than every within-condition pair) and n pairs each, and the within-pair spread (the largest minus '
          'the smallest within-condition pair), on the scale the card\'s Scale line names, which is not the scale of the listed '
          'numbers when it is a log ratio. It is a description with no outcome word: it has no direct source (its analogue is the '
          'reproducibility threshold of Yardimci et al. 2019), and with two samples per condition its order carries no more '
          'evidence than the exact floor 1/3. A condition mean is the mean of its samples; '
          'the lowest and highest beside it are single samples, never the condition\'s number. '
          + ''.join(e['legend'] + ' ' for e in COMBINED.values()) + 'On a same-depth line the numbers are the range over the seeds. Depth '
          'branches disagree: full depth and same depth both ran and give opposite classes. Unavailable: the data could not give '
          'that branch at all (e.g. a same-depth draw too shallow to balance), said at the top of the page. In brackets, the '
          'validity flags of a number: [single sample side] a condition has a single sample, the within-condition pairs are the '
          'other side\'s and its own replicate variation is not seen; [n too small to test]; [not computable]; '
          '[not converged] or [orientation unchecked], with how many units the requirement established; [weights recomputed by the engine] '
          'the number reads a sample whose stored balance was unusable and that the engine rebalanced. [split halves]: no side '
          'has replicates, the within pair is the difference between two random halves of a sample\'s reads '
          '(counting noise only, usually far below replicate variation; HiCRep, Yang et al. 2017; Yardimci et al. 2019).')


def counted(n, word):
    """'1 seed', '2 seeds'."""
    return f'{n} {word}' if n == 1 else f'{n} {word}s'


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


def _filtered_rows(path, where, roles=None, reference=None, params=None, *, mode='values'):
    """Rows picked by where and by the run's reference condition."""
    if not roles or reference is None:
        yield from _stream(path, where=where, mode=mode)
        return
    if roles.get('right_condition') == 'same':
        # An external annotation list is read for every condition, as in operators/right_choice.py.
        have, conditions = set(), _sample_conditions((), params, reference)
        for r in _stream(path, where=where, mode=None):
            have.add(r.get('right_condition') or '')
            conditions.update(r[c] for c in ('condition', 'condition_a', 'condition_b') if r.get(c))
        if have and _right_choice().as_annotation(have, reference, conditions):
            roles = {k: v for k, v in roles.items() if k != 'right_condition'}
    rows = _stream(path, where=where, mode=mode)
    yield from (r for r in rows if all((r.get(c) == reference) == (role == 'same') for c, role in roles.items()))


def _stream(path, columns=(), *, where=None, mode='values', optional_analysis=False):
    with open(path, newline='') as f:
        reader = csv.DictReader(f, delimiter='\t')
        fields = set(reader.fieldnames or ()) if columns or where else ()
        if columns and not set(columns) <= fields:
            return
        if where is None:
            yield from reader
            return
        if optional_analysis and 'analysis' not in fields and 'analysis' in where:
            where = {k: v for k, v in where.items() if k != 'analysis'}
        yield from _read_rows(path, reader, fields, where, mode)


def _read_rows(path, rows, fields, where, mode):
    observed = _coverage_read(path, where, mode, fields)
    if not where:
        yield from rows
        return
    for row in rows:
        if _matches(row, where):
            yield row
        else:
            for key, selections, values in observed:
                if not values.overflow and not any(_matches(row, selection) for selection in selections):
                    values.add(row[key])


def _rows(path, **kwargs):
    return list(_stream(path, **kwargs))


def _empty(value):
    return value is None or value == '' or value.lower() == 'nan'


def _reason(reasons, row):
    if not _empty(row.get('not_evaluable')):
        reasons[re.sub(rf'{MISSING}:\s*', '', row['not_evaluable'])] = None


def _missing_reasons(reasons, column=None):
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
    if n == 0:
        return '0bp'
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
    if row.get('motif_class'):
        parts.append(row['motif_class'])
    return ' '.join(parts)


def _same(a, b):
    return a.get('analysis') == b.get('analysis') and a['condition'] == b['condition'] and ident(a) == ident(b)


def _who(r, several):
    """How a line names its row: the condition, the analysis label when the measure's rows carry several (e.g.
    loop_strength and loop_strength_union), the window, tolerance or distance band."""
    return ' '.join(x for x in (r['condition'], r['analysis'] if several else '', ident(r)) if x)


def _picked(path, where, key):
    """The verdict table's rows of a measure: the delivered item's `where` (as the registry's delivers give it),
    else analysis == the verdict's result_key."""
    return _rows(path, where=where or {'analysis': key})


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


NO_NUMBERS = ('class', 'verdict')   # a measure whose unit is a class or a verdict lists no number of its own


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


def depth_per_measure(catalog):
    """The card line (registry card_depth_table: true) that answers "should I downsample?": which measures the plan's
    depth rule compares at equal depth, read from each measure's registry (depth_sensitive, equal_depth_definition)."""
    counts, sensitive, insensitive, defined, full = [], [], [], [], []
    for name, m in sorted(catalog.registry().items()):
        if m.get('kind', 'measure') != 'measure':
            continue
        if m.get('equal_depth_definition'):
            defined.append(name)
        elif (m.get('depth_sensitive') or {}).get('sensitive'):
            (counts if m['depth_sensitive'].get('default_draws') else sensitive).append(name)
        elif m.get('depth_sensitive'):
            insensitive.append(name)
        else:
            full.append(name)
    return ('Depth per measure (no downsampling by hand): counts of called features, read at equal depth by default '
            'whenever the compared depths differ (one draw, full depth beside it): ' + ', '.join(counts)
            + '; declared depth-sensitive, read at full depth with the '
            'compared samples\' cis contacts and depth ratios stated, compared at equal depth when the call turns the '
            'family\'s seeds on: ' + ', '.join(sensitive)
            + '; declared not depth-sensitive (read at full depth; the equal-depth number beside it when the call turns '
            'its family\'s seeds on): ' + ', '.join(insensitive)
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


def _pair_depth_ratios(depths, samples):
    """[(a, b, deeper / shallower)] of every pair of the samples whose depth is known."""
    have = [x for x in samples if depths.get(x)]
    return [(a, b, max(depths[a], depths[b]) / min(depths[a], depths[b])) for i, a in enumerate(have) for b in have[i + 1:]]


def _original_depth_notes(depths, conditions, reference):
    """Report within-condition library depth gaps beyond the reference's gap, before matching depths."""
    if not depths or not reference:
        return {}
    by = {}
    for sample, condition in conditions.items():
        if sample in depths and condition:
            by.setdefault(condition, []).append(sample)
    base = [x[2] for x in _pair_depth_ratios(depths, by.get(reference, []))]
    if not base:
        return {}
    out = {}
    for condition, samples in by.items():
        over = [x for x in _pair_depth_ratios(depths, samples) if condition != reference and x[2] > max(base)]
        if over:
            a, b, ratio = max(over, key=lambda pair: pair[2])
            out[condition] = (f"Original-library depth mismatch for {condition}: "
                              f"{a}–{b} {ratio:.2f}× (control pairs up to {max(base):.2f}×).")
    return out


# measures that compare the sample labels with the maps (sample_grouping's labels line, condition_separation)
LABEL_CHECKS = ('sample_grouping', 'condition_separation')


def _labels_unchecked(made, names, n_conditions):
    """One line on top of the page when the run compares conditions and nothing in it compares the sample labels with the
    maps (sample_grouping, condition_separation): a state of the run, said whatever the comparisons read (T8b R08: no
    longer gated on every comparison being within replicate variation). 11-15: two samples swapped between control and
    treated were named by the SCC label check on the run that had it."""
    judged = [n for n in names if made[n].get('compares')]
    if n_conditions < 2 or not judged or any(n in names for n in LABEL_CHECKS):
        return []
    return [f"Labels not checked this run: no measure here compares the sample labels with the maps (measures comparing "
            f"conditions: {len(judged)}). A mislabelled sample widens the within-condition pairs and narrows the separation; "
            "sample_grouping checks the labels on the same samples (its labels line).", '']


# the labels line's statuses that put a line on top of the page: a relabelling every SCC reading agrees on, or sample
# names naming another condition. Not groups_differ or labels_unsettled (conditions alike on the map, or a grouping
# that follows the draw): a cross-condition question whose answer is "within replicate variation" reads that way too, and saying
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
    rows = [r for r in _stream(path) if r.get('level') == 'dataset']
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
    dataset = [r for r in _stream(path) if r.get('level') == 'dataset']
    note = _shared_group_note(dataset[0]) if dataset else []
    rows = [r for r in dataset if r.get('status') == 'possible_batch_structure']
    if not rows:
        return note
    hit = rows[0]
    by_feature = {}
    table = found.get('group_features.tsv')
    for r in _stream(table) if table and table.is_file() else []:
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
    said = ([f"single sample: {', '.join(names)} {'has' if len(names) == 1 else 'each have'} a single sample, so the "
             "variation between its replicates is not seen" + ('' if len(names) == 1 else ' (for each)')] if names else [])
    said += ([f"split halves: the noise ruler of {', '.join(split)} is the difference between two random halves of "
              f"{'its' if len(split) == 1 else 'each'} sample's reads (split-half pseudoreplicates: half depth, counting "
              "noise only, not the variation between biological replicates, which is usually larger). Where no real "
              "replicate pair is in the threshold the verdict is against that counting noise only: "
              "pseudoreplicates reflect sampling variation only and are the most reproducible pairs there are, "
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


# a combined row's statuses that are facts, not classes (no field source defines recovery classes: T8b, D151): said
# in words; every other status is an internal code and the line gives the numbers
SIGN_VARIES = 'the sign of the margin varies over the depth seeds'
COMBINED_FACTS = {'not_evaluable': 'not computable', 'margin_sign_varies_over_seeds': SIGN_VARIES, 'uncertain': SIGN_VARIES,
                  **NO_REPLICATES}


def _side(r, side, name):
    """One side of a combined row: `vs <name>: mean difference m [lo–hi over n cross-condition pairs], margin x`."""
    mean, lo, hi, n = (r.get(f'{k}_to_{side}') for k in ('mean', 'min', 'max', 'n_pairs'))
    numbers = '' if _empty(mean) else f"mean difference {num(mean)}"
    if numbers and not _empty(lo) and not _empty(hi):
        numbers += f" [{num(lo)}–{num(hi)}" + (f" over {num(n)} cross-condition pairs]" if not _empty(n) else ']')
    margin = r.get(f'margin_to_{side}')
    numbers += ('' if _empty(margin) else (', ' if numbers else '') + f"margin {num(margin)}")
    return f"vs {name}: {numbers or MISSING}"


def _classed(rows, branch, other, why=None):
    """A combined verdict (recovery_status) as numbers (T8b R05): against the reference and against the treated condition,
    the mean cross-condition difference with its range and the condition-separation margin; no class word, since no
    field source defines recovery classes. The recovered fraction is recovery_range's line beside it. A status that is a
    fact (no replicates, not computable, margin sign varies over seeds) is said; the other depth branch is given by its
    own numbers."""
    lines, brief, notes, weak_texts = [], [], set(), []
    several = len({r['analysis'] for r in rows}) > 1
    for r in _combined(rows, branch):
        ref, trt = r.get('reference_condition') or 'the reference', r.get('treated_condition') or 'the treated condition'
        said = f"{_side(r, 'reference', ref)}; {_side(r, 'treated', trt)}"
        fact = COMBINED_FACTS.get(r.get('status'))
        if fact:
            said += f" ({fact})"
        seeds = _seeds(rows, r) if branch == 'depth' else []
        if len(seeds) > 1:
            span = lambda side: [float(s[f'margin_to_{side}']) for s in seeds if not _empty(s.get(f'margin_to_{side}'))]
            ranges = [f"{side} {num(min(v))}–{num(max(v))}" for side, v in (('vs reference', span('reference')),
                                                                             ('vs treated', span('treated'))) if v]
            said += f" ({len(seeds)} seeds; margin " + ', '.join(ranges) + ')' if ranges else f" ({len(seeds)} seeds)"
        twin = [o for o in _combined(rows, other) if _same(o, r)]
        if twin:
            said += (f" | {BRANCH_EN[other]}: {_side(twin[0], 'reference', ref)}; {_side(twin[0], 'treated', trt)}")
        weak = '' if _empty(r.get('evidence')) else ' [single sample side]'
        weak_texts += [r['evidence']] if weak else []
        lines.append(f"- {_who(r, several)}: {said}{weak}")
        brief.append((r, said + weak))
    notes |= set(_weak_note(weak_texts))
    return lines, _by_condition(brief, several), notes


# The tool's full name as the agent has it: the MCP server is registered as "hicagent" (bench/harness/chain_run.py), so a
# bare detail(...) copied from a card is reported as "no such tool".
DETAIL_TOOL = 'mcp__hicagent__detail'
VALUE_LINES = 12   # a descriptive measure's card shows at most this many lines of its number; the rest by name of table
COVERAGE_PREFIX = 'Not shown here (more rows: per chromosome, per sample, per position, other branches and seeds): '
COVERAGE_LIMIT = 480
_CARD_READS = ContextVar('card_reads', default=None)
_RECEIPT = ContextVar('card_receipt', default={})       # the run's receipt, for the plain name of a step


def _compact(chroms):
    """chr16, chr30, chr31, chr32 -> 'chr16, chr30–32' (a run of numbered chromosomes of one prefix is a range)."""
    out, run = [], []
    def flush():
        if len(run) > 2:
            out.append(f"{run[0][0]}{run[0][1]}–{run[-1][1]}")
        else:
            out.extend(f"{p}{n}" for p, n in run)
        run.clear()
    for name in chroms:
        m = re.fullmatch(r'(\D*)(\d+)', str(name))
        if m and (not run or (run[-1][0] == m.group(1) and run[-1][1] + 1 == int(m.group(2)))):
            run.append((m.group(1), int(m.group(2))))
            continue
        flush()
        if m:
            run.append((m.group(1), int(m.group(2))))
        else:
            out.append(str(name))
    flush()
    return ', '.join(out)


def skipped_note(receipt, measure):
    """The skipped-chromosome note of every step that feeds `measure` (receipt steps[].skipped_chroms: a chromosome with no
    balanceable bin, left out with a data note; downstream steps read the same map), printed on the card next to its number lines:
    `(chr16, chr30–32 skipped: no balanceable bins)`. '' when no step of the measure skipped one."""
    owners = (receipt or {}).get('step_owners') or {}
    rows = [job for job in (receipt or {}).get('steps') or [] if job.get('skipped_chroms') and measure in owners.get(job['id'], ())]
    skipped = {}
    for job in rows:
        skipped.setdefault(job['skipped_chroms'].get('why') or 'no balanceable bins', []).extend(job['skipped_chroms']['chroms'])
    return '; '.join(f"({_compact(list(dict.fromkeys(chs)))} skipped: {why})" for why, chs in skipped.items())


def plain_step(receipt, step_id):
    """A step said by the measure it belongs to, never by its internal path (F1 item 6)."""
    from hicagent.asset_api import plain_step as plain
    return plain(receipt or _RECEIPT.get(), step_id)


def _coverage_read(path, where, mode, fields=()):
    reads = _CARD_READS.get()
    table = reads.get(path) if reads is not None and mode else None
    return table.read(where, mode, fields) if table is not None else ()


def _table_paths(item, root):
    return [Path(root) / path for path in item.get('paths') or [item['path']]]


def _table_label(item, path=None):
    # Render actual delivery links while retaining the registry key for matching a card's readings.
    if path is None:
        return ', '.join(_table_label(item, p) for p in item.get('paths') or [item['path']])
    parts = Path(path).parts
    return Path(*parts[2:]).as_posix() if parts[:1] == ('result',) and len(parts) > 2 else item['table']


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


def _selected_rows(spec, item, root, params, where, *, mode='values'):
    for path in _table_paths(item, root):
        yield from _filtered_rows(path, where, spec.get('reference'), _reference(params), params, mode=mode)


def _branch(row):
    return (row['branch'] or 'main') if 'branch' in row else None


def _planned(m, chosen=None):
    """The branch the plan chose for the measure's main number (receipt depth_reads, carried on m as depth_read by
    cards()); with no choice recorded (a template without a depth rule): equal depth for a measure defined there
    (registry equal_depth_definition), else full depth. Never the registry's wording of a "primary" branch."""
    c = chosen or m.get('depth_read') or {}
    return c.get('branch') or ('depth' if m.get('equal_depth_definition') else 'main')


def _choose_branch(m, have, chosen=None):
    want = _planned(m, chosen)
    return want if want in have or not have else sorted(have)[0]


def _group_key(spec, row):
    return tuple(tuple(row.get(x, '') for x in c) if isinstance(c, list) else row.get(c, '')
                 for c in spec['rows_by'])


def _group_name(spec, key):
    """Print a rows_by key as on verdict cards, with the registry's names and sizes."""
    names = spec.get('names') or {}
    labels = {**LABELS, **(spec.get('labels') or {})}   # labels: a column's own wording, e.g. near_tolerance_bp: 'near = within '
    parts = []
    for c, v in zip(spec['rows_by'], key):
        if isinstance(c, list) and all(x.endswith('_bp') for x in c) and not any(_empty(x) for x in v):
            parts.append(f'distance ≥{bp(v[0])}' if len(v) == 2 and float(v[1]) < 0
                         else 'distance ' + '–'.join(bp(x) for x in v))
        elif isinstance(c, list):
            parts.append('→'.join(x for x in v if not _empty(x)))
        elif c in labels and not _empty(v):
            parts.append(f'{labels[c]}{bp(v)}')
        elif c in (spec.get('bp') or []) and not _empty(v):
            parts.append(bp(v))
        elif not _empty(v):
            parts.append(str((names.get(c) or {}).get(v, v)))
    return ' '.join(x for x in parts if x)


def _branch_groups(spec, rows, new):
    """Fold one accumulator per branch and raw rows_by key, in first appearance order."""
    parts = {}
    for row in rows:
        groups = parts.setdefault(_branch(row), {})
        key = _group_key(spec, row)
        if key not in groups:
            groups[key] = new(row)
        groups[key].add(row)
    return parts


def _capped(lines, table):
    return lines[:VALUE_LINES] + [f"- … {len(lines) - VALUE_LINES} more lines, see {table}"] if len(lines) > VALUE_LINES else lines


def _is_reference(who, reference):
    """A brief line's name (a condition, maybe after a window or band) is the run's reference condition's."""
    return bool(reference) and (who == reference or who.endswith(' ' + reference))


BRANCH_EN = {'main': 'full depth', 'depth': 'same depth'}
# full depth and same depth both ran and give opposite verdicts (or classes of a combined verdict): the item is not read either way.
# Not "unavailable", which is kept for a branch the data could not give at all (receipt["unavailable"])


class _ReadingGroup:
    """The words, seed count and details of a rule reading."""

    def __init__(self, spec, words):
        self.spec = spec
        self.words = words
        self.counts, self.reasons, self.detail = {}, {}, {}
        self.bars = [{} for _ in spec.get('bars') or ()]
        self.seeds = set()
        self.n = self.missing = self.no_replicates = self.clear = 0

    def add(self, row):
        spec = self.spec
        self.n += 1
        value = row.get(spec['column'])
        word = MISSING if _empty(value) else self.words.get(value, value)
        self.counts[word] = self.counts.get(word, 0) + 1
        if _empty(value):
            self.missing += 1
            _reason(self.reasons, row)
        self.no_replicates += value in NO_REPLICATES
        self.clear += 'clear' in spec and value == str(spec['clear'])
        if not _empty(row.get('depth_seed')):
            self.seeds.add(row['depth_seed'])
        if not _empty(row.get(spec.get('detail'))):
            self.detail[row[spec['detail']]] = None
        for (_, pair, column), shown in zip(spec.get('bars') or (), self.bars):
            if not _empty(row.get(pair)) and not _empty(row.get(column)):
                shown[f"{row[pair]} ({num(row[column])})"] = None

    def details(self):
        return list(self.detail) + [f"{label} {', '.join(shown)}"
                                    for (label, _, _), shown in zip(self.spec.get('bars') or (), self.bars) if shown]


def _reading_lines(m, items, root, catalog, params):
    """A rule-judged measure's machine verdict (registry verdict.reading: the rule made a column of a delivered table,
    one entry per rule): [{label, table, column, words, where?, reference?, rows_by, names?, clear?}].
    One line per rows_by group: with `clear` (the column value the rule asks of every row, e.g. every treated
    replicate above random), how many rows read what (the count of rows with that value among them);
    without it, the line's reading in words (several rows, e.g. seeds: whether they agree and the counts).
    Returns (source, lines, notes)."""
    lines, notes, sources = [], set(), []
    for spec in m['verdict'].get('reading') or []:
        item = next((i for i in items if i['table'] == spec['table']), None)
        if not item:
            lines.append(f"- {spec['label']}: {spec['table']} was not delivered this time")
            continue
        # rows without a reading stay: they are counted as unestimable, never dropped from the n of a tally
        rows = _selected_rows(spec, item, root, params, spec.get('where') or item.get('where') or {})
        if spec.get('optional'):
            rows = (r for r in rows if not _empty(r.get(spec['column'])))
        words = {**NO_REPLICATES, **(spec.get('words') or {})}
        parts = _branch_groups(spec, rows, lambda _: _ReadingGroup(spec, words))
        branch = None if None in parts or not parts else _choose_branch(m, parts)
        source = ' | '.join(x for x in ('reads ' + BRANCH_EN[branch] if branch in BRANCH_EN else '', spec['table']) if x)
        if source not in sources:
            sources.append(source)
        own, clear_any, same = [], False, []   # same: (who, said) of lines without details, to join when all read alike
        for key, reading in parts.get(branch, {}).items():
            who = _group_name(spec, key)
            n = reading.n
            counts = reading.counts
            tally = ', '.join(f'{w} {k}/{n}' for w, k in counts.items())
            seeds = len(reading.seeds)
            if reading.missing == n:
                said = _missing_reasons(reading.reasons, spec['column'])
            elif 'clear' in spec and reading.no_replicates == n:
                said = NO_REPLICATES['no_replicates']
            elif 'clear' in spec:
                said = tally   # the rows of each reading, counted (D6: no clear / not clear word)
            elif len(counts) == 1:
                said = next(iter(counts)) + (f' (the same in all {seeds} seeds)' if seeds > 1 else f' (the same in all {n} rows)' if n > 1 else '')
            else:
                said = f"not consistent ({tally})"
                notes.add('the depth seeds read differently' if seeds > 1 else 'the rows of one line read differently')
            details = reading.details()
            own.append(f"- {who + ': ' if who else ''}{spec['label']} {said}" + (f" ({'; '.join(details)})" if details else ''))
            same.append((who, said) if who and not details else None)
            clear_any |= reading.clear == n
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


AXIS_NOTE_CAP = 6   # regions named in the axis line (the pc1_orientation check caps its list the same way)


def _orientation_line(rows):
    from hicagent.asset_api import orientation_reading

    reading = orientation_reading(
        dict(sample=r.get('sample'), region=r['region'], rho=r['rho_orientation'], n=r.get('n_orientation_bins'),
             basis={'gc': 'GC', 'gene_density': 'gene density'}.get(r.get('orientation_track'), r.get('orientation_track')),
             abs_rho_e2=r.get('abs_rho_e2'))
        for r in rows if 'rho_orientation' in r
    )
    return [f'Rests on E1 orientation. {reading}'] if reading else []


def _axis_line(m, items, root, checks, seen):
    """The compartment reading block's line for regions whose E1 was not the first vector (compartment_orientation's
    axis_reason e1_off_axis_taken or e1_dominated_taken, with the sentence of its axis_note), whatever was planned: the agent learns it on the
    card, not only when the pc1_orientation check ran. With that check in the run its own line names the regions
    (checks), so this line points there; a second card of the page points to the first. [] when no region was taken."""
    if not m.get('e1_used'):
        return []
    item = next((i for i in items if i['table'].endswith('compartment_orientation/orientation.tsv')), None)
    path = Path(root) / item['path'] if item else None
    if not path or not path.is_file():
        return []
    every = [r for r in _stream(path) if r.get('branch') in (None, '', 'main')]
    reading = _orientation_line(every)
    rows = [r for r in every if r.get('axis_reason') in AXIS_TAKEN]
    differs = _axis_differs(every)
    if not rows:
        return reading + _axis_differs_line(differs, seen, m)
    if any(c.get('check') == 'pc1_orientation' and c.get('in_selection', True) and 'Axis not E1' in (c.get('summary') or '')
           for c in checks or ()):
        return (reading + [f'Axis not E1 in {counted(len(rows), "region")}: named in the pc1_orientation check line (run-time checks).']
                + _axis_differs_line(differs, seen, m))
    if 'axis_line' in seen:
        return (reading + [f"Axis not E1 in {counted(len(rows), 'region')}: named on the card of {seen['axis_line']}."]
                + _axis_differs_line(differs, seen, m))
    seen['axis_line'] = m['measure']
    several = len({r['sample'] for r in rows}) > 1
    said = '; '.join(f"{r['region']}" + (f" ({r['sample']})" if several else '') + f": {r['axis_note']}"
                     for r in rows[:AXIS_NOTE_CAP]) + (f'; and {len(rows) - AXIS_NOTE_CAP} more' if len(rows) > AXIS_NOTE_CAP else '')
    return (reading + [f'Axis not E1 in {counted(len(rows), "region")} (orientation table: compartment_orientation/orientation.tsv): {said}']
            + _axis_differs_line(differs, seen, m))


AXIS_TAKEN = ('e1_off_axis_taken', 'e1_dominated_taken')


def _axis_differs(rows):
    """{(condition, region): {sample: rank taken}} for the regions where replicates of one condition were put on different axes
    (the same chromosome, E1 in one replicate and another vector in another): an axis that depends on the replicate is said once."""
    taken = {}
    for r in rows:
        try:
            index = int(float(r.get('chosen_index')))
        except (TypeError, ValueError):
            continue                                  # no rank recorded for this region
        if r.get('sample') and r.get('region'):
            taken.setdefault((r.get('condition') or '', r['region']), {})[r['sample']] = index
    return {key: per for key, per in taken.items() if len(per) > 1 and len(set(per.values())) > 1}


def _axis_differs_line(differs, seen, m):
    """One line: "Axis differs between replicates on chr10 (Trt: Trt_1 E1, Trt_2 E2); ..." (capped like the axis line; said on the first
    card of a page only). [] when no region differs."""
    if not differs or 'axis_differs' in seen:
        return []
    seen['axis_differs'] = m['measure']
    named = [f"{region} ({condition + ': ' if condition else ''}{', '.join(f'{s} E{i}' for s, i in sorted(per.items()))})"
             for (condition, region), per in sorted(differs.items())]
    return ['Axis differs between replicates on ' + '; '.join(named[:AXIS_NOTE_CAP])
            + (f'; and {len(named) - AXIS_NOTE_CAP} more' if len(named) > AXIS_NOTE_CAP else '')
            + ': the same chromosome is read on different eigenvectors in sibling replicates.']


def _e1_line(m, items, root, params, samples):
    """Which E1 track the measure's numbers and verdict read (registry `e1_used`: {says, track?, table?}): one line
    "E1 used: …", the shared track's samples filled into {pooled} (_track_samples; `table` gives the fallback rows),
    so every compartment card says whether it reads each sample's own E1 or one pooled control map's."""
    spec = m.get('e1_used')
    if not spec:
        return []
    reference = _reference(params)
    item = _item(items, spec['table']) if spec.get('table') else None
    rows = _stream(Path(root) / item['path']) if item and (Path(root) / item['path']).is_file() else ()
    members = _track_samples(spec, samples or {}, rows, reference) if spec.get('track') else None
    track = {'assembly_gc': 'assembly GC', 'gc': 'GC', 'gene_density': 'gene density'}.get(params.get('orientation_track'))
    if params.get('orientation_track') == 'registered_signal':
        track = 'registered signal ' + ', '.join(params.get('orientation_signal_sets') or [])
    phasing = f' phased by {track}' if track else ''
    return ['E1 used: ' + spec['says'].replace('{pooled}', _whose(members, reference)).replace('{phasing}', phasing)]


def _rests_on(m, how_readings, compared):
    """The "Rests on" line of the measure (the engine's text, hicagent.readings_text): which reading each axis of the
    measure's declared `readings:` used and who chose it (the plan's `how.readings` rows of this measure), and what the
    companion readings showed (`compared`, from _readings_compare). [] when no axis is to be said."""
    rows = [r for r in how_readings or [] if r.get('measure') == m.get('measure')]
    if not rows:
        return []
    from hicagent.asset_api import rests_on_line
    labels = {key: {**{o['name']: o['short'] for o in axis.get('options') or [] if o.get('short')},
                    **{o['name'] + ' source': o['source'] for o in axis.get('options') or [] if o.get('source')}}
              for key, axis in (m.get('readings') or {}).items()}
    line = rests_on_line(rows, compared, labels)
    return [line] if line else []


def _rests_on_quality(m, checks):
    """"Rests on k of n <units> (<fact>: <criterion>); not established: <unit value>, …" for the measure (the engine's text,
    hicagent.quality): what the run's `quality` check rows (quality.yaml `requires:`) found over the units the measure reads.
    Read from the receipt's check rows, an engine record of verdicts, never computed here. [] when no row reached the measure."""
    from hicagent.asset_api import rests_on_quality_line
    return rests_on_quality_line(checks, m.get('measure'))


FULL_ONLY = 'full depth only'
NOT_RUN = 'full depth only this time (same depth did not run)'
UNAVAILABLE = 'full depth only this time (same depth unavailable, the reason is at the top of the page)'
BOTH = 'full depth + same depth'
DEPTH_ONLY = 'same depth only this time'


def defined_depth(depth, reason):
    """The head of a measure computed at equal depth as part of its definition (receipt depth_reads `definition`):
    what it is computed on and how many draws its rows hold, not a same-depth check of a comparison."""
    drawn = re.search(r'\((\d+) seeds?', depth)
    n = int(drawn.group(1)) if drawn else 0
    if not n:
        return f'{reason}; no equal-depth rows this time'
    return (f"{reason} ({n} draw{'s' if n > 1 else ''}" + ('; full depth beside it)' if depth.startswith(BOTH) else ')'))


POSITION_COLUMNS = ({'chrom', 'start'}, {'chrom1', 'start1'}, {'feature_id'})


def _why(m, branch, catalog, chosen=None):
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


def _input_check_lines(registry, delivered, root, catalog, params):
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
            rows = _selected_rows(spec, item, root, params, spec.get('where') or item.get('where') or {})
            parts = {}
            for r in rows:
                value = r.get(spec['column'])
                if _empty(value) or value == 'not_evaluable':
                    continue
                groups = parts.setdefault(_branch(r), {})
                values = groups.setdefault(_group_key(spec, r), [])
                off = value != spec['expect'] if 'expect' in spec else float(value) <= spec['at_most']
                if off:
                    values.append(
                        (f"{r[spec['each']]} " if spec.get('each') else '') + num(r[spec['value']])
                        + (f" (random {num(r[spec['baseline']])}, 95% upper bound {num(r[spec['baseline_high']])})"
                           if spec.get('baseline') else ''))
            branch = None if None in parts or not parts else _choose_branch(m, parts)
            for key, values in parts.get(branch, {}).items():
                if values:
                    who = _group_name(spec, key)
                    lines.append(f"- {who + ' ' if who else ''}{spec['label']} {', '.join(values)}: {spec['says_off']}. {spec['basis']}")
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
        said = dict.fromkeys(r[spec['column']] for r in (_stream(path) if path.exists() else ()) if not _empty(r.get(spec['column'])))
        if said:
            lines += [f"{spec['label']}:"] + [f'- {x}' for x in said] + ['']
    return lines


def _source_lines(receipt):
    """Where the positions come from (receipt position_sources): each step that called positions, with what it is
    (its registered name, e.g. cooltools dots or the registered loop calls), on which samples, computed in this run
    or reused from an earlier run by id; each registered or declared set by name and the steps reading it. Said
    whenever a run has positions: a reused call read as a new one, or a call read as registered calls, changes what
    a count is a count of (R4/R5 11-19)."""
    rows = receipt.get('position_sources') or []
    names = {r['object_id']: r['name'] for r in receipt.get('external_sets') or []}
    unchecked = {}
    for row in receipt.get('checks') or []:
        if row['check'] != 'reference_consistent' or not row.get('in_selection', True) or not row.get('unchecked_units'):
            continue
        path = Path(row['detail']) if row.get('detail') else None
        details = json.loads(path.read_text()) if path and path.is_file() else []
        for verdict in next((r['verdicts'] for r in details if r['key'] == row['key']), []):
            if verdict['result'] == 'unchecked':
                ids = verdict['unit'].split(' × ', 2)[:2]
                unchecked.setdefault(verdict['reason'], {}).update(dict.fromkeys(names.get(oid, oid) for oid in ids))
    out = []
    for r in rows:
        if 'set' in r:
            out.append(f"- registered set {r['set']} ({r['type']}), read as given by {', '.join(dict.fromkeys(plain_step(receipt, s) for s in r['read_by']))}"
                       + (f" and {len(r['read_by']) - 3} more steps" if len(r['read_by']) > 3 else ''))
            continue
        on = f" on {', '.join(r['samples'])}" if r['samples'] else ''
        when = (f"reused from {', '.join(r['reused_from'])} (the same step on the same inputs, not computed again)"
                if r['reused_from'] else 'computed in this run')
        out.append(f"- {plain_step(receipt, r['step'])}: {r['named']}{on}, {when}")
    resolutions = dict.fromkeys(
        (job['settings']['domain_bin_size_bp'], job['settings']['loop_bin_size_bp'])
        for job in receipt.get('steps') or []
        if job.get('operator') == 'loop_domains' and job.get('status') == 'completed'
        and 'domain_bin_size_bp' in (job.get('settings') or {}))
    for domains, loops in resolutions:
        domain_size = f'{domains:,} bp' if domains is not None else 'unknown resolution'
        loop_size = f'{loops:,} bp' if loops is not None else 'unknown resolution'
        out.append(f'- Loop-domain corner matching used domains at {domain_size} and loops at {loop_size}.')
    if unchecked:
        out.append('- Chromosome length comparisons left unchecked for ' + '. '.join(
            f"{', '.join(inputs)} ({reason})" for reason, inputs in unchecked.items()) + '.')
    return ['Where the positions come from:'] + out + [''] if out else []


def _stated_limit_lines(receipt):
    """What the run said it could not do on this data (receipt dataset_notes from the job's data_notes), one line each:
    the loop caller's chromosomes and resolutions with no normalization vector or no calls, an Arrowhead call with no domains.
    The notes are picked by the engine (hicagent.asset_api.run_stated_limits), the same ones the run page shows."""
    from hicagent.asset_api import run_stated_limits
    return ['Not called (stated by the run): ' + note for note in run_stated_limits(receipt)]


WHY_NOT_CALLED = {'heap': 'Juicer pre had too little heap for KR', 'no vector': 'no normalization vector in the map',
                  'zoom skipped': 'Juicer pre skipped the zoom', 'filter failed': "HiCCUPS' post-processing filter failed"}


def _is_fixed_reference_call(job):
    """Whether a hiccups_loops step called the fixed reference loops: legacy `params.fixed_reference` when set,
    otherwise the reference-loops fragment's step id (`*.loops` or `loops`) once fixed_reference is retired."""
    params = job.get('params') or {}
    if 'fixed_reference' in params:
        return bool(params['fixed_reference'])
    step_id = str(job.get('id') or '')
    return step_id == 'loops' or step_id.endswith('.loops')


def _called_gap_limits(m, steps):
    """Limits of a measure that reads the fixed reference loops (registry `depends` reference_loops), from the calls
    that made them (receipt steps[].settings.not_called, hiccups_loops): a chromosome the caller got no vector for at a
    resolution has no loops there, so it is missing from the positions at that resolution, or altogether when every
    requested resolution is lost. One limit per call step, the chromosomes with what was lost and why."""
    if 'reference_loops' not in (m.get('depends') or []):
        return []
    out = []
    for job in steps or ():
        gaps = (job.get('settings') or {}).get('not_called')
        if job.get('operator') != 'hiccups_loops' or job.get('status') != 'completed' or not gaps \
                or not _is_fixed_reference_call(job):
            continue
        asked = sorted({int(r) for r in (job.get('params') or {}).get('resolutions') or []})
        lost = {}
        for g in gaps:
            for chrom in ([g['chrom']] if g.get('chrom') else ['every chromosome']):
                lost.setdefault(chrom, {}).setdefault(g.get('because') or '', set()).update(
                    [g['resolution']] if g.get('resolution') else asked)
        parts = []
        for chrom, reasons in lost.items():
            resolutions = sorted(set().union(*reasons.values()))
            kept = [r for r in asked if r not in resolutions]
            what = ', '.join(f"{', '.join(f'{r / 1000:g}' for r in sorted(rs))} kb ({WHY_NOT_CALLED.get(why, why)})"
                             for why, rs in reasons.items())
            parts.append(f"{chrom}: no loops called at {what}; "
                         + (f"its positions come from {', '.join(f'{r / 1000:g}' for r in kept)} kb only" if kept
                            else 'it has no positions'))
        out.append(f"Fixed reference loop positions (read by {m.get('measure') or 'this measure'}) leave out what HiCCUPS could not call: " + '; '.join(parts)
                   + '. The measure is read on the loops that were called.')
    return out


def _balance_lines(receipt):
    """Show balancing provenance from completed jobs and nonconvergence recorded by balance steps."""
    scopes = dict.fromkeys(
        scope for job in receipt.get('steps') or [] if job.get('status') == 'completed'
        for scope in (job.get('settings') or {}).get('balance_scope', '').split('; ')
        if ': recomputed, ' in scope)
    warnings = (note for note in receipt.get('dataset_notes') or [] if note.startswith('balance did not converge'))
    return ['Balancing weights: ' + scope for scope in dict.fromkeys([*scopes, *warnings])]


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


def _parameter_line(spec, params):
    """Format a card line using resolved parameters and text for absent values."""
    if any(params.get(name) is None for name in spec['requires']):
        return None
    parts = {}
    fields = defaultdict(lambda: None, params)
    for name, part in spec['parts'].items():
        value = params.get(part['param'])
        if value is None or value == '':
            parts[name] = part['empty']
        elif 'by_value' in part:
            parts[name] = part['by_value'][value]
        elif part.get('format') == 'bp':
            parts[name] = bp(value)
        elif part.get('format') == 'bp_range':
            parts[name] = '–'.join(bp(bound) for bound in value)
        else:
            parts[name] = part['text'].format_map(fields)
    return spec['text'].format_map(parts)


def _parameter_lines(spec, params, steps):
    if not spec:
        return []
    if selector := spec.get('step'):
        configs = (step['params'] for step in steps
                   if step.get('operator') == selector['operator']
                   and step['id'].endswith(selector['id_suffix']))
    else:
        configs = (params,)
    return list(dict.fromkeys(line for config in configs if (line := _parameter_line(spec, config))))


# ------------------------------------------------------------------------------------------------ the summary tables
# Every number a measure card prints comes from its summary step (operators/measure_summary.py): `levels.tsv` (a value per
# condition, reading, region and scope, with n and the range of the samples) and `contrasts.tsv` (an effect with its interval,
# a test with p, its floor and q, n per side, the verdict pair_contrast writes today and the flags). The card formats their
# cells: no mean, ratio, count or ranking is formed here. A number's validity flags (no test, unchecked units, not
# computable, ...) stand on the line of that number, never only in a note. What a summary does not deliver is not on the
# card; the measure's tables hold the rest, named by path (each block of lines says its summary table: "details: <path>").

SUMMARY_TABLES = ('levels', 'contrasts')
SCOPE_KEYS = ('analysis', 'window_bp', 'tolerance_bp', 'flank_bp', 'low_bp', 'high_bp', 'motif_class', 'chroms')
# the flags of a summary row in the card's words. A flag not listed is printed as written, so no flag is ever dropped
FLAG_WORDS = {
    'single_sample_side': 'a side has a single sample',
    'n_too_small_for_test': 'n too small to test',
    'outside_replicate_range': "outside the other side's replicate range",
    'within_replicate_range': "within the other side's replicate range",
    'unit_positions_not_replicates': "the test counts positions (mean of the condition's samples)",
    'p_floor_above_alpha': 'the smallest p this design can give is above 0.05',
    'split_half_only': 'the noise ruler is the split halves alone (counting noise)',
    'declared_pairs_partial': 'only some samples have a declared control pair',
    'pair_flips_preserve_strata': 'pair swaps preserve condition counts within each stratum',
    'not_evaluable': 'not computable',
    'no_finite_values': 'not computable (no finite value)',
    'log2_ratio_needs_positive_values': 'not computable (a log2 ratio needs positive values)',
    'table_not_found': 'not computable (the table was not delivered)',
    'target_no_rows': 'not computable (no row overlaps the target)',
    'family_cannot_pass': 'the BH family cannot pass (its p floors are too high for its size)',
    'no_p_in_source': 'the source table gives no p',
    'no_second_condition': 'no second condition',
    'no_reference_range': 'the reference has one sample, so it has no replicate range',
    'no_declared_table_delivered': 'none of the declared tables was delivered',
    'unstratified_samples': 'some samples have no cohort (their own stratum)',
}
# flags that say how a number was formed, not whether it holds: said once on the title of the block whose rows carry them
DESCRIPTIVE = {'no_sample_column': 'one pooled value (no sample column)', 'no_condition_column': 'no condition column (one value for the pair of conditions)',
               'multiple_rows_per_group': 'the mean of several rows', 'multiple_rows_per_sample': 'several rows per sample, their mean',
               'across_pairs': 'the mean of the cross-condition pairs ending in this condition',
               'no_pairs_of_this_condition': 'no pair of this condition'}
# flags said on lines of their own (the headline order and extremes, the companion readings)
QUIET_FLAGS = ('rank:', 'extreme:', 'reading_direction_differs:', 'reading_order_differs:',
               'left_out:', 'replicate:')
EFFECT_WORDS = {'log2_ratio': 'log2 ratio', 'difference': 'difference', 'fold': 'fold over the null'}
TEST_WORDS = {'rank_sum_positions': 'rank-sum', 'rank_sum_samples': 'exact rank-sum',
              'replicate_permutation': 'replicate permutation', 'distance_permutation': 'distance permutation',
              'sign_flip': 'sign-flip', 'van_elteren': 'van Elteren (stratified rank-sum)',
              'partially_paired_permutation': 'restricted permutation'}
SUMMARY_LINES = 12   # lines of one block (one quantity's levels, or the per-region tests) a full card prints; the rest by path
SUMMARY_BRIEF = 4    # the same on the first screen


class _Summary:
    """The summary tables of one measure on this page: levels and contrasts rows (dicts of text cells, as delivered), the
    receipt's one-line reason for a summary table that was not delivered (an empty summary, no second condition), the
    delivered paths {kind: path}, and the rows the summary wrote for a declared table missing beside delivered ones
    (`table_not_found`: no number, one line per table on the card)."""

    def __init__(self, levels=(), contrasts=(), lines=(), paths=None):
        rows = list(levels), list(contrasts)
        self.missing = [r for part in rows for r in part if 'table_not_found' in _flags(r)]
        self.levels, self.contrasts = ([r for r in part if 'table_not_found' not in _flags(r)] for part in rows)
        self.lines = list(lines)
        self.paths = dict(paths or {})

    def rows(self):
        return self.levels + self.contrasts

    def only(self, tag):
        """The same summary restricted to one reading tag ('' = the primary)."""
        return _Summary([r for r in self.levels if _companion(r) == tag],
                        [r for r in self.contrasts if _companion(r) == tag], (), self.paths)


def _tsv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def _summary_of(measure, root, folder, receipt):
    """The delivered summary of `measure`: `<folder>/<measure>_summary_levels/levels.tsv` and `..._contrasts/contrasts.tsv`,
    and the receipt's not_produced line of a summary table that was not delivered (the summary says why)."""
    out = _Summary()
    omitted = receipt.get('not_produced') or {}
    read = {}
    for kind in SUMMARY_TABLES:
        relative = f'{folder}/{measure}_summary_{kind}/{kind}.tsv'
        path = Path(root) / relative
        if path.is_file():
            read[kind] = _tsv(path)
            out.paths[kind] = f'{measure}_summary_{kind}/{kind}.tsv'   # as detail(section="table", path=...) takes it
        elif relative in omitted:
            out.lines.append((kind, str(omitted[relative])))
    return _Summary(read.get('levels', ()), read.get('contrasts', ()), out.lines, out.paths)


def _flags(row):
    return [f for f in str(row.get('flags') or '').split(';') if f]


def _flag_words(flag):
    if flag.startswith('positions_dropped_nonfinite:'):
        ref, _, cond = flag.partition(':')[2].partition('/')
        if ref and cond:
            return f'positions with missing or non-finite sample values dropped (reference {ref}, condition {cond})'
    if flag.startswith('positions_dropped_nonpositive:'):
        ref, _, cond = flag.partition(':')[2].partition('/')
        if ref and cond:
            return f'positions with non-positive condition means dropped for the log2 ratio (reference {ref}, condition {cond})'
    if flag.startswith('quality_unchecked:'):
        # k/n or no_units: the units of the samples a requirement checked and the ones that passed (operators/measure_summary.py)
        _, fact, share = (flag.split(':') + ['', ''])[:3]
        if share == 'no_units':
            word = ('orientation' if any(x in fact for x in ('orient', 'pc1', 'e1')) else
                    'convergence' if 'converg' in fact else fact.replace('_', ' '))
            return f'{word} not judged (no applicable units)'
        k, _, n = share.partition('/')
        word = ('orientation unchecked' if any(x in fact for x in ('orient', 'pc1', 'e1')) else
                'not converged' if 'converg' in fact else f'{fact.replace("_", " ")} unchecked')
        return f'{word}: {k} of {n} units established'
    if flag.startswith('not_converged'):
        return 'not converged' + (f" ({flag.split(':', 1)[1]})" if ':' in flag else '')
    return FLAG_WORDS.get(flag, flag.replace('_', ' '))


# {fact: [not-established units]} of the card being built: the receipt's `quality` check rows that reached its measure
# (quality.not_established: unit, result, measured {sample, region, rho, basis}), so a flagged line names its units
_QUALITY = ContextVar('quality_units', default={})
# the samples whose weights the engine recomputed (a layer stored as NaN, rebalanced) that the measure being carded reads
# (receipt weights_recomputed): the line of a number of such a sample says so
_RECOMPUTED = ContextVar('weights_recomputed', default=frozenset())
RECOMPUTED_FLAG = 'weights recomputed by the engine'
NAMED = 4   # failing units named on one line; the rest are counted (the Rests on line names more)


def _quality_units(m, checks):
    out = {}
    for row in checks or []:
        record = row.get('quality') or {}
        if m.get('measure') in (record.get('measures') or []):
            for unit in record.get('not_established') or []:
                out.setdefault(record.get('fact'), {}).setdefault(unit.get('unit'), unit)
    return {fact: list(units.values()) for fact, units in out.items()}


def _unit_said(fact, unit):
    measured = unit.get('measured') if isinstance(unit.get('measured'), dict) else {}
    if fact == 'orientation' and 'rho' in measured:
        rho = measured.get('rho')
        return f"{unit.get('unit')} ρ {'undefined' if rho is None or _empty(str(rho)) else num(str(rho))}"
    return str(unit.get('unit'))


def _named(fact, row):
    """'; not established: S1 chr10 ρ 0.017, …' for a row flagged on `fact`: the units of the row's samples (all the
    requirement's units when the row names no sample, or none of its samples is among them)."""
    units = _QUALITY.get().get(fact) or []
    samples = set(filter(None, str(row.get('samples') or '').split(';')))
    mine = [u for u in units if (u.get('measured') or {}).get('sample') in samples] if samples else []
    units = sorted(mine or units, key=lambda u: str(u.get('unit')))
    if not units:
        return ''
    said = [_unit_said(fact, u) for u in units[:NAMED]]
    return '; not established: ' + ', '.join(said) + (f' and {len(units) - NAMED} more' if len(units) > NAMED else '')


def _rests_on_words(flag, flags):
    """`rests_on:<fact>:k/n` (4b-early: on every row of a summary whose requirements include the orientation of E1): said
    only when it says something the row's other flags do not: 0/0 (no unit judged: a supplied track, neither confirmed nor
    failed), or k < n without a quality_unchecked flag on the same fact."""
    _, fact, share = (flag.split(':') + ['', ''])[:3]
    k, _, n = share.partition('/')
    if n in ('0', '') and k in ('0', ''):
        if any(f == f'quality_unchecked:{fact}:no_units' for f in flags):
            return ''
        return f'{fact} not judged (no unit judged: a supplied track)'
    if k != n and not any(f.startswith(f'quality_unchecked:{fact}:') for f in flags):
        return f'{fact}: rests on {k} of {n} units'
    return ''


def _validity(rows, value_column='value'):
    """The validity of one printed number, in words, from its summary row(s): every flag the rows carry (bar the ones said
    on lines of their own), with the units a quality requirement left out named; "not computable" for an empty value;
    any row `reason` copied from the source table; "rests on k of n units" when a requirement left units out. '' when clean."""
    said = []
    reasons = []
    for r in rows:
        flags = [f for f in _flags(r) if not f.startswith(QUIET_FLAGS) and f not in DESCRIPTIVE]
        for f in flags:
            if f.startswith('rests_on:'):
                said.append(_rests_on_words(f, flags))
            elif f.startswith('quality_unchecked:'):
                said.append(_flag_words(f) + _named(f.split(':')[1], r))
            else:
                said.append(_flag_words(f))
        row_samples = set(filter(None, str(r.get('samples') or '').split(';')))
        # a row that names no sample (a pooled table: no sample column) rests on every sample the measure read, the rebalanced ones too
        if _RECOMPUTED.get() & row_samples if row_samples else _RECOMPUTED.get():
            said.append(RECOMPUTED_FLAG)
        said = [x for x in said if x]
        ok, total = r.get('units_ok'), r.get('units_total')
        if not _empty(ok) and not _empty(total) and float(ok) < float(total) \
                and not any(f.startswith('quality_unchecked:') or (f.startswith('rests_on:') and _rests_on_words(f, flags))
                            for f in flags):
            said.append(f'rests on {num(ok)} of {num(total)} units')
        if not _empty(r.get('reason')):
            reasons.append(str(r['reason']).strip())
    if rows and all(_empty(r.get(value_column)) for r in rows) and not any(w.startswith('not computable') for w in said):
        said.insert(0, 'not computable')
    if reasons:
        why = '; '.join(dict.fromkeys(reasons))
        replaced = False
        for i, item in enumerate(said):
            if item in ('not computable', 'not computable (no finite value)'):
                said[i] = f'not computable ({why})'
                replaced = True
                break
        if not replaced:
            said.append(why)
    return '; '.join(dict.fromkeys(said))


def _with_validity(text, rows, value_column='value'):
    flags = _validity(rows, value_column)
    return f'{text} [{flags}]' if flags else text


def _spec_kind(spec):
    """The `row_kind` a summary row of this row spec carries (operators/measure_summary.py row_kind)."""
    where = spec.get('where')
    if not where:
        return f"table={spec.get('table', '')}"
    parts = []
    for column, want in where.items():
        op = '='
        if isinstance(want, dict):
            want, op = want.get('not'), '!='
        parts.append(f"{column}{op}{'|'.join(map(str, want)) if isinstance(want, list) else want}")
    return ','.join(parts)


def _labels(m):
    """{(reading, row_kind, quantity): row spec} of the measure's `summary.rows`, the spec a summary row comes from (its
    label, `beside`, region columns); a summary written before row_kind named a spec with no `where` has row_kind ''."""
    out = {}
    for spec in (m.get('summary') or {}).get('rows') or []:
        quantity = 'n_rows' if spec.get('count') else spec.get('value')
        kinds = [_spec_kind(spec)] + ([''] if not spec.get('where') else [])
        for kind in kinds:
            out.setdefault((spec.get('reading') or 'primary', kind, quantity), spec)
            out.setdefault(('*', kind, quantity), spec)
    return out


def _spec_of(labels, row):
    key = (row.get('row_kind') or '', row.get('quantity') or '')
    return labels.get((row.get('reading') or 'primary', *key)) or labels.get(('*', *key)) or {}


def _label_of(labels, row):
    return _spec_of(labels, row).get('label') or str(row.get('quantity') or '').replace('_', ' ')


def _region_columns(spec):
    by = [c for c in spec.get('by') or [] if c not in ('condition', 'sample', 'depth_seed') and c not in SCOPE_KEYS]
    return by + ([spec['count']] if spec.get('count') else [])


REFERENCE_COLUMNS = ('reference_condition',)   # a `by` column naming the control of a row's condition: said as control→condition


def _region(row, spec=None):
    """The region of a summary row as printed: its `by` cells, a `_bp` column as a size (chr1 2.5Mb); a reference-condition
    cell is not a region (_condition says it)."""
    names = _region_columns(spec or {})
    out = []
    for k, x in enumerate(str(row.get('region') or '').split('|')):
        column = names[k] if k < len(names) else ''
        if x == '' or column in REFERENCE_COLUMNS:
            continue
        try:
            out.append(bp(x) if column.endswith('_bp') else x)
        except ValueError:
            out.append(x)
    return ' '.join(out)


def _condition(row, spec=None):
    """The condition of a summary row as printed: control→condition when a `by` column names its control."""
    cond = row.get('condition') or ''
    names = _region_columns(spec or {})
    cells = str(row.get('region') or '').split('|')
    ref = next((cells[k] for k, c in enumerate(names) if c in REFERENCE_COLUMNS and k < len(cells) and cells[k]), '')
    return f'{ref}→{cond}' if ref and cond else cond or ref


def _scope(row):
    """The window, tolerance, distance band or motif class of a summary row (ident)."""
    return ident({k: row.get(k, '') for k in SCOPE_KEYS if k != 'analysis'})


def _seed(row):
    return '' if _empty(row.get('depth_seed')) else str(int(float(row['depth_seed'])))


def _row_branch(row):
    return row.get('branch') or 'main'


def _companion(row):
    """The reading tag of a companion row: an axis option (`window:w500k`), a leave-out (`leave_out:without_<sample>`) or a test
    beside the default (`test:replicate_permutation`); '' for the primary."""
    tag = row.get('reading') or 'primary'
    return '' if tag == 'primary' else tag


def _group(rows, keys):
    out = {}
    for r in rows:
        out.setdefault(tuple(r.get(k) or '' for k in keys), []).append(r)
    return out


def _seed_span(rows, column):
    """The column's cells over the depth seeds of one line, as printed: one number when they agree, else lowest–highest (the
    cells themselves, never a mean)."""
    cells = [r[column] for r in rows if not _empty(r.get(column))]
    if not cells:
        return ''
    if len({num(c) for c in cells}) == 1:
        return num(cells[0])
    return span(min(cells, key=float), max(cells, key=float))


def _summary_depth(m, summary, catalog, unavailable=False):
    """The card head's depth word from the summary rows' branches and seeds (what the delivered numbers hold)."""
    seeds, main = set(), False
    for r in summary.rows():
        if _row_branch(r) == 'depth':
            seeds.add(_seed(r) or '?')
        else:
            main = True
    n = len(seeds - {'?'}) or 1
    if seeds and not main:
        return f'{DEPTH_ONLY} ({n} seed{"s" if n > 1 else ""}; full depth did not run)'
    if seeds:
        return f'{BOTH} ({n} seed{"s" if n > 1 else ""})'
    if not catalog.depth_reading(m) and not m.get('equal_depth_definition'):
        return FULL_ONLY
    return UNAVAILABLE if unavailable else NOT_RUN


class _Block(tuple):
    """(title, lines, path) of a block of summary lines, with the summary rows it prints (`rows`) and the pointer lines of the
    delivered tables placed after it (`pointers`, _place_pointers)."""

    def __new__(cls, title, lines, path, rows=()):
        block = super().__new__(cls, (title, lines, path))
        block.rows, block.pointers = list(rows), []
        return block


def _block(title, lines, path, rows=(), key=''):
    """A block of summary lines under its title, with the summary table and the row key the agent reads them by
    (`details: <path> <column>=<value> ...`) and the flags of its rows that say how the numbers were formed:
    (title, lines, path)."""
    if not lines:
        return []
    formed = list(dict.fromkeys(DESCRIPTIVE[f] for r in rows for f in _flags(r) if f in DESCRIPTIVE))
    return [_Block(title + (f" [{'; '.join(formed)}]" if formed else ''), lines, f'{path} {key}'.strip() if path else '', rows)]


def _key(m, rows, *columns):
    """The row key of a block: the summary columns its rows share (measure, reading, row_kind, quantity)."""
    parts = [f"measure={m['measure']}"]
    for column in columns:
        values = {r.get(column) or '' for r in rows}
        if len(values) == 1 and next(iter(values)):
            parts.append(f'{column}={next(iter(values))}')
    return ' '.join(parts)


def _raw_pointer(labels, rows, raw):
    """For a flagged line: the delivered table its summary row was read from and the key columns (the row spec's table,
    `where` and `by`), so the agent can look at the units behind the flag."""
    spec = _spec_of(labels, rows[0]) if rows else {}
    if not spec.get('table'):
        return ''
    where = ' '.join(f"{c}={v if not isinstance(v, dict) else '!' + str(v.get('not'))}" for c, v in (spec.get('where') or {}).items())
    by = ', '.join(c for c in spec.get('by') or [] if c != 'condition')
    return f" (raw: {raw.get(spec['table'], spec['table'])}" + (f' {where}' if where else '') + (f'; by {by}' if by else '') + ')'


def _pointed(line, labels, rows, raw):
    """A summary line with the raw table pointer when one of its numbers carries a validity flag."""
    return line + _raw_pointer(labels, rows, raw) if raw is not None and _validity(rows, 'value' if 'value' in rows[0] else 'effect') else line


def _shown(blocks, limit):
    """The card lines of summary blocks, at most `limit` lines of each; the rest named by the block's path."""
    out = []
    for item in blocks:
        if isinstance(item, str):
            out.append(item)
            continue
        title, lines, path = item
        out.append(f'{title} (details: {path}):' if path else f'{title}:')
        out += lines if len(lines) <= limit else \
            lines[:limit] + [f'- … {len(lines) - limit} more lines, see {path or "the summary"}']
        out += getattr(item, 'pointers', ())     # after its lines, whatever the limit cut: first_screen keeps them
    return out


# ---- contrasts: the verdict line and the test

CONTRAST_KEYS = ('row_kind', 'quantity', 'region', *SCOPE_KEYS, 'stratum', 'reference', 'condition', 'target', 'test')
PER_REPLICATE = 'per_replicate'   # operators/measure_summary.py: a row that reads one replicate against the reference's range


def _today_row(row):
    """The summary row as pair_contrast's verdict row (_tier): today_* cells and the single-sample sides from n per side."""
    singles = [c for c, n in ((row.get('reference'), row.get('n_ref')), (row.get('condition'), row.get('n_cond')))
               if c and not _empty(n) and float(n) == 1]
    return {'verdict': row.get('today_verdict') or '',
            'noise': '' if _empty(row.get('today_noise')) else row['today_noise'], 'single_sides': ', '.join(singles),
            'split_sides': row.get('condition') if 'split_half_only' in _flags(row) else '',
            'reference_condition': row.get('reference') or '', 'condition': row.get('condition') or '',
            'evidence': ' and '.join(singles)}


def _today_margin(rows):
    margin, noise = _seed_span(rows, 'today_margin'), _seed_span(rows, 'today_noise')
    if not margin:
        return ''
    word = 'split-half spread' if rows[0].get('today_verdict') in (BEYOND_HALVES, WITHIN_HALVES) else 'within-pair spread'
    return f"margin {margin}" + (f"; {word} {noise}" if noise else '')


SEPARATION = 'condition separation'   # the described reading of the replicate rule (measures/replicate_rule.yaml)


def _separation(rows):
    """The described reading "condition separation" of one contrast (pair_contrast through the summary's today_* cells):
    the closest cross-condition pair, the farthest within-condition pair, their margin and n pairs each, as numbers (the
    seeds' cells as spans). No outcome word: printed after the primary row. '' when the row carries none."""
    r = rows[0]
    v = r.get('today_verdict') or ''
    if not v:
        return ''
    if v == 'not_evaluable':
        return f"{SEPARATION}: not computable (within-condition or cross-condition pairs missing)"
    if v in NO_REPLICATES:
        return f"{SEPARATION}: no within-condition pair (each side it reads has one sample) [n too small to test]"
    if v in (BEYOND_HALVES, WITHIN_HALVES):   # split halves alone: a described line of its own, never on the comparison line
        return ''
    closest, farthest = _seed_span(rows, 'today_cross_closest'), _seed_span(rows, 'today_within_farthest')
    margin, spread = _seed_span(rows, 'today_margin'), _seed_span(rows, 'today_noise')
    halves = False
    within = 'within-condition pair'
    parts = ([f"closest cross-condition pair {closest}", f"farthest {within} {farthest}"] if closest and farthest else [])
    if margin:
        parts.append(f"margin {margin}")
    said = ', '.join(parts)
    n_x, n_w = _seed_span(rows, 'today_n_across'), _seed_span(rows, 'today_n_within')
    if n_x and n_w:
        said += f"; {n_x} cross, {n_w} within pairs"
    if spread:
        said += f"; {'split-half' if halves else 'within-pair'} spread {spread}"
    t = _today_row(r)
    flag = f" [single sample side: {_one_side(t)}]" if _singles(t) else ''
    return f"{SEPARATION}: {said or 'no numbers'}{flag}"


def _split_half(rows):
    """The described reading "split-half counting noise" of a contrast whose only within pair is the two random halves of
    a sample's reads (pair_contrast beyond / within split-half noise): the half pair's distance and the closest
    cross-condition pair, as numbers; '' otherwise. Printed on a line of its own, never on the comparison line."""
    r = rows[0]
    if r.get('today_verdict') not in (BEYOND_HALVES, WITHIN_HALVES):
        return ''
    d_h, closest = _seed_span(rows, 'today_within_farthest'), _seed_span(rows, 'today_cross_closest')
    sides = ' and '.join(x for x in (r.get('reference'), r.get('condition')) if x)
    return (f"split-half counting noise of {sides}: {d_h or MISSING} (two random halves of one sample's reads: half depth, "
            f"counting noise only, not replicate variation)" + (f"; closest cross-condition pair {closest}" if closest else ''))


def _test_name(row, p):
    test = row.get('test') or ''
    if test == 'source':
        return row.get('test_source') or "the operator's own test"
    if test and test != 'none':
        return TEST_WORDS.get(test, test.replace('_', ' '))
    return 'test' if p and row.get('unit') else ''


def _test_text(rows):
    """The design-matched test of one contrast: effect with its interval, the test and its unit, p with its floor, q, n per
    side and the draws (the seeds' cells as spans); the validity flags in brackets."""
    r = rows[0]
    if r.get('design') == 'stated':    # a verdict the table states itself (verdict_of): what it compares, no test of ours
        return r.get('test_source') or 'the verdict the table states'
    parts = []
    effect = _seed_span(rows, 'effect')
    kind = EFFECT_WORDS.get(r.get('effect_kind') or '', (r.get('effect_kind') or '').replace('_', ' '))
    if effect:
        lo, hi = _seed_span(rows, 'ci_low'), _seed_span(rows, 'ci_high')
        level = '' if _empty(r.get('ci_level')) else f", {num(r['ci_level'])} interval"
        parts.append(f"effect {effect}{f' ({kind})' if kind else ''}" + (f" [{lo}, {hi}{level}]" if lo and hi else ''))
    unit = r.get('unit') or ''
    p = _seed_span(rows, 'p')
    if test := _test_name(r, p):
        parts.append(test + (f" over {unit}" if unit else ''))
    if p:
        floor = _seed_span(rows, 'p_floor')
        parts.append(f"p {p}" + (f" (floor {floor})" if floor else ''))
        q = _seed_span(rows, 'q')
        if q and not _empty(r.get('m')) and float(r['m']) > 1:
            parts.append(f"BH q {q} over {num(r['m'])}")
    else:
        floor = _seed_span(rows, 'p_floor')
        parts.append('no test' + (f" (the lowest p this design can give is {floor})" if floor else ''))
    if not _empty(r.get('n_ref')) or not _empty(r.get('n_cond')):
        parts.append(f"n {num(r.get('n_ref') or '')} vs {num(r.get('n_cond') or '')}")
    if not _empty(r.get('n_matched_pairs')):
        pairs = _seed_span(rows, 'n_matched_pairs')
        unmatched = _seed_span(rows, 'n_unmatched_samples')
        parts.append(f"{pairs} matched {'pair' if pairs == '1' else 'pairs'}, "
                     f"{unmatched} unmatched {'sample' if unmatched == '1' else 'samples'}")
    if r.get('directions'):     # each unit's own effect: the direction count, and the effects themselves when there is no test
        each = '' if p or _empty(r.get('unit_effects')) else f" ({str(r['unit_effects']).replace(';', ', ')})"
        parts.append(f"{unit or 'units'}: {r['directions']}{each}")
    if not _empty(r.get('n_draws')):
        parts.append(f"{num(r['n_draws'])} draws")
    return _with_validity(', '.join(parts), rows, 'effect')


def _who_of(labels, r, several_kinds):
    who = [f"{r['reference']}→{r.get('condition') or ''}" if r.get('reference') else _condition(r, _spec_of(labels, r))]
    if r.get('stratum'):     # a cohort, a batch (batch=<b>) or both (<cohort>|batch=<b>)
        who.append(' '.join(x.replace('batch=', 'batch ') if x.startswith('batch=') else f"cohort {x}"
                            for x in str(r['stratum']).split('|')))
    who += [_scope(r), _region(r, _spec_of(labels, r))]
    if r.get('target'):
        who.append(f"target {r['target']}")
    if several_kinds:
        who.append(f"[{_label_of(labels, r)}]")
    return ' '.join(x for x in who if x)


def _replicate_lines(labels, summary, branch):
    """The per-replicate rows (`per_replicate: true` row specs) as lines: for each comparison, region and quantity, each replicate of
    the condition with its value, the sign of its change against the reference's mean and whether it lies inside the range of the
    reference's replicates. Descriptive: no direction is claimed from them."""
    rows = [r for r in summary.contrasts if r.get('test') == PER_REPLICATE and _row_branch(r) == branch and not _seed(r)]
    several = len({(r.get('row_kind'), r.get('quantity')) for r in rows}) > 1
    lines = []
    for _, group in _group(rows, CONTRAST_KEYS).items():
        said = []
        for r in sorted(group, key=lambda x: next((f[10:] for f in _flags(x) if f.startswith('replicate:')), '')):
            name = next((f[10:] for f in _flags(r) if f.startswith('replicate:')), '')
            effect = float(r['effect']) if not _empty(r.get('effect')) else 0.0
            sign = 'above' if effect > 0 else 'below' if effect < 0 else 'at'
            where = ('outside' if 'outside_replicate_range' in _flags(r) else 'inside' if 'within_replicate_range' in _flags(r) else '')
            where = (f"{where} the {r['reference']} replicate range" if where else 'no reference replicate range (one reference sample)')
            said.append(f"{name} {num(r['statistic'])}: {sign} the {r['reference']} mean, {where}")
        r = group[0]
        range_text = str(r.get('test_source') or '').removeprefix('range of the ').strip()
        lines.append(f"- {_who_of(labels, r, several)}: " + '; '.join(said) + (f" ({range_text})" if range_text else ''))
    return lines


def _contrast_lines(labels, summary, branch, other, raw=None):
    """(verdict lines, test lines, notes) of one reading: a verdict line per contrast that carries today's verdict (its
    words, margin and test; the other branch's verdict beside it; the depth seeds of one line as spans and whether their
    verdicts agree), and a test line per contrast without one (a per-region effect beside a genome-wide verdict)."""
    rows = [r for r in summary.contrasts if r.get('test') != PER_REPLICATE]
    verdicts, tests, notes = [], [], set()
    several = len({(r.get('row_kind'), r.get('quantity')) for r in rows}) > 1
    mine = _group([r for r in rows if _row_branch(r) == branch], CONTRAST_KEYS)
    theirs = _group([r for r in rows if _row_branch(r) == other], CONTRAST_KEYS)
    for key, group in mine.items():
        merged = [r for r in group if not _seed(r)] or group
        who = _who_of(labels, group[0], several)
        test = _test_text(group)
        if not merged[0].get('today_verdict'):
            tests.append(_pointed(f"- {who}: {test}", labels, group, raw))
            continue
        separation = _separation(group)
        line = f"- {who}: {test}" + (f" | {separation}" if separation else '')
        seeds = sorted({_seed(x) for x in group if _seed(x)})
        if len(seeds) > 1:
            line += f" ({len(seeds)} seeds: the numbers are their range)"
        twin = [x for x in theirs.get(key, []) if x.get('today_verdict')]
        if twin:
            effect = _seed_span(twin, 'effect')
            if effect:
                line += f" | {BRANCH_EN[other]} effect {effect}"
                mine_e = [float(x['effect']) for x in group if not _empty(x.get('effect'))]
                their_e = [float(x['effect']) for x in twin if not _empty(x.get('effect'))]
                if mine_e and their_e and (min(mine_e) > 0 > max(their_e) or max(mine_e) < 0 < min(their_e)):
                    notes.add('the two depth branches give effects of opposite sign')
        r = merged[0]
        details = ' '.join(x for x in (summary.paths.get('contrasts', ''), f"reading={r.get('reading') or 'primary'}",
                                       f"quantity={r.get('quantity')}", f"condition={r.get('condition')}") if x)
        verdicts.append(_pointed(line + f" | details: {details}", labels, group, raw))
        halves = _split_half(group)
        if halves:
            verdicts.append(f"  {halves}")
    return verdicts, tests, notes


# ---- levels: the numbers of each condition

def _level_value(group):
    """One quantity of one condition as printed: the condition mean with n and the lowest and highest sample, or the one value
    (one sample, or a pooled table with no sample column); the seeds' cells as spans; its validity flags in brackets."""
    r = group[0]
    value = _seed_span(group, 'value')
    if not value:
        return _with_validity(MISSING, group)
    n = r.get('n') or ''
    seeds = sorted({_seed(x) for x in group if _seed(x)})
    seeded = f'{len(seeds)} seeds' if len(seeds) > 1 else ''
    if _empty(n) or float(n) <= 1:
        sample = '' if _empty(n) or float(n) == 0 or r.get('samples') == r.get('condition') else (r.get('samples') or '1 sample')
        inner = '; '.join(x for x in (seeded, sample) if x)
        text = value + (f' ({inner})' if inner else '')
    else:
        lo, hi = _seed_span(group, 'value_low'), _seed_span(group, 'value_high')
        text = f"mean {value} ({seeded + '; ' if seeded else ''}{num(n)} samples, lowest {lo}, highest {hi})"
    return _with_validity(text, group)


LEVEL_LINE = ('condition', 'stratum', *SCOPE_KEYS, 'region', 'target')
_ORDER = ContextVar('condition_order', default=())


def _order_of(condition):
    """The place of a condition in the run's condition order (condition_order, else conditions); the rest after, as the
    summary lists them."""
    order = list(_ORDER.get())
    return order.index(condition) if condition in order else len(order)


def _single_no_value(r):
    """A condition of one sample with no value: the "Summary note" of the primary's levels counts it, once, with the table's reason."""
    # library choice [A490]
    return 'no_finite_values' in _flags(r) and not _empty(r.get('n')) and float(r['n']) == 1 and bool(r.get('condition'))


def _depth_dependence_text(rule, group):
    """The words for a count that collapses at equal depth (a row spec's `depth_dependence: {below, basis}`): "the call set
    depends on depth: N at full depth, M at equal depth" when the equal-depth draws exist and even the largest of them is below
    `below` of the full-depth count; nothing without draws, without a positive full-depth count, or when the draws hold up."""
    full = [x for x in group if _row_branch(x) == 'main' and not _empty(x.get('value'))]
    draws = [x for x in group if _row_branch(x) == 'depth' and not _empty(x.get('value'))]
    try:
        top = float(full[0]['value'])
        largest = max(float(x['value']) for x in draws)
    except (IndexError, ValueError):
        return ''
    if top <= 0 or largest >= float(rule['below']) * top:
        return ''
    return (f"the call set depends on depth: {num(full[0]['value'])} at full depth, {_seed_span(draws, 'value')} at equal depth"
            f"{f' ({len(draws)} seeds)' if len(draws) > 1 else ''}; the equal-depth count is below {float(rule['below']):.3g} of the full-depth count")


def _level_lines(labels, summary, branch, other, reference, raw=None, collapse_singles=False, *, rank=None):
    """(blocks, heads): the levels of one reading, a block per quantity (in the order the summary has them; a `beside`
    quantity joins the line of the quantity before it), a line per condition, scope and region, lines with a value before
    lines with none (the reference first inside each), the other branch beside the card's when both ran. collapse_singles
    (the primary, whose Summary note counts them): a one-sample condition with no value gets no line of its own.
    The declared rank quantity's lines are sorted by descending value on the card's branch.
    heads: [(who, {label: (number, table)})] of the region-less lines."""
    from hicagent.asset_api import level_preview_order

    rows = summary.levels
    if not rows:
        return [], []
    both = {_row_branch(r) for r in rows} >= {branch, other}
    kind_of = lambda r: (r.get('row_kind'), r.get('quantity'))
    leads, beside = [], {}
    for r in rows:
        kind = kind_of(r)
        if kind in leads or any(kind in v for v in beside.values()):
            continue
        if _spec_of(labels, r).get('beside') and leads:
            beside.setdefault(leads[-1], []).append(kind)
        else:
            leads.append(kind)
    blocks, heads = [], {}
    for kind in leads:
        mine = [r for r in rows if kind_of(r) == kind]
        label = _label_of(labels, mine[0])
        spec = _spec_of(labels, mine[0])
        lines = []
        groups = _group(mine, LEVEL_LINE)
        valueless = lambda g: all(_empty(x.get('value')) for x in g)
        ordered = sorted(groups, key=lambda k: (valueless(groups[k]), not _is_reference(k[0], reference), _order_of(k[0])))
        if rank and kind[1] == rank:
            def rank_group(key):
                on = [r for r in groups[key] if _row_branch(r) == branch]
                return min(level_preview_order(r, rank) for r in on or groups[key])

            ordered.sort(key=rank_group)
        for key in ordered:
            group = groups[key]
            r = group[0]
            if collapse_singles and not both and all(_single_no_value(x) for x in group if _row_branch(x) == branch):
                continue
            parts = []
            for b in ([branch, other] if both else [branch]):
                on = [x for x in group if _row_branch(x) == b]
                if not on:
                    continue
                said = _level_value(on)
                for extra in beside.get(kind, []):
                    twin = [x for x in rows if kind_of(x) == extra and _row_branch(x) == b
                            and tuple(x.get(k) or '' for k in LEVEL_LINE) == key]
                    if twin:
                        lead_unit = str(on[0].get('unit') or '').strip()
                        twin_unit = str(twin[0].get('unit') or '').strip()
                        unit_tag = f' ({twin_unit})' if twin_unit and twin_unit != lead_unit else ''
                        said += f"; {_label_of(labels, twin[0])} {_level_value(twin)}{unit_tag}"
                parts.append((f"{BRANCH_EN[b]} " if both else '') + said)
                # a row declared `key` (measure summary rows) is a head also when it carries a region: the measure has no one
                # number, and its key readings must reach the opening line and the answer sheet (the region before the condition)
                if b == branch and (not r.get('region') or spec.get('key')) and not _empty(r.get('value')):
                    who = ' '.join(x for x in ((_region(r, spec) if r.get('region') else ''), r.get('condition') or '', _scope(r)) if x)
                    heads.setdefault(who, {})[label] = (_seed_span(on, 'value'), summary.paths.get('levels', ''))
            if not parts:
                continue
            who = ' '.join(x for x in (_condition(r, spec), f"cohort {r['stratum']}" if r.get('stratum') else '',
                                       _scope(r), _region(r, spec), f"target {r['target']}" if r.get('target') else '') if x)
            lines.append(_pointed(f"- {who}: " + ' | '.join(parts), labels, group, raw))
            if both and spec.get('depth_dependence'):
                said = _depth_dependence_text(spec['depth_dependence'], group)
                if said:
                    lines.append(f"  - {who}: {said}")
        blocks.append((label, lines, mine))
    return blocks, list(heads.items())


def _ranked_groups(summary, branch):
    """{line key: [the rows of one ordered line, in rank order]} of a summary: the quantities `rank:k` ranks inside one scope,
    region and condition (a headline `order: levels`)."""
    rows = [r for r in summary.levels if _row_branch(r) == branch and not _seed(r)] or \
        [r for r in summary.levels if _row_branch(r) == branch]
    ranked = {id(r): int(f.split(':', 1)[1]) for r in rows for f in _flags(r) if f.startswith('rank:')}
    return {key: sorted(group, key=lambda x: ranked[id(x)])
            for key, group in _group([r for r in rows if id(r) in ranked], LEVEL_LINE).items()}


def _order_text(labels, group):
    return ' > '.join(_with_validity(f"{_label_of(labels, x)} {num(x['value'])}", [x]) for x in group)


def _headline_lines(m, labels, summary, branch, readings=None):
    """The measure's declared headline (summary.headline), from the flags the summary sets: `order: levels` the quantities of
    one line ranked (rank:k), `extremes` the highest and lowest region of each quantity (extreme:max / extreme:min). No
    ranking is done here. readings: {tag: that reading's summary}: where a reading ranks the quantities in another order than
    the primary (the primary rows say `reading_order_differs:<tag>`), the primary's line says so, with the reading's order."""
    head = (m.get('summary') or {}).get('headline') or {}
    rows = [r for r in summary.levels if _row_branch(r) == branch and not _seed(r)] or \
        [r for r in summary.levels if _row_branch(r) == branch]
    out = []
    if head.get('order'):
        others = {tag: _ranked_groups(sub, branch) for tag, sub in (readings or {}).items()}
        for key, group in _ranked_groups(summary, branch).items():
            r = group[0]
            who = ' '.join(x for x in (_condition(r, _spec_of(labels, r)), _scope(r), _region(r, _spec_of(labels, r))) if x)
            line = f"- Order{' in ' + who if who else ''}: " + _order_text(labels, group)
            changed = {f.split(':', 1)[1] for x in group for f in _flags(x) if f.startswith('reading_order_differs:')}
            for tag in changed:
                if key in others.get(tag, {}):
                    line += f"; order changes under {tag}: " + _order_text(labels, others[tag][key])
            out.append(line)
    if head.get('extremes'):
        groups = {}
        for r in rows:
            if any(f.startswith('extreme:') for f in _flags(r)):
                outer = '|'.join(str(r.get('region') or '').split('|')[:-1])
                groups.setdefault((r.get('row_kind'), r.get('quantity'), r.get('condition') or '', _scope(r), outer), []).append(r)
        for (_, _, cond, scope, outer), group in groups.items():
            said = [_with_validity(f"{word} {str(r.get('region') or '').split('|')[-1]} {num(r['value'])}", [r])
                    for word, flag in (('highest', 'extreme:max'), ('lowest', 'extreme:min')) for r in group if flag in _flags(r)]
            who = ' '.join(x for x in (cond, scope, outer.replace('|', ' ')) if x)
            out.append(f"- {_label_of(labels, group[0])}{', ' + who if who else ''}: " + ', '.join(said))
    return out


def _reading_tags(summary):
    """The companion readings the summary delivers: axis options (`<axis>:<option>`), in the order of the rows."""
    return list(dict.fromkeys(_companion(r) for r in summary.rows()
                              if _companion(r) and not _companion(r).startswith(('leave_out:', 'test:'))))


def _reading_name(m, axis, option):
    """How a reading is named in a sentence: its declared `short`, else its name; the primary when `option` is None."""
    options = (((m or {}).get('readings') or {}).get(axis) or {}).get('options') or []
    chosen = next((o for o in options if (o.get('name') == option if option else o.get('default'))), None) or {}
    return chosen.get('short') or chosen.get('name') or option or 'the primary reading'


def _effect_word(row):
    """up / down for the sign of a contrast row's effect (the condition against the reference), '' where it has none."""
    if row is None or _empty(row.get('effect')):
        return ''
    effect = float(row['effect'])
    return 'up' if effect > 0 else 'down' if effect < 0 else 'no change'


def _pair_ident(r):
    """What pairs a companion reading's contrast row with the primary's: condition, region, reference, depth, stratum and scope.
    A band of the whole distance range (low 0, high -1) and an empty cell, which a table reads back as NaN, are the primary's no-band scope."""
    cell = lambda k: '' if _empty(str(r.get(k) or '')) or (k, str(r.get(k))) in (('low_bp', '0'), ('high_bp', '-1')) else str(r.get(k))
    return tuple(cell(k) for k in ('condition', 'region', 'reference', 'depth_seed', 'stratum', *(k for k in SCOPE_KEYS if k != 'analysis')))


def _direction_lines(m, summary, branch):
    """One line per condition for each axis that declares `compare_direction: true`: where a companion reading moves the other way
    from the primary, both directions are named by their readings' names, each with its condition-separation margin when the
    row has one (none with a single map per side: then the change alone is said; page-wave2 #24). The genome row (no
    region) of each condition is named, the rows of the regions counted."""
    out = []
    for axis, spec in ((m or {}).get('readings') or {}).items():
        if not spec.get('compare_direction'):
            continue
        for tag in _reading_tags(summary):
            if not tag.startswith(axis + ':'):
                continue
            option = tag.partition(':')[2]
            beside = {_pair_ident(r): r for r in summary.contrasts if _companion(r) == tag and _row_branch(r) == branch
                      and r.get('test') != PER_REPLICATE}
            by = {}
            for r in summary.contrasts:
                twin = beside.get(_pair_ident(r)) if not _companion(r) and _row_branch(r) == branch and r.get('test') != PER_REPLICATE else None
                first, second = _effect_word(r), _effect_word(twin)
                if twin is None or first in ('', 'no change') or second in ('', 'no change'):
                    continue
                by.setdefault(r.get('condition') or '', []).append((r, twin, first != second))
            inside = lambda x: (f", margin {num(x['today_margin'])}" if not _empty(x.get('today_margin')) else '')
            for condition, rows in by.items():
                whole = [x for x in rows if _empty(x[0].get('region') or '')]
                regions = [x for x in rows if not _empty(x[0].get('region') or '')]
                flipped = [x for x in regions if x[2]]
                parts = []
                for r, twin, differs in whole:
                    if differs:
                        name, other = _reading_name(m, axis, None), _reading_name(m, axis, option)
                        parts.append(f"{condition} vs {r.get('reference') or 'the reference'}: {name} {_effect_word(r)}{inside(r)}, "
                                     f"{other} {_effect_word(twin)}{inside(twin)}; the direction differs between {name} "
                                     f"and {other}")
                if flipped:
                    said = f"{len(flipped)} of {len(regions)} regions move the other way under {_reading_name(m, axis, option)}"
                    parts.append(said if parts else f"{condition}: {said}")
                if parts:
                    out.append('- Direction by ' + axis.replace('_', ' ') + ': ' + '; '.join(parts))
    return out


FLAGGED_SHOWN = 4


def _compared(summary, branch, m=None):
    """{(axis, option): {status, detail?, disagrees}} for the "Rests on" line, from the flags the summary sets on the primary
    contrast rows (reading_direction_differs, reading_order_differs: facts about the sign and the order). A
    direction that differs names both directions: "<condition>: down under <primary>, up under <reading>"."""
    out = {}
    primary = [r for r in [*summary.contrasts, *summary.levels] if not _companion(r) and _row_branch(r) == branch]
    words = {'reading_direction_differs': 'direction changes', 'reading_order_differs': 'order changes'}
    ident = _pair_ident
    for tag in _reading_tags(summary):
        axis, _, option = tag.partition(':')
        beside = {ident(r): r for r in summary.contrasts if _companion(r) == tag and _row_branch(r) == branch
                  and r.get('test') != PER_REPLICATE}
        found = {}
        for r in primary:
            for f in _flags(r):
                kind, _, flagged = f.partition(':')
                if flagged == tag and kind in words:
                    who = ' '.join(x for x in (r.get('condition') or '', _scope(r), str(r.get('region') or '').replace('|', ' ')) if x)
                    first, second = _effect_word(r), _effect_word(beside.get(ident(r)))
                    if kind == 'reading_direction_differs' and first and second and m is not None:
                        who += f": {first} under {_reading_name(m, axis, None)}, {second} under {_reading_name(m, axis, option)}"
                    found.setdefault(kind, []).append(who)
        says = [words[k] for k in words if k in found]
        # (a measure with a row per chromosome can flag them all: the first FLAGGED_SHOWN are named, the rest counted)
        shown = lambda v: ', '.join(list(dict.fromkeys(v))[:FLAGGED_SHOWN]) + (
            f" and {len(set(v)) - FLAGGED_SHOWN} more (flags in the summary contrasts)" if len(set(v)) > FLAGGED_SHOWN else '')
        detail = '; '.join(f"{words[k]}: {shown(v)}" for k, v in found.items())
        out[(axis, option)] = dict(status=' and '.join(says) or 'computed beside',
                                   **({'detail': detail} if detail else {}), disagrees=bool(says))
    return out


def _block_unit(rows, default_unit=''):
    """Distinct per-row unit(s) of a level block when they differ from the measure's default unit; '' otherwise."""
    units = list(dict.fromkeys(str(r.get('unit') or '').strip() for r in rows if not _empty(r.get('unit'))))
    if not units:
        return ''
    if default_unit and units == [str(default_unit).strip()]:
        return ''
    return '; '.join(units)


def _summary_lines(m, summary, branch, other, reference, raw=None):
    """(verdict lines, the rest, notes, heads) of the measure's summary: the primary's verdict lines; then the declared
    headline, the levels, the tests without a verdict, the companion readings, the tests beside the default and the
    leave-outs, each a block naming its summary table; one line for a summary table that was not delivered."""
    labels = _labels(m)
    rank = (m.get('summary') or {}).get('rank_levels')
    default_unit = m.get('sample_unit') or m.get('unit') or ''
    levels_path, contrasts_path = summary.paths.get('levels', ''), summary.paths.get('contrasts', '')
    primary = summary.only('')
    verdicts, tests, notes = _contrast_lines(labels, primary, branch, other, raw)
    blocks, heads = _level_lines(labels, primary, branch, other, reference, raw, collapse_singles=True, rank=rank)
    # the readings computed beside the primary: each one's summary, for the order the headline says under it and against it
    beside = {tag: summary.only(tag) for tag in _reading_tags(summary)}
    rest = [x for x in _direction_lines(m, summary, branch)]
    rest += _block('Headline', _headline_lines(m, labels, primary, branch, beside), levels_path, primary.levels,
                  _key(m, primary.levels, 'reading'))
    for label, lines, rows in blocks:
        unit = _block_unit(rows, default_unit)
        title = f'Numbers, {label}' + (f' [{unit}]' if unit else '')
        rest += _block(title, lines, levels_path, rows, _key(m, rows, 'reading', 'row_kind', 'quantity'))
        # one-sample conditions with no value: said once, in the table's own words for why (the row's `reason`), not in a
        # claim of ours about what a measure needs
        singles = {}
        for r in rows:
            if _row_branch(r) == branch and _single_no_value(r):
                region = _region(r, _spec_of(labels, r))
                singles.setdefault((region, str(r.get('reason') or '').strip()), []).append(r['condition'])
        for (region, why), conds in singles.items():
            conds = list(dict.fromkeys(conds))
            n_single = len(conds)
            subject = f"Summary note for {region}" if region else 'Summary note'
            rest.append(f"{subject}: {n_single} {'condition has' if n_single == 1 else 'conditions have'} one sample and no value"
                        + (f" ({why})" if why else '') + f": {', '.join(conds)}.")
    tested = [r for r in primary.contrasts if not r.get('today_verdict') and r.get('test') != PER_REPLICATE]
    rest += _block('Tests of other contrasts', tests, contrasts_path, tested, _key(m, tested, 'reading', 'row_kind', 'quantity'))
    replicates = [r for r in primary.contrasts if r.get('test') == PER_REPLICATE]
    rest += _block('Per replicate: each replicate of a condition against the reference replicates (descriptive, no test)',
                   _replicate_lines(labels, primary, branch), contrasts_path, replicates,
                   _key(m, replicates, 'reading', 'row_kind', 'quantity') + ' test=per_replicate')
    for tag in dict.fromkeys(_companion(r) for r in summary.rows() if _companion(r)):
        sub = summary.only(tag)
        v, t, _ = _contrast_lines(labels, sub, branch, other, raw)
        b, _ = _level_lines(labels, sub, branch, other, reference, raw, rank=rank)
        order = [] if tag.startswith(('test:', 'leave_out:')) else _headline_lines(m, labels, sub, branch)
        per = _replicate_lines(labels, sub, branch)
        if tag.endswith(':matched_pairs'):
            title = 'Matched pairs only'
        elif tag.startswith('test:'):
            title = f"{tag.split(':', 1)[1].replace('_', ' ')} beside the default test"
        elif tag.startswith('leave_out:'):
            title = f"Without {tag.split(':', 1)[1].removeprefix('without_')}"
        else:
            unit = _block_unit(sub.levels, default_unit)
            title = f"Reading {tag} (computed beside the primary" + (f"; unit: {unit})" if unit else ')')
        rest += _block(title, v + t + order + per + [x for _, block, _ in b for x in block], contrasts_path if v or t else levels_path,
                       sub.rows(), f"measure={m['measure']} reading={tag}")
    evaluable = {}
    for r in primary.levels:
        if _row_branch(r) == branch and not _empty(r.get('evaluable_fraction')):
            evaluable.setdefault(r.get('condition') or '', r['evaluable_fraction'])
    if evaluable:
        rest.append('Evaluable fraction: ' + '; '.join(f"{c} {num(x)}" for c, x in evaluable.items()))
    left_out = list(dict.fromkeys(
        str(r['left_out']).strip() for r in primary.levels
        if _row_branch(r) == branch and not _empty(r.get('left_out'))
    ))
    if left_out:
        rest.append('Left out: ' + '; '.join(left_out))
    for kind, line in summary.lines:
        if kind == 'contrasts' and 'mode does not apply' in line and summary.levels:
            continue   # a descriptive measure: no contrast is declared, the levels say it
        rest.append(f"Summary {kind}: {line}")
    missing = {}
    for r in summary.missing:
        spec = _spec_of(labels, r)
        table = spec.get('table') or str(r.get('row_kind') or '').partition('=')[2]
        missing.setdefault(table, []).append(_label_of(labels, r))
    for table, said in missing.items():
        rest.append(f"Not delivered this time: {table} (no summary row for {'; '.join(dict.fromkeys(said))})")
    return verdicts, rest, notes, heads


def _weak_lines(summary, branch):
    """The single-sample and split-half notes of the card, from the primary contrast rows' n per side and flags."""
    rows = [r for r in summary.contrasts if not _companion(r) and _row_branch(r) == branch and r.get('today_verdict')]
    texts = []
    single = list(dict.fromkeys(c for r in rows for c, n in ((r.get('reference'), r.get('n_ref')), (r.get('condition'), r.get('n_cond')))
                                if c and not _empty(n) and float(n) == 1))
    if single:
        texts.append(f"weak: {' and '.join(single)} {'has' if len(single) == 1 else 'have'} a single sample")
    split = list(dict.fromkeys(c for r in rows if 'split_half_only' in _flags(r) for c in (r.get('reference'), r.get('condition')) if c))
    if split:
        texts.append(f"the noise ruler of {' and '.join(split)} is the difference between two random halves")
    return _weak_note(texts)


def _pairing_from_design(params, summary):
    """The declared treated/control pairs a paired contrast reads (the plan's comparison_design), once per card."""
    if not any(r.get('design') == 'paired' for r in summary.contrasts):
        return ''
    design = params.get('comparison_design') or {}
    if isinstance(design, str):
        try:
            design = json.loads(design)
        except ValueError:
            design = {}
    pairs = list(dict.fromkeys(f"{control}->{treated}" for c in (design.get('comparisons') or []) if c.get('design') == 'paired'
                               for treated, control in c.get('pairs') or []))
    if not pairs:
        return ''
    return ("paired: each compared sample is judged against its own control (registry paired_control or a shared biological unit; a shared batch is a stratum, not a pairing; "
            f"parameter paired_controls; {{}} compares every pair): {', '.join(pairs)}")


def _confounded_from_design(params, summary):
    """The plan's comparison_design facts that batch and condition cannot be separated (the `design` rule's batch_confounded),
    one line per comparison this card's contrasts read, as facts: the test cannot tell the batch from the condition there."""
    design = params.get('comparison_design') or {}
    if isinstance(design, str):
        try:
            design = json.loads(design)
        except ValueError:
            design = {}
    read = {(r.get('reference'), r.get('condition')) for r in summary.contrasts}
    return [f"- design, {c.get('condition')} vs {c.get('reference')}: {c['batch_confounded']}"
            for c in design.get('comparisons') or []
            if c.get('batch_confounded') and (c.get('reference'), c.get('condition')) in read]


def _test_unit_lines(summary):
    """State each comparison's test and unit once, using the same names as the contrast lines."""
    lines = {}
    for row in summary.contrasts:
        if row.get('design') == 'stated' or row.get('test') == PER_REPLICATE or not row.get('unit'):
            continue
        if test := _test_name(row, not _empty(row.get('p'))):
            condition, reference = row.get('condition'), row.get('reference')
            who = f'{condition} vs {reference}' if reference else condition
            label = f'design, {who}' if who else 'design'
            lines[f"- {label}: {test} over {row['unit']}"] = None
    return list(lines)


# why a card is "not judged" (the measure compares no conditions): what is true of this measure and this run
NOT_JUDGED_ONE_CONDITION = ('not judged: one condition, so no between-sample comparison exists; the values are descriptive')
NOT_JUDGED_KIND = 'not judged (a position set, an intermediate or a description)'
POSITION_SET_TYPES = {'boundary_set', 'domain_set', 'tad_set', 'gene_set', 'peak_set', 'loop_set', 'motif_set', 'pc1_track'}


@functools.lru_cache(maxsize=None)
def _output_type(fragment, output):
    """The type of the table or object a fragment's output delivers (fragments/<fragment>/fragment.yaml), None when unknown."""
    import yaml
    try:
        outputs = (yaml.safe_load((HERE.parent / 'fragments' / fragment / 'fragment.yaml').read_text()) or {}).get('outputs') or {}
    except (OSError, ValueError):
        return None
    declared = outputs.get(output)
    return declared.get('type') if isinstance(declared, dict) else declared


def position_or_intermediate(m):
    """Whether the measure's own output is a position set (boundaries, loops, a PC1 track ...) or an intermediate other
    measures read (the registry's `feeds`): the measure delivers positions, not values to compare, whatever the conditions."""
    if m.get('feeds'):
        return True
    kind = _output_type(m.get('fragment'), m.get('output')) if m.get('fragment') and m.get('output') else None
    return kind in POSITION_SET_TYPES


def _not_judged_reason(m, n_conditions):
    """The reason a measure with no verdict is not judged: with one condition there is no between-sample comparison (unless
    the measure delivers a position set or an intermediate, whose reason is its kind); else the kind of output."""
    return NOT_JUDGED_ONE_CONDITION if n_conditions == 1 and not position_or_intermediate(m) else NOT_JUDGED_KIND


def card(m, entry, items, root, params, replicates, catalog, shared, depth=None, chosen=None, samples=None, dataset=None, seen=None,
         depth_notes=None, *, method_params=None, measures=None, steps=(), depth_plan=None, how_readings=None, checks=None,
         summary=None, recomputed=(), n_conditions=None):
    """{'brief': first-screen lines, 'full': the whole card} of one measure. Its numbers are the cells of the measure's
    summary (`summary`, _summary_of): the verdict lines from contrasts.tsv, the numbers from levels.tsv, each block naming its
    table; the head, the parameters, the readings it rests on, the limits and the notes from the registry and the receipt.
    The full card adds every limit the measure registers and its delivered tables."""
    seen = {} if seen is None else seen
    summary = summary or _Summary()
    depth = depth or _summary_depth(m, summary, catalog)
    name = f"== {m['measure']} {m['title']}" + (' (primary)' if entry.get('primary') else '') + \
           (' (side evidence, computed by default)' if entry.get('side') else '') + \
           (f" (switch {entry['when']})" if entry.get('when') else '')
    head = name + f" | {depth}"
    mode_note = _card_mode(m, params)
    v = m.get('verdict')
    reference = _reference(params)
    branch = _choose_branch(m, {_row_branch(r) for r in summary.rows()}, chosen)
    other = 'main' if branch == 'depth' else 'depth'
    why = _why(m, branch, catalog, chosen) if depth.startswith(BOTH) else None
    readings = (_e1_line(m, items, root, params, samples) + _axis_line(m, items, root, checks, seen)
                + _rests_on(m, how_readings, _compared(summary, branch, m))
                + _rests_on_quality(m, checks))
    loop_matchers = {'match_loops', 'loop_pair_retention', 'fixed_loops', 'loop_list_check'}
    if loop_matchers.intersection(m.get('depends') or ()) or m.get('list_check'):
        readings += list(dict.fromkeys(job['settings']['Loop matching'] for job in steps
                                       if (job.get('settings') or {}).get('Loop matching')))
    if m['measure'] == 'chromosome_pair_enrichment':
        readings += list(dict.fromkeys(job['settings']['Expected contact coverage'] for job in steps
                                       if (job.get('settings') or {}).get('Expected contact coverage')))
    if mode_note:
        readings = [mode_note, *readings]
    reuse_notes = dict.fromkeys(line for family in (depth_plan or {}).values()
                                if m['measure'] in family.get('measures', {})
                                for line in family.get('reuse_notes', []))
    readings.extend(f'- {line}' for line in reuse_notes)
    raw = {i['table']: _table_label(i) for i in items}
    order = params.get('condition_order') or params.get('conditions')
    token = _ORDER.set(tuple(map(str, order)) if isinstance(order, (list, tuple)) else ())
    named = _QUALITY.set(_quality_units(m, checks))
    weights = _RECOMPUTED.set(frozenset(recomputed))
    try:
        verdict_lines, numbers, notes, heads = _summary_lines(m, summary, branch, other, reference, raw)
    finally:
        _ORDER.reset(token)
        _QUALITY.reset(named)
        _RECOMPUTED.reset(weights)
    source = '; '.join(summary.paths.values()) or 'no summary delivered'
    compares = False   # a pair_contrast measure with a contrast row on its branch (for the page's labels line)
    design = _confounded_from_design(params, summary) + _test_unit_lines(summary)
    if isinstance(v, dict) and v.get('by') == 'pair_contrast':
        tag = _read_tag(m, depth, branch, why)
        lines = [head + f" | reads {BRANCH_EN[branch]}" + (f' (why: {why})' if why else '') + f" | {source}"]
        brief = [name + f" | {tag} | {source}"]
        judged = [r for r in summary.contrasts if not _companion(r) and _row_branch(r) == branch and r.get('today_verdict')]
        if not verdict_lines:
            verdict_lines = ['- the summary has no verdict row of this measure']
        lines += verdict_lines
        brief += verdict_lines
        compares = bool(judged)
        notes |= set(_weak_lines(summary, branch))
        notes |= {text for condition, text in (depth_notes or {}).items() if any(r.get('condition') == condition for r in judged)}
        pairing = _pairing_from_design(params, summary)
        if pairing:
            notes.add(pairing)
        if _planned(m, chosen) == 'depth' and branch != 'depth':
            notes.add('no same-depth result this time; the lines read full depth')
        lines += readings + _scale_line(m, catalog)
        brief += readings + _scale_line(m, catalog)
    elif isinstance(v, dict) and v.get('by') in COMBINED:
        # a combined verdict (catalog.combined): its class words from the verdict step's status table, as today; its
        # numbers are the summary's
        item = next((i for i in items if i['table'].endswith(f"{v['by']}/status.tsv")), None)
        rows = _picked(Path(root) / item['path'], item.get('where'), v['result_key']) if item else []
        label = f"{item['table']} analysis={v['result_key']}" if item else '—'
        lines = [head + f" | reads {BRANCH_EN[branch]}" + (f' (why: {why})' if why else '') + f" | {label}"]
        brief = [name + f" | {_read_tag(m, depth, branch, why)} | {label}"]
        if rows:
            full_, verdict_lines, class_notes = _classed(rows, branch, other, why)
            lines += full_
            brief += verdict_lines
            notes |= class_notes
        else:
            lines.append('- the verdict table has no rows of this measure')
            brief.append(lines[-1])
            verdict_lines = []
        lines += readings
        brief += readings
    elif isinstance(v, dict) and v.get('by') == 'rule':
        source_, values, rule_notes = _reading_lines(m, items, root, catalog, params) if v.get('reading') else (None, [], set())
        notes |= rule_notes
        top = (f" | judged by rule (verdict of measures/{m['measure']}.yaml)" + (f' | {source_}' if source_ else '')
               if v.get('reading') else f" | the verdict is a written rule (verdict of measures/{m['measure']}.yaml), read it off the tables")
        lines = [head + top] + values + readings
        brief = [name + f" | {depth}" + top] + values + readings
        verdict_lines = []
    else:
        not_judged = _not_judged_reason(m, n_conditions)
        lines = [head + f' | {not_judged} | {source}'] + readings
        brief = list(lines)
        verdict_lines = []
    lines += design
    brief += design
    placed = _place_pointers(m, items, root, numbers)    # the delivered tables that refine a block, named after it
    lines += _shown(numbers, SUMMARY_LINES)
    brief += _shown(numbers, SUMMARY_BRIEF)
    if m['measure'] == 'domain_score' and (item := _item(items, 'measure_domains/summary.tsv')):
        counts = defaultdict(list)
        for path in _table_paths(item, root):
            for row in _rows(path, where=item.get('where')):
                if row.get('metric') == 'domain_score' and _row_branch(row) == branch and not _empty(row.get('n_not_evaluable')):
                    key = (row['bin_size_bp'], row.get('window_bp'), row.get('analysis'), row['sample'])
                    counts[key].append(int(row['n_not_evaluable']))
        for (size, window, analysis, sample), values in counts.items():
            count = str(values[0]) if min(values) == max(values) else f'{min(values)}–{max(values)}'
            reading = ' (own condition domains)' if analysis == 'domain_score_each_condition' else ''
            scale = f'{num(size)} bp bins' + (f', {num(window)} bp window' if not _empty(window) else '')
            line = f'- {sample} at {scale}{reading} had {count} domains not evaluable.'
            lines.append(line)
            brief.append(line)
    if skipped := skipped_note(_RECEIPT.get(), m['measure']):      # F1 item 7: next to the numbers it affects
        lines.append(skipped)
        brief.append(skipped)
    if m.get('computes'):
        lines.insert(1, f"Computes: {m['computes']}")
        brief.insert(1, lines[1])
    parameter_line = m.get('card_parameter_line')
    if parameter_line and (not parameter_line.get('table') or any(item['table'] == parameter_line['table'] for item in items)):
        parameter_lines = _parameter_lines(parameter_line, params, steps)
        lines[1:1] = brief[1:1] = parameter_lines
    if m.get('reads'):
        lines.append(f"Numbers: {m['reads']}")
        brief.append(lines[-1])
    sign = m.get('sign')
    if isinstance(sign, dict):
        lines.append(f"Direction: positive = {sign['positive']} ({', '.join(sign['of'])})")
        brief.append(lines[-1])
    tail = []
    says = {f"plot_{m['measure']}" + (f"_{p.get('name') or p['operator'].removeprefix('plot_')}" if k else ''): p['says']
            for k, p in enumerate(m.get('plots') or []) if p.get('says')}
    figures = [i['path'].removesuffix('.tsv') + '.png' + (f" ({says[Path(i['table']).stem]})" if Path(i['table']).stem in says else '')
               for i in items if i['table'].startswith('plots/')]
    if figures:
        tail.append('Figures: ' + '; '.join(figures))
    positions = _positions(items, root)
    if positions:
        tail.append('Tables by position: ' + '; '.join(positions))
    if m.get('card_depth_table'):
        tail.append(depth_per_measure(catalog))
    if m.get('card_position_source'):
        tail.append(position_source(params))
    coverage = _table_coverage(items, root, placed)
    if coverage:
        tail.append(coverage)
    own = _card_limits(m, params, replicates, shared, chosen, catalog)
    own += [x for x in _called_gap_limits(m, steps) if x not in own]
    limit_lines = [f'- {text}' for text in own]
    if own:
        said = [x if x not in seen or len(x) <= REPEAT else f'(also holds here: "{x[:60].rstrip()}…", in full on {seen[x]})'
                for x in own]
        for x in own:
            seen.setdefault(x, m['measure'])
        tail.append('Limits: ' + _sentences(said))
    drawn = re.search(r'\((\d+) seeds?', depth)
    if drawn and int(drawn.group(1)) > 1:
        notes.add(SEEDS_SAY)
    if re.search(r'\((\d+) draws', depth):
        notes.add(SEEDS_SAY)
    if notes:
        tail.append('Note: ' + '; '.join(sorted(notes)))
    full = lines.copy()
    for line in tail:
        full.extend(['Limits:', *limit_lines] if line.startswith('Limits: ') else [line])
    full.append('Delivered tables: ' + '; '.join(_table_label(i) + (f" ({i['quantity']})" if i.get('quantity') else '')
                                                 for i in items if not i['table'].startswith('plots/')))
    is_judged = isinstance(v, dict) and v.get('by') in (*JUDGED_BY, 'rule')
    headline = _headline(m, heads, reference, verdict_lines)
    reading = next((x for x in _shown(numbers, 1) if x.startswith('- ')), '')
    said = (headline['numbers'] + (f" [{headline['unit']}]" if headline['unit'] else '')) if headline else reading.removeprefix('- ')
    if mode_note:
        said = f'{mode_note} {said}'.rstrip()
    from hicagent.asset_api import method_choice_lines
    if method_params is None:
        method_params = {key: {'value': value} for key, value in params.items()}
    choices = list(method_choice_lines(catalog.root, m, method_params, names=measures, effect=lambda spec: None,
                                       observed_effect=lambda parameter, value: None))
    split = next((row for key, row in method_params.items() if key.endswith('split_half_samples')), {})
    if isinstance(v, dict) and (split.get('value') or (1 in replicates and split.get('from') != 'caller')):
        for definition in [v, *(x for x in v.values() if isinstance(x, dict) and x.get('output') == 'own_strength_pairs'
                                 and 'own' in params.get('saddle_groupings', []))]:
            for parameter, required in (definition.get('split_half_method') or {}).items():
                row = next((row for key, row in method_params.items() if key == parameter or key.endswith('_' + parameter)), {})
                if (value := row.get('value')) and value != required:
                    reason = ('needs .hic; the halves are coolers' if row.get('from') == 'caller'
                              else f'and {required} use different compartment axes; the halves are coolers')
                    choices.append(f"Split-half ruler not computed: {value} {reason} (use {parameter}={required} to get it).")
    brief += choices
    full += choices
    return {'brief': brief + tail, 'full': full, 'compares': compares, 'limits': len(own), 'coverage': None,
            'answer_facts': design + limit_lines[:2],
            'headline': headline,
            'index': (_verdict_words(verdict_lines) if verdict_lines else 'by rule' if is_judged else
                      NOT_JUDGED_ONE_CONDITION if _not_judged_reason(m, n_conditions) == NOT_JUDGED_ONE_CONDITION else 'not judged',
                      said)}


def _headline(m, heads, reference, verdict_lines):
    """One line of a measure for the page's opening block: the treated conditions' main-branch numbers first, the
    control's after them as the reference, the unit, the verdict words and the summary table. None when the card has
    no region-less number to give (the opening block then says so)."""
    treated, control = [], []
    for who, readings in heads:
        values = ', '.join(f'{label} {number}' if len(readings) > 1 else number for label, (number, _) in readings.items())
        tables = [table for _, table in readings.values()]
        (control if _is_reference(who, reference) else treated).append((who, values, tables))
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
    tables = '; '.join(dict.fromkeys(t for _, _, tables in shown + control for t in tables if t))
    return {'numbers': said, 'unit': unit, 'verdicts': _verdict_words(verdict_lines) if verdict_lines else '',
            'ruler': '', 'table': tables}


def _positions(items, root):
    """The measure's delivered tables with a row per genomic position (coordinate columns chrom/start, chrom1/start1 or
    feature_id, read from the header): where 'which boundaries / loops / bins changed' is answered row by row."""
    out = []
    for item in items:
        path = Path(root) / item['path']
        if not path.is_file() or item['table'].startswith('plots/'):
            continue
        with open(path, newline='') as f:
            header = set(next(csv.reader(f, delimiter='\t'), []))
        if any(cols <= header for cols in POSITION_COLUMNS) and _table_label(item) not in out:
            out.append(_table_label(item))
    return out


POINTER = '→ table: '      # first_screen.py keeps a line that holds this when it cuts a card
POINTER_QUANTITY = 160     # characters of the registry quantity a pointer carries


def _pointer_line(label, quantity):
    """`  → table: <label> (<quantity>)`: the delivered table that refines the numbers above it."""
    if quantity and len(quantity) > POINTER_QUANTITY:
        quantity = quantity[:POINTER_QUANTITY - 1].rsplit(' ', 1)[0] + '…'
    return f'  {POINTER}{label}' + (f' ({quantity})' if quantity else '')


def _place_pointers(m, items, root, numbers):
    """Put each delivered table of the measure (not its summaries or plot data) after the block of numbers it refines, as a
    pointer line `→ table: <label> (<quantity>)`, and return the labels placed. Whose block it is:
    - the registry delivery's `beside:`, when it has one: a reading tag of the summary rows (`primary`, `e1_grouping:own`) or
      the table of one of its row specs (a table of another quantity of the same part);
    - else the block whose rows are read from that table (the finer layer under the number: per region, sample or seed);
    - else the block of a summary table in the same folder (the same step: the other readings of it, per-region rows).
    The table is placed once, at the first block that claims it. A table no block claims stays on the "not shown here" line."""
    blocks = [b for b in numbers if isinstance(b, _Block) and b.rows]
    if not blocks:
        return set()
    labels = _labels(m)
    sources = []
    for block in blocks:
        tables = {spec['table'] for spec in (_spec_of(labels, r) for r in block.rows) if spec.get('table')}
        sources.append((block, tables, {r.get('reading') or 'primary' for r in block.rows},
                        {t.rpartition('/')[0] for t in tables} - {''}))
    declared = {d.get('quantity'): d['beside'] for d in m.get('delivers') or [] if d.get('beside')}
    placed = set()
    for item in items:
        if item['table'].startswith(('plots/', 'summary/')):
            continue
        folder = item['table'].rpartition('/')[0]
        if item.get('quantity') in declared:
            named = declared[item['quantity']]
            home = next((b for b, tables, readings, _ in sources if named in readings or named in tables), None)
        else:
            home = (next((b for b, tables, _, _ in sources if item['table'] in tables), None)
                    or next((b for b, _, _, folders in sources if folder and folder in folders), None))
        if home is None:
            continue
        for path in _table_paths(item, root):
            label = _table_label(item, path.relative_to(root))
            if label not in placed:
                placed.add(label)
                home.pointers.append(_pointer_line(label, item.get('quantity')))
    return placed


def _table_coverage(items, root, placed=()):
    """The "not shown here" line: the measure's delivered tables other than its summaries, by the path detail(section="table")
    reads and what they hold (registry quantity): the layers under the card's numbers. A table already placed beside its numbers
    (`placed`, _place_pointers) is not repeated."""
    tables, quantities = {}, {}
    for item in items:
        if item['table'].startswith(('plots/', 'summary/')):
            continue
        for path in _table_paths(item, root):
            label = _table_label(item, path.relative_to(root))
            if label in placed:
                continue
            tables.setdefault(label, label)
            if item.get('quantity'):
                quantities.setdefault(label, item['quantity'])
    if not tables:
        return None
    room = COVERAGE_LIMIT - len(COVERAGE_PREFIX + '; '.join(tables.values()))
    for index, (name, quantity) in enumerate(quantities.items()):
        share = room // (len(quantities) - index) - 3
        if share > 10:
            shortened = quantity if len(quantity) <= share else quantity[:share - 1].rsplit(' ', 1)[0] + '…'
            tables[name] += f' ({shortened})'
            room -= len(shortened) + 3
    return COVERAGE_PREFIX + '; '.join(tables.values())


def _card_mode(measure, params):
    """The note of the measure's card mode whose parameter values this run has (registry card_modes: when, note)."""
    for mode in measure.get('card_modes', []):
        if all(params.get(name) == value for name, value in mode['when'].items()):
            return mode['note']
    return None


def _scale_line(m, catalog):
    """One line saying which scale the margin and the replicate-pair spread are in (registry pair_value) and which scale the
    numbers listed below them are in (registry unit), and that the two differ when they do: the numbers of a ratio-valued
    measure are linear O/E or counts while the ruler is a log2 ratio, and a plain difference of the listed numbers set against
    that ruler reads wrong (the Nakato 2023 time course, two engine answers)."""
    kind = _pair_scale()(m)
    if kind is None:
        return []
    pair, unit = m['pair_value'], str(m.get('unit') or '')
    listed = '' if unit.split(' ')[0].rstrip(',;') in NO_NUMBERS else f' The numbers listed below are {unit}.'
    if kind == 'log2':
        return [f"Scale: margin and replicate-pair spread are on one scale, the {pair} (0 = equal, 1 = twofold).{listed} "
                "They are not on that scale: to put a change of the listed numbers against the ruler take |log2(b / a)| "
                "of the two values, never their plain difference b - a"]
    same = {'difference': 'a plain difference in the unit of the numbers listed below, so a difference of two of those '
                          'numbers can be set against it directly',
            'fraction': 'a fraction between 0 and 1 (a share, not a ratio)',
            'correlation': 'a correlation coefficient (-1 to 1, higher = more alike), not a ratio'}[kind]
    return [f"Scale: margin and replicate-pair spread are the {pair}: {same}.{listed}"]


def _card_limits(m, params, replicates, shared, chosen, catalog):
    """The limits a measure's card states this run: the ones whose condition the run meets, the ones registered for
    its card (`card: true`), its family's same-depth limit when same depth is off, and every limit with no condition."""
    # a limit on depth_seeds reads the measure's own family's seeds (a composition renames them: qc_depth_seeds)
    fam = catalog.family_seeds(catalog._family_of_measure(m['measure'], catalog.registry()) + '-family', 'depth_seeds')
    own = [x for x in _active_limits(m.get('limits'), {**params, 'depth_seeds': params.get(fam, params.get('depth_seeds'))},
                                     replicates) if x not in shared]
    own += [x['text'] for x in m.get('limits') or [] if x.get('card') and x['text'] not in own + shared]
    # its family's same-depth check off this run (the family's seeds parameter, by default depth_seeds, is []); when
    # the plan's depth rule left it off, the head already says why (chosen reason), and "can reflect depth" would
    # contradict a reason such as "depths are covered" or "not declared depth-sensitive"
    # (a call that turned same depth off itself, depth_seeds: [], meets the limit: it is said)
    if not (chosen or {}).get('reason') or chosen['reason'].startswith('the call turned same depth off'):
        own += [x for x in catalog.depth_off_limits(m['measure'], params) if x not in own]
    # every limit with no condition stands on its first-screen card too: the card is what the reader sees, and a limit
    # left behind detail() reads as no limit (audit 11-15, 4 questions). A limit whose condition this run does not meet
    # is not a limit of this run (R4 11-19: "each sample's loops are its registered loop calls" stood on a card whose
    # loops cooltools dots had called, with registered_sample_loops [])
    return own + [x['text'] for x in m.get('limits') or [] if not x.get('when') and x['text'] not in own + shared]


def _split_half_ruler_notes(steps):
    """A half can fail while other jobs under its step still produce maps."""
    return list(dict.fromkeys(job['unavailable'] for job in steps
                              if job.get('operator') == 'split_half' and job.get('unavailable')))


HEADLINE_GROUPS = 6   # conditions (× windows or bands) one opening line gives; the card has the rest


# what agreeing depth seeds say and do not say (coach 11-15 18:3x: an agent read three seeds giving the same value as
# evidence that a change is not noise, a second time): said on every card whose same depth drew several seeds
SEEDS_SAY = ('the depth seeds are random draws of the same samples down to the shallowest depth, not replicates: '
             'a narrow range over the seeds says only that the draw barely moves this number at this depth, not that the '
             'conditions differ (that is the test over the replicates)')

SHORT_LEGEND = ('Terms (each defined here; numbers, not conclusions about the biology): the design-matched test gives the effect, its '
                'interval, the test over its unit, p with its floor and the BH q, and each unit\'s direction; a p below the 0.05 '
                'convention is data. Condition separation (a described reading, printed after the test) = the closest '
                'cross-condition pair, the farthest within-condition pair, their margin (positive = every cross-condition pair '
                'is further apart than every within-condition pair) and n pairs each, with the within-pair spread (the largest '
                'minus the smallest within-condition pair); not computable = pairs or values missing; paired with each sample\'s '
                'own control = the cross-condition pairs are only the declared treated/control pairs (registry paired_control or a '
                'shared biological unit); no within-condition pair = no side it reads has two samples. In brackets, the validity '
                'flags of the number beside them: [single sample side], [split halves] (the within pair is two random halves of '
                'one sample\'s reads: counting noise only), [n too '
                'small to test], [not computable], [not converged: k of n units established], [orientation unchecked: k of n '
                'units established; not established: the units and their ρ], [orientation not judged] (no unit was judged: '
                'a supplied E1 track, neither confirmed nor failed). '
                + ''.join(e['short_legend'] + ' ' for e in COMBINED.values()) + 'Trends: monotonic / plateau / non-monotonic / no '
                'change. Unavailable (said at the top) = the data could not give a result. The replicate pairs\' own values are '
                'given lowest to highest, on the pair scale (how far apart the replicates are; the split halves when there are '
                'no replicates).')
# said on the first screen only when this run computed same depth (a card's head says which branch its lines read)
SHORT_LEGEND_SAME_DEPTH = (' Same depth: a number on one depth draw rests on the one subsample drawn, its draw-to-draw '
                           'variation not measured; with several draws the numbers are their range; depth branches disagree = '
                           'full depth and same depth both ran and give opposite classes; unavailable also = a depth branch the data could not give. The other depth branch '
                           'is named only where it differs. Each card head says which depth branch its lines read and why; same '
                           'depth draws the seeds the call gives, one (seed 0) unless it names more (a measure defined at equal depth, such as replicate SCC, '
                           'draws once as part of its definition). Seeds agreeing is not evidence of a change: they are draws of '
                           'the same samples, not replicates.')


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
    'depth branches disagree', 'depth seeds disagree', 'not computable', 'no replicate pairs', 'beyond split-half noise',
    'within split-half noise', 'beyond replicate variation on one side only', 'beyond replicate variation',
    'within replicate variation',
    *(w.split(' (')[0] for e in COMBINED.values() for w in e['classes'].values()))))
INDEX_LIMIT = 2000   # characters of the index at the top of the page: a client that saves a long reply as a file shows the first 2,000


def _verdict_words(lines):
    """What a judged card's lines say, for the index: each contrast's effect ('T effect 0.12'), else the class or state words
    of a combined line ('not computable 2'), read back from the card's own lines in the order they appear."""
    counted = {}
    for line in lines:
        hit = re.match(r'^- (.+?): effect (\S+)', line)
        if hit:
            counted[f'{hit.group(1)} effect {hit.group(2)}'] = 1
            continue
        for part in line.split(': ', 1)[-1].split('; '):
            found = VERDICT_WORDS.search(part)
            if found:
                counted[found.group()] = counted.get(found.group(), 0) + 1
    return ', '.join(f'{w} {n}' if n > 1 else w for w, n in counted.items()) or 'see the card'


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
    head = (f"Index of the {len(listed)} cards below (each card: effects, numbers, then its limits and notes; "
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
    catalog = _catalog()
    _RECEIPT.set(receipt)
    # the plan's choice of branch per measure (receipt depth_reads: {measure: {branch, reason, definition?}}): the one
    # source every reading of a card takes its branch from (_branch_of), carried on the measure as depth_read (flows
    # review 11-15 #2: the verdict line read the plan's branch, the course, group means and grade comparison the
    # registry's)
    chosen = receipt.get('depth_reads') or {}
    registry = {n: dict(m, depth_read=chosen[n]) if n in chosen else m for n, m in catalog.registry().items()}
    param_rows = (receipt.get('how') or {}).get('params', [])
    params = {p['name']: p['value'] for p in param_rows}
    method_params = {p['name']: p for p in param_rows if not p.get('unused') and p.get('applies', True)}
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
        for measure in item.get('shared_by') or [item.get('measure')]:
            delivered.setdefault(measure, []).append(item)
    # measures the plan left out because a step they read was skipped (a precondition declared otherwise: skip):
    # one line saying they are unavailable, why and what gives them, instead of a card reading empty tables
    from hicagent.asset_api import run_gap_hint
    gap_hint = run_gap_hint(receipt)
    left_out = {}
    for s in receipt.get('skipped') or []:
        for n in s['unavailable']:
            switch = f" (switch {', '.join(s['switches'])})" if s.get('switches') else ''
            left_out.setdefault(n, f"== {n} unavailable: {s['item']} was skipped, it needs {s['needs']} "
                                   f"and has {s['has']}; to get it: {s['fix']}{switch}\n{gap_hint}")
    # measures a step of theirs failed by an internal fault of the engine (receipt failed_steps, failure.py): no card;
    # said apart from the data's limits, first on the page
    from hicagent.failure import grouped
    failed = grouped(receipt.get('failed_steps'))
    for f in failed:
        for n in f['measures']:
            left_out[n] = (f"== {n} FAILED by an internal fault of the engine (not a limit of the data, not an input of "
                           f"the call); its tables are not in this delivery: {f['error']}\n"
                           + run_gap_hint(receipt, f['steps'][0]))
    # measures of this template whose switch (`when`, comma-separated) is off this run: no table, so no card;
    # one line per set of switches saying so and how to turn them on, instead of the measure going unmentioned
    concepts = {**{c['list']: c for c in catalog.vocab['concepts'] if c.get('list')},
                **{c['name']: c for c in catalog.vocab['concepts']}}
    # measures the call did not ask for (params.measures): not computed; the plan page gave each one's time
    def uncomputed(row):
        if 'enabled' not in row:  # older receipts used produced to mean enabled
            return row.get('produced')
        return row['enabled'] and not row.get('produced')

    left = [row['measure'] for row in receipt.get('left_out_measures') or [] if uncomputed(row)]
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
    planned_gaps = {row['measure'] for row in receipt.get('will_not_produce') or []}
    for gates, off in switched.items():
        line = (f"== {', '.join(off)} unavailable: switch {', '.join(gates)} is off this run; to get "
                f"{'them' if len(off) > 1 else 'it'}: give {'; '.join(turn_on(g) for g in gates)}")
        for n in off:
            left_out[n] = line + ('\n' + gap_hint if n in planned_gaps else '')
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
    quals = {q for n in names for q in catalog.qualifier_names(registry[n])}
    sources += [registry[q] for q in sorted(quals) if q in registry]
    sources += [c for c in catalog.vocab['concepts'] if c['name'] in params]
    shared, reference_routes = [], []
    for job in receipt.get('steps') or []:
        if job.get('operator') != 'compartment_call' or not job['id'].endswith('reference_track.call'):
            continue
        settings = job.get('settings') or {}
        if source := settings.get('e1_source'):
            norm = settings.get('juicer normalization')
            line = f"Shared saddle reference: {source}" + (f" ({norm})" if norm else "")
            if line not in reference_routes:
                reference_routes.append(line)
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
    ruler_limits = _split_half_ruler_notes(receipt.get('steps') or [])
    other = [u for u in started if not on_depth(u)
             and not all(reason in ruler_limits for reason in u['reason'].split('; '))]
    reasons = list(dict.fromkeys(u['reason'] for u in gone))
    summaries = {n: _summary_of(n, root, folder, receipt) for n in names}
    depths = {n: _summary_depth(registry[n], summaries[n], catalog, bool(gone)) for n in names}
    for n, choice in (receipt.get('depth_reads') or {}).items():
        if choice.get('definition') and n in depths:
            # depth as part of the measure's definition (registry equal_depth_definition), not a same-depth check
            depths[n] = defined_depth(depths[n], choice['reason'])
            continue
        # the plan left same depth out for a reason (e.g. the depth difference is within replicate variation)
        if depths.get(n) == NOT_RUN and choice.get('reason'):
            depths[n] = f"full depth only this time (same depth not computed: {choice['reason']})"
    said = {}   # limit text -> the measure whose card states it in full (a long limit is stated once per page)
    depth_notes = {}
    depth_plan = receipt.get('depth_plan') or {}
    for family in depth_plan.values():
        if any(n in chosen for n in family.get('measures', {})):
            own = _original_depth_notes(family.get('depths') or {}, conditions, _reference(params))
            depth_notes.update({n: own for n in family['measures'] if n in chosen})
    read = {x for v in ((receipt.get('how') or {}).get('samples') or {}).values() if isinstance(v, list) for x in v if x}
    n_conditions = len({conditions[x] for x in read if x in conditions})
    made = {n: card(registry[n], entries[n], delivered[n], root, params, replicates, catalog, shared, depths[n],
                    chosen.get(n), (receipt.get('how') or {}).get('samples') or {}, dataset, said,
                    depth_notes.get(n), method_params=method_params, measures=names,
                    steps=receipt.get('steps') or (), depth_plan=depth_plan,
                    how_readings=(receipt.get('how') or {}).get('readings'),
                    checks=receipt.get('checks'), summary=summaries[n], n_conditions=n_conditions,
                    recomputed=(receipt.get('weights_recomputed') or {}).get(n, ())) for n in names}
    # a declared table of a measure the call did not select (in_selection false) is in the receipt, not on this page
    said_checks = [c for c in receipt.get('checks') or [] if c.get('in_selection', True)]
    checks = {}
    for c in said_checks:
        checks[c['result']] = checks.get(c['result'], 0) + 1
    odd = list(dict.fromkeys(f"{c['check']}: {c.get('line') or c['result']}" for c in said_checks
                             if c['result'] == 'mismatch'))
    described = list(dict.fromkeys(c['line'] for c in said_checks if c['result'] == 'described' and c.get('line')))
    checks.pop('described', None)
    # declared tables this run did not deliver (the engine's delivered_tables check): a card that would read them is
    # missing or short, so they are said on top
    missing = list(dict.fromkeys(c.get('line') or c['key'] for c in said_checks if c['result'] == 'missing'))
    rid = receipt['run_id']
    trust = ['Run-time checks: ' + (', '.join(f'{k} {v}' for k, v in sorted(checks.items())) or 'none recorded')
             + (' (why some were unchecked: section="methodology")' if checks.get('unchecked') else '')
             + ('; mismatches: ' + '; '.join(odd) if odd else '')
             + ('; declared but not delivered: ' + '; '.join(missing) if missing else '')]
    trust.extend(f'E1 orientation. {line}' for line in described)
    if missing:
        trust.append(gap_hint)
    trust += ['Diagonal mask: ' + source for source in dict.fromkeys(
        (job.get('settings') or {}).get('diagonal mask source', '') for job in receipt.get('steps') or [])
        if 'ignore_diags missing' in source]
    trust += _balance_lines(receipt) + _stated_limit_lines(receipt) + reference_routes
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
            _software(catalog)]
    ran = any(d.startswith((BOTH, DEPTH_ONLY)) for d in depths.values())
    page = [f"Result cards: {len(names)} measures. {SHORT_LEGEND}{SHORT_LEGEND_SAME_DEPTH if ran else ''}", '']
    # the engine's notes on imported sets whose coordinates may not be the matrices' (how.coordinates): on top
    # agrees: not declared and read as the matrices' assembly from the coordinates, said under Trust instead
    noted = [n for n in (receipt.get('how') or {}).get('coordinates') or [] if not n.get('agrees')]
    if noted:
        page += [f'{CHECK_COORDINATES} (results given as usual): ' + '; '.join(
            f"{s} ({'; '.join(dict.fromkeys(n['note'] for n in noted if n['set'] == s))})"
            for s in dict.fromkeys(n['set'] for n in noted)), '']
    # the delivered rows whose floor checks the inputs (registry input_check), wherever they are delivered
    checked = _input_check_lines(registry, receipt.get('delivers') or [], root, catalog, params)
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
    if ruler_limits:
        page += [*ruler_limits, '']
    if other:
        page += ['Not available, a limit of the data, not an error (the rest as usual):']
        page += list(dict.fromkeys(f"- {plain_step(receipt, u['step'])}: {u['reason']}" for u in other)) + ['']
    # the same-depth steps not computed: where it started and the steps that needed them
    lost = sum(1 for u in receipt.get('unavailable') or [] if on_depth(u) or u.get('because') in {g['step'] for g in gone})
    if gone:
        page += [f"Same depth unavailable: a limit of the data, not an error ({lost} steps not computed, "
                 f"{len(hit)} measures affected: {', '.join(hit) or 'none'}; full depth and the other measures as usual). "
                 "Reason: " + '; '.join(reasons), '']
    page += _lab_reports(dataset, receipt, names)
    # the conditions of the samples the run read, whatever its inputs are named (boundary_matrices, matrices, ...)
    page += _labels_unchecked(made, names, n_conditions)
    # the labels in doubt go above the index: every card below is read on them; above them, the checks that measured a
    # mismatch and were accepted (user 2026-11-16: the warning must be put in front of the agent, not only under Trust)
    from hicagent.asset_api import accepted_lines
    doubt = accepted_lines(receipt.get('checks')) + _labels_in_doubt(delivered, names, root) \
        + _batch_structure(delivered, names, root)
    factor = _combine_lines(delivered, root, params)
    # a question that compares conditions reads the endpoint tables as each condition against the control; the time-course
    # judgments (onset, fraction of an endpoint, last step) do not apply to them
    doubt += factor
    # registered inputs on chromosomes the run's chroms left out (how.chroms_excluded): the results speak only for the
    # chromosomes analysed; said on top of the page, as the plan page said it
    from hicagent.asset_api import chrom_scope_lines, standard_default_lines
    scope = standard_default_lines((receipt.get('how') or {}).get('standard_defaults')) \
        + chrom_scope_lines((receipt.get('how') or {}).get('chroms_excluded'))
    scope.extend(p['basis'] for p in (receipt.get('how') or {}).get('params', [])
                 if p.get('basis') and not p.get('unused'))
    if any(job.get('operator') == 'hiccups_loops' and job.get('status') == 'completed'
           and job.get('inputs', {}).get('hic') for job in receipt.get('steps', [])):
        scope.append('Native .hic HiCCUPS supplied loop calls.')
    scope.extend(dict.fromkeys(row['basis'] for row in receipt.get('vector_choices') or [] if row.get('basis')))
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
        if planned_gaps.intersection(switch_off):
            page.append(gap_hint)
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
                         judged=not made[n]['index'][0].startswith('not judged'), primary=bool(entries[n].get('primary')))
                 for n in names}
    return {'page': '\n'.join(page), 'measures': {**{n: '\n'.join(made[n]['full']) for n in names},
                                                 **{n: left_out[n] for n in entries if left_out.get(n)}},
            'headlines': headlines, 'legend': LEGEND,
            'answer_facts': {n: made[n]['answer_facts'] for n in names if made[n]['answer_facts']}}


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
    primary ones), with the treated conditions' numbers, the unit, the verdict words, the control's within-group limit as
    the ruler and the table; a measure that has no card (skipped, failed, its switch off) says it cannot answer. Placed
    above the index and inside the head the first screen keeps whole, so a cut card cannot take the numbers with it."""
    asked = [str(x) for x in params.get('measures') or []]
    missing = [n for n in (asked or [n for n, e in entries.items() if e.get('primary')]) if n not in direct and n in left_out]
    lines = []
    for n in direct[:OPENING_LINES]:
        h = made[n].get('headline')
        title = registry[n]['title']
        coverage = made[n].get('coverage')
        if not h:
            lines.append(f"- {title} ({n}): " + (coverage or 'no single number; read its card'))
            continue
        lines.append(f"- {title} ({n}): {h['numbers']}" + (f" [{h['unit']}]" if h['unit'] else '')
                     + (f"; {h['verdicts']}" if h['verdicts'] else '') + (f"; {h['ruler']}" if h['ruler'] else '')
                     + (f"; table {h['table']}" if h['table'] else '') + (f"; {coverage}" if coverage else ''))
    if len(direct) > OPENING_LINES:
        lines.append(f"- … and {len(direct) - OPENING_LINES} more measures, in the index below")
    for n in missing:
        lines.append(f"- {registry[n]['title'] if n in registry else n} ({n}): cannot answer this run, "
                     + left_out[n].split(' unavailable: ', 1)[-1].removeprefix(f'== {n} ').split('; to get')[0][:160])
    if not lines:
        return []
    return [f'What answers the request (per measure: the treated conditions\' numbers, then the control\'s; the effects; the ruler gives the control\'s within-group limit and its source; the table, under {folder}/; each card below '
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


def _software(catalog):
    """The versions of the packages the asset set declares (environment.yml), as installed where this run computed."""
    import platform
    import re
    from importlib import metadata
    import yaml
    env = yaml.safe_load((HERE.parent / 'environment.yml').read_text()) or {}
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
