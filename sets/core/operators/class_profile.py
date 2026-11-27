"""Profile of each class of a labelled partition on the registered marks, and a name for it only where the profile earns one.

Inputs are the tables the class annotation already computes (Rao 2014 Extended Procedures V.b.2):
- `tests`: per class and mark, the rank-sum of the class against all other intervals with its auc, and the class median over the
  genome-wide median (class_comparison, one-versus-rest, reference_scope own_all);
- `nulls`: per class and interval set (NADs, LADs), the bases shared and the same count when the class is moved at random
  along the genome (association_null, overlap_bases; the fold over the null mean is the ratio of lengths Rao 2014 V.b.2 takes);
- `means`: the covered-base mean of every class interval (bin_signal), read only to compare two A-side classes with one another;
- `mapping`: the A or B side of each class (subcompartment_mapping), read only to know which side a class is on;
- `signals`, `annotations`, `segments`: read for their facts only (declared cell, role, name), never for values.

Output `profile` is one row per class and mark: the estimate (the median ratio to the genome-wide median on a positive scale; the median
difference from it, in the track's own units, on a signed track; or the fold over the null), the p, the Benjamini-Hochberg q
over every class x mark of the same partition and family, the direction (up, down, none, conflict) and the provenance of the mark
(same_cell, reference_line, cell_not_declared) against the cell of the classes.
Output `names` is one row per class: the A1/A2/B1/B2/B3 name its profile matches under the rules below, or `unassigned` with the
reason. The rules are the paper's text about each class (qualitative directions), never the paper's calls."""
import re
from itertools import combinations

import numpy as np
import pandas as pd

from ._class_comparison import compare
from ._common import outputs, read_table, write_table
from .association_null import _name as null_set_name
from .bin_signal import signal_names

SIGNAL_COLUMNS = ['sample', 'condition', 'class', 'track', 'track_kind', 'feature', 'partition', 'estimate', 'estimate_kind',
                  'estimate_unit', 'auc', 'p', 'q', 'q_family', 'direction', 'n_class', 'track_cell', 'class_cell', 'provenance']
NAME_COLUMNS = ['sample', 'condition', 'class', 'side', 'name', 'name_status', 'name_reason', 'evidence', 'n_evidence',
                'evidence_provenance', 'runner_up', 'class_cell']
RATIO_KIND = 'median ratio to the genome-wide median'
DIFFERENCE_KIND = 'median difference from the genome-wide median, in the track units'
LOG_UNIT = re.compile(r'log|z-?score', re.I)
PAIR_COLUMNS = ['sample', 'class_x', 'class_y', 'track', 'feature', 'n_x', 'n_y', 'auc_x_above_y', 'p', 'q', 'higher']

# What each name asks of a class, taken from the paper's description of the class (Rao 2014 main text, Results, subcompartments
# paragraph; saved in the lane's QUOTES.md): the class's side, and the direction of marks against all other intervals. A
# direction needs q below the threshold; "up" is enrichment, "down" depletion; `not_up` is anything but a significant enrichment.
RULES = {
    'B1': {'side': 'B', 'requires': [('h3k27me3', 'up'), ('h3k36me3', 'down')],
           'source': 'B1 correlates positively with H3K27me3 and negatively with H3K36me3'},
    'B2': {'side': 'B', 'requires': [('nad', 'up')],
           'source': 'B2 is enriched at NADs'},
    'B3': {'side': 'B', 'requires': [('nad', 'down')], 'forbids': [('h3k27me3', 'up')],
           'source': 'B3 is strongly depleted at NADs and tends to lack the marks of the others (no H3K27me3 enrichment)'},
}
# A1 and A2 are both on the A side and both early replicating; they differ by two things the text states between them: A2 is more
# strongly associated with H3K9me3 than A1, and A2 continues replicating into the middle of S phase while A1 finishes at the
# beginning of it. Compared class with class, never against the rest.
A_PAIR_FEATURES = ('h3k9me3', 'repli_s2')
A_SOURCE = ('A2 is more strongly associated with H3K9me3 than A1 and continues replicating into the middle of S phase, '
            'where A1 finishes at the beginning of S phase')

HISTONE = re.compile(r'(?<![A-Za-z0-9])(h\d[a-z]?\d+(?:me\d|ac)|h2a\.?z)(?![A-Za-z0-9])', re.I)
HISTONE_LOOSE = re.compile(r'(h\d[a-z]?\d+(?:me\d|ac))', re.I)
PHASE = re.compile(r'(g1b|s[1-4]|g2)(?=pct|[^a-z0-9]|$)', re.I)


def bh(p):
    """Benjamini-Hochberg q of a vector of p (Benjamini and Hochberg 1995); NaN stays NaN and is not counted."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    n = int(ok.sum())
    if n:
        order = np.argsort(p[ok], kind='stable')
        ranked = p[ok][order] * n / (np.arange(n) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        out = np.empty(n)
        out[order] = np.minimum(ranked, 1.0)
        q[ok] = out
    return q


def feature_of(name, role=''):
    """The mark a track measures, from its declared name and role (a small library vocabulary): a histone modification, a
    Repli-seq phase, nucleolus-associated domains, or lamina association; None for anything else."""
    text = f'{name} {role}'
    low = text.lower()
    if re.search(r'repli', low):
        tail = low.split('repli', 1)[1]
        tail = tail.split('seq', 1)[1] if tail.startswith('seq') else tail
        found = PHASE.search(re.sub(r'gm\d+', '', tail))
        return f'repli_{found.group(1).lower()}' if found else None
    found = HISTONE.search(text) or HISTONE_LOOSE.search(text)
    if found:
        return found.group(1).lower().replace('.', '')
    if re.search(r'nucleol|(?<![a-z0-9])nads?(?![a-z0-9])', low):
        return 'nad'
    if re.search(r'lamin|(?<![a-z0-9])lads?(?![a-z0-9])|nuclear (lamina|periphery|envelope)', low):
        return 'lamina'
    return None


def tokens(text):
    return set(re.findall(r'[a-z0-9]+', str(text).lower()))


def provenance(track_cell, class_labels):
    """same_cell when the track's declared cell is the cell of the classes: the words of one (case and punctuation ignored) are all
    words of the other for the classes' condition or sample name; reference_line when it names another cell; cell_not_declared when
    it names none. Words, not substrings: a one-letter sample name must not match every cell."""
    if track_cell in (None, '', 'not declared') or (isinstance(track_cell, float) and np.isnan(track_cell)):
        return 'cell_not_declared'
    cell = tokens(track_cell)
    for label in class_labels:
        words = tokens(label)
        if cell and words and (cell <= words or words <= cell):
            return 'same_cell'
    return 'reference_line'


def direction(estimate_side, q, alpha):
    """up / down when the q passes and the side is known; none when it does not; undefined without a p."""
    if not np.isfinite(q):
        return 'undefined'
    # source: Benjamini & Hochberg 1995 (doi:10.1111/j.2517-6161.1995.tb02031.x) at alpha, the q is printed beside the direction [A260]
    if q >= alpha:
        return 'none'
    return {1: 'up', -1: 'down'}.get(estimate_side, 'none')


def signed_tracks(means, tests, facts):
    """{(partition, signal)} whose scale is not a positive one, so that a ratio of medians is not a quantity: the declared unit says it
    is a log, ratio or standardised score (the track's own declaration, not its name); or a covered-base mean of the track is below
    zero; or the genome-wide median is not above zero (a ratio over it flips sign or is undefined)."""
    out = set()
    if means is not None and len(means):
        low = means.assign(_p=means['interval_sample'].astype(str), _s=means['signal'].astype(str)).groupby(['_p', '_s'])['value'].min()
        out |= {key for key, value in low.items() if value < 0}
    if tests is not None and len(tests):
        part = tests['interval_sample'].astype(str) if 'interval_sample' in tests else pd.Series('', index=tests.index)
        reference = tests['reference_median'] if 'reference_median' in tests else pd.Series(np.nan, index=tests.index)
        for p, sig, ref in zip(part, tests['signal'].astype(str), reference):
            if (np.isfinite(ref) and ref <= 0) or LOG_UNIT.search(str(facts.get(sig, {}).get('unit') or '')):
                out.add((p, sig))
    return out


def signal_rows(tests, alpha, facts, labels_of, signed=frozenset()):
    """One profile row per class and signal from the class-versus-rest table; q over every class x signal of a partition."""
    if tests is None or not len(tests):
        return pd.DataFrame(columns=SIGNAL_COLUMNS)
    frame = tests.copy()
    frame['partition'] = frame['interval_sample'].astype(str) if 'interval_sample' in frame else ''
    frame['q'] = np.nan
    for _, part in frame.groupby('partition', sort=False):
        frame.loc[part.index, 'q'] = bh(part['p'].to_numpy(float))
    rows = []
    for _, r in frame.iterrows():
        info = facts.get(str(r['signal']), {})
        feature = feature_of(r['signal'], info.get('role', ''))
        auc = float(r.get('auc', np.nan))
        side = 0 if not np.isfinite(auc) or auc == 0.5 else (1 if auc > 0.5 else -1)
        ratio = r.get('median_ratio', np.nan)
        # a ratio of medians is a ratio only on a positive scale; on a signed track (log-ratio, or any with values below zero) the
        # estimate is the median difference from the genome-wide median in the track's own units, never called a ratio
        difference = (str(r['partition']), str(r['signal'])) in signed
        if difference:
            ratio = float(r['median_a'] - r['reference_median']) if np.isfinite(r.get('median_a', np.nan)) and np.isfinite(r.get('reference_median', np.nan)) else np.nan
            # library choice: no field source found; conflict = the median side and the rank (AUC) side disagree, both printed (estimate, auc) [A264]
            ratio_side = 0 if not np.isfinite(ratio) else (1 if ratio > 0 else -1 if ratio < 0 else 0)
        else:
            ratio_side = 0 if not (np.isfinite(ratio) and r.get('reference_median', 1) > 0) else (1 if ratio > 1 else -1 if ratio < 1 else 0)
        verdict = direction(side, r['q'], alpha)
        if verdict in ('up', 'down') and ratio_side and ratio_side != side:
            verdict = 'conflict'
        labels = labels_of(r['partition'])
        rows.append({'sample': r['partition'], 'condition': info.get('condition', ''), 'class': str(r['class_a']),
                     'track': str(r['signal']), 'track_kind': 'signal', 'feature': feature or '', 'partition': '',
                     'estimate': float(ratio) if np.isfinite(ratio) else np.nan, 'estimate_kind': DIFFERENCE_KIND if difference else RATIO_KIND,
                     'estimate_unit': (str(info.get('unit') or 'track units') if difference else 'ratio'), 'auc': auc, 'p': float(r['p']), 'q': float(r['q']), 'q_family': 'signal rank-sum, class x mark, per partition',
                     'direction': verdict, 'n_class': int(r['n_a']), 'track_cell': info.get('cell', ''),
                     'class_cell': ' / '.join(labels), 'provenance': provenance(info.get('cell'), labels)})
    return pd.DataFrame(rows, columns=SIGNAL_COLUMNS)


def null_rows(nulls, alpha, facts, labels_of):
    """One profile row per class, interval set and partition (fit) from the circular-shift null; q over every class x set."""
    if nulls is None or not len(nulls):
        return pd.DataFrame(columns=SIGNAL_COLUMNS)
    frame = nulls.copy()
    frame['q'] = np.nan
    for _, part in frame.groupby(frame['sample'].astype(str), sort=False):
        frame.loc[part.index, 'q'] = bh(part['p'].to_numpy(float))
    rows = []
    for _, r in frame.iterrows():
        info = facts.get(str(r['against']), {})
        fold = r.get('fold', np.nan)
        labels = labels_of(str(r['sample']))
        side = 0 if not np.isfinite(fold) or fold == 1 else (1 if fold > 1 else -1)
        rows.append({'sample': str(r['sample']), 'condition': str(r.get('condition', '') or ''), 'class': str(r['class']),
                     'track': str(r['against']), 'track_kind': 'interval_overlap',
                     'feature': feature_of(r['against'], info.get('role', '')) or '', 'partition': str(r.get('partition', '') or ''),
                     'estimate': float(fold) if np.isfinite(fold) else np.nan, 'estimate_kind': 'bases shared over the mean when the class is moved at random', 'estimate_unit': 'fold',
                     'auc': np.nan, 'p': float(r['p']), 'q': float(r['q']), 'q_family': 'overlap null, class x interval set, per sample',
                     'direction': direction(side, r['q'], alpha), 'n_class': int(r['n_observed']) if np.isfinite(r.get('n_observed', np.nan)) else 0,
                     'track_cell': info.get('cell', ''), 'class_cell': ' / '.join(labels),
                     'provenance': provenance(info.get('cell'), labels)})
    return pd.DataFrame(rows, columns=SIGNAL_COLUMNS)


def feature_direction(rows):
    """One direction per class and feature over its tracks and partitions: the shared one, `mixed` when they disagree."""
    out = {}
    for (cls, feature), part in rows[rows['feature'].ne('')].groupby(['class', 'feature'], sort=False):
        seen = set(part['direction']) - {'undefined'}
        # library choice: no field source found; mixed = the partitions give different directions, each printed in the profile rows [A661]
        out[(cls, feature)] = (seen.pop() if len(seen) == 1 else ('mixed' if seen else 'undefined'), part)
    return out


def satisfied(want, got):
    return got == 'up' if want == 'up' else got == 'down' if want == 'down' else got != 'up'


def judge(name, cls, side, directions):
    """(status, reason, evidence parts) of a class against one rule: match, fail or unevaluable (a required mark is not in the data)."""
    rule = RULES[name]
    if side != rule['side']:
        return 'fail', f"on side {side or 'unknown'}, {name} is on side {rule['side']}", []
    missing, evidence = [], []
    for feature, want in rule['requires']:
        got = directions.get((cls, feature))
        if got is None or got[0] == 'undefined':
            missing.append(feature)
            continue
        if not satisfied(want, got[0]):
            return 'fail', f'{feature} is {got[0]}, {name} needs {want}', []
        evidence.append((feature, got[0], got[1]))
    for feature, banned in rule.get('forbids', []):
        got = directions.get((cls, feature))
        if got is not None and got[0] == banned:
            return 'fail', f'{feature} is {banned}, {name} lacks it', []
        if got is not None:
            evidence.append((feature, got[0], got[1]))
    if missing:
        return 'unevaluable', f"{name} needs {', '.join(missing)}, which no track of the data measures", evidence
    return 'match', '', evidence


def describe(evidence):
    """The evidence of a name as text (feature direction, estimate, q, where the mark comes from) and its provenance."""
    parts, kinds = [], set()
    for feature, verdict, rows in evidence:
        best = rows.sort_values('q').iloc[0]
        parts.append(f"{feature} {verdict} ({'difference' if best['estimate_kind'] == DIFFERENCE_KIND else best['estimate_kind'].split(' ')[0]} {best['estimate']:.3g}, q {best['q']:.2g}, "
                     f"{best['track']}{' [' + best['track_cell'] + ']' if best['track_cell'] else ''}, {best['provenance']})")
        kinds.add(best['provenance'])
    if not kinds:
        return '; '.join(parts), ''
    if kinds == {'same_cell'}:
        return '; '.join(parts), 'same_cell'
    return '; '.join(parts), 'reference_line' if 'reference_line' in kinds else 'cell_not_declared'


def pair_tests(means, a_classes, alpha, facts):
    """Rank-sum of one A-side class against the other on each mark of A_PAIR_FEATURES; q over pair x mark."""
    rows = []
    if means is None or not len(means) or len(a_classes) != 2:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    for (x, y) in combinations(sorted(a_classes), 2):
        for (partition, signal), part in means.groupby([means['interval_sample'].astype(str), means['signal'].astype(str)], sort=False):
            feature = feature_of(signal, facts.get(signal, {}).get('role', ''))
            if feature not in A_PAIR_FEATURES:
                continue
            fx = part.loc[part['interval_class'].astype(str).eq(x), 'value'].to_numpy(float)
            fy = part.loc[part['interval_class'].astype(str).eq(y), 'value'].to_numpy(float)
            fx, fy = fx[np.isfinite(fx)], fy[np.isfinite(fy)]
            stat = compare(fx, fy)
            rows.append({'sample': partition, 'class_x': x, 'class_y': y, 'track': signal, 'feature': feature, 'n_x': len(fx), 'n_y': len(fy),
                         'auc_x_above_y': stat['auc'], 'p': stat['p']})
    table = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    if len(table):
        table['q'] = bh(table['p'].to_numpy(float))
        table['higher'] = [('' if not (np.isfinite(q) and q < alpha and np.isfinite(a) and a != 0.5)
                            else (x if a > 0.5 else y))
                           for x, y, a, q in zip(table['class_x'], table['class_y'], table['auc_x_above_y'], table['q'])]
    return table


def name_a_classes(a_classes, pairs, alpha, facts, labels):
    """{class: (name or '', reason, evidence text)} for the A-side classes: A1 and A2 only when exactly two classes are on the A side
    and the marks that separate them (q passing) all point the same way."""
    # source: Rao 2014 Cell 159:1665 (doi:10.1016/j.cell.2014.11.021, PMID 25497547) Results: two A subcompartments, A1 and A2; the reason (how many classes are on the A side) is printed [A662]
    if len(a_classes) != 2:
        why = (f'{len(a_classes)} classes are on the A side; A1 and A2 are told apart only as a pair of A-side classes'
               if len(a_classes) else 'no class is on the A side')
        return {c: ('', why, '', '') for c in a_classes}
    if not len(pairs):
        return {c: ('', 'no track of the data measures H3K9me3 or S2 replication, the marks that separate A1 from A2', '', '') for c in a_classes}
    called = pairs[pairs['higher'].ne('')]
    if not len(called):
        return {c: ('', f'no mark that separates A1 from A2 passes q < {alpha}', '', '') for c in a_classes}
    higher = set(called['higher'])
    # library choice: no field source found; the reason lists each separating mark and the class it points to [A663]
    if len(higher) != 1:
        return {c: ('', 'the marks that separate A1 from A2 point to different classes: '
                    + '; '.join(f"{r.feature} higher in {r.higher}" for r in called.itertuples()), '', '') for c in a_classes}
    a2 = higher.pop()
    a1 = next(c for c in a_classes if c != a2)
    text = '; '.join(f"{r.feature} higher in {a2} (auc {r.auc_x_above_y:.3g}, q {r.q:.2g}, {r.track})" for r in called.itertuples())
    kinds = {provenance(facts.get(t, {}).get('cell'), labels) for t in called['track']}
    kind = 'same_cell' if kinds == {'same_cell'} else 'reference_line' if 'reference_line' in kinds else 'cell_not_declared'
    return {a1: ('A1', '', text, kind), a2: ('A2', '', text, kind)}


def names_table(profile, sides, pairs, alpha, labels, sample, condition, facts):
    directions = feature_direction(profile)
    classes = sorted(set(sides) | set(profile['class']) if len(profile) else set(sides))
    a_classes = [c for c in classes if sides.get(c) == 'A']
    found = name_a_classes(a_classes, pairs, alpha, facts, labels)
    rows = {}
    for cls in classes:
        side = sides.get(cls, '')
        if cls in found:
            name, reason, text, kind = found[cls]
            rows[cls] = dict(name=name, reason=reason, evidence=text, n_evidence=0 if not name else text.count(';') + 1,
                             provenance=kind, runner_up='')
            continue
        if not side:
            rows[cls] = dict(name='', reason='no A or B side for this class (no E1 track, or its mean E1 and membership correlation disagree)',
                             evidence='', n_evidence=0, provenance='', runner_up='')
            continue
        verdicts = {n: judge(n, cls, side, directions) for n in RULES}
        matched = [n for n, v in verdicts.items() if v[0] == 'match']
        pending = [n for n, v in verdicts.items() if v[0] == 'unevaluable']
        # library choice: no field source found; names follow Rao 2014 (PMID 25497547) qualitative class descriptions, and an unmatched or doubly matched profile prints its reason [A665]
        if len(matched) == 1:
            text, kind = describe(verdicts[matched[0]][2])
            rows[cls] = dict(name=matched[0], reason='', evidence=text, n_evidence=len(verdicts[matched[0]][2]), provenance=kind, runner_up='')
        elif len(matched) > 1:
            rows[cls] = dict(name='', reason=f"the profile matches {' and '.join(matched)}", evidence='', n_evidence=0, provenance='',
                             runner_up='')
        elif pending:
            rows[cls] = dict(name='', reason='; '.join(verdicts[n][1] for n in pending), evidence='', n_evidence=0, provenance='',
                             runner_up=pending[0] if len(pending) == 1 else '')
        else:
            rows[cls] = dict(name='', reason='the profile matches no named class: ' + '; '.join(verdicts[n][1] for n in verdicts),
                             evidence='', n_evidence=0, provenance='', runner_up='')
    # one name for one class only: a name two classes match is a profile that does not tell them apart, so neither takes it
    counts = pd.Series([r['name'] for r in rows.values() if r['name']]).value_counts()
    for cls, row in rows.items():
        # library choice: no field source found for one name per class; the reason names both classes and runner_up the name [A664]
        if row['name'] and counts[row['name']] > 1:
            others = [c for c, r in rows.items() if r['name'] == row['name']]
            row.update(reason=f"classes {' and '.join(others)} both match {row['name']}; the profile does not separate them",
                       runner_up=row['name'], name='', evidence=row['evidence'], provenance='')
    table = pd.DataFrame([{'sample': sample, 'condition': condition, 'class': cls, 'side': sides.get(cls, ''), 'name': r['name'],
                           'name_status': 'named' if r['name'] else 'unassigned', 'name_reason': r['reason'], 'evidence': r['evidence'],
                           'n_evidence': r['n_evidence'], 'evidence_provenance': r['provenance'], 'runner_up': r['runner_up'],
                           'class_cell': ' / '.join(labels)} for cls, r in rows.items()], columns=NAME_COLUMNS)
    return table


def sides_of(rows):
    """{class label: side} of one sample's mapping rows; a class that carries a reference name (class_segments name) is read under it too."""
    side = lambda v: v if isinstance(v, str) else ''
    out = {str(c): side(v) for c, v in zip(rows['class'], rows['side'])}
    if 'name' in rows:
        out.update({str(n): side(v) for n, v in zip(rows['name'], rows['side']) if isinstance(n, str) and n})
    return out


def facts_of(signals, annotations):
    """{track name as the tables spell it: declared cell, role, condition} for the signals and the annotation sets."""
    out = {}
    if signals:
        for obj, name in zip(signals, signal_names(signals, per_sample=True)):
            out[str(name)] = {'cell': obj.facts.get('cell'), 'role': str(obj.facts.get('role') or ''), 'condition': obj.facts.get('condition'), 'unit': obj.facts.get('signal_unit')}
    clash = {}
    for obj in annotations or []:
        name = str(null_set_name(obj))
        info = {'cell': obj.facts.get('cell'), 'role': str(obj.facts.get('role') or ''), 'condition': obj.facts.get('condition')}
        if name in out and out[name].get('cell') != info['cell']:
            clash[name] = True
        out[name] = info
    for name in clash:
        out[name]['cell'] = None            # two different cells under one name: not told apart, so not declared
    return out


def run(ctx, inputs, params):
    alpha = float(params['q_threshold'])
    tests = read_table(inputs['tests'][0].path)[0] if inputs.get('tests') else None
    nulls = read_table(inputs['nulls'][0].path)[0] if inputs.get('nulls') else None
    means = read_table(inputs['means'][0].path)[0] if inputs.get('means') else None
    maps = [read_table(o.path)[0] for o in inputs.get('mapping') or []]
    mapping = pd.concat(maps, ignore_index=True) if maps else None
    facts = facts_of(inputs.get('signals'), inputs.get('annotations'))
    # the cell of the classes of each sample: the condition and the sample name of its partition or mapping
    cells = {}
    for obj in inputs.get('segments') or []:
        sample = str(obj.facts.get('sample') or '')
        cells.setdefault(sample, []).extend(str(v) for v in (obj.facts.get('condition'), sample) if v)
    if mapping is not None and len(mapping):
        for sample, part in mapping.groupby(mapping['sample'].astype(str), sort=False):
            cells.setdefault(sample, []).extend(str(v) for v in [*part['condition'].dropna().unique(), sample] if v)

    def labels_of(sample):
        return list(dict.fromkeys(cells.get(str(sample)) or [v for each in cells.values() for v in each]))

    parts = [t for t in (signal_rows(tests, alpha, facts, labels_of, signed_tracks(means, tests, facts)), null_rows(nulls, alpha, facts, labels_of)) if len(t)]
    profile = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=SIGNAL_COLUMNS)
    if not len(profile) and mapping is None:
        raise ValueError('class_profile: neither a class-versus-rest table nor an overlap null was given, so there is nothing to profile')
    samples = list(dict.fromkeys([*profile['sample'].astype(str), *([] if mapping is None else mapping['sample'].astype(str))]))
    names, pair_tables = [], []
    for sample in samples:
        own = profile[profile['sample'].astype(str).eq(sample)]
        rows = mapping[mapping['sample'].astype(str).eq(sample)] if mapping is not None else pd.DataFrame(columns=['class', 'side', 'condition'])
        sides = sides_of(rows)
        a_classes = [c for c, v in sides.items() if v == 'A']
        part_means = means[means['interval_sample'].astype(str).eq(sample)] if means is not None and len(means) else means
        pairs = pair_tests(part_means, a_classes, alpha, facts)
        pair_tables.append(pairs)
        condition = (rows['condition'].dropna().iloc[0] if 'condition' in rows and rows['condition'].notna().any()
                     else (own['condition'].iloc[0] if len(own) else ''))
        names.append(names_table(own, sides, pairs, alpha, labels_of(sample), sample, condition, facts))
    names = pd.concat(names, ignore_index=True) if names else pd.DataFrame(columns=NAME_COLUMNS)
    pairs = pd.concat([t for t in pair_tables if len(t)], ignore_index=True) if any(len(t) for t in pair_tables) else pd.DataFrame(columns=PAIR_COLUMNS)
    meta = {'q_threshold': alpha, 'rules': {k: v['source'] for k, v in RULES.items()} | {'A1/A2': A_SOURCE},
            'family_note': 'q is Benjamini-Hochberg over every class x mark of one partition, separately for the rank-sum family and the overlap-null family'}
    stats = {'n_classes': int(len(names)), 'n_named': int((names['name_status'] == 'named').sum()),
             'n_reference_line_rows': int(profile['provenance'].eq('reference_line').sum()) if len(profile) else 0,
             'effective_params': {'q_threshold': alpha}}
    return outputs({'profile': write_table(ctx, 'result/class_profile/profile.parquet', profile, meta, tsv=True),
                    'names': write_table(ctx, 'result/class_profile/names.parquet', names, meta, tsv=True),
                    'pairs': write_table(ctx, 'result/class_profile/pairs.parquet', pairs, meta, tsv=True)},
                   facts={'profile': meta, 'names': meta, 'pairs': meta}, stats=stats)
