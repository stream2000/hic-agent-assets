"""selected_on: which maps an object set was selected on, and what that means for the maps a reading reads.

An object table's selected_on column (reference_loops, loop_calls' sample table and object_change write it) holds per
object the labels of the maps it was selected on (called, classed or ranked by a change; replicate level), ;-joined:
a label selected low (the side a class was chosen below) carries :low; a half of a map is <label>_half1 or _half2,
with the split it is a half of after @ (map_halves: <label>_half1@<split>); a map binomially drawn before the
selection carries the share drawn after ~ (<label>~0.136897: loop_calls pool equal_depth);
unknown is a token like the others (a selection not declared upstream), kept beside the known ones
(unknown;stim;vehicle:low). An empty value: selected on none of these maps (an independent set). An object table with
no selected_on column, or an object missing from the tables, is unknown. A reading on maps the objects were selected on
keeps the noise that selected them; only the known tokens count against the maps read.

parse / join: one value; drawn: the draw shares of a set's labels; same_map: a token against a map read; selected_on_of: each object's value from the tables
that included it; selection_read: per map read, the objects selected high and low on it, and mixed where the maps read
were not selected alike; clean_maps / clean_said: the maps a set was not selected on, between which its change reads
without the selection; said_rows: the gate's text per map (the problem's facts: the selected counts first, a side with
none left out); attach: a reading's gate columns, facts, Choices line and notes; from_summary: the same from a
summary that carries the columns (a per-sample table read again on a subset of its maps)."""
import hashlib
import re

import numpy as np
import pandas as pd

UNKNOWN = 'unknown'
LOW = ':low'
DRAW = '~'
_HALF = re.compile(r'^(.*)[:_]half([12])(?:@(\w+))?$')
# per map read: objects selected high, low, either way (each once), objects with an unknown token, and the gate
COLUMNS = ['n_selected_high', 'n_selected_low', 'n_selected_on_read', 'n_selected_unknown', 'selected_on_read_mixed']
PATTERN = 'selected_on_pattern'


def _tokens(value):
    text = '' if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
    return [UNKNOWN if t.lower() == UNKNOWN else t for t in (x.strip() for x in text.split(';'))
            if t and t.lower() not in ('none', 'nan')]


def parse(value):
    """([(label, 'high' | 'low')], has_unknown) of one selected_on value (empty or missing: no token); a draw share
    (~) is not part of the label."""
    tokens = _tokens(value)
    return ([(t[:-len(LOW)].split(DRAW)[0], 'low') if t.endswith(LOW) else (t.split(DRAW)[0], 'high')
             for t in tokens if t != UNKNOWN], UNKNOWN in tokens)


def drawn(values):
    """{label: the draw shares its tokens carry, sorted} over selected_on values (only labels with a share)."""
    out = {}
    for value in values:
        for t in _tokens(value):
            label, _, share = t.removesuffix(LOW).partition(DRAW)
            if share:
                out.setdefault(label, set()).add(share)
    return {k: sorted(v) for k, v in out.items()}


def join(*values):
    """One selected_on value holding every token of the values once, in order (unknown kept as a token)."""
    return ';'.join(dict.fromkeys(t for value in values for t in _tokens(value)))


def same_map(token, label):
    """A token names the map read: the same label; a whole map and one of its halves (the halves' reads are the
    whole map's); two halves of one map unless they are the two halves of one named split (<label>_half1@<split> and
    <label>_half2@<split>, disjoint reads): halves of different splits, or of a split not named, share reads."""
    if token == label:
        return True
    t, m = _HALF.match(token), _HALF.match(label)
    if t and m:
        return t.group(1) == m.group(1) and not (t.group(3) and t.group(3) == m.group(3) and t.group(2) != m.group(2))
    return bool((t and t.group(1) == label) or (m and m.group(1) == token))


def _keys(frame, columns):
    """Row keys of `frame`: its feature_id and its coordinates (chromosome columns as text, positions as integers)."""
    out = [list(frame.feature_id.astype(str)) if 'feature_id' in frame else [None] * len(frame)]
    if set(columns) <= set(frame.columns):
        out.append([tuple(str(x) if c.startswith('chrom') else int(x) for c, x in zip(columns, row))
                    for row in frame[columns].itertuples(index=False, name=None)])
    else:
        out.append([None] * len(frame))
    return list(zip(*out))


def selected_on_of(paths, objects, columns, given=None, rename=None):
    """(the selected_on value of each row of `objects`, in order; how it was found). The caller's selected_on= holds
    for every object (given, not 'auto'); else the tables at `paths` with a selected_on column, an object matched by
    feature_id (where the table and the objects carry one) or by its coordinate `columns` (BEDPE or BED, the table's
    chromosome names spelled through `rename`), an object in several tables holding every token and one in none
    unknown; with no such table, every object unknown. A file that is not a table, or a table without selected_on or
    without the keys, is skipped; any other error is raised."""
    if given not in (None, 'auto'):
        return [join(given)] * len(objects), 'given'
    columns, rename, found = list(columns), rename or {}, {}
    for path in paths:
        try:
            table = pd.read_csv(path, sep='\t', comment='#', dtype={c: str for c in columns if c.startswith('chrom')})
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
            continue
        if 'selected_on' not in table or not ('feature_id' in table or set(columns) <= set(table.columns)):
            continue
        for c in (c for c in columns if c.startswith('chrom') and c in table):
            table[c] = table[c].map(lambda x: rename.get(x, x))
        for keys, value in zip(_keys(table, columns), table.selected_on):
            for key in (k for k in keys if k is not None):
                found[key] = join(found[key], value) if key in found else join(value)
    if not found:
        return [UNKNOWN] * len(objects), 'unknown'
    out = []
    for keys in _keys(objects, columns):
        got = [found[k] for k in keys if k is not None and k in found]
        out.append(join(*got) if got else UNKNOWN)
    return out, 'table'


def selection_read(marks, labels, *, keep_pattern=False):
    """Per map, count objects selected high, low or either way and compare each object's selection across maps.
    Keep the fingerprint when another recipe will need to compare a subset using only the summary."""
    parsed = [parse(v) for v in marks.values()]
    n_unknown = sum(u for _, u in parsed)
    rows, patterns = {}, {}
    for m in labels:
        ways = [{way for label, way in tokens if same_map(label, m)} for tokens, _ in parsed]
        pattern = bytes(('high' in w) + 2 * ('low' in w) for w in ways)
        patterns[m] = 'sha256-' + hashlib.sha256(pattern).hexdigest()
        rows[m] = {'n_selected_high': sum('high' in w for w in ways), 'n_selected_low': sum('low' in w for w in ways),
                   'n_selected_on_read': sum(bool(w) for w in ways), 'n_selected_unknown': n_unknown}
        if keep_pattern:
            rows[m][PATTERN] = patterns[m]
    return _mixed(rows, patterns.values())


def _mixed(rows, patterns):
    differ = len(set(patterns)) > 1
    for r in rows.values():
        r['selected_on_read_mixed'] = int(differ and r['n_selected_on_read'] > 0)
    return rows


def said(row, of, unit='loops'):
    """The text of one map's columns: high on n, low on m of N objects (none of N); N left out when not known."""
    parts = [f'{way} on {row[f"n_selected_{way}"]:,}' for way in ('high', 'low') if row[f'n_selected_{way}']]
    return (', '.join(parts) or 'none') + (f' of {of:,} {unit}' if of else f' {unit}')


def clean_maps(read):
    """The maps read that a set was not selected on (no object selected on them either way, none unknown), when it
    was selected on some other map read and two or more are left: a change between two of them reads the set without
    that selection. [] otherwise."""
    if any(r['n_selected_unknown'] for r in read.values()):
        return []
    clean = [m for m, r in read.items() if not r['n_selected_on_read']]
    return clean if 2 <= len(clean) < len(read) else []


def clean_said(clean, name='it'):
    """The sentence of clean_maps: the set was not selected on these maps, so its change between them is read
    without that selection."""
    if not clean:
        return ''
    maps = ', '.join(clean[:-1]) + f' or {clean[-1]}'
    return (f'{name} was not selected on {maps}: its change between '
            + ('them' if len(clean) == 2 else 'any two of them') + ' is read without that selection')


def said_rows(read, of, unit='loops'):
    """{map: the gate's text on it}: where the set was selected (high on n, low on m of N; a side with none is not
    said), and on a map selected on, the maps a change between which reads the set without that selection."""
    clean = clean_said(clean_maps(read), 'the set')
    return {m: f'{m}: {said(r, of, unit)}' + (f'; {clean}' if clean and r['n_selected_on_read'] else '')
            for m, r in read.items()}


def unknown_choice(n_unknown, of, unit='loops'):
    """facts.choices.selected_on when objects carry an unknown token (the call's Choices line)."""
    return {'value': 'auto', 'chosen': {UNKNOWN: int(n_unknown)}, 'of': int(of or n_unknown), 'unit': unit,
            'means': f'it is not known on which maps these {unit} were selected (no selected_on column, or unknown in '
                     'it): give selected_on= (the labels of the maps they were called or chosen on, ;-joined, :low for '
                     'chosen low, the component maps of a pooled map; none for a set chosen on no map read here)'}


def describe(read, of, facts, notes, unit='loops', not_read=(), draws=None):
    """The facts and notes of a reading's gate: the text per map, the Choices line of the unknown tokens, the labels
    selected on that are no map read (one line: a pooled map counts only through its component maps' labels), and the
    note when every map read selected the objects the same way. `draws` ({label: shares}): a map the objects were selected on after a binomial
    draw says the share (most of its reads took no part in the selection)."""
    draws = draws or {}
    facts['selected_on_read'] = {
        m: said(r, of, unit) + ''.join(f', selected on a {" / ".join(v)} draw of it' for k, v in draws.items()
                                       if same_map(k, m))
        for m, r in read.items()}
    n_unknown = max([r['n_selected_unknown'] for r in read.values()], default=0)
    if n_unknown:
        facts.setdefault('choices', {})['selected_on'] = unknown_choice(n_unknown, of, unit)
    if not_read:
        facts['selected_on_not_read'] = list(not_read)
        notes.append(f'selected on maps not read here: {", ".join(not_read)}; a selection counts against a map read only '
                     'by its label (a pooled map through the labels of its component maps)')
    if any(r['n_selected_on_read'] for r in read.values()) and not any(r['selected_on_read_mixed'] for r in read.values()):
        notes.append(f'every read map selected these {unit} the same way (' + '; '.join(
            f'{m} {t}' for m, t in facts['selected_on_read'].items()) + '): each map is favoured on its own selection, '
            'and a held-out reading avoids that selection')


def attach(rows, marks, labels, facts, notes, unit='loops', how=None, *, keep_pattern=False):
    """A reading's gate: selection_read's columns on each summary row (dicts with 'sample'), describe's facts and
    notes, and how the values were found. Returns {map: columns}."""
    read = selection_read(marks, labels, keep_pattern=keep_pattern)
    texts = said_rows(read, len(marks), unit)
    for r in rows:
        r.update(read[r['sample']], selected_on_said=texts[r['sample']])
    seen = {label for v in marks.values() for label, _ in parse(v)[0]}
    describe(read, len(marks), facts, notes, unit, sorted(t for t in seen if not any(same_map(t, m) for m in labels)),
             drawn(marks.values()))
    if how:
        facts['selected_on_from'] = how
    return read


def from_summary(table, labels):
    """{map: COLUMNS} from a summary that carries the count columns (loop_strength's), mixed judged again over the
    maps `labels` read now; None when the summary does not carry them."""
    if not set(COLUMNS[:4]) <= set(table.columns):
        return None
    selected = table.drop_duplicates('sample').set_index('sample').loc[lambda t: t.index.isin(labels)]
    rows = selected[COLUMNS[:4]].astype(int).to_dict('index')
    if PATTERN in selected and selected[PATTERN].notna().all():
        patterns = selected[PATTERN]
    else:
        # Earlier summaries keep counts. A difference proves selection differs, while equal counts leave that unresolved.
        patterns = selected[COLUMNS[:3]].itertuples(index=False, name=None)
    return _mixed(rows, patterns)
