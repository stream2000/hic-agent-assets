"""The first screen of treatment_factor_comparison (the recipe's `combine.card`): what the card page says above the
measure cards when a question compares treatment conditions, read from the factor_comparison tables the run delivered.

Called by the core card writer (tools/cards.py) for every recipe whose `combine` names a `card` module:
    lines(delivered, root, params, tables, helpers) -> [str]
tables: [(table name, delivered path)] of this recipe's combine outputs; helpers: the card writer's readers (item,
rows, empty, num). [] when none of the tables was delivered. Moved out of tools/cards.py (core-set D, S1 review fix 1):
the core card writer knows no lab operator's table schema."""
import re
from pathlib import Path

TABLES = []
h = None


def lines(delivered, root, params, tables, helpers):
    global TABLES, h
    TABLES, h = list(tables), helpers
    return _factor_lines(delivered, root, params)


def _factor_rows(delivered, root, every_branch=False):
    """{table: (path, rows)} of the combining recipe's tables a card delivered (render.combine_delivers), or {}: the rows of
    the main branch, or of every branch with every_branch."""
    found = {}
    for items in delivered.values():
        for t, table in TABLES:
            item = h.item(items, table)
            if item and (Path(root) / item['path']).is_file():
                found[t] = (item['path'], h.rows(Path(root) / item['path']))
    if 'effects' not in found:
        return {}
    branches = list(dict.fromkeys(r.get('branch') or 'main' for r in found['effects'][1]))
    branch = 'main' if 'main' in branches else branches[0] if branches else 'main'

    def main(rows, one=None):
        rows = [r for r in rows if (r.get('branch') or 'main') == (one or branch)]
        merged = [r for r in rows if h.empty(r.get('depth_seed'))]
        return merged if merged else rows
    if every_branch:
        return {t: (path, {b: main(rows, b) for b in branches}) for t, (path, rows) in found.items()}
    return {t: (path, main(rows)) for t, (path, rows) in found.items()}


def _cut(merges, k):
    """The groups (frozensets of condition names) of a dendrogram (its merges, lowest first) cut into k clusters."""
    names = {n for m in merges for n in m['left'].split(', ') + m['right'].split(', ')}
    groups = [frozenset([n]) for n in sorted(names)]
    for m in sorted(merges, key=lambda m: int(m['merge']))[:max(len(names) - k, 0)]:
        joined = frozenset(m['left'].split(', ')) | frozenset(m['right'].split(', '))
        groups = [g for g in groups if not g <= joined] + [joined]
    return groups


def _grouping_text(groups):
    return ' | '.join('{' + ', '.join(sorted(g)) + '}' for g in sorted(groups, key=lambda g: (-len(g), sorted(g))))


def _grouping_lines(delivered, root, clusters=3):
    """One line: the groups the dendrograms give (cut into `clusters`), for each weighting of the vectors (the effects in
    rulers, the change pattern) and each branch (main: every quantity; depth: the depth-sensitive ones at the same depth)
    side by side, and whether they agree. A grouping from one of them alone is not to be quoted when they do not."""
    got = _factor_rows(delivered, root, every_branch=True)
    if 'dendrogram' not in got:
        return []
    sims = got.get('similarity', ('', {}))[1]
    sources = {}
    for branch, rows in got['dendrogram'][1].items():
        count = next((r['n_quantities'] for r in sims.get(branch, []) if not h.empty(r.get('n_quantities'))), '?')
        for weighting in dict.fromkeys(r.get('weighting') or 'ruler' for r in rows):
            merges = [r for r in rows if (r.get('weighting') or 'ruler') == weighting]
            k = min(clusters, len(merges))
            if k >= 2:
                sources[(branch, weighting, count)] = _cut(merges, k)
    if not sources:
        return []
    common = set.intersection(*({n for g in groups for n in g} for groups in sources.values()))
    def key(groups):
        return frozenset(frozenset(g & common) for g in groups if g & common)
    distinct = {}
    for (branch, weighting, count), groups in sources.items():
        distinct.setdefault(key(groups), []).append((f"{branch} branch ({count} quantities), "
                                                     + ('effects in rulers' if weighting == 'ruler' else 'change pattern'), groups))
    k_text = f"dendrograms cut into {min(clusters, max(len(g) for g in sources.values()))} groups"
    if len(distinct) == 1:
        only = next(iter(distinct.values()))
        return [f"- Grouping of the conditions ({k_text}; the effects in rulers and the change pattern, every branch): all {len(only)} agree: "
                f"{_grouping_text(only[0][1])} ({'; '.join(n for n, _ in only)})"]
    shown = [f"{_grouping_text(items[0][1])} ← {'; '.join(n for n, _ in items)}" for items in distinct.values()]
    return [f"- Grouping of the conditions ({k_text}; the effects in rulers and the change pattern, every branch): the groupings do NOT agree, "
            f"so no one of them is the grouping; say which reading each rests on: " + ' || '.join(shown)]


def _factor_lines(delivered, root, params):
    """The first screen of a question that compares treatment conditions (the delivered tables of a combining comparison recipe,
    render.combine_delivers): one line per judgment, with the numbers, the unit and the ruler. 1. which conditions change the
    same quantities by the same amounts (cosine of the effect vectors, the first joins of the clustering); 2. their order by
    size (in rulers), the neighbours the ruler cannot tell apart said so; 3. the effect of one condition as a fraction of
    another's, on both scales, and not to be read when the denominator's effect is within the control fluctuation; 4. what was
    done with a sample that is not adequate (left out by the call, or the evidence it is weak). [] when no table was delivered."""
    got = _factor_rows(delivered, root)
    if not got:
        return []
    effects = got['effects'][1]
    conditions = list(dict.fromkeys(r['condition'] for r in effects))
    quantities = list(dict.fromkeys(r['quantity'] for r in effects))
    def scale_word(unit, used):
        # 'absolute difference (|b - a|, slope (log10 P per log10 s))' -> 'difference, slope (log10 P per log10 s)'; log2 -> 'log2 ratio'
        if used == 'log2' or str(unit).startswith(('absolute log2', 'log2 ratio')):
            return 'log2 ratio'
        inner = re.match(r'(?:absolute difference \(\|b - a\||difference \(signed)(?:, (.*))?\)$', str(unit))
        return 'difference' + (f', {inner.group(1)}' if inner and inner.group(1) else '')
    units = {r['quantity']: scale_word(r.get('unit'), r.get('used')) for r in effects}
    used = {r['quantity']: r.get('used') or 'linear' for r in effects}
    tables = ', '.join(path for path, _ in got.values())
    out = [f"Conditions against the control, each quantity read in the control replicates' ruler (the largest distance between two "
           f"control replicates; effect in rulers = the condition's mean pair distance from the control over it): "
           f"{len(conditions)} conditions, {len(quantities)} quantities ({'; '.join(q + ' [' + units[q] + ']' for q in quantities)}):"]
    # 1. similarity
    sims = [r for r in got.get('similarity', ('', []))[1] if not h.empty(r.get('cosine'))]
    if sims:
        sims.sort(key=lambda r: -float(r['cosine']))
        def agree(r):
            # how many quantities the two change alike: a cosine is never given without it
            if h.empty(r.get('n_same')):
                return ''
            names = [q for q in str(r.get('differs_in') or '').split('; ') if q]
            tail = f"; differing in: {', '.join(names[:3])}{f' +{len(names) - 3} more' if len(names) > 3 else ''}" if names else ''
            pattern = f"; change pattern cosine {h.num(r['cosine_pattern'])}" if not h.empty(r.get('cosine_pattern')) else ''
            return (f" ({r['n_same']} same direction, {r['n_opposite']} opposite, {r['n_one_moves']} only one moves, "
                    f"{r['n_neither']} neither beyond the ruler{tail}{pattern})")
        # the six most alike pairs, and for a condition none of them mentions its most alike pair (a factor must not drop out of the line)
        chosen = sims[:6]
        for c in conditions:
            if not any(c in (r['condition_a'], r['condition_b']) for r in chosen):
                chosen.append(next((r for r in sims if c in (r['condition_a'], r['condition_b'])), None) or {})
        shown = '; '.join(f"{r['condition_a']} – {r['condition_b']} cosine {h.num(r['cosine'])}, r {h.num(r['pearson'])}{agree(r)}" for r in chosen if r)
        merges = sorted((r for r in got.get('dendrogram', ('', []))[1] if (r.get('weighting') or 'ruler') == 'ruler'), key=lambda r: float(r['height']))
        first = f"; clustering joins {merges[0]['left']} and {merges[0]['right']} first (height {h.num(merges[0]['height'])})" if merges else ''
        left = sims[0].get('left_out') or ''
        out += _grouping_lines(delivered, root)
        out.append(f"- Similar factors (cosine of the effect vectors over {sims[0]['n_quantities']} quantities; it is carried by the quantities with "
                   f"the largest effects in rulers, so never read it alone. In brackets, per pair: the quantities where both effects are beyond the control "
                   f"ruler with the same / the opposite sign, where only one is beyond it, where neither is, the ones that differ named, and the cosine of "
                   f"the change pattern, which counts each quantity once; every pair and quantity in the tables; a reading, not a test): "
                   f"{shown}{first}" + (f"; left out (not measured for every condition): {left}" if left else ''))
    else:
        out.append('- Similar factors: not computed (fewer than two conditions, or no quantity measured for all of them).')
    # 2. ranking
    ranking = got.get('ranking', ('', []))[1]
    composite = sorted((r for r in ranking if r['quantity'] == 'composite'), key=lambda r: int(r['rank']))
    if composite:
        order = ''
        for i, r in enumerate(composite):
            weak = ' [weak: single sample]' if str(r.get('evidence', '')).startswith('weak') else ''
            order += f"{r['condition']} {h.num(r['size_in_rulers'])}{weak}"
            if i + 1 < len(composite):
                order += ' ≈ ' if r['tied_with_next'] == 'True' else ' > '
        tied = [f"{composite[i]['condition']} and {composite[i + 1]['condition']} (gap {h.num(composite[i]['gap_to_next'])} ruler)"
                for i in range(len(composite) - 1) if composite[i]['tied_with_next'] == 'True']
        top = {}
        for q in quantities:
            rows = sorted((r for r in ranking if r['quantity'] == q), key=lambda r: int(r['rank']))
            if rows:
                top[q] = rows[0]['condition']
        out.append(f"- Strength order (composite = mean |effect in rulers| over {composite[0]['n_quantities']} quantities, strongest first; ≈ = not "
                   f"separable from the next by this ruler): " + order
                   + ('; not separable: ' + '; '.join(tied) if tied else '')
                   + '; strongest per quantity: ' + ', '.join(f"{q} {c}" for q, c in top.items()))
    else:
        out.append('- Strength order: not computed (no quantity measured for every condition).')
    # 3. ratios
    ratios = got.get('ratios', ('', []))[1]
    denominator = params.get('ratio_denominator')
    if ratios:
        text = []
        for c in dict.fromkeys(r['condition'] for r in ratios):
            mine = [r for r in ratios if r['condition'] == c]
            comp = next((r for r in mine if r['quantity'] == 'composite'), None)
            def one(q):
                # the quantity's own scale first; the other beside it only where it tells another story (other sign, or 20% apart)
                by_scale = {r['scale']: r for r in mine if r['quantity'] == q}
                first = by_scale.get(used.get(q)) or next(iter(by_scale.values()))
                other = next((r for r in by_scale.values() if r is not first), None)
                text_ = f"{q} {h.num(first['ratio'])}"
                if other is not None and not h.empty(other['ratio']) and not h.empty(first['ratio']):
                    x, y = float(first['ratio']), float(other['ratio'])
                    if x * y < 0 or abs(x - y) > 0.2 * max(abs(x), abs(y)):
                        text_ += f" ({other['scale']} {h.num(other['ratio'])})"
                return text_ + (' [unreliable]' if str(first['status']).startswith('unreliable') else '')
            per = [one(q) for q in dict.fromkeys(r['quantity'] for r in mine if r['quantity'] != 'composite')]
            text.append(f"{c} / {mine[0]['denominator']}: " + (f"composite {h.num(comp['ratio'])} (in rulers); " if comp else '') + ', '.join(per))
        out.append("- Effect as a fraction of another condition's (ratio of effects, not of raw values; each quantity on its own scale, the other "
                   "scale in brackets only where it gives another sign or a ratio 20% apart: scale-dependent; [unreliable] = the denominator's effect is "
                   "within the control replicates' ruler, the number is not to be read): " + ' | '.join(text))
    elif denominator:
        out.append(f"- Effect as a fraction of {denominator}'s: not computed ({denominator} has no effect row: left out, or not measured).")
    else:
        out.append("- Effect as a fraction of another condition's: not computed, no ratio_denominator given (name the condition whose "
                   "effect is the denominator; it is not guessed).")
    # 4. inadequate samples
    left = params.get('exclude_samples') or []
    weak = [c for c in conditions if any(str(r.get('evidence', '')).startswith('weak') for r in effects if r['condition'] == c)]
    out.append("- Samples judged inadequate: " + (f"left out of every number above (exclude_samples): {', '.join(left)}" if left else
                                                  "none left out (exclude_samples is empty; to leave one out give it there, to read it apart give it a group of its own in groups)")
               + ('; conditions with a single sample [single sample side]: ' + ', '.join(weak) if weak else ''))
    out += [f"Tables: {tables}", '']
    return out
