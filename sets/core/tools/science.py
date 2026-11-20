"""Science-question readings the verdict cards add (tools/cards.py):

- chrom_consistency_lines: per-chromosome consistency of a measure that registers `per_chromosome` (the reading in
  measures/per_chromosome.yaml): the same per-sample number on each chromosome, its change against the reference
  condition, and how many chromosomes moved the same way as the genome-wide change and how many the other way, with
  a two-sided sign test. Only the run's own tables are read.

`c` is the cards module (its table helpers)."""
import math
from pathlib import Path

MIN_CHROMS = 6   # fewest chromosomes with a direction for which a two-sided sign test can reach p < 0.05 (2 x 0.5^6)
BRIEF_LINES = 4  # per-chromosome lines a first-screen card keeps per reading; the rest are counted and stay on the full card


# ---------------------------------------------------------------- per-chromosome consistency

def sign_test(k, n):
    """Two-sided sign test: n signed differences, k of them on one side (Dixon and Mood 1946)."""
    if n == 0:
        return float('nan')
    low = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(low + 1)) / 2 ** n)


def _change(kind, ref, value):
    if kind == 'log2_ratio':
        return math.log2(value / ref) if ref > 0 and value > 0 else None
    return value - ref


def _means(c, m, spec, items, root, render, chrom=None):
    """{(analysis label, condition, chromosome or ''): mean} of a per-sample table on the measure's main branch (all
    seeds' rows), or None when the table was not delivered."""
    item = c._item(items, spec['table'])
    if not item or not (Path(root) / item['path']).is_file():
        return None
    rows = [r for r in c._rows(Path(root) / item['path']) if c._matches(r, spec.get('where') or {})
            and not c._empty(r.get('sample')) and not c._empty(r.get(spec['value']))]
    by = {}
    for r in c._main_rows(m, rows, render):
        by.setdefault((c.ident(r), r['condition'], r[chrom] if chrom else ''), []).append(float(r[spec['value']]))
    return {k: sum(v) / len(v) for k, v in by.items()}


def consistency(c, m, spec, items, root, render, reference):
    """[{label, condition, genome, same, opposite, flat, opposite_chroms, p, reading}] of one per_chromosome spec."""
    per = _means(c, m, spec, items, root, render, spec.get('chrom', 'chrom'))
    genome = _means(c, m, spec['genome'], items, root, render)
    if not per or genome is None:
        return []
    out = []
    keys = sorted({(label, cond) for label, cond, _ in per if cond != reference})
    for label, cond in keys:
        g_ref, g = genome.get((label, reference, '')), genome.get((label, cond, ''))
        g_change = _change(spec['change'], g_ref, g) if g_ref is not None and g is not None else None
        chroms = sorted({ch for la, co, ch in per if la == label and co == cond})
        changes = {}
        for ch in chroms:
            ref = per.get((label, reference, ch))
            changes[ch] = None if ref is None else _change(spec['change'], ref, per[(label, cond, ch)])
        signed = {ch: d for ch, d in changes.items() if d}
        if not g_change:
            up = [ch for ch, d in signed.items() if d > 0]
            out.append(dict(label=label, condition=cond, genome=g_change, g_ref=g_ref, g=g, up=len(up),
                            down=len(signed) - len(up), flat=len(changes) - len(signed), reading='no_genome_change'))
            continue
        same = [ch for ch, d in signed.items() if (d > 0) == (g_change > 0)]
        other = [ch for ch in signed if ch not in same]
        n = len(signed)
        p = sign_test(len(same), n)
        reading = ('too_few' if n < MIN_CHROMS else
                   'consistent' if p < 0.05 and len(same) > len(other) else 'not_consistent')
        out.append(dict(label=label, condition=cond, genome=g_change, g_ref=g_ref, g=g, same=len(same),
                        opposite=len(other), opposite_chroms=other, flat=len(changes) - n, p=p, reading=reading))
    return out


def _consistency_line(c, spec, row, reference):
    words = spec.get('words') or {'up': 'up', 'down': 'down'}
    who = ' '.join(x for x in (row['condition'], row['label']) if x)
    flat = f"; {row['flat']} with no change or no value" if row['flat'] else ''
    if row['reading'] == 'no_genome_change':
        return (f"- {who}: genome-wide no change against {reference}; chromosomes {words['up']} {row['up']}, "
                f"{words['down']} {row['down']}{flat}")
    way = words['up'] if row['genome'] > 0 else words['down']
    named = (f" ({', '.join(row['opposite_chroms'])})" if 0 < len(row['opposite_chroms']) <= 5 else '')
    said = {'consistent': 'consistent across chromosomes',
            'not_consistent': 'not consistent: the chromosomes split, so the genome-wide change is not a broad one',
            'too_few': f'too few chromosomes to read (a sign test needs at least {MIN_CHROMS} with a direction)'}[row['reading']]
    return (f"- {who}: genome-wide {way} against {reference} ({c.num(str(row['g_ref']))} -> {c.num(str(row['g']))}); "
            f"{row['same']} chromosomes the same way, {row['opposite']} the other way{named}{flat}; "
            f"sign test p = {c.num(str(row['p']))}: {said}")


def changed_keys(c, rows, branch):
    """{(condition, analysis label)} the measure's verdict judges a change (beyond replicate variation, clear or
    marginal; beyond split-half noise too, weak evidence) on the branch the card reads: the first screen keeps the per-chromosome lines of these only. Within
    replicate variation the chromosomes split anyway, so there they would only invite a misreading."""
    return {(r['condition'], c.ident(r)) for r in c._combined(rows, branch) if r.get('verdict') in c.BEYONDS}


def chrom_consistency_lines(c, m, items, root, render, params, changed=None):
    """(full lines, first-screen lines) of a measure's per_chromosome readings; nothing when the measure has none, the
    run has no reference condition or the tables were not delivered. changed (changed_keys): the first screen keeps
    only the lines of a condition and range the verdict judges a change; None keeps every line (no verdict to read)."""
    reference = c._reference(params)
    if not m.get('per_chromosome') or reference is None:
        return [], []
    full, brief = [], []
    for spec in m['per_chromosome']:
        rows = consistency(c, m, spec, items, root, render, reference)
        if not rows:
            continue
        head = (f"Per chromosome, {spec['name']} ({spec['table']}; reading measures/per_chromosome.yaml, "
                "a corroboration, not a replicate verdict):")
        lines = [_consistency_line(c, spec, r, reference) for r in rows]
        full += [head] + lines
        kept = [(ln, r) for ln, r in zip(lines, rows) if changed is None or (r['condition'], r['label']) in changed]
        if not kept:
            continue
        top = head if changed is None or len(kept) == len(rows) else (
            head[:-2] + f"; first screen: only where the verdict is a change, {len(kept)} of {len(rows)} lines, "
            "the rest on the full card):")
        if len(kept) <= BRIEF_LINES:
            brief += [top] + [ln for ln, _ in kept]
        else:
            counts = {}
            for _, r in kept:
                counts[r['reading']] = counts.get(r['reading'], 0) + 1
            names = {'consistent': 'consistent', 'not_consistent': 'not consistent', 'too_few': 'too few chromosomes',
                     'no_genome_change': 'no genome-wide change'}
            each = 'condition x ' + ('distance' if any(r['label'] for _, r in kept) else 'row') if len(
                {r['condition'] for _, r in kept}) < len(kept) else 'condition'
            brief.append(top[:-1] + f": {len(kept)} lines (one per {each}): "
                         + ', '.join(f"{names[k]} {v}" for k, v in counts.items()) + ' (each line on the full card)')
            brief += [ln for ln, r in kept if r['reading'] == 'not_consistent'][:BRIEF_LINES]
    return full, brief
