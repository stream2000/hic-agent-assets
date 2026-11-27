"""Plotting verb: a measure's replicate-to-replicate picture, the figure behind its verdict card.

Reads the pair tables the verdict reads (the same inputs, filter and parameters as pair_contrast) and draws one
panel per analysis (the identity columns pair_contrast groups by: branch, analysis, window_bp, tolerance_bp,
flank_bp, low_bp, high_bp). In a panel each pair of samples is one point, placed in its class: within one
condition (each condition), or across two conditions (reference first; a directional table keeps its a -> b
order). The depth branch shows every seed's points, marked by seed. For each compared condition the panel title
gives the verdict and margin from pair_contrast.judge (the function the verdict step runs, so the words and
numbers are the card's); over that condition's own columns a dashed line marks the within-condition bound (max for a distance, min for a
similarity) and a solid line the across bound (min / max) when the panel has at most one seed. Each compared
condition has its own colour (the reference's colour is the first, as in the other figures, so the compared ones
take the next), both its lines in it, and a column several conditions use is split between them. The y axis says
the measure's pair value in words (the registry's pair_value)."""
import numpy as np
import pandas as pd

from ._common import read_table
from ._filters import same_value
from ._limits import nothing_to_draw
from matplotlib.lines import Line2D

from ._plotting import COLOURS, caption, figure, plt, show, wrap
from .pair_contrast import GROUPS, judge

WORDS = {'beyond_replicate_variation': 'beyond replicate variation', 'within_replicate_variation': 'within replicate variation',
         'beyond_split_half_noise': 'beyond split-half noise only', 'within_split_half_noise': 'within split-half noise',
         'uncertain': 'seeds disagree', 'margin_sign_varies_over_seeds': 'margin sign varies over seeds', 'not_evaluable': 'not evaluable'}
BRANCH = {'main': 'full depth', 'depth': 'same depth (every sample downsampled to one depth)'}
SPAN = {'window_bp': 'window', 'tolerance_bp': 'tolerance', 'flank_bp': 'flank'}
CAPTION = {
    'distance': ('Each point is the difference of one sample pair; larger means less alike. Each compared condition has one colour (see the legend); its solid and dashed lines share that colour and are drawn over the columns it uses; '
                 'when several conditions share a column, each takes a segment of it. Solid line: the smallest difference among the pairs across conditions; dashed line: the largest difference among the pairs within a condition. '
                 'Solid above dashed means beyond replicate variation; margin = solid − dashed. '),
    'similarity': ('Each point is the similarity of one sample pair; larger means more alike. Each compared condition has one colour (see the legend); its solid and dashed lines share that colour and are drawn over the columns it uses; '
                   'when several conditions share a column, each takes a segment of it. Solid line: the largest similarity among the pairs across conditions; dashed line: the smallest similarity among the pairs within a condition. '
                   'Solid below dashed means beyond replicate variation; margin = dashed − solid. '),
}


def kb(value):
    return f'{float(value) / 1000:g} kb'


def panel_label(groups, key):
    """The analysis a panel shows, in words: full depth · window 200 kb · distance 0.1–1 Mb."""
    words = []
    values = dict(zip(groups, key))
    for g, v in values.items():
        if not show(v):
            continue
        if g == 'branch':
            words.append(BRANCH.get(v, v))
        elif g in SPAN:
            words.append(f'{SPAN[g]} {kb(v)}')
        elif g == 'low_bp':
            words.append(f"distance {kb(v)}–{kb(values.get('high_bp'))}")
        elif g == 'analysis':
            words.append(str(v))
    return ' · '.join(words)


def shown(c):
    """A pair class as the axis says it."""
    return c.replace(' -> ', ' → ')


def classes(table, reference, directional):
    a = table['condition_a'] if 'condition_a' in table else table['condition']
    b = table['condition_b'] if 'condition_b' in table else table['condition']
    out = []
    for x, y in zip(a.astype(str), b.astype(str)):
        if x == y:
            out.append(f'within {x}')
        elif directional:
            out.append(f'{x} -> {y}')
        else:
            first, second = (x, y) if x == reference else (y, x) if y == reference else sorted((x, y))
            out.append(f'{first} vs {second}')
    return out


def run(ctx, inputs, params):
    table = pd.concat([read_table(obj.path)[0] for obj in inputs['pairs']], ignore_index=True)
    for column, wanted in (params['filter'] or {}).items():
        table = table.loc[same_value(table[column], wanted)]
    reference = params['reference_condition']
    if table.empty:
        raise nothing_to_draw(params['title'] or params['result_key'] or params['name'],
                              '0 sample pairs' + (' after the filter' if params['filter'] else ''))
    table = table.assign(pair_class=classes(table, reference, params['directional']),
                         value=pd.to_numeric(table[params['value']], errors='coerce'))
    groups = [c for c in GROUPS if c in table]
    parts = list(table.groupby(groups, sort=False, dropna=False)) if groups else [((), table)]
    n = len(parts)
    cols = min(n, 2)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7.5 * cols, 4.2 * rows), squeeze=False)
    kept, verdicts = [], []
    for ax, (key, part) in zip(axes.ravel(), parts):
        key = key if isinstance(key, tuple) else (key,)
        label = panel_label(groups, key)
        order = sorted(dict.fromkeys(part.pair_class), key=lambda c: (not c.startswith('within'),
                                                                    c != f'within {reference}', c))
        x = {c: i for i, c in enumerate(order)}
        seeds = list(dict.fromkeys(part['depth_seed'].dropna())) if 'depth_seed' in part else []
        markers = 'osD^v<>'
        for k, seed in enumerate(seeds or [None]):
            sub = part if seed is None else part.loc[part.depth_seed == seed]
            jitter = (k - (len(seeds) - 1) / 2) * 0.08 if seeds else 0
            ax.scatter([x[c] + jitter for c in sub.pair_class], sub.value, marker=markers[k % len(markers)],
                       s=36, color='#333333', facecolors='none' if k else '#333333',
                       label=f'seed {show(seed)}' if seed is not None else None)
        rows_ = judge(part, params)
        final = [r for r in rows_ if 'n_seeds' in r] or rows_
        lines = []
        compared = list(dict.fromkeys(r['condition'] for r in final))
        colour = {c: COLOURS[(i + 1) % len(COLOURS)] for i, c in enumerate(compared)}
        users = {}   # column -> the conditions whose lines it carries, in order
        for r in final:
            for c in order:
                if c in (f"within {r['condition']}", f'within {reference}') or (
                        r['condition'] in c and reference in c and not c.startswith('within')):
                    users.setdefault(x[c], []).append(r['condition'])
        for r in final:
            lines.append(f"{r['condition']}: {WORDS.get(r['verdict'], r['verdict'])}, margin {r['margin']:.3g}"
                         + (f"–{r['margin_max']:.3g} ({r['n_seeds']} seeds)" if r.get('n_seeds') else ''))
            verdicts.append(f"{label + ' ' if label else ''}{r['condition']}: {r['verdict']}")
            if len(seeds) > 1:
                continue
            # the bounds over this condition's own columns only: within it, within the reference, and across the two
            mine = [p for p, conds in users.items() if r['condition'] in conds]
            distance = params['direction'] == 'distance'
            pooled = [r['within_reference_max' if distance else 'within_reference_min']]
            if params['within'] == 'both':
                pooled.append(r['within_condition_max' if distance else 'within_condition_min'])
            bound = np.nanmax(pooled) if distance else np.nanmin(pooled)
            across = r['across_min' if distance else 'across_max']
            for p in mine:
                share = users[p]
                lo = p - 0.4 + 0.8 * share.index(r['condition']) / len(share)
                hi = lo + 0.8 / len(share)
                ax.hlines([bound], lo, hi, colors=colour[r['condition']], linestyles='dashed', linewidth=1.2)
                ax.hlines([across], lo, hi, colors=colour[r['condition']], linewidth=1.2)
        ax.set_xticks(range(len(order)), [shown(c) for c in order], rotation=30, ha='right')
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_ylabel(wrap(params['value_label'] or params['value'], 2.2, size=8), fontsize=8)
        ax.set_title((label + '\n' if label else '') + '\n'.join(lines), fontsize=9)
        if len(seeds) > 1:
            ax.legend(fontsize=7, loc='best')
        else:
            ax.legend(handles=[Line2D([], [], color=colour[c], label=c) for c in compared], fontsize=7, loc='upper left',
                      bbox_to_anchor=(1.0, 1.0), title='compared condition', title_fontsize=7)
        kept.append(part.assign(**{g: k for g, k in zip(groups, key)}))
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    fig.suptitle(f"{params['title'] or params['result_key'] or params['value']}: pairwise comparison between replicates and between conditions",
                 fontsize=11)
    caption(fig, CAPTION[params['direction']] + ('A panel with several seeds draws no lines; its title gives the margin range. '
                                                 if any(len(p['depth_seed'].dropna().unique()) > 1 for _, p in parts
                                                        if 'depth_seed' in p) else ''))
    fig.tight_layout()
    columns = [c for c in groups + ['depth_seed', 'pair_class', 'sample_a', 'condition_a', 'sample_b', 'condition_b',
                                    'sample', 'condition', 'value'] if c in table]
    data = pd.concat(kept, ignore_index=True)[list(dict.fromkeys(columns))] if kept else pd.DataFrame(columns=columns)
    return figure(ctx, params['name'], fig, data, params['formats'],
                  facts={'plot': 'pairs', 'measure': params['result_key'], 'value': params['value']},
                  stats={'n_panels': n, 'n_points': int(data.value.notna().sum()),
                         'verdicts': verdicts})
