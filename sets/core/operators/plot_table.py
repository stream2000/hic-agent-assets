"""Plotting verb: any delivered table as bars, lines or points.

Reads one or more tables of the same kind (they are stacked), keeps the rows `filter` names, and draws `y` against
`x`, one colour per value of `hue`, one panel per combination of the `facet` columns. Bars of one x side by side
per hue; lines join the x values in the table's order (e.g. the steps of a condition order). The data table is
the rows drawn with the columns used."""
import pandas as pd

from ._common import read_table
from ._filters import same_value
from ._limits import nothing_to_draw
from ._plotting import COLOURS, figure, labelled, plt



def run(ctx, inputs, params):
    table = pd.concat([read_table(obj.path)[0] for obj in inputs['tables']], ignore_index=True)
    for column, wanted in (params['filter'] or {}).items():
        table = table.loc[same_value(table[column], wanted)]
    x, y, hue, facet = params['x'], params['y'], params['hue'] or None, list(params['facet'] or [])
    facet = [f for f in facet if f in table and table[f].nunique(dropna=False) > 1]
    if table.empty or y not in table or not pd.to_numeric(table[y], errors='coerce').notna().any():
        raise nothing_to_draw(params['title'] or params['name'],
                              f'0 rows with a value of {y}' + (' after the filter' if params['filter'] else ''))
    used = list(dict.fromkeys(facet + [c for c in (hue, x) if c] + [y]))
    data = table[used].copy()
    data[y] = pd.to_numeric(data[y], errors='coerce')
    parts = list(data.groupby(facet, sort=False, dropna=False)) if facet else [((), data)]
    cols = min(len(parts), 3)
    rows = -(-len(parts) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 3.8 * rows), squeeze=False)
    for ax, (key, part) in zip(axes.ravel(), parts):
        key = key if isinstance(key, tuple) else (key,)
        levels = list(dict.fromkeys(part[hue].astype(str))) if hue else ['']
        xs = list(dict.fromkeys(part[x].astype(str)))
        width = 0.8 / len(levels)
        for i, level in enumerate(levels):
            sub = part if not hue else part.loc[part[hue].astype(str) == level]
            pos = [xs.index(v) for v in sub[x].astype(str)]
            colour = COLOURS[i % len(COLOURS)]
            if params['kind'] == 'bar':
                ax.bar([p - 0.4 + width * (i + 0.5) for p in pos], sub[y], width=width, color=colour, label=level or None)
            elif params['kind'] == 'line':
                ax.plot(pos, sub[y], marker='o', color=colour, label=level or None)
            else:
                ax.scatter(pos, sub[y], color=colour, label=level or None)
        ax.set_xticks(range(len(xs)), xs, rotation=30, ha='right')
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_title(labelled(zip(facet, key)), fontsize=9)
        if hue:
            ax.legend(title=hue, fontsize=7, title_fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0))  # outside: bars fill the panel
    for ax in axes.ravel()[len(parts):]:
        ax.axis('off')
    if params['title']:
        fig.suptitle(params['title'], fontsize=10)
    fig.tight_layout()
    return figure(ctx, params['name'], fig, data, params['formats'], facts={'plot': 'table', 'x': x, 'y': y},
                  stats={'n_panels': len(parts), 'n_points': int(data[y].notna().sum())})
