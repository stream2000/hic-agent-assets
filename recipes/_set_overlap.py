"""Coordinate membership in a named background, before any subtraction or anchor padding."""
import pandas as pd

from _hic import name_map


def membership(sets, backgrounds, *, loops=False):
    """Count each input row once, however many background rows it intersects. Exact keys follow the set tests.
    A BEDPE overlap requires both anchors to hit the same background loop, in either orientation."""
    if not backgrounds:
        return []
    import bioframe

    coords = ['chrom', 'start', 'end']
    ends = [[c + suffix for c in coords] for suffix in ('1', '2')] if loops else [coords]
    keys = [c for end in ends for c in end]

    def intervals(frame, cols):
        return frame[cols].set_axis(coords, axis=1).reset_index(drop=True)

    lines = []
    for other in backgrounds:
        background = sets[other]
        exact = pd.MultiIndex.from_frame(background[keys])
        for name, frame in sets.items():
            if name == other:
                continue
            shared = pd.MultiIndex.from_frame(frame[keys]).isin(exact).sum()
            hits = set()
            for i, end in enumerate(ends):
                a, b = intervals(frame, ends[0]), intervals(background, end)
                a['chrom'] = a.chrom.map(name_map(a.chrom.unique(), b.chrom.unique()))
                a = a.dropna()
                if a.empty or b.empty:
                    continue
                pairs = bioframe.overlap(a, b, how='inner', return_index=True, return_input=False)
                if loops and len(pairs):
                    x, y = intervals(frame, ends[1]), intervals(background, ends[1 - i])
                    x['chrom'] = x.chrom.map(name_map(x.chrom.unique(), y.chrom.unique()))
                    x = x.iloc[pairs['index']].reset_index(drop=True)
                    y = y.iloc[pairs['index_']].reset_index(drop=True)
                    pairs = pairs[(x.chrom == y.chrom) & (x.start < y.end) & (x.end > y.start)]
                hits.update(pairs['index'])
            rule = 'both anchors of one loop' if loops else 'intervals'
            lines.append(f'{name} against {other}: exact coordinates {shared}/{len(frame)}, '
                         f'overlap of at least 1 bp {len(hits)}/{len(frame)} ({rule}, including exact matches)')
    return lines
