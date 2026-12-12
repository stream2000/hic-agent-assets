"""Figure boundary_profile: the mean log2 insulation of each condition's maps around the reference condition's
boundaries (reference_boundaries, its pooled map's calls), the replicates' range as a band, and beside it each map's
boundary count at the shared cutoff (boundary_count_change), a bar a condition with a dot a map. Each map is read once:
its first run in the call (boundary_comparison runs the full-depth one first)."""
import math
from pathlib import Path

from _figure import condition_colours, number


def first_runs(spec, maps=None):
    """{sample: (condition, job)}: the first job of each map among a track measure's jobs."""
    found = {}
    for job in (spec or {}).get('jobs') or []:
        # A count's layer is implicit in the track it read. Compare job folder names so that
        # this also works after a session has moved.
        if maps is not None and (source := job.inputs.get('track')):
            if job.label not in maps or Path(source).parent.parent.name != maps[job.label][1].out.parent.name:
                continue
        if (job.out / spec['file']).is_file():
            found.setdefault(job.label, (job.condition or job.label, job))
    return found


def profile(rows, boundaries, k):
    """The mean over the boundaries of the track at each offset -k..k bins (blank bins left out)."""
    by_chrom = {}
    for r in rows:
        v = number(r.get('log2_insulation_score'))
        by_chrom.setdefault(r['chrom'], {})[int(r['start'])] = v
    size = None
    for chrom in by_chrom.values():
        starts = sorted(chrom)
        if len(starts) > 1:
            size = starts[1] - starts[0]
            break
    sums, counts = [0.0] * (2 * k + 1), [0] * (2 * k + 1)
    for chrom, start in boundaries:
        values = by_chrom.get(chrom) or {}
        for i in range(-k, k + 1):
            v = values.get(start + i * (size or 0))
            if v is not None and math.isfinite(v):
                sums[i + k] += v
                counts[i + k] += 1
    return [s / c if c else math.nan for s, c in zip(sums, counts)], size


def draw(jobs, params, plt, read, tracks):
    import numpy as np
    k = params['flank_bins']
    rows = read(jobs[0], 'boundaries.tsv')
    boundaries = [(r['chrom'], int(r['start'])) for r in rows
                  if not params['evaluable_only'] or str(r.get('evaluable', '1')).lower() in ('1', 'true')]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), width_ratios=[3, 2], layout='constrained')
    maps = first_runs(tracks.get('insulation_track'))
    counts = first_runs(tracks.get('boundary_count_change'), maps)
    conditions = list(dict.fromkeys([c for c, _ in maps.values()] + [c for c, _ in counts.values()]))
    colours = condition_colours(plt, conditions)
    size = jobs[0].params.get('resolution')
    for condition in conditions:
        curves = []
        for sample, (c, job) in maps.items():
            if c == condition:
                curve, step = profile(read(job, 'track.tsv'), boundaries, k)
                if size and step and step != size:
                    raise ValueError(f'{sample}: {step} bp insulation bins do not match the {size} bp boundary layer')
                size = size or step
                curves.append(curve)
        if curves:
            stack = np.array(curves, dtype=float)
            x = np.arange(-k, k + 1)
            left.plot(x, np.nanmean(stack, axis=0), color=colours[condition], lw=1.4,
                      label=f'{condition} ({len(curves)} map{"s" if len(curves) > 1 else ""})')
            if len(curves) > 1:
                left.fill_between(x, np.nanmin(stack, axis=0), np.nanmax(stack, axis=0), color=colours[condition],
                                  alpha=0.2, lw=0)
    if maps:
        left.axvline(0, color='0.6', lw=0.5, ls=':')
        left.legend(fontsize=7, frameon=False)
    else:
        left.text(0.5, 0.5, 'no insulation track in the call', transform=left.transAxes, ha='center',
                  fontsize=7, color='0.35')
    left.set_xlabel(f'bins from the boundary ({size // 1000:g} kb bins)' if size else 'bins from the boundary', fontsize=7)
    left.set_ylabel('mean log2 insulation', fontsize=7)
    left.set_title(f'{len(boundaries)} reference boundaries', fontsize=8, loc='left')
    for x, condition in enumerate(conditions):
        values = [number(read(job, 'counts.tsv')[0].get('n_boundaries_shared_cutoff')) if read(job, 'counts.tsv')
                  else None for c, job in counts.values() if c == condition]
        values = [v for v in values if v is not None]
        if values:
            right.bar(x, sum(values) / len(values), 0.6, color=colours[condition], alpha=0.45)
            right.plot([x] * len(values), values, 'o', ms=4, color=colours[condition])
    right.set_xticks(range(len(conditions)))
    right.set_xticklabels(conditions, rotation=30, ha='right', fontsize=7)
    right.set_ylabel('boundaries at the shared cutoff', fontsize=7)
    if not counts:
        right.text(0.5, 0.5, 'no boundary count in the call', transform=right.transAxes, ha='center',
                   fontsize=7, color='0.35')
    for axis in (left, right):
        axis.tick_params(labelsize=6)
        for side in ('top', 'right'):
            axis.spines[side].set_visible(False)
    return fig, 0
