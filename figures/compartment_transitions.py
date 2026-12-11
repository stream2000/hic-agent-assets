"""Figure compartment_transitions: the class transition table of compartment_quartile_classes with reference= (the
authors' CompartmentSwitching figure, barplot_compartmentswitching.ipynb, Nakato et al. 2023): one panel a reference
class, one stacked bar a map (the reference condition's maps first, then each condition's), each bar the share of that
reference class's bins in each class of the map (transitions.tsv, level class, share_of_reference_class)."""
from _figure import number

CLASSES = ['StrongA', 'WeakA', 'WeakB', 'StrongB']
NAMES = {'StrongA': 'Strong A', 'WeakA': 'Weak A', 'WeakB': 'Weak B', 'StrongB': 'Strong B'}
# the classes are ordered from A to B: two reds and two blues of one diverging scale (RdBu, as the saddle figure)
COLOURS = {'StrongA': '#b2182b', 'WeakA': '#ef8a62', 'WeakB': '#67a9cf', 'StrongB': '#2166ac'}


def ordered(jobs, given):
    """The jobs grouped by condition, the reference first (`given`, else the reference of the query that ran them,
    else the first in call order)."""
    names = list(dict.fromkeys(job.condition or job.label for job in jobs))
    reference = given or next((j.query.get('reference') for j in jobs if (j.query or {}).get('reference')), None)
    names = ([reference] if reference in names else []) + [n for n in names if n != reference]
    return [j for n in names for j in jobs if (j.condition or j.label) == n], names


def draw(jobs, params, plt, read):
    use, names = ordered(jobs[:params['max_samples']], params['reference'])
    left_out = len(jobs) - len(use)
    share = {}
    for job in use:
        for row in read(job, 'transitions.tsv'):
            if row.get('level') == 'class':
                share[job.label, row['reference_class'], row['class']] = number(row.get('share_of_reference_class'))
    same = {job.label: number((read(job, 'summary.tsv') or [{}])[0].get('same_class_share')) for job in use}
    labels = [f'{job.condition or ""}: {job.label}' if job.condition and job.condition != job.label else job.label
              for job in use]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 1.2 + 0.32 * len(use)), sharey=True, layout='constrained')
    for axis, ref_class in zip(axes, CLASSES):
        start = [0.0] * len(use)
        for cls in CLASSES:
            widths = [share.get((job.label, ref_class, cls)) or 0.0 for job in use]
            axis.barh(range(len(use)), widths, left=start, height=0.72, color=COLOURS[cls], edgecolor='white',
                      linewidth=1.0, label=NAMES[cls])
            start = [a + b for a, b in zip(start, widths)]
        axis.set_title(f'{NAMES[ref_class]} of the reference', fontsize=8)
        axis.set_xlim(0, 1)
        axis.set_xticks([0, 0.5, 1])
        axis.set_xticklabels(['0', '50%', '100%'], fontsize=6)
        axis.tick_params(axis='y', length=0)
        for side in ('top', 'right'):
            axis.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(use)))
    axes[0].set_yticklabels([f'{name}  (same class {same[j.label]:.0%})' if same.get(j.label) is not None else name
                             for name, j in zip(labels, use)], fontsize=6)
    axes[0].invert_yaxis()
    fig.supxlabel("share of the reference class's bins, by the map's class (quartiles of each track's own E1)",
                  fontsize=7)
    axes[-1].legend(title="the map's class", loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=7,
                    title_fontsize=7, frameon=False)
    return fig, left_out
