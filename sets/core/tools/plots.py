"""Plot steps of a thin template, from the measure registry's `plots:` (library/PLOTS.md). render.py calls these;
the logic lives here so render.py only gains two calls.

A measure's `plots:` lists its default figures, each {operator, output?, inputs?, depth?, params?, name?}:
- operator: a plotting verb (operators/plots.yaml);
- output: the output of the measure's fragment the verb reads (into the verb's one slot, SLOTS); default the
  output its verdict reads (the verdict's `output`, else the measure's own `output`);
- inputs: instead of output, {verb slot: fragment output} for a verb that reads several tables;
- depth: false reads the full-depth output only (a picture where a drawn copy of each sample would repeat it);
- params: the verb's parameters; `$name` reads the template's parameter;
- name: the step-name suffix of a second or later figure (default the verb without plot_), where the verb alone
  would read as part of the measure's name (decay_slope's P(s) curve: plot_decay_slope_ps_curve);
- says: what the figure shows in words (e.g. whose E1 groups a saddle's bins), put in its delivers note and beside
  it on the card's Figures line.
plot_pairs takes its parameters from the measure's verdict (the pair_contrast keys, or for a combined verdict
its `to_treated` keys against the treated condition), so its titles carry the verdict's words and margins, the
measure's title, and on the y axis the measure's `pair_value` (what one pair's number is, in words).

Each figure is one step `plot_<measure>` (the second and later figures of a measure: `plot_<measure>_<name or verb>`),
switched by `plots` (off by default: a figure is drawn when the caller asks) and by the measure's own switch.
Nothing reads a figure, so the other steps, their jobs and reuse keys are the same with plots on or off."""

SLOTS = {'plot_pairs': 'pairs', 'plot_table': 'tables', 'plot_apa': 'cells', 'plot_saddle': 'cells',
         'plot_decay': 'curves', 'plot_decay_ratio': 'ratios', 'plot_decay_slope_curve': 'slopes', 'plot_compartment_genome': 'tracks', 'plot_virtual4c': 'profiles',
         'plot_gene_fraction': 'fractions', 'plot_motif_orientation': 'summary'}
COLUMNS = {'plot_pairs': ['pair_class', 'sample_a', 'sample_b', 'value'],
           'plot_apa': ['sample', 'offset_x', 'offset_y', 'value_mean'],
           'plot_saddle': ['sample', 'group_i', 'group_j', 'log2_obs_over_exp'],
           'plot_decay': ['sample', 'condition', 'distance_bp', 'probability'],
           'plot_decay_ratio': ['condition', 'sample', 'distance_bp', 'log2_ratio'],
           'plot_decay_slope_curve': ['sample', 'condition', 'distance_bp', 'slope'],
           'plot_compartment_genome': ['sample', 'chrom', 'start', 'end', 'E1'],
           'plot_virtual4c': ['sample', 'condition', 'chrom', 'start', 'end', 'contact'],
           'plot_boundary_classes': ['feature_id', 'sample_a', 'sample_b', 'delta', 'class'],
           'plot_direction_tracks': ['track', 'chrom', 'start', 'end', 'sample_a', 'sample_b', 'sample', 'delta', 'value'],
           'plot_gene_fraction': ['condition', 'boundary_class', 'flank_bp', 'observed', 'random_q05', 'random_q95'],
           'plot_motif_orientation': ['loop_set', 'n_oriented', 'n_convergent', 'frac_convergent', 'random_mean',
                                      'random_high']}
KINDS = {'plot_pairs': 'per-pair plot (one point per pair of samples, verdict and margin in the title)', 'plot_table': 'plot',
         'plot_apa': 'APA plot', 'plot_saddle': 'saddle plot', 'plot_decay': 'P(s) curve plot', 'plot_decay_ratio': 'P(s) ratio to control plot', 'plot_decay_slope_curve': 'local slope curve plot',
         'plot_compartment_genome': 'genome-wide E1 plot', 'plot_virtual4c': 'virtual 4C plot',
         'plot_boundary_classes': 'per-boundary change heatmap and class fraction plot',
         'plot_direction_tracks': 'track plot along the chromosome (with differential segments)',
         'plot_gene_fraction': 'fraction-by-distance plot (with random quantile band)',
         'plot_motif_orientation': 'orientation class bar plot (with random baseline)'}
VERDICT_KEYS = ('value', 'direction', 'directional', 'within', 'orientation', 'filter')


def figures(entry, m):
    """[(step id, plot entry)] of a named measure."""
    out = []
    for k, p in enumerate(m.get('plots') or []):
        sid = f"plot_{m['measure']}" + (f"_{p.get('name') or p['operator'].removeprefix('plot_')}" if k else '')
        out.append((sid, p))
    return out


def _verdict_params(m):
    """The pair_contrast keys the figure redraws, its result key, and the parameter naming its reference condition
    (a combined verdict's to_treated half compares against its own baseline condition, as render.py's contrast step)."""
    v = m['verdict']
    if isinstance(v.get('to_treated'), dict):   # a combined verdict (render.combined)
        return v['to_treated'], v['result_key'], v['to_treated']['reference']
    return v, v['result_key'], 'reference_condition'


def steps(query, measures, refs):
    """The plot steps of the named measures. refs(fragment, output, depth) -> the references of that output at full
    depth and (depth true, when the template has a depth block) in it."""
    out = []
    for e in query['measures']:
        m = measures[e['measure']]
        for sid, p in figures(e, m):
            params = dict(p.get('params') or {})
            output = p.get('output')
            if p['operator'] == 'plot_pairs':
                v, key, reference = _verdict_params(m)
                params.update({k: v[k] for k in VERDICT_KEYS if k in v}, reference_condition=f'${reference}',
                              result_key=key, title=m['title'], value_label=m['pair_value'])
                output = output or v.get('output', m['output'])
            when = ['$plots'] + [f'${w}' for w in str(e.get('when') or '').split(',') if w]
            if p.get('when'):
                name, _, member = p['when'].partition(' has ')
                when.append({'contains': ['$' + name, member]})
            slots = p.get('inputs') or {SLOTS[p['operator']]: output or m['output']}
            out.append({'id': sid, 'operator': p['operator'], 'when': when if len(when) > 1 else when[0],
                        'in': {slot: refs(m['fragment'], o, p.get('depth', True)) for slot, o in slots.items()},
                        'params': dict(params, name=sid)})
    return out


def delivers(entry, m):
    """Delivers items of a named measure's figures: the table drawn (plots/<step>.tsv), the image beside it."""
    items = []
    for sid, p in figures(entry, m):
        columns = COLUMNS.get(p['operator']) or [p['params']['x'], p['params']['y']]
        when = ','.join([w for w in (entry.get('when'),) if w] + ['plots'] + ([p['when']] if p.get('when') else []))
        items.append({'quantity': f"{m['title']}: {KINDS[p['operator']]}", 'table': f'plots/{sid}.tsv',
                      'columns': columns,
                      'note': (f"{p['says'][0].upper()}{p['says'][1:]}. " if p.get('says') else '') + f'The image is {sid}.png in the same directory (add pdf to {sid}.formats in params for a pdf as well); the table holds every number drawn. Drawn only with plots: [enabled].',
                      'when': when, 'measure': m['measure']})
    return items
