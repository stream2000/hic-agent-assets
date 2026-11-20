"""Write the parts of the layered set that follow from the measure registry and the parameter vocabulary.

    python assets/tools/render.py           # rewrite the generated parts in place
    python assets/tools/render.py --check   # exit 1 and list what differs or breaks the rules (operator-sources, notes-verbs below)

What it writes (nothing else in a file is touched):
- each question template with a `measures:` list: the trailing block after the GENERATED marker.
  First the wiring (wiring(), below): `parameters` (template_parameters()), `inputs`, `steps`, `outputs`. Then
  `delivers:` + `limits:`. delivers = every registry item of every named measure, tagged with the measure's name and
  the template's switch (`when`); limits = the template's own `template_limits` (only what is about this
  question alone) + each measure's, qualifier's and template parameter's (vocabulary `limits`) limits (a limit tied to a parameter value says so in front).
- the basis text of every parameter in the files the vocabulary's `applies_to` lists: it starts with the
  concept's `means` (a fragment may add its own words after it, behind "; ").
A question may name a comparison from comparisons/. Its recipe defines the ruler, statistic and readings.
What it checks besides: every such parameter is a vocabulary concept (or label); each pair_contrast step's
params agree with the verdict of the measure whose result_key it carries; no template names a measure the
registry marks `status: not_implemented` (its `missing` list says what is lacking)."""
import json
import re
import sys
from pathlib import Path

import yaml

SET = Path(__file__).resolve().parents[1]
MARK = '# ---- generated below by tools/render.py from measures/ and vocabulary/; not written by hand ----\n'
VERDICT_KEYS = ('value', 'direction', 'directional', 'within', 'orientation', 'filter')
def comparison(name=None):
    """Resolve the registered comparison, including the settings it inherits."""
    name = name or 'ordered_series'
    path = SET / 'comparisons' / f'{name}.yaml'
    if path.parent != SET / 'comparisons' or not path.is_file():
        raise ValueError(f'unknown comparison: {name}')
    spec = load(path)
    base = spec.pop('extends', None)
    return {**(comparison(base) if base else {}), **spec}


def combined(v):
    """A verdict that combines the measure's verdict against the reference (`to_reference`, another measure's
    pair_contrast) with a pair_contrast against a second baseline (`to_treated`) through the operator `by`, which
    writes `<by>/status.tsv`; its class words are the glossary entry `verdict.<by>` (`classes`)."""
    return isinstance(v, dict) and isinstance(v.get('to_treated'), dict)


def judged(v):
    """A verdict read against replicate variation: pair_contrast, or a combined verdict over pair_contrasts."""
    return isinstance(v, dict) and (v.get('by') == 'pair_contrast' or combined(v))


def combined_verdicts():
    """{operator: glossary entry} of the combined verdicts (combined()) the library registers: the glossary entries
    verdict.<operator> with `classes`. Their words for the cards (`classes`, `legend`, `short_legend`) and for the
    listing (`reads`, `filter`, `judged`, `switch_words`); the one reader of them (cards.py and listing.py)."""
    out = {}
    for path in sorted((SET / 'glossary').glob('verdict.*.yaml')):
        entry = load(path) or {}
        if entry.get('classes'):
            out[path.stem.removeprefix('verdict.')] = entry
    return out


def comparison_course(design, measure, ref, sid, when, params):
    course = design['course']
    values = {**params, 'analysis': measure['verdict']['result_key'],
              'quantity': measure.get('sample_quantity') or measure['title'], 'unit': measure.get('sample_unit', '')}
    knobs = {k: values.get(v[1:], v) for k, v in course['params'].items()}
    return dict(id=sid, operator=course['operator'], **{'in': {'pairs': ref}}, when=when, params=knobs)


def comparison_combiner(spec, reads, when, params):
    knobs = {k: params.get(v[1:], v) if v.startswith('$') else v for k, v in spec['params'].items()}
    return dict(id=spec['id'], operator=spec['operator'], when=when, **{'in': {spec['input']: reads}}, params=knobs)


def comparison_steps(name, bindings, params):
    """An authored comparison block. Its inputs are the registered measures' typed pair-value ports."""
    design, measures = comparison(name), registry()
    values = {**{p: None for p in (design.get('combine') or {}).get('parameters') or []}, **params}
    when = [values.get('condition_order', '$condition_order')]
    steps, outputs, reads = [], {}, []
    for measure, alias, ports in bindings:
        m = measures[measure]
        if not has_course(m):
            raise ValueError(f'{measure} has no per-sample pair values for {name}')
        port = m['verdict'].get('output', m['output'])
        sid = alias + COURSE_SUFFIX
        reads_pairs = [alias + '.' + p for p in (port, 'depth_' + port) if p in ports]
        steps.append(comparison_course(design, m, reads_pairs, sid, when, values))
        outputs.update({alias + '_' + table: sid + '.' + table for table in design['course']['outputs']})
        if 'combine' in design:
            reads.append(sid + '.' + design['combine']['input'])
    if spec := design.get('combine'):
        steps.append(comparison_combiner(spec, reads, when, values))
        outputs.update({t: spec['id'] + '.' + t for t in spec['outputs']})
    return dict(steps=steps, outputs=outputs)


# A family input of maps that keep their trans contacts (inter-chromosomal measures): at full depth the template's
# matrices; in the depth block a second same-depth draw over the whole map (scope genome, rebalanced genome-wide),
# because the shared same-depth draw is per chromosome cis and drops trans.
TRANS_MATRICES = 'trans_matrices'
HICS = 'hics'
TRANS_DRAW = {'scope': 'genome', 'cis_only': False}
# The template parameter naming the measures a call asks for: the engine computes only what they read (their outputs in
# `measure_outputs`, written below the outputs, and the steps those need; compiler.asked_outputs). Empty = all of them.
ASKED = 'measures'


def family_seeds(family, depth):
    """The seeds parameter of one family's same-depth block (loop-family, depth_seeds -> loop_depth_seeds): given, it acts
    on that family's block only; by default it is the template's depth_seeds, so a template-level value still sets every
    family."""
    return family.removesuffix('-family') + '_' + depth


_LOADED = {}


def load(path):
    """A YAML file, parsed once per content version (path, size, mtime) and handed out as a fresh copy: the catalog and
    composing read the same fragment files many times over (each measure's family); a file changed on disk is read
    again, so a long-running server sees edits."""
    import copy
    path = Path(path)
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _LOADED:
        _LOADED[key] = yaml.load(path.read_text(), Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
    return copy.deepcopy(_LOADED[key])


def entries(rel, root=None):
    """The entries of one entity directory of the set (one YAML file per entry), in file-name order."""
    return [load(p) for p in sorted(((root or SET) / rel).glob('*.yaml'))]


def load_vocabulary(root=None):
    """The vocabulary as {section: [entries]} from vocabulary/<section>/<name>.yaml (applies_to: {fragments: [...]})."""
    root = root or SET
    out = {d.name: entries(d.relative_to(root), root) for d in sorted((root / 'vocabulary').iterdir()) if d.is_dir()}
    if 'applies_to' in out:
        out['applies_to'] = {'fragments': [e['name'] for e in out['applies_to']]}
    return out


VOCAB = load_vocabulary()


def load_variants(root=None):
    """The registered variants (variants/<name>.yaml, kind variant; D95 rule 4) in the shape the preset path reads:
    {name, title, aliases, means, values: [{concept, family, value, basis, only_with}], not_available}. A block names
    its fragment group (group:) and, optionally, the measures it is limited to (measures: -> only_with)."""
    out = []
    for v in entries(Path('variants'), root or SET) if ((root or SET) / 'variants').is_dir() else []:
        values = []
        for block in v.get('extends') or []:
            for concept, spec in (block.get('overrides') or {}).items():
                src = spec.get('source') or {}
                basis = src.get('where') or src.get('paper') or src.get('library') or ''
                values.append({'concept': concept, 'family': block.get('group', ''), 'value': spec.get('default'),
                               'basis': basis, **({'only_with': block['measures']} if block.get('measures') else {})})
        out.append({**{k: v[k] for k in ('name', 'title', 'aliases', 'means', 'not_available') if k in v},
                    'values': values})
    return out



def _plots():
    import importlib.util
    spec = importlib.util.spec_from_file_location('layered_plots', Path(__file__).resolve().parent / 'plots.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PLOTS = _plots()   # plot steps and their delivers items (tools/plots.py)


def flow(value):
    # dumped inside a list: a bare scalar would end with the document marker '...'
    return yaml.safe_dump([value], default_flow_style=True, allow_unicode=True, sort_keys=False,
                          width=10 ** 6).strip()[1:-1]


def registry():
    return {m['measure']: m for m in (load(p) for p in sorted((SET / 'measures').glob('*.yaml')))}


def qualifier_names(m):
    """A measure's registry qualifiers by name, and same_depth when it has a same-depth reading (depth_reading): the
    qualifier is not written in the registry, it follows the measure's depth_sensitive."""
    names = [next(iter(q)) if isinstance(q, dict) else q for q in m.get('qualifiers') or []]
    return names + ['same_depth'] if depth_reading(m) else names


def depth_reading(m):
    """Whether a measure has a same-depth reading wired by the same_depth qualifier: it declares depth_sensitive (the
    comparison control, read by the plan's depth rule only). Which branch its main number reads is the plan's choice
    (depth_rule.depth_plan, receipt depth_reads), not the registry's. A measure computed at equal depth as part of its
    definition (equal_depth_definition) has its own draw in its fragment, not this one."""
    return bool(m.get('depth_sensitive'))


def depth_statement(m):
    """The one sentence on depth of a measure, from its registry (equal_depth_definition or depth_sensitive): where it
    is computed and how a comparison controls depth. The catalog page and the cards print it; nothing else words it."""
    d = m.get('equal_depth_definition')
    if d:
        on = {'genome': 'whole-map downsampling, trans kept', 'chromosome_cis': 'per-chromosome cis downsampling'}.get(d.get('scope'), d.get('scope'))
        return (f"computed at equal depth, as the measure is defined ({on}, {d['seeds']} draw{'s' if d['seeds'] > 1 else ''}"
                + (f", the draw of {d['reads']}" if d.get('reads') else '') + f"): {d['basis']}; whatever the depths, not "
                "switched by the depth rule or a call; the original-depth number beside it where the tables have one")
    x = m.get('depth_sensitive')
    if x:
        return ('compared across conditions on full depth, or on same depth when the plan\'s depth rule finds the depth '
                'differences of the compared pairs beyond those of the replicates and an asked measure of the family is '
                'declared depth-sensitive; this one is ' + ('' if x['sensitive'] else 'not ') + f"declared depth-sensitive: {x['basis']}")
    return 'computed at full depth only (no same-depth reading)'


def outputs_of(m):
    """(fragment, output, when) of everything a measure delivers: `fragment`/`output`, then `secondary_outputs`."""
    return [(m['fragment'], m['output'], None)] + [(o['fragment'], o['output'], o.get('when'))
                                                  for o in m.get('secondary_outputs') or []]


def addon_outputs(m):
    """{(fragment, output)} a measure marks `needs_control: optional` in its `secondary_outputs`: add-ons that need the
    control condition (a change against it) and whose absence leaves the measure's reading intact. The engine plans the
    measure without the control when only these outputs need it (compiler.absent_control), and names them as left out."""
    return {(o['fragment'], o['output']) for o in m.get('secondary_outputs') or [] if o.get('needs_control') == 'optional'}


def besides(query, measures, family):
    """[(fragment, short, bind, names)] of the named measures' `beside` entries on this family, each fragment once.
    A beside fragment belongs to the set of the measure that names it, not to the family: it runs next to the family
    include on every branch (full depth, each same-depth draw, the split halves), reading that branch's family outputs
    (`bind`: {its input: family output}), and its outputs join the family's under the names `as` gives
    ({family-level name: its output}, default the same names). So a reading another set adds to a family's quantity
    (computed on each branch like the family's own steps) needs no switch in the family fragment."""
    found = {}
    for e in query['measures']:
        for b in measures[e['measure']].get('beside') or []:
            if b['family'] == family and b['fragment'] not in found:
                frag = load(SET / 'fragments' / b['fragment'] / 'fragment.yaml')
                names = b.get('as') or {o: o for o in frag['outputs']}
                found[b['fragment']] = (b['fragment'], b['fragment'].replace('-', '_'), b['bind'], names, frag)
    return list(found.values())


def vocabulary():
    v = load_vocabulary()
    means = {}
    for c in v['concepts'] + v.get('labels', []) + v.get('scales', []):
        means[c['name']] = c['means']
        if c.get('list'):
            means[c['list']] = c['means']
    return v, means


def expansions(query, measures, vocab):
    """{qualifier: the list parameter it expands over}: a qualifier of any named measure that is a vocabulary concept
    with a `list` name (window -> windows), or a registered qualifier whose `parameter` is one (same_depth ->
    depth_seed -> depth_seeds). The template's `qualifiers` only overrides: another parameter name, or `off`."""
    lists = {c['name']: c['list'] for c in vocab['concepts'] if c.get('list')}
    found = {}
    for e in query['measures']:
        for q in qualifier_names(measures[e['measure']]):
            concept = measures[q].get('parameter') if q in measures else q
            if concept in lists:
                found.setdefault(q, lists[concept])
    for q, value in (query.get('qualifiers') or {}).items():
        if value in (False, 'off'):
            found.pop(q, None)
        else:
            found[q] = value
    return found


def includes_of(name):
    return [s for s in load(SET / 'fragments' / name / 'fragment.yaml')['steps'] if 'include' in s]


def feeders(query, measures):
    """(measure, fragment) of each named measure with `feeds: {<family input>: <its output>}`: a reference object
    computed upstream of the family (once, at full depth) whose outputs the family reads (e.g. the reference
    positions). The fragment is the one of its registered outputs that holds those outputs."""
    found = []
    for e in query['measures']:
        m = measures[e['measure']]
        if m.get('feeds'):
            frags = {f for f, o, _ in outputs_of(m) if o in m['feeds'].values()}
            if len(frags) != 1:
                raise ValueError(f"{m['measure']}: the outputs it feeds must come from the one fragment it is registered on (found {sorted(frags)})")
            found.append((m, frags.pop()))
    return found


def families_of(query, measures):
    """{family fragment: the entries of `measures` it computes}. The families are the fragments the vocabulary gives a
    scale; a measure belongs to the family whose includes hold its fragments, a reference object (feeds) to the
    family with the inputs it feeds, a derived measure to the family it runs in (derived: runs_in)."""
    holds = {c['family']: {s['include'] for s in includes_of(c['family'])} for c in VOCAB['scales']}
    inputs = {f: set(load(SET / 'fragments' / f / 'fragment.yaml')['inputs']) for f in holds}
    parts = {}
    for e in query['measures']:
        m = measures[e['measure']]
        if m.get('derived'):
            # a derived measure reads several families' outputs; it runs in one of them (derived()).
            parts.setdefault(m['derived']['runs_in'], []).append(e)
            continue
        frags = {f for f, _, _ in outputs_of(m) if f} - {b['fragment'] for b in m.get('beside') or []}
        found = [f for f in holds if (set(m['feeds']) <= inputs[f] if m.get('feeds') else frags <= holds[f])
                 and all(b['family'] == f for b in m.get('beside') or [])]
        if len(found) != 1:
            raise ValueError(f"{m['measure']}: no single family fragment computes it (found {found})")
        parts.setdefault(found[0], []).append(e)
    return parts


def family_of(query, measures, vocab=None):
    """The family fragment of a template whose measures all belong to one family."""
    parts = families_of(query, measures)
    if len(parts) != 1:
        raise ValueError(f'the named measures belong to {len(parts)} families: {sorted(parts)}')
    return next(iter(parts))


def reference_grouping_gate(query, measures):
    entries = families_of(query, measures).get('compartment-family', [])
    return (any(e['measure'] == 'reference_pc1' and e.get('dependency') for e in entries)
            and any(e['measure'] == 'compartment_strength' for e in entries)
            and not any(e['measure'] in {'compartment_switching', 'pc1_correlation',
                                         'compartment_contact_classes', 'compartment_strength_trans'}
                        for e in entries))


def family_statement(query, measures, window):
    """{include, bind, upstream} of the family: each feeding measure's fragment upstream (as the first family input
    it feeds; its inputs bound by name to the template inputs, or as its registry `inputs` says; `window: $window`
    when the measure carries the window qualifier and there is a window block), the family's inputs bound to the
    feeders' outputs, or by name to the template inputs (vocabulary `inputs`)."""
    family = family_of(query, measures, VOCAB)
    upstream, fed = [], {}
    for m, frag in feeders(query, measures):
        alias = next(iter(m['feeds']))
        names = load(SET / 'fragments' / frag / 'fragment.yaml')['inputs']
        step = {'include': frag, 'as': alias, 'bind': {i: (m.get('inputs') or {}).get(i, i) for i in names}}
        if window and 'window' in qualifier_names(m):
            step['params'] = {'window': '$window'}
        if m['measure'] == 'reference_pc1' and reference_grouping_gate(query, measures):
            step['when'] = {'contains': ['$saddle_groupings', 'shared']}
        upstream.append(step)
        fed.update({i: f'{alias}.{o}' for i, o in m['feeds'].items()})
    template_inputs = {i['name'] for i in VOCAB['inputs']}
    bind = {}
    for name in load(SET / 'fragments' / family / 'fragment.yaml')['inputs']:
        if name == 'matrices':
            # Each branch supplies its own maps, including draws of explicitly bound matrices.
            continue
        if name in query.get('bind', ()):
            bind[name] = name
            continue
        if name == TRANS_MATRICES:
            bind[name] = 'matrices'
            continue
        if name not in fed and name not in template_inputs:
            raise ValueError(f'input {name} of family fragment {family} is provided by no named measure (name the measure whose registry entry feeds it)')
        bind[name] = fed.get(name, name)
    for step in upstream:
        if step.get('when'):
            for name, source in bind.items():
                if source.startswith(step['as'] + '.'):
                    bind[name] = [{'from': source, 'when': step['when']}]
    return {'include': family, 'bind': bind, 'upstream': upstream}


def switch_problems(query, measures, family):
    """A named measure's `when` is the switch of the family's include of its fragment (when that include has one),
    and an include under a switch is named under the same switch."""
    problems = []
    switch = {s['include']: _switch(s.get('when')) for s in includes_of(family)}
    params = load(SET / 'fragments' / family / 'fragment.yaml').get('parameters') or {}
    for e in query['measures']:
        if e.get('auto'):
            continue   # wired by the generator, which gates the family's include on the entry's switch (gate_added)
        m, when = measures[e['measure']], e.get('when')
        own = switch.get(m['fragment'])
        if own and own not in _switch_names(when):
            problems.append(f"{m['measure']}: its fragment {m['fragment']} sits under switch {own} in family fragment {family}, but the template says {when}")
        if when and not depth_reading(m) and not _gates(when) <= set(params):
            problems.append(f"{m['measure']} is done at full depth only, so its switch {when} must be a parameter of family fragment {family} (turned off in the depth block)")
    return problems


def _membership_gates(when):
    items = when if isinstance(when, list) else [when]
    return [item for item in items if isinstance(item, dict) and 'contains' in item]


def _gates(when):
    """The switch names of a `when` that must be on: one `$name` or a list of them (all must be on); a measure entry's
    `when` may name several switches as one text, a,b (a combined verdict on a measure that sits under its own switch
    needs both). A `{not: ...}` part (e.g. the loop family's 'not at
    same depth with registered loops') names no switch that turns it on."""
    return set(_switch_names(when))


def _switch_names(when):
    """The switch names of a `when` in order (see _gates); `{not: ...}` parts are left out."""
    names = when if isinstance(when, list) else [when] if when else []
    return [n.strip().lstrip('$') for w in names if isinstance(w, str) for n in w.split(',') if n.strip()]


def _switch_ref(when):
    """A measure entry's `when` as a step's: '$a', or ['$a', '$b'] for several."""
    names = ['$' + n for n in _switch_names(when)]
    return names[0] if len(names) == 1 else names


SAME_DEPTH_SEEDS = 'same_depth_seeds'


def _renamed_ref(when, old, new):
    """A `when` with `$old` read as `$new` (nested lists and {not: ...} included)."""
    if isinstance(when, list):
        return [_renamed_ref(w, old, new) for w in when]
    if isinstance(when, dict):
        return {k: _renamed_ref(v, old, new) for k, v in when.items()}
    return f'${new}' if when == f'${old}' else when


def _on_branch(when, depth):
    """A family output's `when` as the template sees it on one branch: `$depth_branch` (on only in the depth block) is
    read off, so `{not: [$x, $depth_branch]}` is always on at full depth and `{not: $x}` at same depth."""
    def item(w):
        if isinstance(w, dict) and 'not' not in w:
            return w   # {equals: [$param, value]}: a value switch, not a branch condition
        if isinstance(w, dict):
            inner = w['not'] if isinstance(w['not'], list) else [w['not']]
            if '$depth_branch' in inner:
                if not depth:
                    return None   # not (x and off): always on
                rest = [x for x in inner if x != '$depth_branch']
                return {'not': rest[0] if len(rest) == 1 else rest}
            return w
        return None if w == '$depth_branch' and depth else w
    if when is None:
        return None
    if isinstance(when, list):
        kept = [x for x in (item(w) for w in when) if x is not None]
        return (kept[0] if len(kept) == 1 else kept) or None
    return item(when)



def _full_only(when):
    """A family output that is off on every resampled branch: its `when` has a bare `{not: $depth_branch}` (a step
    the family runs at full depth only, whatever the switches, e.g. the merged-map loop calls)."""
    items = when if isinstance(when, list) else [when]
    return any(isinstance(w, dict) and (w.get('not') == '$depth_branch' or w.get('not') == ['$depth_branch'])
               for w in items)


def _switch(when):
    """The first switch a `when` needs on (its `$name`, the first of a list), or None."""
    return next(iter(_switch_names(when)), None)


def limit_text(limit, parameters):
    """A registry limit as one line; tied to a parameter value, the condition goes in front."""
    cond = [f'{k} is {flow(v)}' for k, v in (limit.get('when') or {}).items() if k in parameters]
    return (f"(when {', '.join(cond)}) " if cond else '') + limit['text']


def _and_when(when, switch):
    """A step's or output's `when` with one more switch that must be on."""
    have = [] if when is None else when if isinstance(when, list) else [when]
    return [f'${switch}'] + [w for w in have if w != f'${switch}'] if have else f'${switch}'


def _and_any(when, switches):
    """A step's or output's `when` with the added entries' switches: all of them when there is one; when several
    families of added entries share the family (the label check and the batch check), any one of them on is enough
    ({not: [{not: $a}, {not: $b}]}: not (a off and b off)), the entries' own measures being gated inside the family."""
    names = sorted(switches)
    if len(names) == 1:
        return _and_when(when, names[0])
    either = {'not': [{'not': f'${n}'} for n in names]}
    have = [] if when is None else when if isinstance(when, list) else [when]
    return [either] + [w for w in have if w != either]


def gate_added(built, switches, gate=True):
    """A family present only for the measures the generator adds (the label check): every top-level step and output
    of it under the entries' switch, and the switch a parameter of the template (vocabulary spec), so [] computes
    none of it and the plan says so."""
    concepts = {c['name']: c for c in VOCAB['concepts']}
    params = {}
    for name in sorted(switches):
        c = concepts[name]
        params[name] = {'type': c['type'], **(c.get('defaults') or {}), 'basis': c['means']}
    if not gate:
        return dict(built, params={**params, **built['params']})
    steps, outputs = [], {}
    for step in built['steps']:
        step = dict(step)
        step['when'] = _and_any(step.get('when'), switches)
        steps.append(step)
    for k, v in built['outputs'].items():
        v = dict(v)
        v['when'] = _and_any(v.get('when'), switches)
        outputs[k] = v
    return dict(built, params={**params, **built['params']}, steps=steps, outputs=outputs)


RENAMED = {}   # {measure: {parameter: its name in the template}} of the last wiring() (combine's renames)


def wiring(query, measures, ports=None):
    """(text, parameters) of the generated wiring: one family as _one_family() builds it; several families each
    built alone and put together by combine()."""
    parts = families_of(query, measures)
    # a family a derived measure runs in goes after the families it reads (its step reads their outputs)
    hosts = {measures[e['measure']]['derived']['runs_in'] for es in parts.values() for e in es
             if measures[e['measure']].get('derived')}
    # a family whose every entry is side evidence (entry `side: true`: P(s) beside the loop measures) goes after the
    # others and takes their names as they are (combine `side`)
    side = {f for f, es in parts.items() if all(e.get('side') for e in es)}
    parts = dict(sorted(parts.items(), key=lambda kv: (kv[0] in side, kv[0] in hosts)))
    built = {f: _one_family(dict(query, measures=entries), measures) for f, entries in parts.items()}
    # names taken inside a host family's blocks: another family's top-level step of that name is renamed, or the
    # derived step there would read the block's own (e.g. full)
    taken = {c.get(k) for f in hosts for s in built[f]['steps'] for c in s.get('steps') or [] for k in ('id', 'as')}
    # families present only for the measures the generator adds (label_check_entries): renamed alone on a clash,
    # and computed only under the added entries' switch
    guests = {f for f, entries in parts.items() if entries and all(e.get('auto') for e in entries)}
    # a family the caller named measures of too keeps its steps (the added checks read the same SCC); the switch is
    # still a template parameter, so [] leaves the added measures out
    for f, entries in parts.items():
        switches = {e['when'] for e in entries if e.get('auto')}
        if switches:
            built[f] = gate_added(built[f], switches, gate=f in guests)
    one = next(iter(built.values())) if len(built) == 1 else combine(built, taken - {None}, side if len(side) < len(built) else set(), guests)
    unknown = [n for n in query.get('parameter_overrides') or {} if not any(n in b['params'] for b in built.values())]
    if unknown:
        raise ValueError(f"{unknown} in parameter_overrides is not a parameter of any family of this template")
    names = one.get('names') or {f: {} for f in built}
    # the parameters each measure's family renamed (generated() renames its delivered tables' switches alike)
    RENAMED.clear()
    RENAMED.update({e['measure']: (one.get('passed') or {}).get(f) or {} for f, es in parts.items() for e in es})

    def read(value):
        if isinstance(value, str) and value.startswith(READ):
            family, name = value[1:].split('.', 1)
            if family not in built or name not in built[family]['exports']:
                raise ValueError(f'a derived measure reads {value[1:]}, but no measure of {family} is named (or it does not export {name})')
            return _rename(built[family]['exports'][name], names[family], {}, True)
        if isinstance(value, list):
            return [read(v) for v in value]
        if isinstance(value, dict):
            return {k: read(v) for k, v in value.items()}
        return value
    one['steps'] = read(one['steps'])
    design = comparison(query.get('comparison'))
    if combine_spec := design.get('combine'):
        combine_courses(one, query, measures, parts, names, combine_spec)
    if ports is not None:
        ports.update(one['ports'])
    lines = ['parameters:'] + [f'  {k}: {flow(v)}' for k, v in one['params'].items()]
    aliases = parameter_aliases(built, one)
    lines += [f'parameter_aliases: {flow(aliases)}'] if aliases else []
    lines += ['inputs:'] + [f'  {k}: {flow(v)}' for k, v in one['inputs'].items()]
    lines += ['steps:'] + _steps(one['steps'], '')
    lines += ['outputs:'] + [f'  {k}: {flow(v)}' for k, v in one['outputs'].items()]
    # which outputs each named measure is read from: a call naming some measures in `measures` gets only those
    lines += ['measure_outputs:'] + [f'  {k}: {flow(v)}' for k, v in one['serves'].items()]
    # the outputs of a measure that need the control and that its reading does without (`needs_control: optional`)
    lines += (['control_addons:'] + [f'  {k}: {flow(v)}' for k, v in one['addons'].items()]) if one['addons'] else []
    # per family seeds parameter: its measures with a same-depth reading, true when declared depth-sensitive
    if one['depth_rule']:
        lines += ['depth_rule:']
        for k, v in one['depth_rule'].items():
            lines += [f'  {k}:'] + [f'    {m}: {flow(d)}' for m, d in v.items()]
    return '\n'.join(lines) + '\n', one['params']


def combine_courses(one, query, measures, parts, names, spec):
    """Collect the always-enabled readings after family aliases have been assigned."""
    family = {e['measure']: f for f, es in parts.items() for e in es}
    always = [c for c in courses(query, measures) if not c[0].get('when')]
    if not always:
        return
    owner = combine_owner(query, measures)[1]['measure']
    reads = []
    for _, m, _ in always:
        step = m['measure'] + COURSE_SUFFIX
        reads.append(f"{names.get(family[m['measure']], {}).get(step, step)}.{spec['input']}")
    when = [f'${COURSE}']
    one['steps'].append(comparison_combiner(spec, reads, when, {}))
    for table in spec['outputs']:
        key = f"{spec['id']}_{table}"
        one['outputs'][key] = {'type': 'metric_table', 'from': f"{spec['id']}.{table}", 'when': when}
        one['serves'][owner] = [*one['serves'].get(owner, []), key]
    for param in spec.get('parameters', []):
        concept = next(c for c in VOCAB['concepts'] if c['name'] == param)
        one['params'][param] = {'type': concept['type'], **concept['defaults'], 'basis': concept['means']}


SAMPLE_SCOPE = ('reference_condition', 'conditions', 'groups', 'exclude_samples')


def parameter_aliases(built, one):
    """{<family>_<name>: the template's name} for every family parameter the template does not call that way. combine()
    renames a name two families both use to <family>_<name>, so one quantity's parameter is decay_slope_ranges when
    the quality family is composed too and slope_ranges when it is not; an agent that copied the name from one plan
    page into the next composition was told it is not a parameter (node 1, 11-15). With these the <family>_<name>
    form is accepted wherever that family is in the template (compiler: parameter_aliases), and a name a plan page
    shows keeps working in a composition of fewer or more measures. The sample scope is never renamed."""
    passed = one.get('passed') or {}
    aliases = {}
    for f, b in built.items():
        prefix = f.removesuffix('-family') + '_'
        for n in b['params']:
            final, alias = (passed.get(f) or {}).get(n, n), prefix + n
            if n in SAMPLE_SCOPE or alias == final or alias in one['params'] or final not in one['params']:
                continue
            aliases.setdefault(alias, final)
    return aliases


HALVES_ON = '$split_half_samples'
# The families whose verdicts read the split halves (pair_contrast halves). The mechanism is generic (any family
# fragment with pair_contrast verdicts); a family joins by its name here once its own redefinition is in the trunk
# (redefinition batch 2 item 3: boundary first, then decay and compartment; loop when its second part is in).
HALVES_FAMILIES = ('boundary-family', 'decay-family', 'compartment-family')


def _one_family(query, measures):
    """parameters, inputs, steps and outputs of a thin template whose measures belong to one family.

    Found, not written: the family fragment (family_of: it computes every measure on one window and one depth
    branch), the qualifier blocks (expansions: same_depth over depth_seeds, window over windows) and the steps each
    window block runs before the family with the family's bindings (family_statement: the named reference objects,
    registry `feeds`). Generated:
    - inputs: the vocabulary `inputs` bound by name (matrices, and those the family and upstream bind) +
      depth_reference_matrix (qualifier same_depth; without a target the draw reads matrices whole, same-depth);
    - a window block (qualifier window: for_values over its parameter), holding upstream, the family at full
      depth (as full) and a depth block (qualifier same_depth: for_values seed, same-depth then the family as
      m with depth_seed $seed). A measure whose registry qualifiers lack same_depth is done at full depth only:
      its template switch (`when`) is [] in the depth block and its family outputs are not exported from it.
      Whether same depth is the primary reading (`same_depth`) or a check (`{same_depth: check}`) does not change
      the wiring, only the limits (generated()). A switch of the family's includes under which no named measure
      sits is [] in both branches and its outputs are not exported (a composition naming part of a family);
    - one verdict step per measure (registry `verdict`): pair_contrast on the measure's output at full depth
      and in the depth block (registry fragment + output, found in the family fragment by its include alias),
      or a combined verdict (combined()) over two such verdicts. A further pair_contrast nested in a pair_contrast verdict
      (e.g. loop_strength.verdict.union) is its own step, named by its result_key, on its `output`. A verdict's
      `filter` goes to pair_contrast as is;
    - outputs: every family output at full depth and (unless full depth only) in the depth block as depth_<name>,
      the depth draws, and each verdict step; besides, each registered output (`fragment`/`output` and
      `secondary_outputs`) of a named measure whose fragment is an upstream include, as <alias>_<output>
      (<alias> when the names agree), with that fragment output's `when` (or the measure's switch)."""
    qualifiers = expansions(query, measures, VOCAB)
    depth, window = qualifiers.get('same_depth'), qualifiers.get('window')
    fam = family_statement(query, measures, window)
    fragment = load(SET / 'fragments' / fam['include'] / 'fragment.yaml')
    alias = {s['include']: s['as'] for s in fragment['steps'] if 'include' in s}
    beside = besides(query, measures, fam['include'])
    via = {}   # family-level output name -> (the beside include's short name, its output)
    for frag, short, _, names, spec in beside:
        alias[frag] = short
        for name, out in names.items():
            fragment['outputs'][name] = {**spec['outputs'][out], 'from': f'{short}.{out}'}
            via[name] = (short, out)
    # a fragment the family includes more than once (feature-association, once per pair of quantities): its measure
    # is read from every copy (serving)
    copies = {}
    for s in fragment['steps']:
        if 'include' in s:
            copies.setdefault(s['include'], []).append(s['as'])
    for frag, short, *_ in beside:
        copies[frag] = [short]
    exported = {o['from']: name for name, o in fragment['outputs'].items()}
    # a measure without same_depth is done at full depth only (a reference object is computed upstream anyway)
    full_only = [e for e in query['measures'] if not depth_reading(measures[e['measure']]) and not measures[e['measure']].get('feeds')]
    # an added entry's switch (the label check) is the template's, not the family fragment's (gate_added)
    off = {w for e in full_only if not e.get('auto') for w in _gates(e.get('when'))}
    # a switch that a measure done at both depths also sits under stays on in the depth block (sample_loop_calls:
    # the anchor peak fraction is full depth only, loop count is not)
    off -= {w for e in query['measures'] if e not in full_only for w in _gates(e.get('when'))}
    # a switch of the family's includes that no named measure's include sits under (e.g. peak_sets of the loop
    # family when no anchor-peak measure is named): off in both branches, its outputs not exported
    named = {f for e in query['measures'] if not measures[e['measure']].get('derived')
             for f, _, _ in outputs_of(measures[e['measure']])}
    gated = {s['include']: _switch(s['when']) for s in fragment['steps'] if 'include' in s and _switch(s.get('when'))}
    # every switch a named measure's include sits under stays, not only its first: loop-length-classes sits under
    # loop_length_classes and sample_loop_calls, and named alone it was turned off with the calls (scan of every
    # measure composed alone, 11-15: loop_length_retention computed nothing)
    unnamed = set(gated.values()) - {w for s in fragment['steps'] if s.get('include') in named for w in _gates(s.get('when'))}
    # a switch a named measure's own fragment reads as a parameter (e.g. an order a fragment reads as data) is
    # data to it, not only a switch: it stays as the caller gives it
    unnamed -= {p for f in named if f in alias
                for p in load(SET / 'fragments' / f / 'fragment.yaml').get('parameters') or {}}
    # a switch that picks where a named measure's include reads an input ({from, when} items of its bind: the domain
    # family's fixed domains from the called boundaries or from the control's Arrowhead domains) is the caller's
    unnamed -= {w for s in fragment['steps'] if s.get('include') in named for v in (s.get('bind') or {}).values()
                if isinstance(v, list) for item in v if isinstance(item, dict) for w in _gates(item.get('when'))}
    off |= unnamed
    # a family whose full-depth steps change when its same-depth block runs (boundary family: full depth is called
    # like the draws, the registered calls read beside, so full and same depth differ only in depth) reads the
    # family's seeds on its full include; the depth and halves blocks get [] (their outputs gated by it not exported)
    seeds_marked = bool(depth) and SAME_DEPTH_SEEDS in (fragment.get('parameters') or {})
    if seeds_marked:
        off |= {SAME_DEPTH_SEEDS}
    family_outputs = {name: o for name, o in fragment['outputs'].items()
                      if not _gates(o.get('when')) & unnamed and o.get('export', True)}
    in_depth = {name: o for name, o in family_outputs.items()
                if not _gates(o.get('when')) & off and not _full_only(o.get('when'))}
    # Explicit SCC outputs can share the QC include with the optional label screen.
    direct_similarity = {f'{alias[frag]}.{output}' for e in query['measures'] if not e.get('auto')
                         for frag, output, _ in outputs_of(measures[e['measure']])
                         if frag == 'qc-similarity' and frag in alias}
    for name, spec in family_outputs.items():
        if spec['from'] in direct_similarity:
            family_outputs[name] = {**spec, 'when': [gate for gate in spec['when'] if gate != '$label_check']}

    # A family output as the steps after the blocks see it: exported by the window block as full_<name> /
    # depth_<name>, or (no window block) straight from the full include and the depth block.
    def src(include, name):
        """A family output as read on one branch: from the family include, or from the beside include next to it."""
        return f'{include}_{via[name][0]}.{via[name][1]}' if name in via else f'{include}.{name}'

    def beside_steps(include, params, when=None):
        """The beside includes of one branch, after its family include (`include` its alias)."""
        out = []
        for frag, short, bind, names, spec in beside:
            own = {k: v for k, v in (params or {}).items() if k in (spec.get('parameters') or {})}
            out.append({'include': frag, 'as': f'{include}_{short}', **({'when': when} if when else {}),
                        'bind': {k: f'{include}.{v}' for k, v in bind.items()}, **({'params': own} if own else {})})
        return out

    def ref(branch, name):
        if window:
            return f'per_window.{branch}_{name}'
        return src(branch, name) if branch in ('full', 'halves') else f'{branch}.{name}'

    def pairs(fragment_name, output):
        name = exported[f"{alias[fragment_name]}.{output}"]
        if not (depth and name in in_depth):
            return [ref('full', name)]
        # an output the depth block only gives under a condition the full branch does not have (the loop family's
        # call-based tables with registered loops): its depth reference is taken under that condition
        when = family_outputs[name].get('when')
        full_when, depth_when = _on_branch(when, False), _on_branch(when, True)
        later = ({'from': ref('depth', name), 'when': depth_when} if depth_when != full_when and depth_when
                 else ref('depth', name))
        return [ref('full', name), later]

    # Split-half pseudoreplicates (operator split_half, template parameter split_half_samples): the family once more on
    # the two random halves of each single sample, its pair tables read by every verdict as that sample's own noise
    # ruler (pair_contrast halves). The halves are resampled maps like a depth draw: the family's steps not redone at
    # same depth are not redone on them either (depth_branch), the switches off in the depth block are off here.
    verdicts = fam['include'] in HALVES_FAMILIES and any(judged(measures[e['measure']].get('verdict'))
                                                         for e in query['measures'])
    halves_off = off if depth else unnamed
    in_halves = {name: o for name, o in family_outputs.items()
                 if not _gates(o.get('when')) & halves_off and not _full_only(o.get('when'))} if verdicts else {}
    branch_marked = 'depth_branch' in (fragment.get('parameters') or {})

    def halves(fragment_name, output):
        name = exported[f"{alias[fragment_name]}.{output}"]
        if name not in in_halves:
            return []
        when = _on_branch(family_outputs[name].get('when'), True) if branch_marked else family_outputs[name].get('when')
        when = [] if when is None else when if isinstance(when, list) else [when]
        return [{'from': ref('halves', name), 'when': [HALVES_ON, *when]}]

    design = comparison(query.get('comparison'))
    def contrast(v, m, sid, when, reference):
        params = {k: v[k] for k in VERDICT_KEYS if k in v}
        params.update(reference_condition=f'${reference}', pairs='$paired_controls', pair_by='$pair_by',
                      between='$between_conditions', result_key=v['result_key'])
        params.update(design.get('contrast', {}))
        split = halves(m['fragment'], v.get('output', m['output']))
        output = v.get('output', m['output'])
        name = exported[f"{alias[m['fragment']]}.{output}"]
        gates = _switch_ref(when) if when else None
        for gate in _membership_gates(family_outputs[name].get('when')):
            gates = [*(gates if isinstance(gates, list) else [gates] if gates else []), gate]
        return dict(id=sid, operator='pair_contrast', **({'when': gates} if gates else {}),
                    **{'in': {'pairs': pairs(m['fragment'], output),
                              **({'halves': split} if split else {})}}, params=params)

    # template inputs: the vocabulary's `inputs` the family and its upstream bind by name, matrices first
    bound = {'matrices'} | {v for v in fam['bind'].values() if isinstance(v, str)}
    bound |= {v for s in fam.get('upstream') or [] for v in (s.get('bind') or {}).values()}
    inputs = {i['name']: i['spec'] for i in VOCAB['inputs'] if i['name'] in bound}
    # A parent flow binds these family slots to typed outputs of its own.
    for slot in query.get('bind', ()):
        if slot in fragment['inputs'] and slot not in inputs:
            inputs[slot] = fragment['inputs'][slot]
    if depth:
        inputs['depth_reference_matrix'] = {'type': 'matrix', 'select': {
            'samples': '$depth_reference', 'bin_size': inputs['matrices']['select']['bin_size']},
            'count': {'min': 0, 'max': 1}}
    if in_halves:
        inputs['split_half_matrices'] = {'type': 'matrix', 'select': {
            'samples': '$split_half_samples', 'bin_size': inputs['matrices']['select']['bin_size']},
            'count': {'min': 0}}
    inner = list(fam.get('upstream') or [])
    # A registered output computed upstream (outside the family, at full depth once, e.g. the reference positions)
    # is exported by name <alias>_<output> (just <alias> when the output has the alias's name).
    upstream = {s['include']: s['as'] for s in inner if 'include' in s}
    upstream_when = {s['include']: s.get('when') for s in inner if 'include' in s}
    up_outputs = {}
    for e in query['measures']:
        if measures[e['measure']].get('derived'):
            continue
        for frag, output, when in outputs_of(measures[e['measure']]):
            if frag in alias:
                continue
            if frag not in upstream:
                raise ValueError(f"{e['measure']}: fragment {frag} is neither in family fragment {fam['include']} nor the fragment of a named position set or intermediate (feeds)")
            o = load(SET / 'fragments' / frag / 'fragment.yaml')['outputs'][output]
            when = o.get('when') or when or upstream_when[frag] or (_switch_ref(e['when']) if e.get('when') else None)
            name = upstream[frag] if output == upstream[frag] else f'{upstream[frag]}_{output}'
            up_outputs[name] = dict(type=o['type'], source=f'{upstream[frag]}.{output}', **({'when': when} if when else {}))
    full_params = {**{switch: [] for switch in sorted(unnamed)},
                   **({SAME_DEPTH_SEEDS: f'${family_seeds(fam["include"], depth)}'} if seeds_marked else {})}
    if direct_similarity:
        full_params['label_check'] = SWITCH_ON
    inner.append({'include': fam['include'], 'as': 'full', 'bind': {'matrices': 'matrices', **fam.get('bind', {})},
                  **({'params': full_params} if full_params else {})})
    inner += beside_steps('full', full_params)
    derived_outputs, owner = {}, {}   # owner: {output or step name: the measure it serves}, for measure_outputs
    for e in query['measures']:
        m = measures[e['measure']]
        if m.get('derived'):
            step, outs_of = derived_step(m, fam, fragment, window)
            inner.append(step)
            derived_outputs.update(outs_of)
            owner.update({name: m['measure'] for name in outs_of})
    outs = {name: o['source'] for name, o in up_outputs.items()}
    outs.update({name: o['source'] for name, o in derived_outputs.items()})
    for name in family_outputs:
        outs[f'full_{name}'] = src('full', name)
        if depth and name in in_depth:
            outs[f'depth_{name}'] = f'depth.{name}'
    # the family's includes reading the trans-keeping maps, and whether any is on in the depth block
    readers = [s for s in fragment['steps'] if 'include' in s and TRANS_MATRICES in (s.get('bind') or {}).values()]
    trans_on = TRANS_MATRICES in (fam.get('bind') or {}) and any(not (_gates(s.get('when')) & off) for s in readers)
    # the extra draw runs under the readers' switch (when they all have the same one)
    trans_when = {s.get('when') for s in readers}
    trans_when = {'when': trans_when.pop()} if len(trans_when) == 1 and None not in trans_when else {}
    if depth:
        params = {'depth_seed': '$seed', **{switch: [] for switch in sorted(off)}}
        if 'depth_branch' in (fragment.get('parameters') or {}):
            # the family's own steps that are not redone at same depth read it (loop family: registered loops)
            params['depth_branch'] = ['enabled']
        why = {'why': 'Full depth only: ' + ', '.join(measures[e['measure']]['title'] for e in full_only) + '.'} if full_only else {}
        draw_bind = {'matrices': 'matrices', 'target': 'depth_reference_matrix'}
        bind = {'matrices': 'draw.matrices', **fam.get('bind', {})}
        if HICS in bind:
            bind[HICS] = []   # a draw is made here from a cooler: it has no .hic (compartment_method=custardpy_juicer reports it unavailable)
        # a family that takes no chroms (the locus family: its viewpoint may lie on any chromosome) draws and balances
        # only the chromosomes it looks at (the viewpoint's, vocabulary viewpoint_chroms); the draw would otherwise
        # inherit chroms from the template and offer it to the caller
        chroms_off = {} if 'chroms' in (fragment.get('parameters') or {}) else {'chroms': '$viewpoint_chroms'}
        draws = [{'include': 'same-depth', 'as': 'draw', 'bind': draw_bind, **({'params': chroms_off} if chroms_off else {})}]
        block_outs = {'draws': 'draw.draws'}
        if TRANS_MATRICES in bind:
            bind[TRANS_MATRICES] = 'draw_trans.matrices' if trans_on else 'draw.matrices'
        if trans_on:
            draws.append({'include': 'same-depth', 'as': 'draw_trans', **trans_when, 'bind': draw_bind, 'params': {**TRANS_DRAW, **chroms_off},
                          'why': 'Trans measures need the trans contacts kept: whole-map downsampling to the same target, rebalanced genome-wide.'})
            block_outs['trans_draws'] = 'draw_trans.draws'
        inner.append({'id': 'depth', 'for_values': {'seed': f'${family_seeds(fam["include"], depth)}'}, 'steps': [
            *draws, {'include': fam['include'], 'as': 'm', 'bind': bind, 'params': params, **why}, *beside_steps('m', params)],
            'outputs': {**{name: src('m', name) for name in in_depth}, **block_outs}})
        outs.update({name: f'depth.{name}' for name in block_outs})
    if in_halves:
        params = {switch: [] for switch in sorted(halves_off)}
        if branch_marked:
            params['depth_branch'] = ['enabled']
        # the halves beside every selected sample: a family step that needs the control (or another condition)
        # among its matrices runs as at full depth, and the samples' own steps are the full branch's (same reuse key)
        bind = {'matrices': ['matrices', 'halves_draw.matrices'], **fam.get('bind', {})}
        if HICS in bind:
            bind[HICS] = []   # a half is made here from a cooler: it has no .hic
        if TRANS_MATRICES in bind:
            bind[TRANS_MATRICES] = [bind[TRANS_MATRICES], 'halves_draw.matrices']   # the halves keep trans
        inner.append({'id': 'halves_draw', 'for_values': {'half': [1, 2]}, 'steps': [
            {'id': 'split', 'operator': 'split_half', 'when': HALVES_ON, 'for_each': 'split_half_matrices',
             'in': {'matrix': 'split_half_matrices'}, 'params': {'half': '$half'},
             'why': 'Split-half pseudoreplicates of each single sample: the distance between its two halves is its own noise ruler (pair_contrast halves).'}],
            'outputs': {'matrices': 'split'}})
        inner.append({'include': fam['include'], 'as': 'halves', 'when': HALVES_ON, 'bind': bind,
                      **({'params': params} if params else {})})
        inner += beside_steps('halves', params, HALVES_ON)
        outs.update({f'halves_{name}': src('halves', name) for name in in_halves})
    steps = [{'id': 'per_window', 'for_values': {'window': f'${window}'}, 'steps': inner, 'outputs': outs}] if window else inner
    outputs = {name: {'type': o['type'], 'from': f'per_window.{name}' if window else o['source'],
                      **({'when': o['when']} if 'when' in o else {})} for name, o in {**up_outputs, **derived_outputs}.items()}
    for name, o in family_outputs.items():
        full_when, depth_when = _on_branch(o.get('when'), False), _on_branch(o.get('when'), True)
        if seeds_marked:
            # the template reads the family's own seeds parameter where the fragment reads same_depth_seeds
            full_when = _renamed_ref(full_when, SAME_DEPTH_SEEDS, family_seeds(fam['include'], depth))
        outputs[name] = {'type': o['type'], 'from': ref('full', name), **({'when': full_when} if full_when else {})}
        if depth and name in in_depth:
            outputs[f'depth_{name}'] = {'type': o['type'], 'from': ref('depth', name),
                                        **({'when': depth_when} if depth_when else {})}
    if depth:
        outputs['depth_draws'] = {'type': 'depth_draw_table', 'from': 'per_window.draws' if window else 'depth.draws'}
        if trans_on:
            outputs['depth_trans_draws'] = {'type': 'depth_draw_table',
                                            'from': 'per_window.trans_draws' if window else 'depth.trans_draws', **trans_when}
    wired, by_key = len(steps), {}
    for e in query['measures']:
        m, when = measures[e['measure']], e.get('when')
        v = m.get('verdict')
        if not judged(v):
            continue
        # each verdict step serves its measure (a further verdict on another output, a combined verdict's two steps too)
        owned = len(steps)
        if v['by'] == 'pair_contrast':
            steps.append(contrast(v, m, m['measure'], when, 'reference_condition'))
            by_key[v['result_key']] = m['measure']
            # a further verdict of the same measure on another of its outputs (e.g. loop strength on the union
            # positions): its own step, named by its result_key
            for key, sub in v.items():
                if isinstance(sub, dict) and sub.get('by') == 'pair_contrast':
                    # under the switches of the family output it reads (the union positions need each sample's own
                    # loops, sample_loop_calls); left out when that output is not exported (a switch no named
                    # measure turns on)
                    name = exported[f"{alias[m['fragment']]}.{sub['output']}"]
                    if name not in family_outputs:
                        continue
                    gates = [*_switch_names(when), *[g for g in _switch_names(family_outputs[name].get('when'))
                                                     if g not in _switch_names(when)]]
                    steps.append(contrast(sub, m, sub['result_key'], ','.join(gates) or None, 'reference_condition'))
        else:
            t = v['to_treated']
            steps.append(contrast(t, m, m['measure'] + '_to_treated', when, t['reference']))
            steps.append(dict(id=m['measure'], operator=v['by'], **({'when': _switch_ref(when)} if when else {}),
                              **{'in': {'to_reference': by_key[v['to_reference']], 'to_treated': m['measure'] + '_to_treated'}},
                              params={v['condition']: f"${v['condition']}", 'result_key': v['result_key']}))
        owner.update({step['id']: m['measure'] for step in steps[owned:]})
    for step in steps[wired:]:
        outputs[step['id']] = {'type': 'metric_table', 'from': step['id'], **({'when': step['when']} if step.get('when') else {})}
    # the time course of every named measure with one number per sample (courses()): trajectory_steps over the
    # pairs its verdict reads (full depth and the depth block), under condition_order and the measure's own switch
    for e, m, v in courses(query, measures):
        sid, when = m['measure'] + COURSE_SUFFIX, course_when(e)
        reads = pairs(m['fragment'], v.get('output', m['output']))
        if m['measure'] == 'compartment_strength':
            shared = {'contains': ['$saddle_groupings', 'shared']}
            reads = [{'from': reads, 'when': shared},
                     {'from': pairs(m['fragment'], 'own_strength_pairs'), 'when': {'not': shared}}]
        steps.append(comparison_course(design, m, reads, sid, when, {}))
        for table in design['course']['outputs']:
            key = sid if table == 'summary' else f'{sid}_{table}'
            outputs[key] = {'type': 'metric_table', 'from': f'{sid}.{table}', 'when': when}
            owner[key] = m['measure']
    # the measures' figures (registry `plots:`, tools/plots.py): leaves under the switch `plots`
    def refs(fragment_name, output, in_depth_too):
        if fragment_name in alias:
            return pairs(fragment_name, output) if in_depth_too else pairs(fragment_name, output)[:1]
        name = upstream[fragment_name] if output == upstream[fragment_name] else f'{upstream[fragment_name]}_{output}'
        return [f'per_window.{name}' if window else up_outputs[name]['source']]
    for step in PLOTS.steps(query, measures, refs):
        if step['operator'] == 'plot_pairs':
            step = dict(step, params={**step['params'], **design.get('contrast', {})})
        steps.append(step)
        outputs[step['id']] = {'type': 'figure', 'from': step['id'], 'when': step['when']}
    owner.update({sid: e['measure'] for e in query['measures'] for sid, _ in PLOTS.figures(e, measures[e['measure']])})
    fam['derived'] = [measures[e['measure']]['fragment'] for e in query['measures'] if measures[e['measure']].get('derived')]
    fam['derived'] += [frag for frag, *_ in beside]
    params = template_parameters(query, measures, fam, qualifiers, [inputs, steps, outputs])
    # a parameter nothing reads is not offered: a caller who gave it got the same result, listed as used (variant
    # runs 11-15: chroms on the locus family, a switch the wiring sets to [] in every include)
    read, taken = _param_use().reads('', {**_fragments(), '': dict(parameters=params, inputs=inputs, steps=steps,
                                                                    outputs=outputs)})
    params = {k: v for k, v in params.items() if k in read}
    # an input only switched-off steps take (deg sets of a family whose gene measure is not named) goes with them
    # A provided typed replacement substitutes a step output at compile time;
    # no included step needs to consume the replacement input directly.
    dropped = {k for k in inputs if k not in taken and not inputs[k].get('replaces')}
    inputs = {k: v for k, v in inputs.items() if k not in dropped}
    steps = _unbind(steps, dropped)
    # each family output as the template's top level sees it (a derived measure of another family reads it)
    exports = {name: ref('full', name) for name in family_outputs}
    # the depth rule's input (depth_rule.depth_plan): per family seeds parameter, whether each measure with a same-depth
    # reading is declared depth-sensitive and why, in words a card reader follows (registry depth_sensitive)
    # and the sample pairs it compares beyond the reference ones (a verdict's `compares`, a time course, the agreement rule)
    # (a measure computed at equal depth as part of its definition, equal_depth_definition, has its own draw and is not
    # in the rule)
    coursed = {m['measure'] for _, m, _ in courses(query, measures)} | {
        e['measure'] for e in query['measures'] if measures[e['measure']].get('course_of')}
    rule = {family_seeds(fam['include'], depth): {e['measure']: depth_declared(measures[e['measure']], e['measure'] in coursed)
                                                  for e in query['measures'] if depth_reading(measures[e['measure']])}} if depth else {}
    serves, ports, addons = serving(query, measures, outputs, owner, exported, copies, upstream, depth)
    return dict(params=params, inputs=inputs, steps=steps, outputs=outputs, exports=exports, depth_rule=rule,
                serves=serves, ports=ports, addons=addons)


def serving(query, measures, outputs, owner, exported, copies, upstream, depth):
    """{measure: the template outputs it is read from} of one family, in output order: its registered outputs
    (`fragment`/`output`, `secondary_outputs`) at full depth and in the depth block, the position sets or intermediates
    it feeds, its verdict, time-course and plot steps, its derived outputs, and the depth draws of a measure with a
    same-depth reading. The engine keeps, for the measures a call asks for, these outputs and the steps they read
    (their judgment against replicates is read from the same per-sample tables, so it stays with them)."""
    names, ports, addons = {}, {}, {}
    # a reference object's checks of the lists it reads (secondary_outputs marked readers: true, e.g. the loop list
    # check of the fixed positions) serve every measure of the template: whoever reads the positions sees them
    checks = [upstream[o['fragment']] if o['output'] == upstream[o['fragment']] else f"{upstream[o['fragment']]}_{o['output']}"
              for e in query['measures'] for o in measures[e['measure']].get('secondary_outputs') or []
              if o.get('readers') and o['fragment'] in upstream]
    for e in query['measures']:
        m = measures[e['measure']]
        mine = [n for n, who in owner.items() if who == m['measure']] + checks
        exposed, optional = {}, []
        marked = addon_outputs(m)
        for frag, output, _ in outputs_of(m):
            if m.get('derived'):
                targets = [output]
            elif frag in upstream:
                alias = upstream[frag]
                targets = [alias if output == alias else f'{alias}_{output}']
            else:
                targets = [exported.get(f'{alias}.{output}') for alias in copies.get(frag, [])]
            for target in targets:
                if target not in outputs:
                    continue
                # Repeated uses of a fragment (e.g. association of several pairs
                # of quantities) have separately named family outputs.
                port = output if len(targets) == 1 else target
                exposed[port] = target
                mine.append(target)
                if (frag, output) in marked:
                    optional.append(target)
                if f'depth_{target}' in outputs:
                    exposed[f'depth_{port}'] = f'depth_{target}'
                    mine.append(f'depth_{target}')
                    if (frag, output) in marked:
                        optional.append(f'depth_{target}')
        ports[m['measure']] = exposed
        if optional:
            addons[m['measure']] = [o for o in outputs if o in optional]
        if depth and depth_reading(m):
            mine += ['depth_draws', 'depth_trans_draws']
        names[m['measure']] = [o for o in outputs if o in mine]
    return names, ports, addons


COURSE = 'condition_order'   # the template parameter a time course reads (the conditions' order)
COURSE_SUFFIX = '_course'
COURSE_STEP_COLUMNS = ['branch', 'depth_seed', 'step', 'from_condition', 'to_condition', 'mean_from', 'mean_to', 'change',
                       'change_log2', 'verdict', 'margin', 'noise', 'strength', 'call', 'difference_unit', 'step_difference',
                       'step_difference_min', 'step_difference_max', 'n_step_pairs', 'ruler_condition', 'ruler_min',
                       'ruler_max', 'n_ruler_pairs', 'step_vs_ruler']
COURSE_SUMMARY_COLUMNS = ['branch', 'order', 'n_steps', 'calls', 'course', 'shape', 'strength']


def courses(query, measures):
    """(entry, measure, verdict) of the named measures that get a generic time course: judged by pair_contrast on
    value `difference` (sample pair tables with one number per sample, value_a / value_b: counts, lengths,
    strengths, the P(s) slope), the course the comparison recipe's operator reads. Position-wise measures (retention, new, A/B labels, insulation, PC1 correlation) have no number
    per sample, so no direction. A measure whose course is registered on its own (a named measure with
    `course_of: <it>`) is left to that one."""
    own = {measures[e['measure']].get('course_of') for e in query['measures']}
    return [(e, measures[e['measure']], measures[e['measure']]['verdict']) for e in query['measures']
            if has_course(measures[e['measure']]) and e['measure'] not in own]


def has_course(m):
    """A measure gets the generic time course under condition_order (courses()): judged by pair_contrast on one
    number per sample (value difference). Not a measure judged per log distance bin (registry `runs`, decay_ratio):
    one course per bin would be dozens of lines; its card reads each condition against the control by distance range."""
    v = m.get('verdict')
    return (isinstance(v, dict) and v.get('by') == 'pair_contrast' and v.get('value') == 'difference'
            and not m.get('runs'))


def course_when(entry):
    return [f'${COURSE}'] + ([f"${entry['when']}"] if entry.get('when') else [])


ENDPOINT_COLUMNS = ['time_point', 'n_samples', 'reference_condition', 'scale', 'scale_unit', 'mean_value', 'reference_mean',
                    'effect', 'effect_pairs', 'ruler_min', 'ruler_max', 'n_ruler_pairs', 'effect_vs_ruler',
                    'fraction_of_endpoint', 'fraction_min', 'fraction_max', 'fraction_status', 'evidence']
ENDPOINT_SUMMARY_COLUMNS = ['reference_condition', 'endpoint', 'n_points', 'scale', 'scale_unit', 'onset', 'onset_threshold',
                            'onset_evidence', 'endpoint_effect', 'endpoint_vs_ruler', 'fractions', 'fraction_status',
                            'last_step', 'last_step_difference', 'ruler_max', 'last_step_vs_ruler', 'onset_agreement',
                            'fraction_agreement', 'last_step_agreement', 'evidence']
SAMPLE_COLUMNS = ['sample', 'condition', 'position', 'value', 'quantity', 'value_unit', 'sample_set']


def _course_items(entry, m, v, when, where):
    """The steps and overall course tables of a measure's time course."""
    return [
        {'quantity': f"{m['title']}: course of each step in condition order", 'table': 'trajectory_steps/steps.tsv',
         'columns': COURSE_STEP_COLUMNS, 'where': where,
         'note': 'Decided step by step between adjacent conditions of condition_order (trajectory_steps, with the previous condition '
                 'as baseline, by the same replicate-against-replicate rule): beyond variation is up or down by the change of the '
                 'replicate means, within variation is flat; mean_from and mean_to are the replicate means of the two conditions (change: their '
                 'difference in the quantity\'s own unit, change_log2: their log2 ratio). Beside each step, on the scale difference_unit names: '
                 'step_difference (mean difference of the sample pairs across the two conditions) and the control\'s replicate-pair '
                 'differences ruler_min to ruler_max (n_ruler_pairs of them), so a step is read against the control replicates even where '
                 'its own conditions have one sample and no verdict; step_vs_ruler says whether the step is larger than every control pair. '
                 'Read the branch the card head names (chosen by the depth rule of the plan, receipt depth_reads).',
         'when': when, 'measure': m['measure']},
        {'quantity': f"{m['title']}: overall course in condition order", 'table': 'trajectory_steps/summary.tsv',
         'columns': COURSE_SUMMARY_COLUMNS, 'where': where,
         'note': 'course is increasing, decreasing (all non-flat steps of the same sign), flat, not_monotonic or not_evaluable. '
                 'shape: monotonic (every step moves, one way), plateau (the moving steps one way, some step flat), '
                 'non_monotonic (steps move both ways), no_change (every step flat) or not_evaluable; strength: clear, '
                 'marginal (a step deciding the shape is marginal) or not_clear (trajectory_steps).',
         'when': when, 'measure': m['measure']}]


def course_delivers(entry, m, v, readings):
    """Describe the tables this comparison delivers for a quantity."""
    when = ','.join([COURSE] + ([entry['when']] if entry.get('when') else []))
    where = {'analysis': v['result_key']}
    items = _course_items(entry, m, v, when, where) + [
            {'quantity': f"{m['title']}: every sample's own value (definition, unit, the sample set)", 'table': 'trajectory_steps/sample_values.tsv',
             'columns': SAMPLE_COLUMNS, 'where': where,
             'note': 'One row per sample of the control and the conditions of condition_order: its own value of the quantity (quantity says what it '
                     'is, value_unit its unit), position in the order (0 = the control), and the set of samples the course reads.',
             'when': when, 'measure': m['measure']},
            {'quantity': f"{m['title']}: effect of each time point against the control, on two scales", 'table': 'trajectory_steps/endpoints.tsv',
             'columns': ENDPOINT_COLUMNS, 'where': where,
             'note': 'Two rows per time point, one per scale (scale, scale_unit): linear = the difference in the quantity\'s own unit, log2 = the '
                     'log2 ratio (only where every mean is positive); a conclusion about a count or a ratio near zero can flip with the scale, so '
                     'neither is chosen. effect = time point mean against the control mean on the scale (signed); effect_pairs = the mean pair '
                     'value between control and time-point samples on the same scale, ruler_min to ruler_max the control replicate pairs\' values on '
                     'that scale, effect_vs_ruler whether effect_pairs is larger than every control pair (the change and its ruler are always on '
                     'the same scale). fraction_of_endpoint = the ratio of effects on the scale, (effect of the time point) / (effect of the '
                     'endpoint) (linear: (t - control) / (endpoint - control); never a ratio of raw values), with fraction_min / fraction_max '
                     'over every combination of control, time-point and endpoint sample; fraction_status unreliable when the endpoint\'s effect is '
                     'itself within the control fluctuation (the number is given, not to be read). A single-sample time point is weak evidence '
                     '(evidence). A reading, not a verdict.',
             'when': when, 'measure': m['measure']},
            {'quantity': f"{m['title']}: onset, fraction and last step, on two scales", 'table': 'trajectory_steps/endpoint_summary.tsv',
             'columns': ENDPOINT_SUMMARY_COLUMNS, 'where': where,
             'note': 'Two rows per analysis, one per scale. onset = the first time point of condition_order whose effect_pairs is larger than '
                     'every control replicate pair (onset_threshold: the largest control pair on this scale; none: no time point is; no_ruler: the '
                     'control has no replicate pair); last_step is the last two time points, last_step_difference against ruler_max '
                     '(last_step_vs_ruler: beyond_ruler_pairs = still moving, within_ruler_pairs = within the control fluctuation, levelled off as '
                     'far as the control replicates can tell); fractions lists each time point\'s fraction of the endpoint. onset_agreement, '
                     'fraction_agreement, last_step_agreement: same when the two scales conclude alike, depends_on_scale when they do not (read '
                     'both rows, the answer depends on the scale), one_scale_only when log2 does not exist for this quantity.',
             'when': when, 'measure': m['measure']}]
    return [item for item in items if Path(item['table']).stem in readings]



READ = '@'   # a derived step's binding to another family's output, resolved once the families are put together


def derived_step(m, fam, fragment, window):
    """(the include of a derived measure's fragment, {output name: {type, source}}). It runs in its family's window
    block (or at the top without one) after the family at full depth, which it reads as `full`: a read of this
    family's output is full.<output>, of this family's input is bound as the family binds it; a read of another
    family is left as @<family>.<output> for wiring() to resolve. Full depth only (the families draw their depths
    on their own scales)."""
    d = m['derived']
    bind = {}
    for key, value in d['reads'].items():
        family, name = value.split('.', 1)
        if family != fam['include']:
            bind[key] = READ + value
        elif name in fragment['outputs']:
            bind[key] = f'full.{name}'
        elif name in fragment['inputs']:
            bind[key] = 'matrices' if name == 'matrices' else (fam.get('bind') or {}).get(name, name)
        else:
            raise ValueError(f"{m['measure']}: {value} it reads is neither an output nor an input of family fragment {family}")
    step = {'include': m['fragment'], 'as': m['measure'], 'bind': bind}
    if window and 'window' in qualifier_names(m):
        step['params'] = {'window': '$window'}
    own = load(SET / 'fragments' / m['fragment'] / 'fragment.yaml')['outputs']
    return step, {name: {'type': o['type'], 'source': f"{m['measure']}.{name}"} for name, o in own.items()}


def _rename(value, names, params, refs):
    """A copy of a generated value with `$<parameter>` renamed (params) and, where it is a reference (refs: a bind,
    in, from or block output value), a template input or top-level step renamed (names; `<id>.<output>` too)."""
    if isinstance(value, str):
        if value.startswith('$') and value[1:] in params:
            return '$' + params[value[1:]]
        head, dot, rest = value.partition('.')
        return names[head] + dot + rest if refs and head in names else value
    if isinstance(value, list):
        return [_rename(v, names, params, refs) for v in value]
    if isinstance(value, dict):
        return {k: _rename(v, names, params, refs) for k, v in value.items()}
    return value


def _rename_steps(steps, names, params, passed):
    out = []
    for step in steps:
        step = dict(step)
        for key in ('id', 'as'):
            if step.get(key) in names:
                step[key] = names[step[key]]
        for key in ('bind', 'in', 'outputs', 'for_each'):
            if key in step:
                step[key] = _rename(step[key], names, params, True)
        for key in ('params', 'for_values', 'when'):
            if key in step:
                step[key] = _rename(step[key], names, params, False)
        if 'steps' in step:
            step['steps'] = _rename_steps(step['steps'], names, params, passed)
        if 'include' in step:
            # a renamed parameter no longer flows into the include by name: pass it
            declared = load(SET / 'fragments' / step['include'] / 'fragment.yaml').get('parameters') or {}
            given = {old: f'${new}' for old, new in passed.items() if old in declared and old not in (step.get('params') or {})}
            if given:
                step['params'] = {**(step.get('params') or {}), **given}
        out.append(step)
    return out


def _param_use():
    """The engine's rule of which template parameters something reads (src/hicagent/param_use.py), loaded by path:
    an authoring tool, run in the repository; the module needs nothing but the standard library."""
    if 'param_use' not in _LOADED:
        import importlib.util
        engine = importlib.util.find_spec('hicagent.param_use')
        spec = importlib.util.spec_from_file_location('hicagent_param_use', engine.origin)
        _LOADED['param_use'] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_LOADED['param_use'])
    return _LOADED['param_use']


def _fragments():
    return {d.name: load(d / 'fragment.yaml') for d in sorted((SET / 'fragments').iterdir())
            if (d / 'fragment.yaml').exists()}


def _unbind(steps, slots):
    """steps with each include's binding of a dropped template input set to [] (an input that may stay empty)."""
    out = []
    for step in steps:
        step = dict(step)
        if 'steps' in step:
            step['steps'] = _unbind(step['steps'], slots)
        if 'bind' in step:
            step['bind'] = {k: [] if isinstance(v, str) and v in slots else v for k, v in step['bind'].items()}
        out.append(step)
    return out


def _included_parameters(steps):
    """The parameters the includes among steps (blocks too) declare: the names an include takes from the template by
    name when its step does not pass them (the engine's include rule: a same-named template parameter is inherited)."""
    names = set()
    for step in steps:
        if 'include' in step:
            names |= set(load(SET / 'fragments' / step['include'] / 'fragment.yaml').get('parameters') or {})
        names |= _included_parameters(step.get('steps') or [])
    return names


def leaking(built):
    """A family's template parameter that would reach another family's step: some include of the other family
    declares a parameter of that name and the other family does not have it itself (so on its own it takes the
    fragment's default). Left as one template parameter it would flow into the other family's include by name
    (compose of the qc family, whose depth_seed defaults to 0, and a family with a same-depth block: the full-depth
    include took seed 0, its rows were labelled branch=depth and judged together with the same-depth ones;
    card-compact 11-15). Such a name is renamed <family>_<name> in the family that has it and passed only to its own
    includes: a family's parameters act in its own part of the template."""
    reach = {f: _included_parameters(b['steps']) for f, b in built.items()}
    return {n for f, b in built.items() for n in b['params']
            if any(n in reach[g] and n not in built[g]['params'] for g in built if g != f)}


def combine(built, taken=(), side=(), guests=()):
    """One template from several families' wiring. A name two families both use for different things is renamed
    in each to <family>_<name> (boundary_, compartment_, loop_): a parameter with different specs (the scale
    bin_size always; then passed to the includes that declare it), a template input with different specs (those
    selecting by the scale), a top-level step or include alias (full, depth), an output. Names the families use
    alike stay one: the sample scope, depth_seeds, peaks, the switches. A family's parameter that another family's
    include would inherit by name (leaking) is renamed in the family that has it too. Steps keep the families' order. `taken`: names
    used inside a block of a family a derived measure runs in; a top-level step of that name is renamed too.
    `side`: families added only as side evidence of one main family (the template's other family): a name they share
    with it is renamed in the side family alone, so the main family's parameters, inputs, steps and outputs are
    called as in its template alone (an agent's bin_size to a loop template stays bin_size), and the side family
    reads the main family's scale (P(s) beside the loops at the loops' bin size).

    `guests`: families present only for measures the generator adds (the label check): a name a guest shares with
    another family is renamed in the guest alone, so the template keeps the parameter, input and output names it has
    without them (a caller's bin_size stays bin_size)."""
    prefix = {f: f.removesuffix('-family') + '_' for f in built}
    guests = set(guests)
    # side evidence is judged among the families the caller named (the added label check is not a main family)
    side = set(side) - guests if len([f for f in built if f not in side and f not in guests]) == 1 else set()
    keep = lambda f, n: bool(side) and (f not in side or n == 'bin_size')   # names not renamed in host family f
    scales = {c['family']: c for c in VOCAB['scales']}

    def clashing(get, alike_ok=True):
        seen = {}
        for f, b in built.items():
            for k, v in get(b).items():
                seen.setdefault(k, []).append(v)
        return {k for k, vs in seen.items() if len(vs) > 1 and (not alike_ok or any(v != vs[0] for v in vs))}

    renamed = {}
    # One analysis view (wrap-up W1): where families differ on `view` only in that one family's default
    # follows its recipe (assembly.view:<recipe parameter>:..., the compartment family: CustardPy's Juicer PC1 is per
    # whole chromosome) and the others take the assembly's view, the template keeps one `view` with the recipe-following
    # default. A cooler call still gets the assembly's view everywhere; a call whose recipe needs whole chromosomes
    # runs every family on whole chromosomes instead of being refused.
    views = {f: b['params']['view'] for f, b in built.items() if f != 'loop-family' and 'view' in b['params']}
    following = {json.dumps(v, sort_keys=True): v for v in views.values()
                 if str(v.get('default_from') or '').startswith('assembly.view:')}
    if len(following) == 1 and all({k: x for k, x in v.items() if k != 'default_from'} ==
                                    {k: x for k, x in next(iter(following.values())).items() if k != 'default_from'}
                                    and str(v.get('default_from') or '').split(':')[0] == 'assembly.view' for v in views.values()):
        shared = next(iter(following.values()))
        built = {f: ({**b, 'params': {**b['params'], 'view': shared}} if f in views else b) for f, b in built.items()}
    hosts = {f: b for f, b in built.items() if f not in guests}
    clash_all = clashing(lambda b: b['params']) | leaking(built)
    seen_host = {}
    for b in hosts.values():
        for k, v in b['params'].items():
            seen_host.setdefault(k, []).append(v)
    clash_host = {k for k, vs in seen_host.items() if len(vs) > 1 and any(v != vs[0] for v in vs)} | leaking(hosts)
    host_names = {n for b in hosts.values() for n in b['params']}
    # Dots has its own view. Keep the existing shared view for the other families when they agree.
    other_views = [b['params']['view'] for f, b in built.items() if f != 'loop-family' and 'view' in b['params']]
    separate_loop_view = ('view' in built.get('loop-family', {}).get('params', {})
                          and other_views and all(v == other_views[0] for v in other_views))
    for f, b in built.items():
        # a guest's parameter the template does not have takes the prefix too (qc_h, qc_similarity): the template's
        # parameter list gains no short name that acts only in the added check (a viewpoint template takes no chroms);
        # one the template has alike stays shared (the boundary family's chroms), and the added switch keeps its name
        # (a name already prefixed, or whose prefixed form the family has itself, qc_weight and weight, stays)
        own = {n for n in set(b['params']) - host_names - {LABEL_CHECK, BATCH_CHECK}
               if not n.startswith(prefix[f]) and prefix[f] + n not in b['params']}
        clash = clash_all | own if f in guests else clash_host
        passed = {n: prefix[f] + n for n in b['params'] if n in clash and (f in guests or not keep(f, n))}
        if separate_loop_view:
            if f == 'loop-family':
                passed['view'] = 'loop_view'
            else:
                passed.pop('view', None)
        # a renamed parameter wins over one already named so: depth_seeds clashing (the depth family declares its own)
        # becomes <family>_depth_seeds, the name of the family's own seeds parameter (family_seeds), whose default
        # reads the template's depth_seeds that the clash removes; the family's depth_seeds spec stands in for both
        params = {passed.get(n, n): spec for n, spec in b['params'].items() if n in passed or n not in passed.values()}
        # a renamed parameter whose default comes from the data still reads the dataset's convention by its own
        # name (qc_chroms reads the dataset's chroms, not the assembly's: self-test 2, compose of the qc and depth
        # families); one with a literal family default keeps it (boundary 1, loop 0 peak flank bins)
        for n, new in passed.items():
            spec = params[new]
            if 'dataset_key' not in spec and 'default' not in spec and spec.get('dataset_default', True):
                params[new] = {**params[new], 'dataset_key': n}
        # a default that reads the family's bin size by name (dataset.matrix_format_choice:<bin parameter>:...) reads it
        # under the name the template gives it (compartment_bin_size beside other families)
        for new, spec in list(params.items()):
            origin = str(spec.get('default_from') or '')
            if origin.startswith('dataset.matrix_format_choice:'):
                from hicagent.param_use import rename_default
                params[new] = {**spec, 'default_from': rename_default(origin, passed)}
            if 'logbin_ranges' in spec:
                params[new] = {**params[new], 'logbin_ranges': _rename(spec['logbin_ranges'], {}, passed, False)}
        if 'bin_size' in passed:
            scale = scales[f]
            params[passed['bin_size']] = {**params[passed['bin_size']], 'basis': scale['means'] + scale['basis']}
        if side and f in side and 'bin_size' in params:
            params.pop('bin_size')   # the main family's scale, declared there
        inputs = {k: _rename(v, {}, passed, False) for k, v in b['inputs'].items()}
        renamed[f] = dict(passed=passed, params=params, inputs=inputs)
    def clashes(families):
        seen_inputs = {}
        for f in families:
            for k, v in renamed[f]['inputs'].items():
                seen_inputs.setdefault(k, []).append(v)
        clash_in = {k for k, vs in seen_inputs.items() if len(vs) > 1 and any(v != vs[0] for v in vs)}
        top = {}
        for f in families:
            for step in built[f]['steps']:
                for key in ('id', 'as'):
                    if key in step:
                        top.setdefault(step[key], set()).add(f)
        clash_ids = {k for k, fs in top.items() if len(fs) > 1 or k in taken}
        seen_out = {}
        for f in families:
            for k in built[f]['outputs']:
                seen_out.setdefault(k, []).append(f)
        return clash_in, clash_ids, top, {k for k, fs in seen_out.items() if len(fs) > 1}
    every, among_hosts = clashes(list(built)), clashes(list(hosts))
    out = dict(params={}, inputs={}, steps=[], outputs={}, names={}, serves={}, ports={}, addons={}, depth_rule={})
    for f, b in built.items():
        r = renamed[f]
        clash_in, clash_ids, top, clash_out = every if f in guests else among_hosts
        top = every[2]
        names = {n: prefix[f] + n for n in clash_in | clash_ids if (n in r['inputs'] or n in top and f in top[n])
                 and not (side and f in hosts and f not in side)}
        out['names'][f] = names
        for k, v in r['params'].items():
            out['params'].setdefault(k, v)
        for k, v in r['inputs'].items():
            out['inputs'][names.get(k, k)] = v
        out['steps'] += _rename_steps(b['steps'], names, r['passed'], r['passed'])
        out_name = lambda k: prefix[f] + k if k in clash_out and not (side and f in hosts and f not in side) else k
        for k, v in b['outputs'].items():
            out['outputs'][out_name(k)] = _rename(v, names, r['passed'], True)
        # a family's own seeds parameter renamed in the clash (quality checks' depth_seeds -> qc_depth_seeds)
        out['depth_rule'].update({r['passed'].get(k, k): v for k, v in b['depth_rule'].items()})
        for measure, outs in b['serves'].items():
            out['serves'][measure] = [out_name(k) for k in outs]
            out['ports'][measure] = {port: out_name(k) for port, k in b['ports'][measure].items()}
        for measure, outs in b['addons'].items():
            out['addons'][measure] = [out_name(k) for k in outs]
    out['passed'] = {f: r['passed'] for f, r in renamed.items()}
    return out


DEFAULT_KEYS = ('default', 'default_from', 'dataset_default')
MARK_KEYS = ('depth_match', 'only_with', 'choices')   # markers the engine reads off a parameter (equal-depth switch; a parameter read only beside another)


def _refs(value):
    if isinstance(value, str):
        return [value[1:]] if value.startswith('$') else []
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    return [r for v in items for r in _refs(v)]


def strict_members(fragment, measures):
    """The measures of the fragment group `fragment` (those whose fragment it includes) when every one of them declares
    its parameters (D95), else []. A group with a legacy member keeps reading its fragment and vocabulary defaults."""
    held = {s['include'] for s in includes_of(fragment)}
    members = [m for m in measures.values() if m.get('fragment') in held and m.get('kind') in (None, 'measure')
               and m.get('status') != 'not_implemented']
    return members if members and all(isinstance(m.get('parameters'), dict) for m in members) else []


def member_defaults(members):
    """{template parameter name: {default | default_from}} of the entries the strict members declare (a list concept's
    value is also given under its list name: window -> windows). The first member that declares an entry gives it;
    the load check's family consistency and default_mismatches see to it that the others say the same."""
    lists = {c['name']: c['list'] for c in VOCAB['concepts'] if c.get('list')}
    out = {}
    split = set(shared_choices(members))   # members that differ on a runtime slot: the family fragment gives the group's
    for m in members:
        for key, entry in m['parameters'].items():
            value = {k: entry[k] for k in ('default', 'default_from') if k in entry}
            if '.' in key or not value or key in split:
                continue
            for name in (key, lists.get(key)):
                if name:
                    # a list concept's plain name (window) is a template parameter only where no named measure
                    # sweeps it (no window block): it runs at the first of the declared values, the one the compiler
                    # keeps when a sweep does not apply
                    one = (name == key and lists.get(key) and isinstance(value.get('default'), list)
                           and value['default'])
                    out.setdefault(name, {'default': value['default'][0]} if one else value)
    return out


def shared_choices(members):
    """{parameter: {value: [measures]}} of the runtime slots on which the members of one fragment group declare different
    defaults (D109: reference_drf_script_segments is CustardPy's own segment table, segment_calling=custardpy_script,
    while the other DRF measures default to native). The group's default for such a slot is the family fragment's own;
    a composition that names measures which agree on another value takes theirs (choice_overrides)."""
    values = {}
    for m in members:
        for key, entry in (m.get('parameters') or {}).items():
            if '.' in key or entry.get('level') != 'runtime_slot' or 'default' not in entry:
                continue
            values.setdefault(key, {}).setdefault(json.dumps(entry['default'], sort_keys=True), []).append(m['measure'])
    return {k: {json.loads(v): sorted(ms) for v, ms in sorted(byv.items())} for k, byv in sorted(values.items()) if len(byv) > 1}


def group_default(fragment, key):
    """The family fragment's own default of a parameter (the group's default where its members differ), else None."""
    entry = (load(SET / 'fragments' / fragment / 'fragment.yaml').get('parameters') or {}).get(key) or {}
    return entry.get('default')


def choice_overrides(families, measures, asked, given):
    """(overrides, notes, problems) for the shared runtime slots of the composed families (shared_choices): the named
    measures of a family that declare such a slot agree on a value other than the group's default -> that value, with a
    note the delivery carries as it carries switched_on; they disagree -> a refusal naming both values (one name, one
    meaning: one parameter cannot hold two values in one plan), which the call raises unless it gives the slot itself
    (api.compose; the composer does not see the call's params). A slot the request gives itself is left alone."""
    overrides, notes, problems = {}, [], []
    for fam, part in families.items():
        members = strict_members(fam, measures)
        for key, by_value in shared_choices(members).items():
            if key in given:
                continue
            named = {m: (measures[m].get('parameters') or {})[key]['default'] for m in
                     sorted({e['measure'] for e in part} & asked) if key in (measures[m].get('parameters') or {})}
            values = {json.dumps(v, sort_keys=True): v for v in named.values()}
            if len(values) > 1:
                said = '; '.join(f"{', '.join(m for m, v in named.items() if v == value)} {key}={value}"
                                 for value in values.values())
                problems.append({'param': key, 'what': f'the named measures declare different {key}',
                                 'hint': f'{said}. One plan takes one {key}: give {key} to choose one, or compose the '
                                         'measures separately.'})
                continue
            if not values:
                continue
            value = next(iter(values.values()))
            if value == group_default(fam, key):
                continue
            overrides[key] = {'default': value}
            notes.append({'switch': key, 'measures': sorted(named),
                          'note': f"{key}={value} for the named {', '.join(sorted(named))}, as the measure declares "
                                  f"(the family default is {group_default(fam, key)}; give {key} to choose another)"})
    return overrides, notes, problems


def shared_default_problems(measures):
    """A fragment group whose members declare different defaults of a runtime slot needs the family fragment's own
    default for it (the value a composition that names none of them takes)."""
    out = []
    for path in sorted((SET / 'fragments').glob('*/fragment.yaml')):
        fam = path.parent.name
        for key, by_value in shared_choices(strict_members(fam, measures)).items():
            if group_default(fam, key) is None:
                said = '; '.join(f"{', '.join(ms)}: {v}" for v, ms in by_value.items())
                out.append(f'fragments/{fam}: its measures declare different {key} defaults ({said}); give the '
                           f'fragment parameter {key} a default, the group\'s value when the named measures do not choose')
    return out


def template_parameters(query, measures, fam, qualifiers, wired):
    """The template's parameters, in this order: the sample scope, the scale, the parameters of the family fragment
    and of the upstream fragments (a block variable replaced by its list: window -> windows, depth_seed ->
    depth_seeds and the qualifier's other parameters), every `$name` the generated wiring reads, the parameters a
    switch requires. Each spec: type from the vocabulary (list[type] for a list name); default from the family
    fragment, else the vocabulary concept's `defaults`, else an upstream fragment; for a list name, the family
    parameter's `list_default` or the qualifier registry's `parameters` (a default of null adds null to the type); the
    scale from vocabulary `scales`
    (dataset_key: the dataset convention it reads). The template's `parameter_overrides` win.

    A fragment group whose measures all declare their parameters (D95; strict_members) has no other source: the
    default of a parameter a member declares is read from the members (family consistency makes them equal), before
    anything the fragment, the vocabulary or the scale says."""
    concepts = {}
    for c in VOCAB['concepts']:
        concepts[c['name']] = (c, False)
        if c.get('list'):
            concepts[c['list']] = (c, True)
    blocks = {c['name']: c['list'] for c in VOCAB['concepts'] if c.get('list') in qualifiers.values()}
    labels = {c['name'] for c in VOCAB['labels']}
    family = load(SET / 'fragments' / fam['include'] / 'fragment.yaml').get('parameters') or {}
    upstream = [load(SET / 'fragments' / s['include'] / 'fragment.yaml').get('parameters') or {}
                for s in fam['upstream'] + [{'include': f} for f in fam.get('derived') or []]]
    extra = {}   # a qualifier's own parameters (same_depth: depth_seeds, depth_reference)
    for q in qualifiers:
        extra.update((measures[q].get('parameters') or {}) if q in measures else {})
    names = ['reference_condition', 'conditions', 'groups', 'exclude_samples', 'bin_size', 'chroms']
    for spec in [family] + upstream:
        for name in spec:
            if name in blocks:
                names += [blocks[name]] + [n for n in extra if n != blocks[name]]
            elif name not in labels:
                names.append(name)
    # the family's own seeds parameter of its same-depth block (family_seeds) comes right after the template's
    own_lists = {family_seeds(fam['include'], v): v for q, v in qualifiers.items() if q == 'same_depth'}
    names += [r for r in _refs(wired) if r not in labels and r not in blocks and r not in own_lists]
    for name in list(names):
        c = concepts.get(name, ({}, False))[0]
        names += c.get('requires') or []
    names = list(dict.fromkeys(names))
    for own, base in own_lists.items():
        names.insert(names.index(base) + 1, own)
    names.append(ASKED)
    scale = next(c for c in VOCAB['scales'] if c['family'] == fam['include'])
    declared = member_defaults(strict_members(fam['include'], measures))
    params = {}
    for name in names:
        if name == 'bin_size':
            if name not in declared and 'default_from' not in scale:
                raise ValueError(f"vocabulary scale {scale['name']} has no default_from and a measure of {fam['include']} "
                                 'declares no parameters to give one: the group is not fully migrated')
            spec = {'type': scale['type'], **(declared.get(name) or {'default_from': scale['default_from']})}
            spec.update({'dataset_key': scale['dataset_key']} if scale.get('dataset_key') else {'dataset_default': False})
            spec['basis'] = concepts['bin_size'][0]['means'] + scale['basis']
            if str(spec.get('default_from', '')).startswith('dataset.shared_resolution_for_log_bins:'):
                spec['logbin_ranges'] = []
                for row in query['measures']:
                    measure = measures[row['measure']]
                    entries = measure.get('parameters') or {}
                    if band := (entries.get('bin_size') or {}).get('logbin_range'):
                        density = entries['contact_decay.bins_per_decade']['default']
                        gates = ['$' + w.strip() for w in row.get('when', '').split(',') if w.strip()]
                        spec['logbin_ranges'].append(dict(measure=row['measure'], range='$' + band,
                                                          bins_per_decade=density, when=gates))
            params[name] = spec
            continue
        if name in own_lists:
            base = own_lists[name]
            short = fam['include'].removesuffix('-family')
            params[name] = {'type': params[base]['type'], 'default_from': f'param:{base}',
                            **({'depth_match': True} if params[base].get('depth_match') else {}),
                            'basis': concepts[base][0]['means'] + f' For the {short} family only (its same-depth block); '
                                     f'Give this parameter to override {base} for this family.'}
            continue
        c, is_list = concepts[name]
        spec = {'type': f"list[{c['type']}]" if is_list else c['type']}
        own = {k: v for k, v in (family.get(name) or {}).items() if k in DEFAULT_KEYS}
        if is_list and c['name'] in family and 'list_default' in family[c['name']]:
            own = {'default': family[c['name']]['list_default']}
        sources = [declared.get(name) or {}, own, extra.get(name) or {}, c.get('defaults') or {}]
        sources += [{k: v for k, v in u.get(name, {}).items() if k in DEFAULT_KEYS} for u in upstream]
        spec.update(next((x for x in sources if x), {}))
        # the family fragment's equal-depth switch marker reaches every template and composition of the family
        # (compiler.single_sample_switches turns such a switch off when one sample is selected)
        spec.update({k: v for k, v in {**c, **(family.get(name) or {})}.items() if k in MARK_KEYS})
        if 'default' in spec and spec['default'] is None:
            # a parameter left empty by default takes null too: a block variable whose block this template does not
            # have (no named measure carries its qualifier) is a plain parameter, depth_seed int or null with null =
            # full depth (the decay curves or the registered TAD count composed alone)
            kinds = spec['type'] if isinstance(spec['type'], list) else [spec['type']]
            spec['type'] = kinds if 'null' in kinds else kinds + ['null']
        # a sentence that holds in this family only (what its pooling step does with the value) follows the means
        spec['basis'] = ' '.join([c['means'], *([c['family_notes'][fam['include']]] if fam['include'] in c.get('family_notes', {}) else [])])
        params[name] = spec
    # an override of a parameter this family does not have belongs to another family of the template (a switch
    # only one family reads, e.g. decay_curves); wiring() checks that some family has it
    for name, override in (query.get('parameter_overrides') or {}).items():
        if name in params:
            # an override that names where the default comes from replaces the default the vocabulary gave
            keep = {k: v for k, v in params[name].items() if not ('default_from' in override and k in DEFAULT_KEYS)}
            params[name] = {**keep, **override}
    return params


def _steps(steps, indent):
    lines = []
    for s in steps:
        if 'steps' not in s:
            lines.append(f'{indent}- {flow(s)}')
            continue
        lines += [f'{indent}- id: {s["id"]}', f'{indent}  for_values: {flow(s["for_values"])}', f'{indent}  steps:']
        lines += _steps(s['steps'], indent + '  ')
        lines.append(f'{indent}  outputs: {flow(s["outputs"])}')
    return lines


BETWEEN = 'between_conditions'


def between_delivers(entry, m):
    """The table of two conditions compared with each other (pair_contrast between.tsv, switch between_conditions) of a
    measure judged by pair_contrast: its rows of the measure's analysis, the verdict table's columns."""
    v = m.get('verdict')
    if not isinstance(v, dict) or v.get('by') != 'pair_contrast' or not v.get('result_key'):
        return []
    when = ','.join([BETWEEN] + ([entry['when']] if entry.get('when') else []))
    return [{'quantity': f"{m['title']}: two conditions compared with each other",
             'table': 'pair_contrast/between.tsv',
             'columns': ['branch', 'analysis', 'reference_condition', 'condition', 'across_min', 'margin', 'verdict', 'strength'],
             'where': {'analysis': v['result_key']},
             'note': 'Same judgment as against the control, for two non-control conditions (reference_condition = the first named in between_conditions).',
             'when': when, 'measure': m['measure']}]


def renamed_when(measure, when):
    """A `when` text (switches joined by ,) with each name the way the measure's family has it in this template."""
    return ','.join(RENAMED.get(measure, {}).get(w.strip(), w.strip()) for w in str(when or '').split(',') if w.strip())


def combine_delivers(query, measures, entry):
    """Deliver the comparison recipe's declared decision tables (its combine `delivers`: quantity, columns, note per
    output table, under the combine operator's result directory) on its first course measure."""
    combine = comparison(query.get('comparison')).get('combine')
    if not combine:
        return []
    owner = combine_owner(query, measures)
    if not owner or owner[0] is not entry:
        return []
    return [{'quantity': combine['delivers'][t]['quantity'], 'table': f"{combine['operator']}/{t}.tsv",
             'columns': combine['delivers'][t]['columns'], 'note': combine['delivers'][t]['note'],
             'when': COURSE, 'measure': owner[1]['measure']} for t in combine['outputs']]


def combine_owner(query, measures):
    """(entry, measure, verdict) of the course measure the decision tables belong to: the first named one that has no
    switch of its own (always computed), else the first."""
    coursed = courses(query, measures)
    return next((c for c in coursed if not c[0].get('when')), coursed[0] if coursed else None)


def generated(query, measures, auto=(), ports=None):
    wired, params = wiring(query, measures, ports)
    items, limits = [], list(query.get('template_limits') or [])
    named = query['measures']
    qualifiers = [measures[q] for q in expansions(query, measures, VOCAB) if q in measures]
    if any(_verdicts(measures[m['measure']].get('verdict')) for m in named):
        qualifiers.append(measures['replicate_rule'])
    for entry in named:
        m = measures[entry['measure']]
        for i, d in enumerate(m.get('delivers') or []):
            item = {'quantity': d['quantity'], 'table': d['table'], 'columns': d['columns']}
            if d.get('where'):
                item['where'] = d['where']
            note = d.get('note', '')
            if entry.get('primary') and i == 0:
                note = 'Primary quantity. ' + note
            if note:
                item['note'] = note
            # a switch of the measure's own delivery under the name its family has in this template (qc_cluster_counts)
            own = ','.join(RENAMED.get(m['measure'], {}).get(w.strip(), w.strip())
                            for w in str(d.get('when') or '').split(',') if w.strip())
            # the entry's own switch too: the name its family gives the parameter when two families clash on it (boundary_peak_sets)
            named_when = renamed_when(m['measure'], entry.get('when'))
            grouping = ('saddle_groupings has shared'
                        if m['measure'] == 'reference_pc1' and reference_grouping_gate(query, measures) else None)
            when = [w for w in (named_when, own, grouping) if w]
            if when:
                item['when'] = ','.join(when)
            item['measure'] = m['measure']
            items.append(item)
        items += between_delivers(entry, m)
        items += [dict(d, when=renamed_when(m['measure'], d['when'])) for d in PLOTS.delivers(entry, m)]
        items += [d for e, x, v in courses(query, measures) if e is entry
                  for d in course_delivers(e, x, v, comparison(query.get('comparison'))['readings'])]
        items += combine_delivers(query, measures, entry)
        # the , that joins several switches is syntax; the text says "a and b"
        switch = f"(when {' and '.join(str(entry['when']).split(','))} is given) " if entry.get('when') else ''
        limits += [switch + limit_text(x, params) for x in m.get('limits') or []]
    for q in qualifiers:
        for x in q.get('limits') or []:
            if x.get('per_family'):
                limits += family_limits(query, measures, x, params)
                continue
            limits.append(limit_text(x, params))
    for c in VOCAB['concepts']:
        if c['name'] in params:
            limits += [limit_text(x, params) for x in c.get('limits') or []]
    seen = set()
    limits = [x for x in limits if not (x in seen or seen.add(x))]
    lines = ['delivers:']
    for item in items:
        first = True
        for key, value in item.items():
            lines.append(('- ' if first else '  ') + f'{key}: {flow(value)}')
            first = False
    lines.append('limits:')
    lines += [f'- {flow(x)}' for x in limits]
    # a measure entry's switch under the name its family has in this template when two families clash on it (the
    # entry says peak_sets, the template's parameter is boundary_peak_sets): the library puts these in the entries on
    # load, so the engine reads the switch the template really has
    switches = {e['measure']: renamed_when(e['measure'], e['when']) for e in query['measures']
                if e.get('when') and not e.get('auto')}
    switches = {m: w for m, w in switches.items()
                if w != next(e['when'] for e in query['measures'] if e['measure'] == m)}
    if switches:
        lines.append('measure_switches: ' + flow(switches))
    if auto:
        # entries the template file does not list but the generator adds (the label check): the library joins them to
        # `measures` on load (hicagent.library), so every reader of the measure list sees them
        lines.append('auto_measures:')
        lines += [f'- {flow(e)}' for e in auto]
    return MARK + wired + '\n'.join(lines) + '\n'


def family_limits(query, measures, limit, params):
    """A qualifier limit marked per_family (same_depth: no same-depth check), once per family of the template with a
    same-depth block: its condition read on that family's own seeds parameter (family_seeds), {measures} the titles of
    the family's measures with a same-depth reading."""
    out = []
    for family, entries in families_of(query, measures).items():
        named = [measures[e['measure']]['title'] for e in entries if depth_reading(measures[e['measure']])]
        lists = expansions(dict(query, measures=entries), measures, VOCAB)
        if named and 'same_depth' in lists:
            own = family_seeds(family, lists['same_depth'])
            when = {own: value for value in (limit.get('when') or {}).values()}
            out.append(limit_text({**limit, 'when': when}, params).replace('{measures}', '; '.join(named)))
    return out


def family_depth_seeds(name, params, measures=None):
    """The seeds a measure's same-depth block ran with: its family's own seeds parameter when the template has one
    (family_seeds), else the template's depth_seeds; None for a measure without a same-depth reading."""
    measures = measures or registry()
    if not depth_reading(measures[name]):
        return None
    own = family_seeds(_family_of_measure(name, measures) + '-family', 'depth_seeds')
    return params.get(own, params.get('depth_seeds'))


def depth_off_limits(name, params, measures=None):
    """The per-family same-depth limits (same_depth `per_family`) of a measure whose family's same-depth block was off
    in a run (family_depth_seeds is []), with {measures} its title: what its card says."""
    measures = measures or registry()
    if family_depth_seeds(name, params, measures) != []:
        return []
    if not depth_declared(measures[name])['sensitive']:
        # its expected value does not move with depth: no limit that depth may show in the conclusion (the card head
        # says which branch it read and why: receipt depth_reads)
        return []
    return [x['text'].replace('{measures}', measures[name]['title'])
            for x in measures['same_depth'].get('limits') or [] if x.get('per_family')]


UNIMPLEMENTED = 'not_implemented'
FAMILY_PREFIXES = [c['family'].removesuffix('-family') + '_' for c in VOCAB['scales']]


def named_problems(query, measures):
    """A template's `measures` list against the registry: every name registered, none marked not implemented."""
    problems = []
    for entry in query['measures']:
        m = measures.get(entry['measure'])
        if m is None:
            problems.append(f'{entry["measure"]} named in measures is not registered')
        elif m.get('status') == UNIMPLEMENTED:
            problems.append(f'{entry["measure"]} named in measures is registered as not implemented (missing: {"; ".join(m.get("missing") or [])})')
    return problems


def depth_declared(m, course=False):
    """{sensitive, basis, compares?} of a measure's registry depth_sensitive, as the template's depth_rule carries it
    (the basis is read on the card: receipt depth_reads; `source`, where the basis comes from, stays in the registry).
    compares: the sample pairs its verdict compares besides the reference replicates and the reference against each
    other condition, for the rule's coverage (depth_rule.pairs). Entries are data (depth_rule.KINDS), the engine names
    no parameter: `replicates` (registry depth_sensitive.pairs: the agreement rule, every condition's replicate pairs),
    the entries a verdict declares in its own `compares` (a second baseline: which parameters name its two conditions
    and the switch), and for a time course (the conditions adjacent in COURSE, the order parameter) an ordered_steps
    entry."""
    d = m.get('depth_sensitive') or {}
    v = m.get('verdict')
    compares = ([d['pairs']] if d.get('pairs') else []) + \
        (list(v.get('compares') or []) if isinstance(v, dict) else []) + \
        ([{'kind': 'ordered_steps', 'order': COURSE}] if course else [])
    return {'sensitive': bool(d.get('sensitive')), 'basis': d.get('basis'), **({'compares': compares} if compares else {})}


def compares_problems(measures):
    """A verdict's `compares` entries are read by the depth rule (depth_rule.compare_problems): an entry it cannot read
    would leave a comparison out of the coverage, so it is a problem here, not a silent skip."""
    from hicagent.depth_rule import compare_problems
    return [f'measures/{name}: verdict.compares: {p}' for name, m in measures.items() if isinstance(m.get('verdict'), dict)
            for p in map(compare_problems, m['verdict'].get('compares') or []) if p]


SCOPES = ('genome', 'chromosome_cis')   # whole-map downsampling keeping trans; per-chromosome cis (measures/same_depth.yaml)


def equal_depth_definition_problems(measures):
    """A measure computed at equal depth as part of its definition declares equal_depth_definition: {scope, seeds: how
    many draws its definition takes, reads?: the measure whose draw it reads, basis, source}; it is not also in the
    comparison rule (depth_sensitive); a fragment with a `defined` block draws as many seeds as its measures say."""
    problems = []
    for name, m in measures.items():
        d = m.get('equal_depth_definition')
        if d is None:
            continue
        if not isinstance(d, dict) or not isinstance(d.get('seeds'), int) or d['seeds'] < 1 or not d.get('basis') \
                or not d.get('source') or d.get('scope') not in SCOPES or (d.get('reads') and d['reads'] not in measures):
            problems.append(f'measures/{name}: equal_depth_definition is {{scope: {"|".join(SCOPES)}, seeds: n >= 1, '
                            f'reads?: a measure, basis: ..., source: ...}}, got {d!r}')
            continue
        if m.get('depth_sensitive'):
            problems.append(f'measures/{name}: computed at equal depth by definition, so not in the comparison depth '
                            'rule too (drop depth_sensitive)')
        block = next((s for s in load(SET / 'fragments' / m['fragment'] / 'fragment.yaml').get('steps') or []
                      if s.get('id') == 'defined'), None) if m.get('fragment') else None
        if block and len((block.get('for_values') or {}).get('seed') or []) != d['seeds']:
            problems.append(f"measures/{name}: equal_depth_definition says {d['seeds']} draw(s), the defined block of "
                            f"fragments/{m['fragment']} draws {block['for_values']}")
    return problems


def depth_sensitive_problems(measures):
    """depth_sensitive, the one field of the comparison control (it also wires the same-depth reading: depth_reading),
    is {sensitive: true|false, basis: why, written for the card's reader, source: where that comes from, pairs?:
    replicates} (the plan's depth rule reads it: depth_rule.depth_plan). A descriptive measure (verdict: none) compares
    no conditions, so it is not declared sensitive (a true there is never read); the same_depth qualifier and its old
    roles (primary / check) are not written in the registry: which branch a main number reads is the plan's."""
    problems = []
    for name, m in measures.items():
        if m.get('kind') != 'measure':
            continue
        if any(q == 'same_depth' or (isinstance(q, dict) and 'same_depth' in q) for q in m.get('qualifiers') or []):
            problems.append(f'measures/{name}: same_depth is not written in qualifiers (it follows depth_sensitive; the '
                            "main branch is the plan's choice, no primary / check role)")
        if m.get('reads_branch'):
            problems.append(f'measures/{name}: reads_branch is retired (equal depth by definition: equal_depth_definition)')
        d = m.get('depth_sensitive')
        if d is None:
            continue
        if not isinstance(d, dict) or not isinstance(d.get('sensitive'), bool) or not d.get('basis') or not d.get('source') \
                or d.get('pairs') not in (None, 'replicates'):
            problems.append(f'measures/{name}: depth_sensitive is {{sensitive: true|false, basis: ..., source: ..., pairs?: replicates}}, got {d!r}')
        elif d['sensitive'] and m.get('verdict') == 'none':
            problems.append(f'measures/{name}: descriptive (verdict: none), so not declared depth-sensitive: it compares no '
                            'conditions and the depth rule never reads it')
    return problems


def status_problems(measures):
    """`status` is absent (implemented) or not_implemented, and not_implemented comes with the non-empty `missing` list of what lacks."""
    problems = []
    for name, m in measures.items():
        if 'status' not in m and 'missing' not in m:
            continue
        if m.get('status') != UNIMPLEMENTED:
            problems.append(f'measures/{name}: status is either absent (implemented) or {UNIMPLEMENTED}, got {m.get("status")!r}')
        elif not m.get('missing'):
            problems.append(f'measures/{name}: {UNIMPLEMENTED} needs missing (what is lacking)')
    return problems


# A delivered column whose name says it carries a sign (a change b - a, a log2 ratio, a signed E1): a measure that
# delivers one says which way is positive (sign), so no card shows a signed number without its direction.
SIGNED_COLUMN = re.compile(r'^(delta|delta_.*|.*_delta|max_mean_delta|log2_ratio.*|log2_total_ratio|E1|.*_vs_reference_median)$')
BOUNDARY_SIGN = 'stronger boundary'


def sign_problems(measures):
    """Every measure (kind: measure) says which way its signed numbers point: `sign: none` (counts, fractions, absolute
    differences, classes, levels) or `sign: {positive: what a positive number means, of: [the delivered columns or
    metric values it applies to]}`. Each name in `of` is delivered (a column, or a value a delivered item selects);
    a measure delivering a column whose name says it is signed (SIGNED_COLUMN) is not `none`; every boundary-family
    measure with a sign has positive = stronger boundary (lead 2026-11-15: one direction on one page)."""
    problems = []
    for name, m in measures.items():
        if m.get('kind') != 'measure':
            continue
        sign = m.get('sign')
        delivered = {c for d in m.get('delivers') or [] for c in d.get('columns') or []}
        selected = {str(v) for d in m.get('delivers') or [] for vs in (d.get('where') or {}).values()
                    for v in (vs if isinstance(vs, list) else [vs])}
        signed = sorted(c for c in delivered if SIGNED_COLUMN.match(c))
        if sign is None:
            problems.append(f'measures/{name}: no sign (direction of the sign); write sign: none when unsigned, and '
                            f'sign: {{positive: what a positive number means, of: [columns]}} when signed')
        elif sign == 'none':
            if signed:
                problems.append(f'measures/{name}: sign: none, but it delivers the signed columns {signed}')
        elif not isinstance(sign, dict) or not sign.get('positive') or not sign.get('of'):
            problems.append(f'measures/{name}: sign is none or {{positive: ..., of: [columns]}}, got {sign!r}')
        else:
            missing = [c for c in sign['of'] if c not in delivered | selected]
            if missing:
                problems.append(f'measures/{name}: {missing} in sign.of are not delivered columns or values')
            if _family_of_measure(name, measures) == 'boundary' and not str(sign['positive']).startswith(BOUNDARY_SIGN):
                problems.append(f'measures/{name}: the positive sign of a boundary-family measure always starts with "{BOUNDARY_SIGN}", got "{sign["positive"]}"')
    return problems


# The scale a judged measure's margin and replicate-pair range are in (registry `pair_value`, the number the pair table
# holds for two samples) against the scale of the numbers its card lists (registry `unit`): a reader who sets a plain
# difference of the listed numbers against a log2 ruler reads a wrong answer (two engine answers on the Nakato 2023 time
# course, 2026-11-16). The card says both scales (tools/cards.py _scale_line); a measure that has a verdict and no
# registered scale cannot be rendered.
PAIR_SCALES = (('log2', re.compile(r'\blog2\b')), ('fraction', re.compile(r'^(fraction|share)\b')),
               ('correlation', re.compile(r'\bcorrelation\b')), ('difference', re.compile(r'\b(difference|distance)\b')))


def pair_scale(measure):
    """The kind of scale (log2 / fraction / correlation / difference) of a measure's pair numbers, read from its
    registry pair_value; None when it registers none or one no kind covers."""
    text = str((measure or {}).get('pair_value') or '')
    return next((kind for kind, pattern in PAIR_SCALES if pattern.search(text)), None)


def scale_problems(measures):
    """Every measure judged by pair_contrast or a combined verdict registers the scale of its pair numbers (pair_value, of
    a kind PAIR_SCALES knows) and the unit of the numbers its card lists (unit); every measure with card_value lines
    registers a unit, so no number on a card is printed without a scale."""
    problems = []
    for name, m in measures.items():
        if m.get('kind') != 'measure':
            continue
        verdict = m.get('verdict')
        if judged(verdict):
            if not m.get('pair_value'):
                problems.append(f'measures/{name}: judged by {verdict["by"]} but has no pair_value (the scale of its margin and range)')
            elif pair_scale(m) is None:
                problems.append(f'measures/{name}: pair_value {m["pair_value"]!r} names no scale the card can say (log2 ratio, '
                                f'fraction, correlation, difference or distance)')
        if (judged(verdict) or m.get('card_value')) and not m.get('unit'):
            problems.append(f'measures/{name}: its card prints numbers but the measure has no unit')
        # a level that is itself negative (a slope) reads the other way round from the sign of its change: the card
        # says in words which way it moved (cards._direction_lines)
        words = m.get('direction_words')
        if words is not None and not (isinstance(words, dict) and all(isinstance(words.get(k), str) and words[k] for k in ('higher', 'lower', 'says'))):
            problems.append(f'measures/{name}: direction_words needs higher, lower and says')
        if m.get('card_value') and re.search(r'\bnegative\b', str(m.get('unit') or '')) and words is None:
            problems.append(f'measures/{name}: its unit says the level is negative, so the card must say in words which way a '
                            f'change moved (direction_words: higher, lower, says)')
    return problems


NON_ENGLISH = re.compile(r'[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]')


def non_english(value, where):
    """Return the paths and texts of non-English fields in an entry."""
    if isinstance(value, dict):
        return [(path, text) for key, item in value.items()
                for path, text in non_english(str(key), f'{where}.{key}') + non_english(item, f'{where}.{key}')]
    if isinstance(value, list):
        return [(path, text) for index, item in enumerate(value)
                for path, text in non_english(item, f'{where}[{index}]')]
    return [(where, value)] if isinstance(value, str) and NON_ENGLISH.search(value) else []


def english_problems(entries, kind):
    """Report non-English fields in the library."""
    problems = []
    for name, entry in entries.items():
        found = non_english(entry, name)
        if found:
            shown = ', '.join(f'{where}: {text[:40]}' for where, text in found[:3])
            problems.append(f'{kind}/{name}: {len(found)} non-English field(s) ({shown})')
    return problems


def deprecated_names(root=SET):
    """{name: glossary key} of the names the glossary retires (each term's `deprecated`)."""
    terms = entries('glossary', root)
    return {name: t['key'] for t in terms for name in t.get('deprecated') or []}


def deprecated_problems(root=SET):
    """One problem per line of the set that uses a retired name (any case); only the glossary's `deprecated`
    lines may hold them. Every text file of the set is read: registry, fragments, queries (hand and generated
    parts), operators, checks, tools, references, READMEs."""
    names = deprecated_names(root)
    if not names:
        return []
    pattern = re.compile('|'.join(re.escape(n) for n in sorted(names, key=len, reverse=True)), re.IGNORECASE)
    lower = {n.lower(): k for n, k in names.items()}
    problems = []
    for path in sorted(root.rglob('*')):
        if path.suffix not in ('.yaml', '.yml', '.py', '.md', '.txt') or '__pycache__' in path.parts or not path.is_file():
            continue
        for number, line in enumerate(path.read_text(errors='replace').splitlines(), 1):
            if (root / 'glossary') in path.parents:
                continue
            for hit in pattern.finditer(line):
                problems.append(f'{path.relative_to(root)}:{number}: retired name "{hit.group(0)}" '
                                f'(glossary {lower[hit.group(0).lower()]}; use its English name)')
    return problems


def vocabulary_entries(vocab):
    """{group.name: entry} of every named entry of the vocabulary (concepts, scales, inputs, labels, parameter sets),
    for the English check."""
    return {f"{group}.{e['name']}": e for group in ('concepts', 'scales', 'inputs', 'labels', 'parameter_sets')
            for e in (load_variants() if group == 'parameter_sets' else vocab.get(group) or [])}


def set_files(kind):
    """{name: parsed file} of every fragment or query of the set (fragments/*/fragment.yaml, queries/*/query.yaml),
    for the English check."""
    folder = {'fragment': 'fragments', 'query': 'queries'}[kind]
    return {path.parent.name: load(path) or {} for path in sorted((SET / folder).glob(f'*/{kind}.yaml'))}


def source_problems(measures):
    """Every measure says where its definition comes from: source: {paper: [file names of references/papers/]: the
    publication that first defined the quantity or the method it is read with, tool: the function and output
    column it is computed with}. A measure this library defines itself (a replicate rule, a pair contrast) names
    the paper of the quantity it compares and its own operator as the tool."""
    papers = {p.stem: load(p) for p in sorted((SET / 'references' / 'papers').glob('*.yaml'))}
    problems = []
    for name, m in measures.items():
        if m.get('kind') != 'measure':
            continue
        src = m.get('source')
        if not isinstance(src, dict) or not src.get('paper') or not src.get('tool'):
            problems.append(f'measures/{name}: source must be {{paper: [file names of references/papers/], tool: function '
                            f'/ output column}}, got {src!r}')
            continue
        keys = src['paper'] if isinstance(src['paper'], list) else [src['paper']]
        unknown = [k for k in keys if k not in papers]
        if unknown:
            problems.append(f'measures/{name}: source.paper {unknown} not in references/papers/')
    return problems


# Attach the optional label screen to cross-condition comparisons. The plan recommends it by design (D119).
LABEL_CHECK = 'label_check'
LABEL_CHECK_MEASURES = ('sample_grouping', 'condition_separation')


def label_check_entries(query, measures):
    """The entries a query gains for the label check: none when no named measure is judged across conditions
    (a pair_contrast verdict); else those of sample_grouping and condition_separation it does not name itself (a
    composition naming condition_separation alone still gets the labels line of sample_grouping)."""
    named = {e['measure'] for e in query['measures']}
    if not any(_verdicts(measures[e['measure']].get('verdict')) for e in query['measures']):
        return []
    return [{'measure': m, 'when': LABEL_CHECK, 'auto': LABEL_CHECK} for m in LABEL_CHECK_MEASURES if m not in named]


BATCH_CHECK = 'batch_check'
BATCH_CHECK_MEASURES = ('library_batches',)


def batch_check_entries(query, measures):
    """The entries a query gains for the batch check, on the same condition as the label check: a named measure is
    judged across conditions (a pair_contrast verdict). Its own switch, so a plan whose label check is off (a
    condition with one sample) still looks at the library composition."""
    named = {e['measure'] for e in query['measures']}
    if not any(_verdicts(measures[e['measure']].get('verdict')) for e in query['measures']):
        return []
    return [{'measure': m, 'when': BATCH_CHECK, 'auto': BATCH_CHECK} for m in BATCH_CHECK_MEASURES if m not in named]


def render_query(path, measures, problems):
    text = path.read_text()
    head = text.split(MARK)[0]
    query = yaml.safe_load(head)
    named = named_problems(query, measures)
    if not named:
        named = [x for f, entries in families_of(query, measures).items()
                 for x in switch_problems(dict(query, measures=entries), measures, f)]
    if named:
        problems += [f'{path}: {p}' for p in named]
        return text
    auto = label_check_entries(query, measures) + batch_check_entries(query, measures)
    query = dict(query, measures=query['measures'] + auto)
    new = head.rstrip('\n') + '\n' + generated(query, measures, auto)
    for step in yaml.safe_load(new).get('steps', []):
        if step.get('operator') != 'pair_contrast':
            continue
        key = step['params'].get('result_key')
        verdicts = [v for m in measures.values() for v in _verdicts(m.get('verdict'))]
        match = [v for v in verdicts if v.get('result_key') == key]
        if not match:
            problems.append(f'{path}: verdict step {step["id"]} has result_key {key} with no registered verdict')
            continue
        for k in VERDICT_KEYS:
            expected = {**match[0], **comparison(query.get('comparison')).get('contrast', {})}.get(k)
            if step['params'].get(k) != expected:
                problems.append(f'{path}: verdict step {step["id"]} has {k}={step["params"].get(k)}, the registry says {match[0].get(k)}')
    return new


def _verdicts(v):
    if not isinstance(v, dict):
        return []
    found = [v] if v.get('by') == 'pair_contrast' else []
    for value in v.values():
        found += _verdicts(value)
    return found


def render_parameters(path, text, means, problems):
    """Each `  name: {...}` line under `parameters:`: basis starts with the vocabulary's means."""
    out, inside = [], False
    for line in text.splitlines(keepends=True):
        if not line.startswith(' '):
            inside = line.startswith('parameters:')
        if inside and line.startswith('  ') and not line.startswith('   ') and ': {' in line:
            name, spec = line.strip().split(': ', 1)
            if name not in means:   # <family>_<concept> (combine()): the concept, for that family
                name = next((name.removeprefix(p) for p in FAMILY_PREFIXES if name.removeprefix(p) in means), name)
            if name not in means:
                problems.append(f'{path}: parameter {name} is not in the vocabulary')
            else:
                spec = yaml.safe_load(spec)
                basis = spec.get('basis') or ''
                if not basis.startswith(means[name]):
                    spec['basis'] = means[name]
                    line = f'  {line.strip().split(": ", 1)[0]}: {flow(spec)}\n'
        out.append(line)
    return ''.join(out)

# ---- Runtime composition: the engine's compose entry calls these (src/hicagent/composing.py). ----

def _fragment_reads(name, seen=None):
    """The `$parameters` the steps of fragment `name` and of the fragments it includes read."""
    seen = set() if seen is None else seen
    path = SET / 'fragments' / str(name) / 'fragment.yaml'
    if name in seen or not path.is_file():
        return set()
    seen.add(name)
    steps = load(path).get('steps') or []
    found = set(re.findall(r'\$([A-Za-z_]\w*)', json.dumps(steps)))
    for step in steps:
        if isinstance(step.get('include'), str):
            found |= _fragment_reads(step['include'], seen)
    return found


def own_parameters(m):
    """The parameters a measure itself names: a legacy measure's `open` list, a D95 measure's declared runtime slots
    (under a list concept's list name) and its `switches`. The composer reads these (the measure's own switch, the parameters its question
    states), not the selections and switches its fragment merely reads."""
    entries = m.get('parameters')
    if not isinstance(entries, dict):
        return list(m.get('open') or [])
    lists = {c['name']: c['list'] for c in VOCAB['concepts'] if c.get('list')}
    # the switches naming the measure turns on (`switches`, a legacy measure's switch in `open`): never parameters
    return [*(lists.get(k, k) for k, e in entries.items() if '.' not in k and e.get('level') == 'runtime_slot'),
            *(m.get('switches') or [])]


def settable(m):
    """The parameters a call may set for a measure. A legacy measure lists them (`open`). A measure that declares
    `parameters` (D95) has its runtime slots (under a list concept's list name) and the fragment parameters it does not
    declare, which the engine's load check allows only for selections, switches and the depth seeds."""
    entries = m.get('parameters')
    if not isinstance(entries, dict):
        return list(m.get('open') or [])
    lists = {c['name']: c['list'] for c in VOCAB['concepts'] if c.get('list')}
    names = {c['name'] for c in VOCAB['concepts']} | set(lists.values())
    out = own_parameters(m)
    frags = [m.get('fragment'), *[o.get('fragment') for o in m.get('secondary_outputs') or []]]
    reads = sorted(set().union(*(_fragment_reads(f) for f in frags if f)))
    declared = set(entries) | {lists.get(k, k) for k in entries}
    for ref in reads:
        ref = 'depth_seeds' if ref == 'depth_seed' else ref
        if ref not in declared and ref in names | {'depth_seeds'} and ref not in out:
            out.append(ref)
    return out


def _switch_of(m, family):
    """The family switch a measure sits under: the `when` of the family output that exports its output, else of the
    family's include of its fragment (e.g. boundary_peak_fraction -> peak_sets), else the vocabulary switch among its
    `open` parameters (a verdict over the family's tables, e.g. a combined verdict)."""
    fragment = load(SET / 'fragments' / family / 'fragment.yaml')
    alias = {s['include']: s['as'] for s in fragment['steps'] if 'include' in s}
    switches = {c['name'] for c in VOCAB['concepts'] if c.get('switch')}
    verdict = next((p for p in own_parameters(m) if p in switches), None)
    def with_verdict(own):
        # a combined verdict on a measure under its own switch needs both
        return f'{own},{verdict}' if combined(m.get('verdict')) and verdict and verdict != own else own
    for o in fragment['outputs'].values():
        if m['fragment'] in alias and o['from'] == f"{alias[m['fragment']]}.{m['output']}" and _switch(o.get('when')):
            # several switches: the first is the family's include of the fragment; an on/off switch after it that
            # the output also needs (replicate_differences: similarity and same_depth) is named too, so naming the
            # measure turns both on
            names = list(_switch_names(o['when']))
            onoff = {c['name'] for c in VOCAB['concepts'] if c.get('switch') and c.get('unit') == 'switch'}
            # The label screen is a separate opt-in when a measure is named directly.
            return with_verdict(','.join([names[0], *[n for n in names[1:] if n in onoff and n != LABEL_CHECK]]))
    own = next((_switch(s.get('when')) for s in fragment['steps'] if s.get('include') == m['fragment']), None)
    return with_verdict(own) if own else verdict


def _words(text):
    """Lower-case words, plural -s dropped (boundaries -> boundary, peaks -> peak)."""
    import re
    out = set()
    for w in re.split(r'[^0-9a-z]+', text.lower()):
        if w.endswith('ies') and len(w) > 4:
            w = w[:-3] + 'y'
        elif w.endswith('s') and not w.endswith('ss') and len(w) > 3:
            w = w[:-1]
        if w:
            out.add(w)
    return out


def user_says(m):
    """A measure's phrasings as users ask for it: user_says is one text or a list of English phrasings."""
    said = m.get('user_says') or []
    return [said] if isinstance(said, str) else list(said)


def said_names(m):
    """English measure title, aliases and user phrasings."""
    return [x for x in [m.get('title'), *(m.get('aliases') or []), *user_says(m)] if x]


def resolve(names):
    """{name: the registered measure it names, or None}. A name names a measure when it is the measure's name (any
    case; spaces or hyphens for underscores) or one of its said_names (title, aliases, user_says; any case); else
    when one measure's said_names contain it or are contained in it; else when every word of a measure's name is
    among its words (the measure with the most such words; a tie names none): "boundary insulation change" ->
    boundary_insulation_change."""
    measures = {n: m for n, m in registry().items() if m.get('kind') == 'measure'}
    found = {}
    for name in names:
        text = name.strip()
        low = text.lower()
        key = low.replace(' ', '_').replace('-', '_')
        exact = [n for n, m in measures.items() if key == n or low in (s.lower() for s in said_names(m))]
        loose = [n for n, m in measures.items() if any(low in s.lower() or s.lower() in low for s in said_names(m))]
        words = _words(text)
        wordy = sorted((-len(_words(n)), n) for n in measures if _words(n) <= words)
        if len(wordy) > 1 and wordy[0][0] == wordy[1][0]:
            wordy = []
        found[name] = exact[0] if exact else loose[0] if len(loose) == 1 else wordy[0][1] if wordy else None
    return found


def named_in(text):
    """The registered measures a whole request names, in registry order: the rules of resolve() applied to a text
    rather than to one name. A measure is named when its name (any case; spaces or hyphens for underscores) or one
    of its said_names (title, aliases, user_says, in whatever language they are written) appears in the text, or
    when every word of its name is among the text's words ("does loop strength drop" names loop_strength). No
    partial or similarity match."""
    import re
    low = text.lower()
    flat = re.sub(r'[\s-]+', '_', low)
    words = _words(text)
    found = []
    for n, m in registry().items():
        if m.get('kind') != 'measure':
            continue
        if n in flat or any(t.lower() in low for t in said_names(m)) or _words(n) <= words:
            found.append(n)
    return found


def measure_phrases(names):
    """Each named measure's title and user_says (how a user asks for it): what a saved composition of these measures
    answers, in the registry's own words (engine: saved_compose.describe)."""
    measures = registry()
    return [t for n in names for t in (measures[n].get('title'), *user_says(measures[n])) if t]


def measure_names():
    return [n for n, m in registry().items() if m.get('kind') == 'measure']


def nearest(name, names):
    """Up to three registered measure names for a name that names none: most words of the name shared, then most
    words shared with the said_names (title, aliases, user_says), then closest spelling."""
    import difflib
    measures = registry()
    words = _words(name)
    key = name.strip().lower().replace(' ', '_').replace('-', '_')

    def said(n):
        m = measures.get(n) or {}
        return _words(' '.join(said_names(m)))
    return [n for *_, n in sorted((-len(_words(n) & words), -len(said(n) & words),
                                   -difflib.SequenceMatcher(None, key, n).ratio(), n) for n in names)[:3]]


def complete(names, measures, bound=()):
    """A caller's measure list as template entries: (entries, added, problems). An entry is a name or
    {measure, primary?}; a name may also be what resolve() reads (title, user_says, "boundary retention"). Each problem names the measure: not registered (with the closest registered names) or
    registered as not implemented (with what it lacks). Added, before the measures that need them: the reference
    object a named family reads (registry `feeds`), the verdict a combined verdict combines with (`to_reference`),
    and for a family a derived measure reads but no named measure is in, the measure registered on the fragment that
    holds the output it reads (provider()); the measures a named one lists `alongside` are entries too, but not `added`
    (they count as asked: computed and carded).
    Each entry's switch (`when`) is the one its family puts it under (_switch_of)."""
    entries = [dict(e) if isinstance(e, dict) else {'measure': e} for e in names]
    said = resolve([e['measure'] for e in entries if e['measure'] not in measures])
    for e in entries:
        if said.get(e['measure']):
            e['measure'] = said[e['measure']]
    known = [n for n, m in measures.items() if m.get('kind') == 'measure']
    problems = []
    for e in entries:
        m = measures.get(e['measure'])
        if m is None or m.get('kind') != 'measure':
            problems.append({'measure': e['measure'], 'what': 'not registered', 'closest': nearest(e['measure'], known)})
        elif m.get('status') == UNIMPLEMENTED:
            problems.append({'measure': e['measure'], 'what': 'registered as not implemented', 'missing': m.get('missing') or []})
        elif _family_of_measure(e['measure'], measures) == NO_FAMILY:
            # computed by a template written by hand only (arrowhead-call): a composition has no family for it
            problems.append({'measure': e['measure'], 'what': 'computed by a template, not composed by name',
                             'templates': hand_templates(m)})
    if problems:
        return entries, [], problems
    added = []
    def put(name, before, move=False, dependency=False):
        at = next((i for i, e in enumerate(entries) if e['measure'] == name), None)
        if at is None:
            entries.insert(entries.index(before), {'measure': name, **({'dependency': True} if dependency else {})})
            added.append(name)
        elif move and at > entries.index(before):
            # named after the measure that combines it: the combined verdict reads it, so it goes first
            entries.insert(entries.index(before), entries.pop(at))
    by_key = {m['verdict']['result_key']: n for n, m in measures.items()
              if isinstance(m.get('verdict'), dict) and m['verdict'].get('result_key')}
    for e in list(entries):
        v = measures[e['measure']].get('verdict')
        if combined(v):
            put(by_key[v['to_reference']], e, move=True)
    for e in list(entries):
        d = measures[e['measure']].get('derived')
        for value in (d or {}).get('reads', {}).values():
            family, name = value.split('.', 1)
            if family == d['runs_in'] or family in families_of({'measures': entries}, measures):
                continue
            put(provider(family, name, measures), e)
    template_inputs = {i['name'] for i in VOCAB['inputs']} | {'matrices'}
    feeds = {i: n for n, m in measures.items() for i in (m.get('feeds') or {})}
    for family, part in families_of({'measures': list(entries)}, measures).items():
        for i in load(SET / 'fragments' / family / 'fragment.yaml')['inputs']:
            if i not in template_inputs and i not in bound and i in feeds:
                put(feeds[i], part[0], dependency=feeds[i] == 'reference_pc1')
    # `alongside`: a measure listed beside this one by default (the dataset's own TAD annotations beside any domain
    # measure); it sits under its family's switch, which the dataset's registry turns on or leaves off
    for e in list(entries):
        for other in measures[e['measure']].get('alongside') or []:
            if all(x['measure'] != other for x in entries) and measures[other].get('status') != UNIMPLEMENTED:
                # not in `added`: it is asked for by default, like a named measure; `alongside` marks it as not
                # named by the caller (its switch left off by the dataset is no reason to stop, compiler.silent_measures)
                entries.append({'measure': other, 'alongside': e['measure']})
    # `side_evidence`: read beside the measures that list it (P(s) beside the loop measures; the lead 11-15: computed by
    # default, not only when named). Asked like a named measure; its family is a side family (wiring: the main
    # family's names stay as in its template alone)
    for e in list(entries):
        for other in measures[e['measure']].get('side_evidence') or []:
            if all(x['measure'] != other for x in entries) and measures[other].get('status') != UNIMPLEMENTED:
                entries.append({'measure': other, 'side': True})
    for family, part in families_of({'measures': entries}, measures).items():
        for e in part:
            when = _switch_of(measures[e['measure']], family)
            if when:
                e['when'] = when
            else:
                e.pop('when', None)
    return entries, added, problems


def hand_templates(m):
    """The templates written by hand (no generated part) whose steps include the measure's fragment."""
    found = []
    for path in sorted((SET / 'queries').glob('*/query.yaml')):
        text = path.read_text()
        if MARK in text:
            continue
        if any(s.get('include') == m['fragment'] for s in yaml.safe_load(text).get('steps') or []):
            found.append(path.parent.name)
    return found


def provider(family, output, measures):
    """The one measure registered on the family include that makes `output` (compartment-family.tracks ->
    compartment_sign): what a composition adds so that a derived measure's other family is there."""
    fragment = load(SET / 'fragments' / family / 'fragment.yaml')
    head = fragment['outputs'][output]['from'].split('.')[0]
    include = next(s['include'] for s in fragment['steps'] if s.get('as') == head)
    found = [n for n, m in measures.items() if m.get('kind') == 'measure' and m.get('fragment') == include
             and not m.get('derived') and not m.get('feeds')]
    if len(found) != 1:
        raise ValueError(f'{family}.{output}: not exactly one measure is registered on fragment {include} ({found}), cannot add it')
    return found[0]


def measure_selection(request, measures=None):
    """Complete a measure list and read its switches without generating steps."""
    global VOCAB
    VOCAB = load_vocabulary()
    measures = registry() if measures is None else measures
    texts = [e if isinstance(e, str) else e['measure'] for e in request['measures']]
    said = resolve([t for t in texts if t not in measures])
    entries, added, problems = complete(request['measures'], measures, request.get('bind', ()))
    out = {'entries': entries, 'added': added, 'problems': problems, 'families': {},
           'resolved': {t: m for t, m in said.items() if m}, 'switched_on': []}
    if problems:
        return out
    # the label check a cross-condition comparison carries (label_check_entries), before the switches and the
    # equal-depth rule below read the entries
    entries += label_check_entries({'measures': entries}, measures) + batch_check_entries({'measures': entries}, measures)
    head = {'format': 1, 'kind': 'query', 'name': request['name'],
            'title': request.get('title') or request['question'], 'question': request['question'], 'requires': []}
    head.update({k: request[k] for k in ('qualifiers', 'parameter_overrides', 'template_limits', 'comparison', 'implementation', 'run_help') if request.get(k)})
    # a measure the caller names asks for itself: the on/off switch it sits under defaults to on in the composed
    # template (named alone with the switch off, it delivered nothing: 2026-11-15, lead). Measures a template file
    # names stay under switches off by default, and so does an entry that carries its own switch (`when`: a
    # template's measure list composed again); a list switch (peak_sets, condition_order…) takes names, not on.
    # Only an on/off switch (vocabulary unit switch) is turned on; a switch that takes values (threshold
    # numbers, merge_samples sample names, cluster_counts) was set to ["enabled"] here and every such compose
    # failed to compile (match-exp out-ae620e2: 14 of C's 50); its measures get a note saying what to give.
    switches = {c['name'] for c in VOCAB['concepts'] if c.get('switch') and c.get('unit') == 'switch'}
    valued = {c['name']: c for c in VOCAB['concepts'] if c.get('switch') and c.get('unit') != 'switch'}
    asked = {e if isinstance(e, str) else e['measure'] for e in request['measures']
             if isinstance(e, str) or 'when' not in e} | set(out['resolved'].values())
    on, give = {}, {}
    for e in entries:
        for gate in sorted(_gates(e.get('when'))):   # a set: the notes' order changed with the hash seed
            if e['measure'] in asked and gate not in (request.get('parameter_overrides') or {}):
                if gate in switches:
                    on.setdefault(gate, []).append(e['measure'])
                elif gate in valued:
                    give.setdefault(gate, []).append(e['measure'])
    if on:
        head['parameter_overrides'] = {**(head.get('parameter_overrides') or {}),
                                       **{gate: {'default': SWITCH_ON} for gate in on}}
    out['switched_on'] = [{'switch': gate, 'measures': names,
                           'note': f"switch {gate} turned on for the named {', '.join(names)} (give {gate}=[] to leave it off)"}
                          for gate, names in on.items()] + \
                         [{'switch': gate, 'measures': names,
                           'note': f"the named {', '.join(names)} count only when {gate}=[{valued[gate]['unit'].removesuffix(' list')}...] is given"
                                   f" ({valued[gate]['means'].removeprefix('Switch: ')})"}
                          for gate, names in give.items()]
    # what the caller named is what is asked: the measures added for them (a position set, a combined verdict's main
    # verdict) are computed only as far as the named ones read them (ASKED; the plan lists the rest with its time),
    # and so are the family's other measures the generated steps would compute too (flow review 11-15: domain count
    # alone composed 109 steps, the domain strength's included, against 61 through the template's measures=). A
    # template's measure list (entries, not names) with nothing added composes to that template, every measure asked.
    if added or any(isinstance(e, str) for e in request['measures']):
        head['parameter_overrides'] = {**(head.get('parameter_overrides') or {}),
                                       ASKED: {'default': [e['measure'] for e in entries if e['measure'] not in added]}}
    head['measures'] = entries
    query = dict(head, bind=request.get('bind', ()))
    out['families'] = {f.removesuffix('-family'): [e['measure'] for e in part]
                       for f, part in families_of(query, measures).items()}
    named = [x for f, part in families_of(query, measures).items()
             for x in switch_problems(dict(query, measures=part), measures, f)]
    chosen, choice_notes, refused = choice_overrides(families_of(query, measures), measures, asked,
                                                     set(request.get('parameter_overrides') or {}))
    if named:
        out['problems'] = [{'measure': None, 'what': x} for x in named]
        return out
    out['choices_refused'] = refused
    if chosen:
        head['parameter_overrides'] = {**(head.get('parameter_overrides') or {}), **chosen}
        out['switched_on'] += choice_notes
    out['head'] = head
    return out


def compose(request):
    """Generate the ordinary query fields and typed port targets for a group of measure includes."""
    measures = registry()
    out = measure_selection(request, measures)
    if out['problems']:
        return out
    head = out.pop('head')
    query = dict(head, bind=request.get('bind', ()))
    ports = out['ports'] = {}
    text = generated(query, measures, ports=ports)
    rendered = yaml.load(render_parameters(request['name'], text, vocabulary()[1], out['problems']),
                         Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
    out['query'] = {**head, **rendered}
    # plots=["enabled"] is taken by every composition (COMPOSE_HOW): one whose measures register no plot still
    # declares it, so the call compiles and the plan lists plots as given but read by no step (nothing to draw)
    if 'plots' not in out['query'].setdefault('parameters', {}):
        concept = next(c for c in VOCAB['concepts'] if c['name'] == 'plots')
        out['query']['parameters']['plots'] = {'type': concept['type'], 'default': concept['defaults']['default'],
                                               'basis': concept['means']}
    return out


SWITCH_ON = ['enabled']   # a vocabulary switch is on when given [enabled] (each switch's means: Switch: given [enabled] …)


def switch_values(params):
    """(params, notes, problems) for a composed call: a vocabulary switch given true or false reads as [enabled] or
    []; a list of names (peak_sets, anchor_sets, condition_order…) given true or false is a problem, with what to write
    (the agent wrote a list switch as true, Sonnet self-test 2026-11-14)."""
    global VOCAB
    VOCAB = load_vocabulary()
    switches = {c['name'] for c in VOCAB['concepts'] if c.get('switch')}
    lists = {c['list']: c for c in VOCAB['concepts'] if c.get('list')}
    out, notes, problems = dict(params or {}), [], []
    for name, value in (params or {}).items():
        if not isinstance(value, bool):
            continue
        if name in switches:
            out[name] = SWITCH_ON if value else []
            notes.append(f'{name}={str(value).lower()} read as a switch: {json.dumps(out[name])}')
        elif name in lists:
            c = lists[name]
            problems.append({'where': f'params.{name}', 'what': f'{name} is a list of {c.get("unit", "names")}, not the switch value {str(value).lower()}',
                             'hint': f'{c["means"]} To use it give a list of names (like [name]); to leave it off give [].'})
    return out, notes, problems


def _family_of_measure(name, measures):
    try:
        return next(iter(families_of({'measures': [{'measure': name}]}, measures))).removesuffix('-family')
    except (ValueError, StopIteration, KeyError, FileNotFoundError):
        return NO_FAMILY


def preset_values(name, parameters, families):
    """(values, notes, problems) of a named parameter set (vocabulary `parameter_sets` by name or one of its `aliases`,
    e.g. custardpy_defaults, also called lab pipeline) for one composed
    template: parameters = its parameters, families = {family: named measures} (composer's `families`). Each value
    of the set names a concept and its family; it goes to the template parameter that concept is called there:
    a family's scale is bin_size in a one-family template and <family>_bin_size with several (the scale's own name);
    another concept is <family>_<concept> when two families' specs clashed, else its own name. Values of families the
    template does not have, and values `only_with` measures none of which is named, are left out (said in notes). The caller's own params win over these (the engine merges)."""
    sets = {s['name']: s for s in load_variants()}
    aliases = {a: s['name'] for s in sets.values() for a in s.get('aliases') or []}
    name = aliases.get(name, name)
    if name not in sets:
        known = [f"{n} ({s['title']}" + ''.join(f', also called {a}' for a in s.get('aliases') or []) + ')' if s.get('title') else n
                 for n, s in sets.items()]
        return {}, [], [{'where': 'preset', 'what': f'no parameter set {name}',
                         'hint': 'parameter sets: ' + '; '.join(known) if sets else 'this asset library registers no parameter set'}]
    shown = f"{sets[name]['title']} ({name})" if sets[name].get('title') else name
    have = {f.removesuffix('-family') for f in families}
    named = {n for names in (families.values() if isinstance(families, dict) else []) for n in names}
    scales = {c['name']: c['family'].removesuffix('-family') for c in VOCAB['scales']}
    values, used, skipped = {}, [], []
    for v in sets[name]['values']:
        family = v['family'].removesuffix('-family')
        if family not in have or (v.get('only_with') and not set(v['only_with']) & named):
            skipped.append(v['concept'])
            continue
        if v['concept'] in scales:
            # bin_size alone, or beside a family added only for the label check (the template keeps its own name)
            candidates = ['bin_size'] if len(have) == 1 else [v['concept'], 'bin_size']
        else:
            candidates = [f"{family}_{v['concept']}", v['concept']]
        target = next((c for c in candidates if c in parameters), None)
        if target is None:
            skipped.append(v['concept'])
            continue
        values[target] = v['value']
        used.append(f"{target}={json.dumps(v['value'], ensure_ascii=False)} ({v['basis']})")
    notes = [f'parameter set {shown}: ' + '; '.join(used)] if used else [f'parameter set {shown}: none of its values applies to these measures']
    if skipped:
        notes.append(f'parameter set {shown}, not used here (the template lacks the family or parameter, or no measure using it is named): ' + ', '.join(dict.fromkeys(skipped)))
    gaps = sets[name].get('not_available') or []
    if gaps:
        notes.append(f'parameter set {shown}, not available in the new library: ' + '; '.join(g['what'] for g in gaps))
    return values, notes, []


# The measure catalog: every implemented measure one line (name | title: user_says), grouped by family. One level
# because match experiment B (Sonnet, the same 50 entries, two runs each; library/BATCH-1115.md) found one level 34
# and 34 right, two levels 31 and 33, two levels with the shown questions' families expanded 32 and 32. The two-level
# layout, the expansion and measures(family=…) were removed after it (lead 2026-11-15; to compare again, restore them
# from commit 0314966). The one level stays the page while it fits the engine's page budget (planning.PAGE_BUDGET);
# measure_index and measure_catalog(family) are only the fallback of a catalog over it (initial interaction
# 2026-11-16: a library ten times this size has a catalog of ~120k characters, past what the client shows).
COMPOSE_HOW = ('Compose by measure name: compose(measures=[name, ...]); the position sets or intermediates a family needs and the '
               'main verdict a combined verdict needs are added automatically. A measure under a parameter counts only when that '
               'parameter is given: a switch as ["enabled"] (true also reads as on), peak sets, samples, thresholds, condition '
               'order and the like as a list of names or values. For plots add plots=["enabled"] (each named measure that registers '
               'a default plot draws it; the plan lists the plot tables, and says when no measure has one).')


def _catalog_groups():
    """({family: [measure names]}, [unimplemented names], registry) over the implemented measures."""
    global VOCAB
    VOCAB = load_vocabulary()
    measures = registry()
    groups, unimplemented = {}, []
    for name, m in measures.items():
        if m.get('kind') != 'measure':
            continue
        if m.get('status') == UNIMPLEMENTED:
            unimplemented.append(name)
            continue
        groups.setdefault(_family_of_measure(name, measures), []).append(name)
    return groups, unimplemented, measures


def measure_catalog(family=None):
    """The registered measures for an agent choosing what to compose: one line per implemented measure
    (name | title: what the user asks) under a heading per family; the measures registered as not implemented are named
    on one closing line. family: only that family's lines (the engine asks for one when the whole catalog is over its
    page budget, composing.catalog; an unknown family is an error naming the families)."""
    groups, unimplemented, measures = _catalog_groups()
    if family is not None and family not in groups:
        raise ValueError(f'Unknown measure family {family!r}; families: ' + ', '.join(groups))
    shown = {family: groups[family]} if family is not None else groups
    lines = ['Measures that can be composed, by family (name | what it is: how the user says it). ' + COMPOSE_HOW]
    named = list(dict.fromkeys(p for names in shown.values() for n in names for p in asked_in_question(measures[n])))
    if named:
        said = question_concepts()
        lines.append('Set in the question (named in [...] on a measure\'s line; pass them in params): '
                     + '; '.join(f'{p}: {said[p]}' for p in named) + '.')
    for f, names in shown.items():
        lines += [f'[{f}]'] + [_described(n, measures) for n in names]
    if unimplemented and family is None:
        lines.append(f"[not implemented, cannot be composed; what is missing is in measures/<name>.yaml] {', '.join(unimplemented)}")
    return '\n'.join(lines)


def measure_index(names=True):
    """The catalog's first level, for when the whole catalog is over the engine's page budget (composing.catalog):
    each family with its count and, with names, its measure names (no description; measures(family=…) gives the
    family's lines, describe(names=[measure]) one measure in full)."""
    groups, unimplemented, _ = _catalog_groups()
    lines = [f'[{f}] {len(ns)} measures' + (': ' + ', '.join(ns) if names else '') for f, ns in groups.items()]
    if unimplemented:
        lines.append(f'[not implemented] {len(unimplemented)}' + (': ' + ', '.join(unimplemented) if names else ''))
    return '\n'.join(lines)


def measure_units(names):
    """{measure: {unit, sample_unit, pair_value}} as the registry states them, for the plan draft's "read in" column
    (composing.measure_units): what scale a number is on before it is read (K5 of the v4 time course read a log2
    pair value as a linear fraction)."""
    measures = registry()
    return {n: {k: measures[n][k] for k in ('unit', 'sample_unit', 'pair_value') if measures[n].get(k)}
            for n in names if n in measures}


def measure_texts():
    """{measure: the texts it goes by (name, title, aliases, user_says)}: what a page ranks measures by (find_short)."""
    groups, _, measures = _catalog_groups()
    return {n: ' \n '.join([n, measures[n].get('title') or '', *(measures[n].get('aliases') or []), *user_says(measures[n])])
            for ns in groups.values() for n in ns}


def _described(name, measures):
    """A measure's catalog line: name | title: its first user_says (the English one), then the registry's catalog_note
    (e.g. which switch turns it on)."""
    m = measures[name]
    # a measure without a verdict (verdict none or absent) only describes; a judged one (pair_contrast, a combined verdict,
    # a written rule) says nothing extra
    notes = [x for x in ('descriptive only' if not isinstance(m.get('verdict'), dict) else None, m.get('catalog_note')) if x]
    asked = asked_in_question(m)
    return (f"{name} | {m['title']}: {(user_says(m) or [''])[0]}" + ''.join(f' ({x})' for x in notes)
            + (f" [{', '.join(asked)}]" if asked else ''))


NO_FAMILY = 'no family'   # catalog heading of measures outside every family
QUESTION = 'in_question'   # vocabulary: a parameter users state in the question itself (its text explains it)


def question_concepts():
    """{the name a caller writes (a concept's list name when it has one): its in_question text}."""
    return {c.get('list', c['name']): c[QUESTION] for c in VOCAB['concepts'] if QUESTION in c}


def asked_in_question(m):
    """The parameters of a measure that change the question itself (vocabulary in_question): those among its
    `open` parameters, and condition_order when it gets the generic time course (has_course)."""
    said = question_concepts()
    names = [p for p in own_parameters(m) if p in said]
    if COURSE in said and COURSE not in names and has_course(m):
        names.append(COURSE)
    return names


def question_problems(vocab):
    """A parameter flagged in_question must say, in English, what it sets (non-empty text) and have its meaning."""
    return [f"vocabulary {c['name']}: in_question needs one non-empty English sentence" for c in vocab['concepts']
            if QUESTION in c and not (isinstance(c[QUESTION], str) and c[QUESTION].strip() and c.get('means'))]


def names():
    """{name: kind} of the names this set registers beyond the engine's (templates, fragments, operators, types):
    every measures/ entry (kind measure, qualifier or verdict_rule) and every vocabulary parameter set
    (kind parameter_set). describe(names=[name]) answers each with name_page(name)."""
    out = {n: m.get('kind', 'measure') for n, m in registry().items()}
    out.update({p.stem: 'comparison' for p in (SET / 'comparisons').glob('*.yaml')})
    out.update({s['name']: 'parameter_set' for s in load_variants()})
    return out


def parameter_sets():
    """Every registered parameter set with its values (concept, family, value, basis, only_with) and what the
    set's original pipeline does that this set cannot."""
    return [{'name': s['name'], 'means': s.get('means', ''), 'values': s.get('values') or [],
             'not_available': s.get('not_available') or [],
             'use': f'compose(measures=[...], preset="{s["name"]}", plan_only=true); params given in the same call win'}
            for s in load_variants()]


_HEADS = {}


def _head(path):
    """A template's hand-written part (above MARK), parsed once per file version (path, size, mtime); read only."""
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _HEADS:
        _HEADS[key] = yaml.safe_load(path.read_text().split(MARK)[0]) or {}
    return _HEADS[key]


def _templates_naming(name):
    """[(template, its entry for the measure)] for the question templates that name a measure."""
    out = []
    for path in sorted((SET / 'queries').glob('*/query.yaml')):
        head = _head(path)
        for e in head.get('measures') or []:
            if e.get('measure') == name:
                out.append((path.parent.name, e))
    return out


def name_page(name):
    """describe(names=[name])'s page for a name in names(): a measure (what it is, how a user asks for it, what can be
    set, its limits, the templates that name it and under which switch, and the compose call); a qualifier or a
    verdict rule (its registry entry); a parameter set (its values with their sources, and how to apply it)."""
    kinds = names()
    if kinds.get(name) == 'comparison':
        return dict(name=name, kind='comparison', **comparison(name))
    if kinds.get(name) == 'parameter_set':
        return {'name': name, 'kind': 'parameter_set', **next(s for s in parameter_sets() if s['name'] == name)}
    m = registry()[name]
    if m.get('kind') != 'measure':
        return {'name': name, 'kind': m.get('kind'), **{k: v for k, v in m.items() if k not in ('kind',)}}
    vocab = load_vocabulary()
    concepts = {c['name']: c for c in vocab['concepts']}
    family = _family_of_measure(name, registry())
    switch = _switch_of(m, family + '-family') if family != NO_FAMILY else None
    page = {'name': name, 'kind': 'measure', 'family': family,
            **{k: m[k] for k in ('title', 'says', 'user_says', 'unit', 'primary', 'secondary', 'fixed', 'bias',
                                  'baselines', 'qualifiers', 'catalog_note') if m.get(k)},
            'status': m.get('status', 'implemented'),
            'depth': depth_statement(m),
            'settable': {p: concepts.get(p, {}).get('means', '') for p in settable(m)},
            'limits': [x['text'] for x in m.get('limits') or []],
            'delivers': [{'quantity': d.get('quantity'), 'table': d.get('table')} for d in m.get('delivers') or []],
            'templates': [{'template': t, **({'switch': e['when']} if e.get('when') else {}),
                           **({'primary': True} if e.get('primary') else {})} for t, e in _templates_naming(name)]}
    if m.get('status') == UNIMPLEMENTED:
        page['compose'] = 'not implemented: cannot be composed yet (see the registry entry for what it lacks)'
        return page
    if family != NO_FAMILY:
        result = compose({'name': name, 'question': name, 'measures': [name]})
        template = result['query']
        slots = {n: spec['type'] for n, spec in template['inputs'].items()}
        family_inputs = load(SET / 'fragments' / (family + '-family') / 'fragment.yaml')['inputs']
        for feeder in registry().values():
            for slot in feeder.get('feeds', {}):
                if slot in family_inputs:
                    slots[slot] = family_inputs[slot]['type']
        page['slots'] = slots
        page['ports'] = {port: template['outputs'][out]['type'] for port, out in result['ports'][name].items()}
    call = f'compose(measures=["{name}"], plan_only=true)'
    if switch:
        unit = concepts.get(switch, {}).get('unit')
        value = '["enabled"]' if unit == 'switch' else '[...]'
        call = f'compose(measures=["{name}"], params={{"{switch}": {value}}}, plan_only=true)'
        page['switch'] = {'name': switch, 'means': concepts.get(switch, {}).get('means', ''),
                          'give': 'an on/off switch: ["enabled"]' if unit == 'switch' else f'a list of {unit or "values"}'}
    page['compose'] = call + '; drop plan_only to run. Other measures can be named in the same list.'
    return page


# ---- library rules that read the whole set (python assets/tools/render.py --check). A problem line starts with the
# rule's id in brackets, so a caller (a test, a person) names the rule, not its wording: [operator-sources],
# [notes-verbs]. The generated-parts rule prints "differs from the generated text:" per file (see main).

def operator_specs(root=SET):
    """{operator name: (file name, spec)} of every operators/*.yaml (a file is {operators: {...}} or the mapping itself).
    An operator with `methods:` gives one entry per method, `<name> (method <m>)`, with the spec that method sees (the
    shared part and its own fields; library/load.py method_spec)."""
    out = {}
    for path in sorted((root / 'operators').glob('*.yaml')):
        doc = load(path) or {}
        for name, spec in (doc.get('operators') or doc).items():
            if not isinstance(spec.get('methods'), dict):
                out[name] = (path.name, spec)
                continue
            shared = {k: v for k, v in spec.items() if k != 'methods'}
            for method, own in spec['methods'].items():
                seen = dict(shared, **{k: v for k, v in own.items() if k != 'params'})
                seen['params'] = {**(shared.get('params') or {}), **(own.get('params') or {})}
                out[f'{name} (method {method})'] = (path.name, seen)
    return out


def operator_source_problems(root=SET):
    """[operator-sources] an operator's `sources` goes into its version (library/load.py), so every module its
    implementation imports (directly or through another module of the set) must be listed there, or a change in that
    module reuses jobs made with the old code; a listed file that is gone fails loading. Listing more than needed is
    allowed (_common.py and the _chromnames.py it imports are always hashed)."""
    import ast
    from functools import cache
    ops = root / 'operators'

    @cache
    def imports(name):
        found = set()
        for node in ast.walk(ast.parse((ops / name).read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                found |= {node.module.split('.')[0] + '.py'} if node.module else {a.name + '.py' for a in node.names}
        return {m for m in found if (ops / m).exists()}

    def closure(name):
        seen, todo = set(), [name]
        while todo:
            for module in imports(todo.pop()) - seen:
                seen.add(module)
                todo.append(module)
        return seen - {name, '_common.py', '_chromnames.py'}

    problems = []
    for name, (file, spec) in operator_specs(root).items():
        listed = set(spec.get('sources') or [])
        impl = spec['impl'].partition(':')[0]
        # a script entry in another language (impl: <file>.R) imports no module of the set
        missing = closure(impl) - listed if (ops / impl).exists() and impl.endswith('.py') else set()
        gone = {x for x in listed if not (ops / x).exists()}
        if missing or gone:
            problems.append(f'[operator-sources] operators/{file} {name}: not listed {sorted(missing)}, gone {sorted(gone)}')
    return problems


def operator_reference_problems(root=SET):
    """[operator-reference] script checksums and line locators must identify a script."""
    problems = []
    for name, (file, spec) in operator_specs(root).items():
        reference = spec.get('reference') or {}
        for entry in (reference, *(reference.get('related') or [])):
            script = (entry.get('script') or '').lower()
            if (entry.get('script_sha256') or entry.get('sha256') or entry.get('lines')) and (
                    not script or script.startswith('written in this library') or 'doi.org/' in script):
                problems.append(f'[operator-reference] operators/{file} {name}: identify the script for its hash or lines')
    return problems


def _when_names(when):
    """The parameter names a `when` mentions: `$name` in a step's `when` (string, list, {not: ...}), bare names in a
    delivered item's comma list (`a, not b`)."""
    text = json.dumps(when)
    return set(re.findall(r'\$(\w+)', text)) or {w for w in re.findall(r'[A-Za-z_]\w*', ' '.join(str(when or '').split(',')))
                                                if w != 'not'}


def _verb_gates(steps, operators, inherited=frozenset(), root=SET):
    """Parameter names in the `when` of every step (and of the blocks and includes around it) that runs one of the
    operators, through nested blocks and included fragments."""
    out = set()
    for step in steps or []:
        here = inherited | _when_names(step.get('when')) if step.get('when') else inherited
        if step.get('operator') in operators:
            out |= here
        if step.get('include'):
            path = root / 'fragments' / step['include'] / 'fragment.yaml'
            if path.exists():
                out |= _verb_gates((load(path) or {}).get('steps'), operators, here, root)
        if step.get('steps'):
            out |= _verb_gates(step['steps'], operators, here, root)
    return out


def named_in_text(root=SET):
    """{phrase: {operator names}}: the words that name a verb (operator spec `named_in_text`) in a template's text."""
    named = {}
    for name, (_, spec) in operator_specs(root).items():
        for phrase in spec.get('named_in_text') or []:
            named.setdefault(phrase, set()).add(name.split(' (method ')[0])
    return named


def notes_verb_problems(root=SET):
    """[notes-verbs] a delivered quantity's note that names a verb (an operator's `named_in_text` words, such as
    "cooltools dots" or "registered loop calls") is only true when the plan runs that verb. Every template with such a
    note is planned (plan only) on the synthetic dataset `toy`, with its defaults and with each switch that gates a
    step running the verb or the note's item, on and off; the plan's own text_warnings are the problems. A plan that
    does not complete is not a problem: it has no text to check (a default plan that fails prints a `note:`)."""
    named = named_in_text(root)
    if not named:
        return []
    candidates = {}
    for path in sorted((root / 'queries').glob('*/query.yaml')):
        query = load(path) or {}
        items = [i for i in query.get('delivers') or [] if any(p in str(i.get('note', '')) for p in named)]
        if items:
            candidates[path.parent.name] = (query, items)
    if not candidates:
        return []
    try:
        registry = _planning_registry(root)
        plan_root = _planning_root(root, registry)
    except Exception as error:   # hicagent or the synthetic dataset is missing
        return [f'[notes-verbs] cannot plan the templates {sorted(candidates)}: {type(error).__name__}: {error}']
    jobs = []
    for name, (query, items) in candidates.items():
        verbs = {op for phrase in named if any(phrase in str(i.get('note', '')) for i in items) for op in named[phrase]}
        names = _verb_gates(query.get('steps'), verbs, root=root) | {n for i in items for n in _when_names(i.get('when'))}
        switches = sorted(n for n in names if str((query.get('parameters') or {}).get(n, {}).get('basis', '')).startswith('Switch'))
        asked = sorted({i['measure'] for i in items if i.get('measure')})   # plan only what the noted quantities need
        jobs += [(plan_root, registry, name, query, {**given, 'measures': asked}, given)
                 for given in [{}] + [{n: v} for n in switches for v in ([], ['enabled'])]]
    # each plan reads the whole set again (about a second); several processes, each with its own workspace
    import multiprocessing
    with multiprocessing.get_context('fork').Pool(min(7, len(jobs))) as pool:
        results = pool.map(_plan_job, jobs, chunksize=1)
    if plan_root != root:
        import shutil
        shutil.rmtree(plan_root.parent, ignore_errors=True)
    problems, seen = [], set()
    for (_, _, name, _, _, given), out in zip(jobs, results):
        if out['status'] != 'completed':
            if not given:   # a switch turned off may leave nothing to plan; the default plan failing leaves the template unchecked
                first = out['errors'][0] if out['errors'] else {}
                print(f"note: notes-verbs: {name} not planned by default ({first.get('where')}: {first.get('what')}); not checked")
            continue
        for w in out['text_warnings']:
            if (name, w['quantity'], w['phrase']) not in seen:
                seen.add((name, w['quantity'], w['phrase']))
                problems.append(f"[notes-verbs] queries/{name}/query.yaml {given or 'by default'}: the note of "
                                f"{w['quantity']!r} names {w['phrase']!r} ({', '.join(w['verbs'])}), which the plan does not run")
    return problems


def _planning_registry(root):
    """The registry directory with dataset toy: the active registry's when it has one, else the synthetic one of
    tests/helpers/synthetic.py (four samples, two conditions), written to a temporary directory."""
    import importlib.util
    import tempfile
    from hicagent_config import Config, registry_file
    config = Config()
    try:
        if registry_file(config.registry, 'toy').exists():
            return str(config.registry)
    except ValueError:   # the registry is one file of another dataset
        pass
    helper = root.parent / 'tests' / 'helpers' / 'synthetic.py'
    if not helper.is_file():
        # Registered assets are staged away from the engine checkout. The
        # bundled planning fixtures stay with that checkout, not each revision.
        from hicagent.api import ROOT
        helper = ROOT / 'tests' / 'helpers' / 'synthetic.py'
    spec = importlib.util.spec_from_file_location('synthetic_for_render', helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return str(module.synthetic_registry(Path(tempfile.mkdtemp(prefix='render-check-'))))


def _planning_root(root, registry):
    """The library the templates are planned in: root, or, when root does not register toy's assembly (the synthetic
    synth1 is in no shipped set), a temporary copy of root with that assembly added from the engine checkout's
    test-only set tests/asset-sets/synth, next to the synthetic registry it comes with. The copy is only planned in."""
    import shutil
    import tempfile
    from hicagent_config import registry_file
    from hicagent.library.sets import entities
    assembly = (load(registry_file(registry, 'toy')) or {}).get('assembly')
    if not assembly or assembly in entities(root / 'references', 'assemblies'):
        return root
    from hicagent.api import ROOT
    fixture = ROOT / 'tests' / 'asset-sets' / 'synth' / 'references'
    if assembly not in entities(fixture, 'assemblies'):
        return root   # planning reports the missing assembly as before
    copy = Path(tempfile.mkdtemp(prefix='render-check-')) / 'library'
    shutil.copytree(root, copy, symlinks=True)
    shutil.copytree(fixture, copy / 'references', dirs_exist_ok=True)
    return copy


_PLANNERS = {}


def _plan_job(job):
    """(status, errors, text_warnings) of the plan-only run of one template with given parameters, on dataset toy.
    A condition the caller must name (e.g. treated) is filled with the dataset's two conditions."""
    import tempfile
    from hicagent.compiler import compile_query
    from hicagent.dataset import Dataset
    from hicagent.library import load as load_library
    from hicagent.workspace.store import FileStore
    root, registry, name, query, params, _ = job
    key = (str(root), registry)
    if key not in _PLANNERS:
        work = Path(tempfile.mkdtemp(prefix='render-check-'))
        _PLANNERS[key] = (load_library(root), Dataset('toy', registry), FileStore(work / 'ws'))
    library, dataset, store = _PLANNERS[key]
    conditions = ['Treatment', 'Control']
    required = {k: conditions[i % 2] for i, k in enumerate(sorted(
        k for k, v in (query.get('parameters') or {}).items()
        if v.get('default') is None and 'default_from' not in v and 'condition' in str(v.get('type'))
        and 'given by the caller' in str(v.get('basis', ''))))}
    # A self-check compiles the candidate directly: opening a workspace here
    # would register it and re-enter the validation that called this check.
    out = compile_query(library, dataset, store, name, params={**required, **params},
                        base=root / 'queries' / name)
    return {'status': 'needs_input' if out['errors'] or out['needs'] else 'completed',
            'errors': out['errors'], 'text_warnings': out['text_warnings']}


def main(check):
    measures = registry()
    vocab, means = vocabulary()
    problems, changed = (status_problems(measures) + shared_default_problems(measures) + depth_sensitive_problems(measures) + compares_problems(measures) + equal_depth_definition_problems(measures) + sign_problems(measures) + scale_problems(measures) + source_problems(measures)
                         + english_problems(measures, 'measures') + english_problems(vocabulary_entries(vocab), 'vocabulary')
                         + english_problems(set_files('fragment'), 'fragments')
                         + english_problems(set_files('query'), 'queries')
                         + english_problems({'glossary': {'terms': entries('glossary')}}, 'glossary')
                         + question_problems(vocab)), []
    targets = {}
    for q in sorted((SET / 'queries').glob('*/query.yaml')):
        if 'measures' in (load(q) or {}):
            targets[q] = 'query'
    for name in vocab['applies_to']['fragments']:
        targets[SET / 'fragments' / name / 'fragment.yaml'] = 'fragment'
    for path, kind in targets.items():
        old = path.read_text()
        new = render_query(path, measures, problems) if kind == 'query' else old
        new = render_parameters(path, new, means, problems)
        yaml.safe_load(new)
        if new != old:
            changed.append(str(path.relative_to(SET)))
            if not check:
                path.write_text(new)
    # after rendering, so the generated parts written above are read too
    problems += deprecated_problems()
    problems += operator_source_problems() + operator_reference_problems() + notes_verb_problems()
    for p in problems:
        print('problem:', p)
    for c in changed:
        print(('differs from the generated text:' if check else 'rewritten:'), c)
    return 1 if problems or (check and changed) else 0


if __name__ == '__main__':
    sys.exit(main('--check' in sys.argv))
