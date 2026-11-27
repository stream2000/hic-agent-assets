"""Find introduces the engine guide and the dataset, lists questions and matching measures, and links to library.tsv.

The hard facts: each condition's samples and their count, a control without replicates, single-sample conditions, the
registered time axis with each point's samples, the other facts the registry records per sample, the registered external sets with the parameter that takes each kind,
how a file the user brings is declared, the parameter sets; then the runs already made in this workspace and the
previous request's.

This set's find page, registered in assetset.yaml (`response: tools/find_short.py:short_page`); the engine calls it
with planning.plan_context(templates=False) and tools.layered (the set's listing.layered for this library and dataset).

The glossary reading (_concepts, terms) stays here: catalog's keyword filter expands a keyword with it."""
import json
from pathlib import Path

import yaml

_CACHE = {}


def _names(term):
    """English display names, including names given in parentheses."""
    import re
    name = term.get('en', '')
    inner = re.findall(r'\(([^)]*)\)', name)
    outer = re.sub(r'\([^)]*\)', ' ', name)
    return [part for text in (outer, *inner) for word in re.split(r' / |,| and ', text)
            if len(part := ' '.join(word.split()).lower()) > 1]


def _entries(root, rel):
    """The entries of one entity directory of the set (one YAML file per entry), in file-name order."""
    return [yaml.safe_load(p.read_text()) for p in sorted((Path(root) / rel).glob('*.yaml'))]


def _vocabulary(root):
    """The vocabulary as {section: [entries]} from vocabulary/<section>/<name>.yaml."""
    folder = Path(root) / 'vocabulary'
    return {d.name: _entries(root, f'vocabulary/{d.name}') for d in sorted(folder.iterdir()) if d.is_dir()}


def _concepts(root):
    """Cache the glossary's English aliases and component concepts."""
    import re
    text = ''.join(p.name + '\0' + p.read_text() + '\0' for p in sorted((Path(root) / 'glossary').glob('*.yaml')))
    key = ('concepts', str(root), text)
    if key not in _CACHE:
        doc = {'terms': _entries(root, 'glossary')}
        owner = {alias.lower(): term.get('match', term['key'])
                 for term in doc['terms'] for alias in term.get('aliases', [])}
        for term in doc['terms']:
            if term.get('aliases'):
                for alias in _names(term):
                    owner.setdefault(alias, term.get('match', term['key']))
        whole = {word.lower() for term in doc['terms'] for word in term.get('whole', [])}

        def pattern(aliases):
            choices = '|'.join(map(re.escape, sorted(aliases, key=lambda alias: (-len(alias), alias))))
            return re.compile(r'(?<![a-z0-9])(' + choices + r')(?:s|es)?(?![a-z0-9])') if choices else re.compile(r'(?!)')

        info = {}
        for alias, concept in owner.items():
            parts = set()
            if alias not in whole and re.search(r'[\s/]', alias):
                others = pattern(word for word, kind in owner.items() if kind != concept)
                parts = {owner[word] for word in _aliases_in(alias, others)}
            info[alias] = concept, parts
        _CACHE[key] = pattern(owner), info
    return _CACHE[key]


def _aliases_in(text, pattern):
    """Match whole aliases, recognising identifiers with underscores and hyphens."""
    return pattern.findall(text.lower().replace('_', ' ').replace('-', ' '))


def terms(text, concepts):
    """Collect each matching alias's concept and its component concepts."""
    pattern, info = concepts
    return {concept for alias in _aliases_in(text, pattern) for concept in (info[alias][0], *info[alias][1])}


def _dataset(data):
    sets = {}
    for name, r in data['external_sets'].items():
        # the factor a peak set measures and the condition it comes from (registry declare.factor, a3020c1)
        said = ', '.join(x for x in (r.get('factor'), r.get('condition')) if x)
        key = (r['type'], tuple(r.get('parameters') or []))
        sets.setdefault(key, []).append(name + (f' ({said})' if said else ''))
    reference = data['defaults'].get('reference_condition')
    # each kind of set with the parameter that takes its names, so a set is chosen by name (anchor_sets=["…"]),
    # not written as "kind:name"; a file the registry does not have is declared in the same call
    listed = '; '.join(f"{kind} ({' or '.join(p + '=[name]' for p in params)}): {', '.join(names)}"
                       if params else f"{kind}: {', '.join(names)}" for (kind, params), names in sets.items())
    return [f"Dataset {data['name']} ({data['assembly']}); its control condition {reference}; chromosomes {', '.join(data['chroms'])}. "
            + GUIDE,
            *_other_datasets(data),
            'Conditions: ' + '; '.join(f"{c} ({_count(info['samples'])}: {', '.join(info['samples'])})" for c, info in data['conditions'].items()),
            *_replicate_lines(data, reference),
            'External sets: ' + (listed or 'none'),
            *_grouping_lines(data),
            *_other_facts(data)] + _time_line(data)


# Other datasets named on the page, and conditions named for each; the rest are counted.
OTHER_DATASETS = 8
OTHER_CONDITIONS = 16


def _other_datasets(data):
    """The other datasets registered beside this one (planning.plan_context: Dataset.other_datasets), one entry each
    with its assembly, species, sample count and conditions. Every tool takes dataset=<name>, and this page, describe,
    catalog, compose and run read one dataset at a time, so a page that did not say they exist left them unreachable:
    the facts above are only this dataset's. Nothing is said when the registry holds no other."""
    others = data.get('other_datasets') or []
    if not others:
        return []

    def entry(o):
        kind = ', '.join(x for x in (o.get('assembly'), o.get('species')) if x)
        conditions = o['conditions']
        shown = ', '.join(conditions[:OTHER_CONDITIONS]) + (f', … ({len(conditions)} in all)' if len(conditions) > OTHER_CONDITIONS else '')
        return (f"{o['name']} ({kind + '; ' if kind else ''}{_count(range(o['samples']))}"
                + (f'; conditions {shown}' if conditions else '') + ')')
    return ['Other datasets registered here (find, describe, catalog, compose, run and the other tools take dataset=<name>; '
            'the facts below are this dataset only): ' + '; '.join(entry(o) for o in others[:OTHER_DATASETS])
            + (f'; … {len(others) - OTHER_DATASETS} more' if len(others) > OTHER_DATASETS else '') + '.']


def _other_facts(data):
    """The sample fields the registry records beyond the engine's own, as written, one line per field with the samples
    each value applies to (planning.plan_context: Dataset.other_facts); the page adds no reading of them."""
    facts = data.get('other_facts') or []
    return (['Other registered facts (per sample, as the registry records them; the engine does not use them):',
             *(f'- {line}' for line in facts)] if facts else [])


def _grouping_lines(data):
    """The registry's grouping (sample table columns that split the samples): the values and their sample counts."""
    return [f"Registered grouping (sample table column {column}): " + '; '.join(f"{v} ({n} samples)" for v, n in groups.items())
            + '. A template with two sides takes them from it: treated_groups=[values], comparison_groups=[values].'
            for column, groups in (data.get('grouping') or {}).items()]


def _count(samples):
    return f"{len(samples)} sample{'s' if len(samples) != 1 else ''}"


def _replicate_lines(data, reference):
    """What the verdicts can stand on, said before any question is chosen (a hard fact of the data, not of a
    template): a control without two samples has no replicate variation to read a change against, and a condition
    with one sample is judged against the other side's replicate pairs only ([single sample side])."""
    out = []
    control = (data['conditions'].get(reference) or {}).get('samples') or []
    if reference and len(control) < 2:
        out.append(f"The control {reference} has {_count(control)}: there is no variation between control replicates, so "
                   "changes are described but not judged against replicate variation.")
    single = [c for c, info in data['conditions'].items() if c != reference and len(info['samples']) == 1]
    if single:
        out.append(f"One sample only: {', '.join(single)}. Quantities within each sample are computed; a comparison with it is "
                   "judged against the other side's replicate pairs only, flagged [single sample side].")
    return out


def _time_line(data):
    """The registered time axis, its groups in order with their sample counts, for a time course: condition_order is
    the caller's list of conditions in order (the control may go first, for the step from it); none on the page
    without a time axis."""
    axis = data.get('time_axis')
    if not axis:
        return []
    on = [g for g, _ in axis['order']]
    groups = axis.get('groups') or {}
    off = [c for c in data['conditions'] if c not in on and not any(g.startswith(c + '_') for g in on)]
    single = [g for g in on if len(groups.get(g) or []) == 1]
    return [f"Time axis ({axis['field']}, {axis['unit']}): "
            + ' < '.join(f'{g} ({t}' + (f", {_count(groups[g])}" if g in groups else '') + ')' for g, t in axis['order'])
            + (f"; not on the axis: {', '.join(off)}" if off else '')
            + ('; every time point has one sample: each comparison is judged against the other side\'s replicate pairs only ([single sample side])' if single and len(single) == len(on)
               else f"; one sample only at {', '.join(single)} ([single sample side])" if single else '')
            + '. For a trend along it give condition_order=[conditions in order] (the control first to include the step'
              ' from it); every measure marked condition_order in the catalog then also reports its trend.']


def _parameter_sets(root):
    """One line from the vocabulary: the named parameter sets (parameter_sets) and how to apply one (compose(preset=…)).
    verify-custardpy match check (11-15): ss-2 ("with the lab's usual parameters") asked the user back, the first page did not say
    a parameter set exists. Names only: a set is passed by its name, and describe gives its values and their sources.
    (How a user's own file is declared is in the guide, USAGE.md.)"""
    sets = _entries(root, 'variants')   # the registered variants (D95 rule 4; formerly vocabulary/parameter_sets)
    if not sets:
        return []
    return ['Parameter sets (applied as a whole when the user asks for a named pipeline or their usual parameters: '
            'compose(measures=[…], preset="<name>"); describe(names=["<name>"]) gives the values and their sources): '
            + ', '.join(s['name'] for s in sets) + '.']


# The engine's guide (describe(names=["usage"])), one clause of the dataset line: the page names it instead of repeating it.
GUIDE = 'Guide (how the engine works and how to read its results): describe(names=["usage"]).'
# The runs already made shown on the first page, latest first; the rest are counted (a long session otherwise grows the
# page with every run: 4.7k at the first message, 11.6k at the eleventh in the core-set B sessions, 11-19).
EARLIER = 8



def short_page(question, context, tools):
    from hicagent.planning import history_section, previous_section
    root = context['assets']['root']
    data = context['dataset']
    lines = ['This dataset (hard facts: what any plan here stands on):',
             *_dataset(data), *_parameter_sets(root), '']
    if context['earlier']:
        earlier = history_section(context['earlier'], rows=True, every=True)
        lines += ['Already run in this workspace (latest first; the values the caller set; where delivered):',
                  *(line + (f"; delivered in {row['delivery_folder']}" if row.get('delivery_folder') else '')
                    for line, row in earlier[:EARLIER]),
                  *([f'… {len(earlier) - EARLIER} older runs: detail(run_id=...) reads any of them.']
                    if len(earlier) > EARLIER else []), '']
    if context['history']:
        lines += previous_section(context['history']) + ['']
    lines += tools.layered()
    return {'page': '\n'.join(lines).rstrip()}
