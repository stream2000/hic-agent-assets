"""The layered set's first page (find(question=<the user's words>)): one line pointing to how to choose and the rules
(listing.USAGE: the server instructions every client receives at connection, and describe(names=["usage"]); the page
does not repeat them), this dataset's hard facts, the runs already made (the latest EARLIER), and then every
registered question and measure, one line each, in the catalog's fixed order and never ranked (listing.compact; one
line per family once the lists pass listing.COMPACT_BUDGET).

Why the lists are here and unranked (design decision F1, 11-19): without them every
message read catalog(kind="questions") and part of catalog(kind="measures") before choosing (median 30k characters
before the first plan in the core-set B sessions); a lexical ranking held the needed measures or question for 20 of 23
covered requests (the misses: close variants crowding out the measure asked for) and led gap requests with neighbours
that do not answer them. The user's 11-16 rule (lists in
a fixed order, never scored) stands.

The hard facts: each condition's samples and their count, a control without replicates, single-sample conditions, the
registered time axis with each point's samples, the other facts the registry records per sample, the registered external sets with the parameter that takes each kind,
how a file the user brings is declared, the parameter sets; then the runs already made in this workspace and the
previous request's.

This set's find page, registered in assetset.yaml (`response: tools/find_short.py:short_page`); the engine calls it
with planning.plan_context(templates=False) and tools.compact (the set's listing.compact for this library and dataset).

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


def _set_params(root):
    """{external set type: every list parameter that selects sets of that type} from the vocabulary's inputs
    (e.g. peak_set -> [annotation_density_sets, peak_sets]); each reads the sets for its own analysis, so none is
    preferred and the order is the inputs' file-name order."""
    vocab = _vocabulary(root)
    out = {}
    for item in vocab.get('inputs') or []:
        spec = item.get('spec') or {}
        chosen = (spec.get('select') or {}).get('external_sets')
        if not (isinstance(chosen, str) and chosen.startswith('$')):
            continue
        # an input may take sets of several types (signal_intervals: [boundary_set, domain_set, ...]): it is listed
        # under each (a list as one key crashed every find, 11-21)
        kinds = spec.get('type')
        for kind in (kinds if isinstance(kinds, list) else [kinds]):
            if chosen[1:] not in out.get(kind, []):
                out.setdefault(kind, []).append(chosen[1:])
    return out


def _dataset(data, root):
    sets = {}
    for name, r in data['external_sets'].items():
        # the factor a peak set measures and the condition it comes from (registry declare.factor, a3020c1)
        said = ', '.join(x for x in (r.get('factor'), r.get('condition')) if x)
        sets.setdefault(r['type'], []).append(name + (f' ({said})' if said else ''))
    reference = data['defaults'].get('reference_condition')
    # each kind of set with the parameter that takes its names, so a set is chosen by name (anchor_sets=["…"]),
    # not written as "kind:name"; a file the registry does not have is declared in the same call
    chooses = _set_params(root)
    listed = '; '.join(f"{kind} ({' or '.join(p + '=[name]' for p in chooses[kind])}): {', '.join(names)}"
                       if kind in chooses else f"{kind}: {', '.join(names)}" for kind, names in sets.items())
    return [f"Dataset {data['name']} ({data['assembly']}); its control condition {reference}; chromosomes {', '.join(data['chroms'])}",
            *_other_datasets(data),
            'Conditions: ' + '; '.join(f"{c} ({_count(info['samples'])}: {', '.join(info['samples'])})" for c, info in data['conditions'].items()),
            *_replicate_lines(data, reference),
            'External sets: ' + (listed or 'none'),
            *_grouping_lines(data),
            *_other_facts(data),
            'A file the user gives (BED peaks, BEDPE loops, a boundary table) that the registry does not have: add '
            'external_sets={name: declaration} to run or compose to import it in the same call, then put the name in the '
            'matching parameter above; how to write a declaration: describe(names=["external_sets"]); a BED or BEDPE without '
            'a header needs no options.'] + _time_line(data)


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


def _parameter_sets(root, one_line=False):
    """One line from the vocabulary: the named parameter sets (parameter_sets) and how to apply one (compose(preset=…)).
    verify-custardpy match check (11-15): ss-2 ("with the lab's usual parameters") asked the user back, the first page did not say
    a parameter set exists. (How a user's own file is declared is _dataset's last line.)"""
    sets = _entries(root, 'variants')   # the registered variants (D95 rule 4; formerly vocabulary/parameter_sets)
    if not sets:
        return []
    if one_line:
        # presentation layered (audit item 8): a line per set, its name and where the values are
        return ['Parameter sets (applied as a whole when the user asks for a named pipeline or their usual parameters; '
                'compose(measures=[…], preset="<name>", plan_only=true); describe(names=["<name>"]) gives the values and their sources):',
                *(f"- {s['name']}: {s.get('title', s['name'])}" for s in sets)]
    return ['Parameter sets (applied as a whole when the user asks for a named pipeline or their usual parameters): '
            + '; '.join(f"{s.get('title', s['name'])} ({s['name']}): {s['means']}" for s in sets)
            + f" Write compose(measures=[…], preset=\"{sets[0]['name']}\", plan_only=true); the plan page lists each value "
              "and where it comes from; values given in params take precedence; every value of each set: describe(names=[\"preset\"])."]


# The usage text is the server instructions (mcp_server.instructions); the page names it instead of repeating it.
USAGE_POINTER = ('How to use the library and its three rules: this server\'s instructions (the same text: '
                 'describe(names=["usage"])); every name you use comes from a list or a describe page.')
# The runs already made shown on the first page, latest first; the rest are counted (a long session otherwise grows the
# page with every run: 4.7k at the first message, 11.6k at the eleventh in the core-set B sessions, 11-19).
EARLIER = 8


REMINDER = ('For each part: where its quantity has more than one measure below, say in your plan review why the one you '
            'plan suits this question and data; if it is not the one labelled field standard, describe that one first.')


def short_page(question, context, tools):
    from hicagent.planning import history_section, previous_section
    root = context['assets']['root']
    data = context['dataset']
    layered = getattr(tools, 'layered', None)
    lines = ([REMINDER, ''] if layered else []) + [USAGE_POINTER, '', 'This dataset (hard facts: what any plan here stands on):',
             *_dataset(data, root), *_parameter_sets(root, one_line=bool(layered)), '']
    if context['earlier']:
        earlier = history_section(context['earlier'], rows=True, every=True)
        lines += ['Already run in this workspace (latest first; the values the caller set; where delivered):',
                  *(line + (f"; delivered in {row['delivery_folder']}" if row.get('delivery_folder') else '')
                    for line, row in earlier[:EARLIER]),
                  *([f'… {len(earlier) - EARLIER} older runs: detail(run_id=...) reads any of them.']
                    if len(earlier) > EARLIER else []), '']
    if context['history']:
        lines += previous_section(context['history']) + ['']
    if layered:
        # presentation layered: the measures that answer the quantities the request names (listing.layered), the rest in library.tsv
        lines += ['The library (fixed order, nothing ranked; describe(names=[...]) gives any one in full):', *layered()]
    elif getattr(tools, 'compact', None):
        # every question and measure, one line each, fixed order, never ranked (decision F1, interaction 11-19)
        lines += ['The library (fixed order, nothing ranked; describe(names=[...]) gives any one in full, '
                  'catalog(kind=...) the full rows and filters):', *tools.compact()]
    elif getattr(tools, 'lists', None):
        lines += ['The library (decide how to fetch from this):', *tools.lists()]
    return {'page': '\n'.join(lines).rstrip()}
