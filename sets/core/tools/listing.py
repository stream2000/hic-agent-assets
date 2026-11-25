"""The layered set's pages for choosing what to compute (user 2026-11-16: three layers, nothing ranked):
- USAGE: how to choose and the rules, rules first. One text for the server instructions and describe(names=["usage"]);
  the first page (find_short.short_page) points to it.
- listing(): the list of measures and the list of questions, everything by default, in a fixed order (family, then
  name), never ranked or scored. A row holds only what choosing needs; how to switch, parameters, fixed choices, bias,
  baselines, limits, delivered tables and steps are on the describe page or the plan. What this dataset lacks is said
  on the row ("missing: peak_sets"), the row is not hidden. Optional filters narrow the list (family, needs, verdict,
  keywords with the glossary's synonyms, each keyword its own group of hits). Over the page budget the list folds to
  one line per family, and family= opens one.
- search(): the measures whose entries match the words of a phrase, ranked by how many of its words (and glossary
  concepts) they match; the engine's coverage lists them as candidates for a part no measure answers.
- compact(): the same two lists as find's first page shows them, one line per question and per measure, while both
  fit in COMPACT_BUDGET; above it one line per family.
- same_measures(): the compose plan's check that a question computes the same measures (or these and more) and gives
  something more.
Registered in assetset.yaml (`listing: tools/listing.py`); the engine calls it from finding.listing."""
import difflib
import json
import re
from pathlib import Path

import yaml

TOOLS = Path(__file__).resolve().parent
SET = TOOLS.parent
MARK = '# ---- generated below by'
KINDS = ('measures', 'questions')

# I-text (attitude, 2026-11-24): facts and routes, not orders. Three hard rules, each with its reason; the rest is
# information. The library is the lab's standard prior, not the boundary of the analysis.
USAGE = '\n'.join([
    'How to use this library.',
    'What it is: the lab\'s standard, defined way to compute these things. Each measure names its method and source, '
    'its parameters with where each value comes from and the standard alternatives, and what it cannot judge on given '
    'data. Use it where it fits; change it with params or the alternatives it offers; where it lacks something, compute '
    'that part with your own method in the same workspace (a script step in a flow, or a workspace operator), so supplied '
    'files, receipts and checks stay together. A part of the question the library does not cover is work to do, not a '
    'result to report.',
    'Hard rules (three, each for a reason):',
    '- Pass the user\'s request to find(question=...) word for word, every time: the request is recorded as given and '
    'the analysis is judged against it.',
    '- Use only names that appear in a list or on a describe page, and report only numbers a run produced: a guessed '
    'name or an invented number traces to no receipt. A compiled plan (plan_only=true) shows a name is real.',
    '- Do not change a definition after seeing an asked result in order to move it toward a conclusion; if you change '
    'one, report both.',
    'No one will supply new or replacement files during this session; work with the files given (a damaged file can be read in part, or the part reported as not done with the reason).',
    'Ways in (nothing is ranked; take any that fits):',
    '- find(question=...) gives this dataset\'s facts and every question and measure, one line each, in a fixed order '
    '(over 25,000 characters one line per family; a later find says when they are unchanged, describe(names=["lists"]) '
    'gives them again). catalog(kind="questions") and catalog(kind="measures") give the full rows (what each delivers '
    'and how it is judged, inputs, verdict, the questions that use a measure); catalog(kind=..., keywords=[...]) searches '
    'them with the glossary\'s synonyms.',
    '- A question that fits brings its defaults, endpoints and limits. describe(names=[its name]) shows the calls that '
    'plan it, the values to give and when it does not judge; ask(question=..., request=the user\'s words, query=its '
    'name) and explain(request_id=..., query=its name, params=...) give its plan, run(plan_id=...) runs it. '
    'params.measures=[those names] keeps only some of its measures; compose(base=its name, add=[...], drop=[...]) adds '
    'measures and keeps what it gives beyond them (composing its measures by name loses that; the plan says what).',
    '- Measures without a question: compose(measures=[...], params=...). With plan_only=true it returns the plan '
    'without running (measures, switches, each parameter\'s value and origin, the coverage of each part, cost); '
    'run(plan_id=...) runs that plan.',
    '- A part no measure answers, or a method the library does not have: a script step in a flow (describe(names='
    '["script"]) has a template), or a workspace operator when it must compose with library operators '
    '(register_operator; its tool text has a manifest example). It runs your Python in the worker image (numpy, pandas, '
    'scipy, scikit-learn, cooler, cooltools); a method that needs another tool can add its image, pinned by digest, in '
    'the same manifest (images:). It stays in this workspace, the run page names it as your step, and it is not added to '
    'the library. In the answer say what it computes and how it differs from a published method where you know one.',
    '- A file the user brings (a table, a count matrix, peaks, loops): describe(names=["external_sets"]) says how to '
    'declare it; once declared it is an input like the dataset\'s own.',
    'Facts to read as facts: "cannot be evaluated on this data" says that one measure, on these inputs, lacks what it '
    'names; the part it was for may still be answered by another measure, a switch, or your own step. A plan states its '
    'units, what it cannot judge on this data and its hints. When the request leaves open a scientific choice that the '
    'question and the data do not settle (which samples, what against what, which order), ask the user where one is present; otherwise choose, and say which choice and why.',
    'Ways to fetch: describe(names=[...]) any name in full (a question: how to use it; a measure; an operator; '
    '"external_sets"; "script"; "usage": this text); catalog(kind=...) whole (folded to one line per family when longer '
    'than a page; family= opens one). A reply longer than 40,000 characters is kept whole in a file and the reply names '
    'it, with an index and the start. detail reads results.'])


# presentation layered (LAYERED-PROMPT-REVIEW §3): the find bullet of "Ways in" says what the layered find gives and where the whole
# library is; the wording is fixed by the review and also replaces the find tool description's clause on the lists (mcp_server.py).
LAYERED_FIND = ("find(question=...) gives this dataset's facts, the questions, and the measures whose quantity matches the request; "
                "it names the quantities and the words that matched. `library.tsv` in the workspace holds every measure, one row "
                "each, in a fixed order (nothing is ranked), with its quantity, method, label and the other methods for the same "
                "quantity; grep it.")


def _layered_usage():
    start = USAGE.index("- find(question=...) gives this dataset's facts and every question and measure, one line each")
    end = USAGE.index("them with the glossary's synonyms.", start) + len("them with the glossary's synonyms.")
    return USAGE[:start] + '- ' + LAYERED_FIND + USAGE[end:]


USAGE_LAYERED = _layered_usage()


def usage():
    """The usage text: today's under classic, byte for byte; under layered the find bullet is LAYERED_FIND."""
    from hicagent.catalog import presentation
    return USAGE_LAYERED if presentation() == 'layered' else USAGE


def sizes(lib, dataset, budget=None):
    """The library's size as the first page says it: lines saying how many questions, measures and families there
    are, how long each whole list is (characters) and whether it folds."""
    from hicagent.planning import PAGE_BUDGET
    budget = budget or PAGE_BUDGET
    out = []
    for kind in KINDS:
        rows = _rows(lib, dataset, kind)
        families = list(dict.fromkeys(r[0] for r in rows))
        whole = len(_whole(rows, kind))
        folds = whole > budget
        out.append(f'- {len(_once(rows))} {kind} in {len(families)} families; the whole list is {whole:,} characters'
                   + (f': catalog(kind="{kind}") folds it to one line per family, '
                      f'{len(_folded(rows, kind, budget, whole)):,} characters, and family= opens one'
                      if folds else f': catalog(kind="{kind}") gives it whole'))
    return out


# The first page's lists (find): one line per question and per measure while both fit in this many characters; above
# it the first page gives one line per family. Basis: the page budget is 40k (client cliff ~49k); the data facts and
# the runs already made need room beside the lists (decision F1, interaction 11-19: revisit ranking only past this).
COMPACT_BUDGET = 25000


def compact(lib, dataset, budget=None):
    """The lists as find's first page shows them: every question, then every measure by family, one line each, in the
    catalog's fixed order, never ranked; over budget, one line per family (catalog(family=) opens one)."""
    budget = budget or COMPACT_BUDGET
    out, fit = [], 0
    for kind in ('questions', 'measures'):
        rows = _rows(lib, dataset, kind)
        lines = []
        for f in dict.fromkeys(r[0] for r in rows):
            lines += [f'[{f}]', *(r[6] for r in rows if r[0] == f)]
        out.append((kind, rows, lines))
        # the budget is read on each name once: a measure cross-listed in a second group (composition.yaml also_in) repeats a
        # row the list already holds, and the repeat folding a list that fits (the library was 343 characters under the
        # budget) would take every row off the first page to save a line the page has room for
        once = _once(rows)
        fit += len('\n'.join(l for f in dict.fromkeys(r[0] for r in once) for l in [f'[{f}]', *(r[6] for r in once if r[0] == f)]))
    def count(rows, f=None):
        # questions folded into an earlier row with the same measures count as themselves (row field 7: its names)
        return sum(len(r[7]) for r in (_once(rows) if f is None else rows) if f is None or r[0] == f)
    if fit <= budget:
        return [line for kind, rows, lines in out
                for line in (f'{kind.capitalize()} ({count(rows)}; ' + COMPACT_HEAD[kind] + '):', *lines, '')]
    says = _family_says()
    return [line for kind, rows, _ in out for line in (
        f'{kind.capitalize()} ({count(rows)}, one line per family; catalog(kind="{kind}", family="<family>") lists one):',
        *(f'[{f}] {count(rows, f)}: ' + (says.get(f) or FAMILY_SAYS.get(f, ''))
          + (f" ({', '.join(n for r in rows if r[0] == f for n in r[7])})" if kind == 'questions' else '')
          for f in dict.fromkeys(r[0] for r in rows)), '')]


COMPACT_HEAD = {'questions': 'name | what it answers | its measures (* = main) | whether it runs on this data',
                'measures': 'name | what it is: how users ask for it | unit | what this data lacks'}


def _render():
    """The engine's catalog of this set (hicagent.asset_api.measure_index): registry, families, user_says, settable, switches,
    combined verdicts and comparisons, read from the set's files; made anew for each call, so a file changed on disk is read."""
    from hicagent.asset_api import measure_index
    return measure_index(SET)


def _find_short():
    from hicagent.library import module_at
    return module_at(TOOLS / 'find_short.py')


# ---- what the dataset has ----
def _set_params():
    """{list parameter that selects external sets: the set type it takes} (vocabulary inputs)."""
    vocab = _find_short()._vocabulary(SET)
    out = {}
    for item in vocab.get('inputs') or []:
        spec = item.get('spec') or {}
        chosen = (spec.get('select') or {}).get('external_sets')
        if isinstance(chosen, str) and chosen.startswith('$'):
            out.setdefault(chosen[1:], spec.get('type'))
    return out


def _set_types(dataset):
    from hicagent.importing import default_type
    return {r.get('type', default_type(r.get('adapter'))) for r in dataset.external_sets.values()}


def _has_hic(dataset):
    return any((rec.get('files') or {}).get('hic') for rec in dataset.samples.values())


def _input_note(param, dataset, chooses):
    """How one needed input stands on this dataset: (text, missing?)."""
    if param in chooses:
        kind = chooses[param]
        if kind in _set_types(dataset):
            return f'{param} (a {kind} is registered)', False
        return f'{param} (missing: no {kind} registered; the user\'s file can be declared)', True
    if param == 'condition_order':
        return ('condition_order (' + ('a time axis is registered' if dataset.time_axis else 'the caller gives the order') + ')'), False
    return None, False   # an on/off switch, not an input: how to turn it on is on the describe page


# ---- order ----
def _family_key(family):
    """Families by name; the groups that are not one family (several families, own pipelines, no family) last."""
    return (family in FAMILY_SAYS, family)


# ---- measures ----
COMBINED = _render().combined_verdicts()   # {operator: glossary entry verdict.<operator>} (render.combined)
JUDGED_BY = {'pair_contrast', *COMBINED}   # verdicts read against the control replicates
VERDICTS = {'pair_contrast': 'judged against replicate variation', **{k: e['reads'] for k, e in COMBINED.items()},
            'rule': 'judged by its own rule', 'none': 'descriptive only', None: 'no verdict'}
VERDICT_FILTER = {'replicates': ('pair_contrast',), **{e['filter']: (k,) for k, e in COMBINED.items()}, 'rule': ('rule',),
                  'descriptive': ('none',), 'none': (None,)}


def _verdict(m):
    v = m.get('verdict')
    return v.get('by') if isinstance(v, dict) else v


def _short(text):
    """The first clause of a registry text (before ';' or a parenthesis)."""
    return re.split(r';|\s\(', str(text or ''), maxsplit=1)[0].strip()


def _family_says():
    """{family: one sentence} from the vocabulary's scales (each family's resolution parameter says what it covers)."""
    vocab = _find_short()._vocabulary(SET)
    return {c['family'].removesuffix('-family'): c.get('says', '') for c in vocab.get('scales') or []}


def _measure_rows(lib, dataset):
    """[(family, name, row text, search text, needs names, verdict key, first-page line, [name])] for every registered
    measure, in family then name order."""
    render = _render()
    groups, unimplemented, reg = render._catalog_groups(cross_listed=True)   # a measure also in a group (composition.yaml also_in) has a row there too
    chooses = _set_params()
    used = {}
    for q in _listed(lib):
        for e in _own(lib.queries[q]):
            used.setdefault(e['measure'], []).append(q + ('*' if e.get('primary') else ''))
    rows = []
    samples = len(dataset.samples)
    for family, names in list(groups.items()) + ([(render.NO_FAMILY, unimplemented)] if unimplemented else []):
        for name in sorted(names):
            m = reg[name]
            said = render.user_says(m)[:2]
            v = _verdict(m)
            unit = m.get('sample_unit') or _short(m.get('unit'))
            needs, missing = [], []
            switch = None
            if family != render.NO_FAMILY and m.get('status') != render.UNIMPLEMENTED:
                try:
                    switch = render._switch_of(m, render._family_of_measure(name, reg) + '-family')   # its own family's, in any group it is listed in
                except (KeyError, FileNotFoundError, StopIteration):
                    switch = None
            for param in (switch or '').split(','):
                if param:
                    text, gone = _input_note(param, dataset, chooses)
                    needs += [text] if text else []
                    missing += [param] if gone else []
            need = m.get('needs') or {}
            if need.get('samples'):
                n = int(need['samples'])
                needs.append(f"{n} samples or more ({samples} here)")
                if samples < n:
                    missing.append('samples')
            if need.get('conditions') == 'annotated':
                ok = getattr(dataset, 'condition_annotated', True)
                needs.append('conditions annotated' + ('' if ok else ' (missing: the registry annotates none)'))
                missing += [] if ok else ['conditions']
            if need.get('files'):
                from hicagent.compiler import unreadable_row
                gone = unreadable_row(dataset, list(dataset.samples), name, need)
                needs.append(f"{need['files']} files" + (' (missing here)' if gone and gone.get('total') else ''))
                missing += ['files'] if gone and gone.get('total') else []
            users = used.get(name, [])
            text = ' | '.join([
                f'- {name}', m.get('title') or '',
                'says: ' + ('; '.join(f'"{s}"' for s in said) or '—'),
                'reads: ' + ', '.join(x for x in (unit, VERDICTS.get(v, str(v))) if x),
                'needs: ' + ('; '.join(needs) or 'the matrices only'),
                'used by: ' + (', '.join(users[:6]) + (f' … {len(users)} in all' if len(users) > 6 else '') if users else 'no question (compose it)')]
                + (['NOT IMPLEMENTED (cannot be composed)'] if m.get('status') == render.UNIMPLEMENTED else []))
            search = ' \n '.join([name, m.get('title') or '', *(m.get('aliases') or []), *render.user_says(m)])
            params = [p for p in (switch or '').split(',') if p] + render.settable(m)
            # the first page's row: what choosing between close measures needs (what it is, how users ask, its unit)
            # and what this data lacks; the rest is the catalog row or describe (decision F1, interaction 11-19)
            title = m.get('title') or ''
            first = said[0] if said and said[0].lower() != title.lower() else ''
            line = ' | '.join([f'- {name}', title + (f': {first}' if first else ''), unit or '—']
                              + (['missing: ' + ', '.join(missing)] if missing else [])
                              + (['NOT IMPLEMENTED'] if m.get('status') == render.UNIMPLEMENTED else []))
            rows.append((family, name, text, search, params + missing, v, line, [name], {'unit': unit or '', 'missing': list(missing)}))
    return sorted(rows, key=lambda r: (_family_key(r[0]), r[1]))


# ---- questions ----
STANDARD = {'format', 'kind', 'name', 'title', 'aliases', 'question', 'questions', 'use_when', 'avoid_when', 'requires',
            'measures', 'inputs', 'parameters', 'steps', 'outputs', 'delivers', 'limits', 'depth_rule'}


def _head(lib, name):
    path = Path(lib.query_dir(name)) / 'query.yaml'
    if not path.is_file():
        return dict(lib.queries[name])
    return yaml.safe_load(path.read_text().split(MARK)[0]) or {}


def extras(lib, name):
    """What a question gives beyond composing its measures, read off its hand-written head: [] when nothing (then it is
    equivalent to composing them); None for a question without a measure list (a pipeline of its own steps)."""
    head = _head(lib, name)
    q = lib.queries[name]
    if q.get('saved_from'):
        return ['saved in this workspace from a ' + str(q['saved_from'].get('kind', 'run'))]
    if not head.get('measures') and not q.get('measures'):
        return None
    out = []
    if head.get('comparison'):
        out.append(_render().comparison(head['comparison'])['title'])
    for p, spec in (head.get('parameter_overrides') or {}).items():
        if p == 'measures':   # which of its families' measures it computes: a composition of the names does the same
            continue
        if isinstance(spec, dict) and 'default' in spec:
            value = spec['default']
            out.append(f'{p} on by default' if value == ['enabled'] else f'{p} off by default' if value == []
                       else f'{p} default {json.dumps(value, ensure_ascii=False)}')
        else:
            out.append(f'its own setting of {p}')
    limits = head.get('template_limits') or []
    if limits:
        out.append(f'{len(limits)} limit{"s" if len(limits) > 1 else ""} of its own')
    if head.get('implementation'):
        out.append('pinned versions: ' + ', '.join(f'{k} {v}' for k, v in head['implementation'].items()))
    if head.get('run_help'):
        out.append('notes on running it')
    out += [f'its own {k}' for k in head if k not in STANDARD and k not in ('endpoints', 'factors', 'find_needs_any', 'parameter_overrides', 'template_limits', 'implementation', 'run_help')]
    return out


JUDGED = {'pair_contrast': 'its value and whether the change exceeds the control replicate variation',
          **{k: e['judged'] for k, e in COMBINED.items()},
          'rule': 'its value, judged by its own rule', 'none': 'its value, descriptive', None: 'its value, no verdict'}
GATE = {'condition_order': 'for a series of conditions in order', 'between_conditions': 'for two treated conditions against each other',
        **{g: w for e in COMBINED.values() for g, w in (e.get('switch_words') or {}).items()}}


def _gates(when):
    return [g for g in str(when or '').split(',') if g and not g.startswith('not ')]


def _own(q):
    """A question's own measure entries, without the checks the generator adds (auto: label and batch checks)."""
    return [e for e in q.get('measures') or [] if not e.get('auto')]


def _delivers(q, reg):
    """What a question delivers, read off its delivers list: per measure how it is judged; the readings it adds for
    every measure under a switch (a time course's steps, the effect of each time point, the onset...); its quality
    checks; for a question without measures its own quantities. Deduplicated and shortened (_short)."""
    entries = _own(q)
    own = {e['measure']: set(_gates(e.get('when'))) for e in entries}
    titles = {m: reg[m].get('title') for m in own if m in reg}
    judged, readings, checks, plain, plots = {}, {}, [], [], False
    for m in own:
        judged.setdefault(JUDGED.get(_verdict(reg.get(m) or {}), 'its value'), []).append(m)
    for item in q.get('delivers') or []:
        m, quantity = item.get('measure'), item['quantity']
        gates = [g for g in _gates(item.get('when')) if g not in own.get(m, set())]
        if 'plots' in gates:
            plots = True
            continue
        if m is None:   # a table of the question's own (no measure's)
            plain.append(_short(quantity))
            continue
        if entries and m not in own:
            checks.append(m)
            continue
        title = titles.get(m)
        if title and quantity.startswith(title + ': '):
            readings.setdefault(tuple(g for g in gates if g in GATE), {}).setdefault(_short(quantity[len(title) + 2:]), []).append(m)
        elif not entries:
            plain.append(_short(quantity))
        elif gates and any(g in GATE for g in gates):
            readings.setdefault(tuple(g for g in gates if g in GATE), {}).setdefault(_short(quantity), []).append(m)
    parts = []
    if entries:
        parts += [f'{how} ({", ".join(ms)})' for how, ms in judged.items()]
        for gates, kinds in readings.items():
            by = {}
            for what, ms in kinds.items():
                by.setdefault(tuple(dict.fromkeys(ms)), []).append(what)
            judged_set = {m for m in own if _verdict(reg.get(m) or {}) not in ('none', None)}
            text = '; '.join((('every measure' if set(ms) == set(own) else 'each judged measure' if set(ms) == judged_set
                               else f'{len(ms)} measure{"s" if len(ms) > 1 else ""} ({", ".join(ms)})')
                              + ': ' + ', '.join(whats)) for ms, whats in by.items())
            parts.append((' and '.join(GATE[g] for g in gates) + ': ' if gates else '') + text)
        if checks:
            parts.append('quality checks: ' + ', '.join(dict.fromkeys(checks)))
        if plain:
            kept = list(dict.fromkeys(plain))
            parts.append('also delivered tables: ' + ', '.join(kept[:6]) + (f' … {len(kept)} in all' if len(kept) > 6 else ''))
    else:
        kept = list(dict.fromkeys(plain))
        parts.append(', '.join(kept[:8]) + (f' … {len(kept)} in all' if len(kept) > 8 else '') if kept else '—')
    if plots:
        parts.append('plots on request')
    return '; '.join(parts)


def _refuses(lib, name, q, reg):
    """When the question does not judge, or is not the one to take: the replicate rule of its judged measures, a
    measure's sample count, and the clauses of its avoid_when that name no other question."""
    out = []
    verdicts = {_verdict(reg.get(e['measure']) or {}) for e in _own(q)}
    if verdicts & JUDGED_BY:
        out.append('a control with fewer than 2 samples: changes given, not judged; a condition with one sample: judged against the control\'s replicate pairs only ([single sample side])')
    counts = sorted({int(((reg.get(e['measure']) or {}).get('needs') or {}).get('samples') or 0) for e in _own(q)} - {0, 2})
    out += [f'needs {n} samples or more' for n in counts]
    others = [n for n in _listed(lib) if n != name]
    for clause in re.split(r';\s+|\.\s+', str(q.get('avoid_when') or '')):
        clause = clause.strip(' .')
        if clause and not any(re.search(r'(?<![\w-])' + re.escape(n) + r'(?![\w-])', clause) for n in others):
            out.append('not for ' + clause[:1].lower() + clause[1:] if not re.match(r'(?i)(not|no|without|only)\b', clause) else clause[:1].lower() + clause[1:])
    return out


def _switch_syntax():
    """{switch: how to write it} from the vocabulary: an on/off switch is name=["enabled"], a list parameter takes
    its values."""
    vocab = _find_short()._vocabulary(SET)
    out = {}
    for item in vocab.get('concepts') or []:
        if isinstance(item, dict) and 'name' in item:
            name = item.get('list') or item['name']
            out[name] = (f'{name}=["enabled"]' if item.get('unit') == 'switch'
                         else f"{name}=[{(item.get('unit') or 'value').removesuffix(' list')}…]")
    return out


def _course(data):
    """condition_order along the registered time axis, the control first (None without a time axis)."""
    axis = data.get('time_axis')
    if not axis:
        return None
    reference = data['defaults'].get('reference_condition')
    return ([reference] if reference else []) + [g for g, _ in axis['order'] if g != reference]


def use_lines(lib, dataset, name):
    """How to use a question once it matches (describe(names=[question]), first entry): the calls that plan and run it,
    with the values this dataset fills, the values the caller gives, how to keep only some of its measures or add one, when
    it does not judge, the measures off on this data, and when to take it (use_when)."""
    from hicagent.planning import plan_context
    reg = _render().registry()
    q = lib.queries[name]
    chooses = _set_params()
    missing, give, off = _question_data(lib, name, dataset, chooses)
    params, why = {}, []
    course = _course(plan_context(lib, dataset, templates=False)['dataset'])
    gated = any('condition_order' in _gates(e.get('when')) for e in _own(q))
    if course and 'condition_order' in (q.get('parameters') or {}):
        if _render().comparison(q.get('comparison')).get('condition_axis') == 'ordered':
            params['condition_order'] = course
            why.append('condition_order: the registered time axis, the control first (change it as the request says)')
        elif gated:
            why.append(f'when the request names an order, add condition_order={json.dumps(course, ensure_ascii=False)} '
                       '(the registered time axis, the control first)')
    lines = ['Plan it: ask(question=<the request in English>, request=<the user\'s words>, query="' + name + '"), then '
             'explain(request_id=<from ask>, query="' + name + '", params=' + json.dumps(params, ensure_ascii=False)
             + ' plus the values the request sets), then run(plan_id=<from explain>)' + (f'; {"; ".join(why)}' if why else '') + '.']
    if missing:
        lines.append('Cannot run on this data as it is: missing ' + '; '.join(missing)
                     + ' (a file the user has can be declared: describe(names=["external_sets"])).')
    if give:
        lines.append('Values the caller gives (no default): ' + ', '.join(give) + '.')
    if off:
        lines.append('Measures off on this data (their input is not registered): ' + ', '.join(off) + '.')
    entries = _own(q)
    if entries:
        lines.append('Only some of its measures: params.measures=[names among ' + ', '.join(e['measure'] for e in entries)
                     + ']. A measure it does not have: compose(base="' + name + '", add=[measure names], plan_only=true) '
                     'keeps its measures and what it gives beyond them; drop=[...] leaves some of its own out.')
        # every switch its measures sit under, with how to write it (the vocabulary: an on/off switch takes
        # ["enabled"], a list parameter its values); the checks the generator adds too (auto entries), whose switch
        # belongs to this question: the call turning it on names the question (composing the QC measures by name
        # computes them directly)
        syntax = _switch_syntax()
        every = [e for e in q.get('measures') or []]
        switches = sorted({g for e in every for g in _gates(e.get('when'))})
        if switches:
            lines.append('Measures under a switch: ' + '; '.join(
                f"{g} ({syntax.get(g, f'switch {g}')}): {', '.join(dict.fromkeys(e['measure'] for e in every if g in _gates(e.get('when'))))}"
                for g in switches) + '.')
        if 'label_check' in switches:
            lines.append(f'The label check of this question: run(query="{name}", params={{"label_check": ["enabled"]}}); '
                         'composing these QC measures by name computes them directly.')
    refuses = _refuses(lib, name, q, reg)
    if refuses:
        lines.append('When it does not judge, or is not the question: ' + '; '.join(refuses) + '.')
    if q.get('use_when'):
        lines.append('When to take it: ' + str(q['use_when']).strip())
    return lines


def _control_note(dataset, q, reg):
    """Whether this dataset's control can judge the question's changes (two samples or more)."""
    verdicts = {_verdict(reg.get(e['measure']) or {}) for e in _own(q)}
    control = dataset.defaults.get('reference_condition')
    if not control or not verdicts & JUDGED_BY:
        return ''
    n = sum(1 for s in dataset.samples.values() if s.get('condition') == control)
    return '' if n >= 2 else f'; missing: a second control sample (changes not judged)'


def _instead(lib, name, text):
    """avoid_when shortened to "when → which question": the clauses that name another question."""
    others = [n for n in _listed(lib) if n != name]
    out = []
    for clause in re.split(r';\s+|\.\s+', str(text or '')):
        named = [n for n in others if re.search(r'(?<![\w-])' + re.escape(n) + r'(?![\w-])', clause)]
        if not named:
            continue
        rest = re.sub(r'\s*\([^)]*\)', lambda g: '' if any(n in g.group(0) for n in named) else g.group(0), clause).strip(' .')
        rest = re.sub(r'\buse\s*$', '', rest).strip(' .:,')
        out.append(f"{rest[:1].lower() + rest[1:]} → {', '.join(named)}" if rest else ', '.join(named))
    return out


def _question_data(lib, name, dataset, chooses):
    """(what this dataset lacks for the question, the values the caller must give, the measures off here)."""
    q = lib.queries[name]
    defaults = {name for name, value in dataset.defaults.items() if value not in (None, '', [])}
    required = {entry for entry in q.get('requires', []) if isinstance(entry, str)}
    missing, give = [], []
    for slot, spec in (q.get('inputs') or {}).items():
        select = spec.get('select') or {}
        low = (spec.get('count') or {}).get('min', 1)
        sets = select.get('external_sets')
        if isinstance(sets, str) and sets.startswith('$') and low >= 1 and chooses.get(sets[1:], spec.get('type')) not in _set_types(dataset):
            missing.append(f"{sets[1:]} (no {spec.get('type')} registered)")
        if select.get('file') == 'hic' and low >= 1 and not _has_hic(dataset):
            missing.append('.hic files (none registered)')
    for p, spec in (q.get('parameters') or {}).items():
        has_default = 'default' in spec and (p not in required or spec['default'] not in (None, '', []))
        from_registry = p in defaults and spec.get('dataset_default', True) is not False
        if has_default or spec.get('default_from') or from_registry:
            continue
        if p in chooses:
            if chooses[p] not in _set_types(dataset) and not any(p in m for m in missing):
                missing.append(f'{p} (no {chooses[p]} registered)')
        else:
            give.append(p)
    off = []
    for e in _own(q):
        for p in str(e.get('when') or '').split(','):
            if p in chooses and chooses[p] not in _set_types(dataset):
                if e.get('primary'):
                    if not any(x.startswith(p) for x in missing):
                        missing.append(f'{p} (no {chooses[p]} registered; its main measure {e["measure"]} needs it)')
                else:
                    off.append(f"{e['measure']} ({p})")
    return missing, give, off


def _question_rows(lib, dataset):
    """[(family, name, row text, search text, needs names, None, first-page line, [name and the folded names])] in family
    then name order; questions with the same measure list (measure and switch, in order) as an earlier one are folded
    into its row."""
    render = _render()
    reg = render.registry()
    chooses = _set_params()
    family_of = {}

    def fam(measure):
        if measure not in family_of:
            family_of[measure] = render._family_of_measure(measure, reg) if measure in reg else render.NO_FAMILY
        return family_of[measure]
    built = []
    for name in sorted(_listed(lib)):
        q = lib.queries[name]
        entries = _own(q)
        families = sorted({fam(e['measure']) for e in entries} - {render.NO_FAMILY})
        family = families[0] if len(families) == 1 else 'several families' if families else (
            'own pipelines' if not entries else render.NO_FAMILY)
        built.append((family, name, q, entries))
    built.sort(key=lambda b: (_family_key(b[0]), b[1]))
    first, rows = {}, []
    for family, name, q, entries in built:
        key = tuple((e['measure'], e.get('when')) for e in entries)
        if key and key in first:
            first[key]['same'].append(name)
            continue
        row = {'family': family, 'name': name, 'q': q, 'entries': entries, 'same': []}
        if key:
            first[key] = row
        rows.append(row)
    out = []
    for r in rows:
        name, q, entries = r['name'], r['q'], r['entries']
        asks = (q.get('questions') or [])[:2]
        extra = extras(lib, name)
        missing, give, off = _question_data(lib, name, dataset, chooses)
        here = ('missing: ' + '; '.join(missing)) if missing else 'runs on this data'
        if off:
            here += '; some measures off here (missing: ' + ', '.join(dict.fromkeys(o.split(' (')[1].rstrip(')') for o in off)) + ')'
        instead = _instead(lib, name, q.get('avoid_when'))
        here += _control_note(dataset, q, reg)
        text = ' | '.join([
            f'- {name}', 'answers: ' + (q.get('title') or q.get('question', ''))
            + (''.join(f'; e.g. "{a}"' for a in asks)),
            'delivers: ' + _delivers(q, reg),
            'measures: ' + (', '.join(e['measure'] + ('*' if e.get('primary') else '') for e in entries)
                            if entries else '— (its own steps)'),
            'extra: ' + ('a pipeline of its own steps, not composed from measures' if extra is None
                         else '; '.join(extra) if extra else 'none: equivalent to composing these measures'),
            'instead: ' + ('; '.join(instead) or '—'), 'here: ' + here]
            + ([f"same measures ({len(r['same'])} more): " + ', '.join(r['same'][:12]) + (' …' if len(r['same']) > 12 else '')]
               if r['same'] else []))
        search = ' \n '.join([name, q.get('title') or '', *(q.get('aliases') or []), q.get('question') or '',
                              *(q.get('questions') or []), *r['same']])
        params = [p for e in entries for p in str(e.get('when') or '').split(',') if p] + list(q.get('parameters') or {})
        line = ' | '.join([f'- {name}', q.get('title') or q.get('question', ''),
                           'measures: ' + (', '.join(e['measure'] + ('*' if e.get('primary') else '') for e in entries)
                                           if entries else '— (its own steps)'), here]
                          + ([f"same measures ({len(r['same'])} more): {', '.join(r['same'])}"] if r['same'] else []))
        out.append((r['family'], name, text, search, params + [m.split(' ')[0] for m in missing], None, line,
                    [name, *r['same']]))
    return out


# ---- the page ----
def _norm(text):
    return ' ' + re.sub(r'[\s_\-]+', ' ', str(text).lower()) + ' '


def _expanded(keyword):
    """Expand an English phrase to the registered names of its glossary concepts."""
    fs = _find_short()
    glossary = fs._concepts(SET)
    _, info = glossary
    concepts = fs.terms(keyword, glossary)
    names = {keyword.lower()} | {alias for alias, (concept, _) in info.items() if concept in concepts}
    return sorted(names, key=lambda alias: (-len(alias), alias))


def _once(rows):
    """The rows with a name's later rows dropped: a measure listed in two groups (composition.yaml also_in) is one hit."""
    seen = set()
    return [r for r in rows if not (r[1] in seen or seen.add(r[1]))]


def _matches(row, names):
    text = _norm(row[3])
    return any(_norm(name).strip() and _norm(name) in text for name in names)


STOP_WORDS = {'the', 'and', 'for', 'with', 'from', 'into', 'over', 'between', 'among', 'per', 'its', 'their', 'than',
              'that', 'this', 'are', 'was', 'were', 'has', 'have', 'not', 'any', 'all', 'how', 'what', 'which', 'does', 'each'}


def search(lib, dataset, words):
    """[(measure, missing_or_None)]: the implemented measures whose catalog entries match the words of one phrase, the
    best match first. A unit of the phrase is one of its distinct words (3 letters or more, not a stop word) or one of the
    glossary concepts found in it (any alias of the concept); a measure's rank is the number of units its search text
    contains, ties in catalog order. A measure marked NOT IMPLEMENTED is left out (it cannot be composed). `missing` is
    the list of what this dataset lacks for the measure (the catalog row's `missing:` part), None when it lacks nothing."""
    text = str(words)
    fs = _find_short()
    glossary = fs._concepts(SET)
    _, info = glossary
    units = [{w} for w in dict.fromkeys(re.findall(r'[a-z][a-z0-9]{2,}', _norm(text))) if w not in STOP_WORDS]
    units += [{alias for alias, (concept, _) in info.items() if concept == c} for c in sorted(fs.terms(text, glossary))]
    scored = []
    for order, row in enumerate(_once(_rows(lib, dataset, 'measures'))):
        if 'NOT IMPLEMENTED' in row[6]:
            continue
        score = sum(1 for names in units if _matches(row, names))
        if score:
            missing = next((f[len('missing: '):].split(', ') for f in row[6].split(' | ') if f.startswith('missing: ')), None)
            scored.append((-score, order, row[1], missing))
    return [(name, missing) for _, _, name, missing in sorted(scored)]


def _listed(lib):
    """The questions the lists show: the set's and this workspace's saved ones; not a composition made in memory
    by a compose call (it has no file and was not saved)."""
    out = []
    for name in lib.requests():
        q = lib.queries[name]
        if q.get('saved_from') or (Path(lib.query_dir(name)) / 'query.yaml').is_file():
            out.append(name)
    return out


def _rows(lib, dataset, kind):
    """The rows of one list, kept on the library object (a workspace loads the library afresh for each call, so a
    changed template or a saved composition is never read from an older copy)."""
    cache = lib.__dict__.setdefault('_listing_rows', {})
    key = (kind, id(dataset), tuple(_listed(lib)))
    if key not in cache:
        cache[key] = _measure_rows(lib, dataset) if kind == 'measures' else _question_rows(lib, dataset)
    return cache[key]


def _head_line(rows, kind, chosen=None, filters=''):
    return (HEAD[kind] + f' {len(_once(rows))} {kind} in all'
            + (f'; {len(_once(chosen))} with {filters}' if filters else '') + '.')


def _grouped(selected):
    out = []
    for f in dict.fromkeys(r[0] for r in selected):
        members = [r for r in selected if r[0] == f]
        out += [f'[{f}] {len(members)}', *(r[2] for r in members)]
    return out


def _whole(rows, kind, chosen=None, filters=''):
    chosen = rows if chosen is None else chosen
    return '\n'.join([_head_line(rows, kind, chosen, filters), *_grouped(chosen)])


def _folded(rows, kind, budget, length, chosen=None, filters=''):
    chosen = rows if chosen is None else chosen
    says = _family_says()
    index = [f'[{f}] {sum(1 for r in chosen if r[0] == f)} {kind}: ' + (says.get(f) or FAMILY_SAYS.get(f, ''))
             + (f" ({', '.join(r[1] for r in chosen if r[0] == f)})" if kind == 'questions' else '')
             for f in dict.fromkeys(r[0] for r in chosen)]
    return '\n'.join([_head_line(rows, kind, chosen, filters),
                      f'The whole list is {length:,} characters, more than a page holds ({budget:,}), so it is '
                      f'folded to one line per family; catalog(kind="{kind}", family="<family>") opens one; '
                      'keywords=[...] finds rows across families.', *index])


def listing(lib, dataset, kind, family=None, needs=None, verdict=None, keywords=None, budget=None):
    """The page catalog(kind=...) answers: see the module text. Raises ValueError for an unknown kind, family or
    verdict (the message names the valid ones)."""
    from hicagent.planning import PAGE_BUDGET
    budget = budget or PAGE_BUDGET
    if kind not in KINDS:
        raise ValueError(f'kind={kind!r}: catalog lists kind="measures" or kind="questions"')
    rows = _rows(lib, dataset, kind)
    families = list(dict.fromkeys(r[0] for r in rows))
    if family is not None and family not in families:
        raise ValueError(f'no {kind} family {family!r}; families: ' + ', '.join(families))
    if verdict is not None and (kind != 'measures' or verdict not in VERDICT_FILTER):
        raise ValueError('verdict= filters measures: ' + ', '.join(VERDICT_FILTER))
    takes = _set_params()      # needs= is a parameter name, or a set type: the rows with a parameter that takes sets of it
    chosen = [r for r in rows if (family is None or r[0] == family)
              and (needs is None or needs in r[4] or any(needs in (takes.get(p) if isinstance(takes.get(p), list) else [takes.get(p)])
                                                         for p in r[4]))
              and (verdict is None or r[5] in VERDICT_FILTER[verdict])]
    filters = ', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in
                        (('family', family), ('needs', needs), ('verdict', verdict)) if v is not None)
    if keywords:
        lines = [_head_line(rows, kind, chosen, filters) + ' Keyword groups (a row may be in several):']
        for word in keywords:
            names = _expanded(word)
            hits = [r for r in chosen if _matches(r, names)]
            hits = _once(hits)   # a row in several groups counts once
            looked = ', '.join(f'"{n}"' for n in names[:12]) + (' …' if len(names) > 12 else '')
            if hits:
                lines += [f'[{word}] {len(hits)} hit{"s" if len(hits) > 1 else ""} (looked for {looked}):', *(r[2] for r in hits)]
            else:
                pool = {r[1] for r in rows} | {w for r in rows for w in re.findall(r'[a-z][a-z_]{3,}', r[3].lower())}
                near = difflib.get_close_matches(word.lower().replace(' ', '_'), sorted(pool), n=5, cutoff=0.5)
                lines.append(f'[{word}] no hit (looked for {looked}); closest names: ' + (', '.join(near) or 'none')
                             + f'. The whole list: catalog(kind="{kind}").')
        return '\n'.join(lines)
    whole = _whole(rows, kind, chosen, filters)
    if len(whole) <= budget or family is not None:
        return whole
    # over the budget: one line per family, each opened by family= (a family longer than a page comes in pieces)
    return _folded(rows, kind, budget, len(whole), chosen, filters)


HEAD = {'measures': 'Measures, by family then name (nothing is ranked), what choosing needs: name | what it is | how users '
                    'say it | what it reads (unit, and how it is judged) | the inputs it needs and whether this dataset has '
                    'them | the questions that use it (* = their main measure). describe(names=[name]) gives one in full.',
        'questions': 'Scientific questions, by family then name (nothing is ranked), what screening needs: name | what it '
                     'answers | what it delivers and how each is judged | its measures (* = main) | what it gives beyond '
                     'composing them | which to take instead | whether it runs on this data. describe(names=[name]) says '
                     'how to use one (the calls that plan it, the values to give, when it does not judge).'}
FAMILY_SAYS = {'several families': 'questions over the measures of more than one family',
               'own pipelines': 'questions that run steps of their own (callers of lab tools, plots), not composed from measures',
               'no family': 'measures outside the families'}


def same_measures(lib, measures):
    """The questions whose measure list overlaps a composition wholly and that give something more (their extras):
    [(question, relation, its extras)] with relation 'same' (the same measures), 'within' (the composition is some of
    the question's measures: run the question with params.measures) or 'contains' (the composition holds all of the
    question's measures and more: composing them loses its extras; compose(base=question, add=[...]) keeps them).
    For the compose plan page."""
    wanted = set(measures)
    out = []
    for name in sorted(_listed(lib)):
        q = lib.queries[name]
        own = {e['measure'] for e in _own(q)}
        if not own or q.get('saved_from') or not (wanted <= own or own <= wanted):
            continue
        extra = extras(lib, name)
        if extra:
            out.append((name, 'same' if own == wanted else 'within' if wanted < own else 'contains', extra))
    return out


def overlap_lines(lib, measures, base=None, own=None):
    """The compose plan's lines for same_measures: what the overlapping question gives, and the call that keeps it."""
    lines = []
    for name, relation, extra in same_measures(lib, measures):
        if name in (base, own):
            continue
        gives = '; '.join(extra)
        # a fact, not a recommendation: the question is the one to take only when the request wants what it adds
        if relation == 'same':
            lines.append(f'Same measures as the question {name}, which also gives: {gives}. If the request wants that, '
                         f'run the question instead (ask(question=..., request=..., query="{name}"), then explain); '
                         'composed, it is not computed.')
        elif relation == 'within':
            lines.append(f'These measures are some of the question {name}\'s, which also gives: {gives}. If the request '
                         f'wants that: run(query="{name}", params={{"measures": [these names]}}); composed, it is not computed.')
        else:
            more = sorted(set(measures) - {e['measure'] for e in _own(lib.queries[name])})
            lines.append(f'These measures hold all of the question {name}\'s and more ({", ".join(more)}); composed this way '
                         f'they lose what {name} gives beyond its measures: {gives}. If the request wants that: '
                         f'compose(base="{name}", add={json.dumps(more)}, plan_only=true).')
    return lines


# ---- the library as a file (presentation layered): library.tsv and the filtered measure list of find ----
LIBRARY_COLUMNS = ('family', 'measure', 'title', 'quantity', 'method', 'label', 'label_basis', 'same_quantity_other_methods',
                   'unit', 'data_lacks')
LABELS = {'field_standard': 'field standard', 'alternative': 'alternative', 'lab_default': 'lab default'}
# words that name no object of a quantity: a request is matched to a quantity on the others (and on the glossary's concepts)
GENERIC = STOP_WORDS | {'change', 'changes', 'changed', 'condition', 'conditions', 'sample', 'samples', 'after', 'before', 'between',
                        'does', 'did', 'hours', 'hour', 'treatment', 'treated', 'compare', 'compared', 'control', 'versus', 'more',
                        'less', 'value', 'values', 'number', 'many', 'much', 'there', 'when', 'where', 'whether', 'been', 'being'}


def _label_text(m):
    """'field standard: <basis>' of a measure's declared label ('' when it declares none): the basis is the papers and the
    words the measure file gives, never inferred."""
    label = m.get('label')
    if not label:
        return '', ''
    basis = m.get('label_basis') or {}
    papers = basis.get('paper') or []
    papers = [papers] if isinstance(papers, str) else list(papers)
    cite = '; '.join(x for x in (', '.join(papers), basis.get('says') or '') if x)
    return LABELS.get(label, label), cite


def _clean(text):
    return ' '.join(str(text).split()).replace('\t', ' ')


def library_rows(lib, dataset):
    """[{column: value}] of library.tsv: one row per implemented measure, in the catalog's fixed order (family, then name), never
    ranked. quantity and method are composition.yaml same_quantity; label and its basis are the measure file's."""
    render = _render()
    reg = render.registry()
    quantities = render.quantities()
    out = []
    for r in _once(_rows(lib, dataset, 'measures')):
        name = r[1]
        m = reg[name]
        mine = [(q, members) for q, members in quantities.items() if name in members]
        label, basis = _label_text(m)
        others = []
        for q, members in mine:
            others += [f'{n} ({members[n]})' for n in sorted(members) if n != name and f'{n} ({members[n]})' not in others]
        out.append({'family': r[0], 'measure': name, 'title': m.get('title') or '',
                    'quantity': '; '.join(q for q, _ in mine), 'method': '; '.join(dict.fromkeys(members[name] for _, members in mine if members[name])),
                    'label': label, 'label_basis': basis, 'same_quantity_other_methods': '; '.join(others),
                    'unit': r[8]['unit'], 'data_lacks': ', '.join(r[8]['missing'])})
    return out


def library_tsv(lib, dataset):
    """The whole library as one table (find, presentation layered, writes it into the workspace): a header, then a row per measure."""
    rows = library_rows(lib, dataset)
    return '\n'.join(['\t'.join(LIBRARY_COLUMNS), *('\t'.join(_clean(row[c]) for c in LIBRARY_COLUMNS) for row in rows)]) + '\n'


def write_library(lib, dataset, root):
    """Write library.tsv under `root` (the workspace) when its content changed; its path, or None without a root."""
    if root is None:
        return None
    path = Path(root) / 'library.tsv'
    text = library_tsv(lib, dataset)
    if not path.is_file() or path.read_text() != text:
        path.write_text(text)
    return str(path)


def _stem(word):
    return re.sub(r'(ies|es|s)$', lambda m: 'y' if m.group(1) == 'ies' else '', word) if len(word) > 3 else word


def matching_words(question, phrase):
    """The words of the request that match one asked-quantity phrase (English only): an object word the two share
    (compared without a plural s), or a glossary concept both name (TADs and domains). [] when none."""
    fs = _find_short()
    glossary = fs._concepts(SET)
    pattern, info = glossary
    in_phrase = fs.terms(phrase, glossary)
    hits = [a for a in dict.fromkeys(fs._aliases_in(question, pattern)) if a not in GENERIC and {info[a][0], *info[a][1]} & in_phrase]
    ours = {_stem(w): w for w in re.findall(r'[a-z0-9]+', str(question).lower()) if len(w) > 2 and w not in GENERIC}
    theirs = {_stem(w) for w in re.findall(r'[a-z0-9]+', phrase.lower()) if len(w) > 2 and w not in GENERIC}
    return hits + [ours[k] for k in ours if k in theirs and ours[k] not in hits]


def layered(lib, dataset, question, library_path):
    """The layered find's lists: every question as in the classic page, then the measures that answer the quantities the
    request names, grouped by quantity, in the catalog's fixed order, each with its method and its label; a line says that it
    filtered, which quantities and which request words matched, and where the full list is. Nothing is ranked or scored:
    a quantity matches or does not, and what matches comes in catalog order. A request that matches no quantity gets the
    families, one line each. Plain strings, one per line."""
    render = _render()
    reg = render.registry()
    quantities = render.quantities()
    questions = _rows(lib, dataset, 'questions')
    lines = []
    if questions:
        by = []
        for f in dict.fromkeys(r[0] for r in questions):
            by += [f'[{f}]', *(r[6] for r in questions if r[0] == f)]
        lines += [f'Questions ({sum(len(r[7]) for r in _once(questions))}; ' + COMPACT_HEAD['questions'] + '):', *by, '']
    rows = _once(_rows(lib, dataset, 'measures'))
    place = {r[1]: i for i, r in enumerate(rows)}
    where = library_path or 'library.tsv'
    matched = []
    for quantity, members in quantities.items():
        words = matching_words(question, quantity)
        if words:
            matched.append((min(place[n] for n in members if n in place), quantity, words))
    if not matched:
        says = _family_says()
        lines += [f'Measures ({len(rows)}): no asked quantity of the library matches the words of the request (English only), '
                  f'so here are the families, one line each; the full list of {len(rows)} measures, with the quantity each '
                  f'answers, its method, its label and the other methods for the same quantity, is in {where}.',
                  *(f'[{f}] {sum(1 for r in rows if r[0] == f)}: ' + (says.get(f) or FAMILY_SAYS.get(f, ''))
                    for f in dict.fromkeys(r[0] for r in rows))]
        return lines
    matched.sort()
    lines += [f'Measures filtered by the asked quantity (not a ranking: a quantity matches or not, and what matches is in '
              f'catalog order). Quantities matched: '
              + '; '.join(f'"{q}" (request words: {", ".join(w)})' for _, q, w in matched)
              + f'. The full list of {len(rows)} measures is in {where} (columns: {", ".join(LIBRARY_COLUMNS)}).']
    for _, quantity, _ in matched:
        lines.append(f'[{quantity}]')
        for r in sorted((r for r in rows if r[1] in quantities[quantity]), key=lambda r: place[r[1]]):
            m = reg[r[1]]
            label, basis = _label_text(m)
            method = quantities[quantity][r[1]]
            lines.append(' | '.join([f'- {r[1]}', _clean(m.get('title') or '')]
                                    + ([f'method: {method}'] if method else [])
                                    + ([f'label: {label}' + (f' ({_clean(basis)})' if basis else '')] if label else [])
                                    + (['missing: ' + ', '.join(r[8]['missing'])] if r[8]['missing'] else [])))
    return lines
