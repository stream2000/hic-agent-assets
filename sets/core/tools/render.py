"""The build-time tool of the layered set: the parts of the set's own files that follow from the measure registry and the parameter
vocabulary, and the YAML-only rules of the library.

    python assets/tools/render.py           # rewrite the generated parts in place
    python assets/tools/render.py --check   # exit 1 and list what differs or breaks the rules (operator-sources below)

What it writes (nothing else in a file is touched):
- the basis text of every parameter in the files the vocabulary's `applies_to` lists: it starts with the
  concept's `means` (a fragment may add its own words after it, behind "; ").
What it checks: the registry (status, sign, scale, source, English text, `compares` entries, retired names), the vocabulary, the
operators' listed sources and script references.

It imports nothing of the engine. The rules that compose or compile (a template's measure list against the registry and its
switches, the generated tail of a template that has one, the notes' verbs planned on the synthetic data) are the engine's:
`python -m hicagent.library.check <tree>` (src/hicagent/library/check.py), which registration and
scripts/assets/render.py run beside this tool. The engine composes templates from composition.yaml; nothing here does.

cards.py does not read this file: the registry, vocabulary, families' depth words and combined verdicts it needs come from the
engine's catalog (hicagent.asset_api.measure_index), the scale kinds from pair_scale.py, which this file shares with it."""
import importlib.util
import re
import sys
from pathlib import Path

import yaml

SET = Path(__file__).resolve().parents[1]


def _sibling(name):
    """A module of tools/ by path (tools/ is not a package, and this file may be loaded by path as well as run)."""
    spec = importlib.util.spec_from_file_location(f'layered_{name}_for_render', Path(__file__).resolve().parent / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pair_scale = _sibling('pair_scale').pair_scale


# What the composer knows of this set besides its registry, vocabulary and fragments (composition.yaml)
COMPOSITION = yaml.safe_load((SET / 'composition.yaml').read_text())


VERDICT_BY = COMPOSITION['verdicts']['by']


def combined(v):
    """A verdict that combines the measure's verdict against the reference (`to_reference`, another measure's
    pair_contrast) with a pair_contrast against a second baseline (`to_treated`) through the operator `by`, which
    writes `<by>/status.tsv`; its class words are the glossary entry `verdict.<by>` (`classes`)."""
    return isinstance(v, dict) and isinstance(v.get('to_treated'), dict)


def judged(v):
    """A verdict read against replicate variation: pair_contrast, or a combined verdict over pair_contrasts."""
    return isinstance(v, dict) and (v.get('by') == VERDICT_BY or combined(v))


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
                sources = spec.get('source') or {}
                basis = '; '.join(filter(None, (src.get('where') or src.get('paper') or src.get('library') or ''
                                                for src in (sources if isinstance(sources, list) else [sources]))))
                values.append({'concept': concept, 'family': block.get('group', ''), 'value': spec.get('default'),
                               'basis': basis, **({'only_with': block['measures']} if block.get('measures') else {})})
        out.append({**{k: v[k] for k in ('name', 'title', 'aliases', 'means', 'not_available') if k in v},
                    'values': values})
    return out


def flow(value):
    # dumped inside a list: a bare scalar would end with the document marker '...'
    return yaml.safe_dump([value], default_flow_style=True, allow_unicode=True, sort_keys=False,
                          width=10 ** 6).strip()[1:-1]


def registry():
    return {m['measure']: m for m in (load(p) for p in sorted((SET / 'measures').glob('*.yaml')))}


def vocabulary():
    v = load_vocabulary()
    means = {}
    for c in v['concepts'] + v.get('labels', []) + v.get('scales', []):
        means[c['name']] = c['means']
        if c.get('list'):
            means[c['list']] = c['means']
    return v, means


UNIMPLEMENTED = 'not_implemented'


FAMILY_PREFIXES = [c['family'].removesuffix('-family') + '_' for c in VOCAB['scales']]


def compares_problems(measures):
    """A verdict's `compares` entries are read by the depth rule (rules/hic.py compare_problems): an entry it cannot read
    would leave a comparison out of the coverage, so it is a problem here, not a silent skip."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('_hic_rules', Path(__file__).resolve().parent.parent / 'rules' / 'hic.py')
    hic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hic)
    compare_problems = hic.compare_problems
    return [f'measures/{name}: verdict.compares: {p}' for name, m in measures.items() if isinstance(m.get('verdict'), dict)
            for p in map(compare_problems, m['verdict'].get('compares') or []) if p]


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


def sign_problems(measures):
    """Every measure (kind: measure) says which way its signed numbers point: `sign: none` (counts, fractions, absolute
    differences, classes, levels) or `sign: {positive: what a positive number means, of: [the delivered columns or
    metric values it applies to]}`. Each name in `of` is delivered (a column, or a value a delivered item selects);
    a measure delivering a column whose name says it is signed (SIGNED_COLUMN) is not `none`. (That every boundary-family
    measure with a sign has positive = stronger boundary, lead 2026-11-15, needs the family the composer finds: the engine's
    library check, hicagent.library.check.)"""""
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
    return problems


# The scale a judged measure's margin and replicate-pair range are in (registry `pair_value`, the number the pair table
# holds for two samples) against the scale of the numbers its card lists (registry `unit`): a reader who sets a plain
# difference of the listed numbers against a log2 ruler reads a wrong answer (two engine answers on the Nakato 2023 time
# course, 2026-11-16). The card says both scales (tools/cards.py _scale_line); a measure that has a verdict and no
# registered scale cannot be rendered.
def scale_problems(measures):
    """Every measure judged by pair_contrast or a combined verdict registers the scale of its pair numbers (pair_value, of
    a kind PAIR_SCALES knows) and the unit of the numbers its card lists (unit); every measure with a summary (its card's lines)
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
        if (judged(verdict) or m.get('summary')) and not m.get('unit'):
            problems.append(f'measures/{name}: its card prints numbers but the measure has no unit')
        # a level that is itself negative (a slope) reads the other way round from the sign of its change: the card
        # says in words which way it moved (cards._direction_lines)
        words = m.get('direction_words')
        if words is not None and not (isinstance(words, dict) and all(isinstance(words.get(k), str) and words[k] for k in ('higher', 'lower', 'says'))):
            problems.append(f'measures/{name}: direction_words needs higher, lower and says')
        if m.get('summary') and re.search(r'\bnegative\b', str(m.get('unit') or '')) and words is None:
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




QUESTION = 'in_question'   # vocabulary: a parameter users state in the question itself (its text explains it)


def question_problems(vocab):
    """A parameter flagged in_question must say, in English, what it sets (non-empty text) and have its meaning."""
    return [f"vocabulary {c['name']}: in_question needs one non-empty English sentence" for c in vocab['concepts']
            if QUESTION in c and not (isinstance(c[QUESTION], str) and c[QUESTION].strip() and c.get('means'))]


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
    """[operator-sources] a listed `sources` file must exist (a missing one fails loading). The Python modules an
    implementation imports are not listed: the code closure of its version (hicagent/library/closure.py) follows the
    imports down to the definitions used, and the core test test_closure_completeness checks that none is listed twice."""
    ops = root / 'operators'
    problems = []
    for name, (file, spec) in operator_specs(root).items():
        gone = sorted(x for x in set(spec.get('sources') or []) if not (ops / x).exists())
        if gone:
            problems.append(f'[operator-sources] operators/{file} {name}: gone {gone}')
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



def main(check):
    measures = registry()
    vocab, means = vocabulary()
    problems, changed = (status_problems(measures) + compares_problems(measures) + sign_problems(measures) + scale_problems(measures)
                         + source_problems(measures)
                         + english_problems(measures, 'measures') + english_problems(vocabulary_entries(vocab), 'vocabulary')
                         + english_problems(set_files('fragment'), 'fragments')
                         + english_problems(set_files('query'), 'queries')
                         + english_problems({'glossary': {'terms': entries('glossary')}}, 'glossary')
                         + question_problems(vocab)), []
    for name in vocab['applies_to']['fragments']:
        path = SET / 'fragments' / name / 'fragment.yaml'
        old = path.read_text()
        new = render_parameters(path, old, means, problems)
        yaml.safe_load(new)
        if new != old:
            changed.append(str(path.relative_to(SET)))
            if not check:
                path.write_text(new)
    problems += deprecated_problems()
    problems += operator_source_problems() + operator_reference_problems()
    for p in problems:
        print('problem:', p)
    for c in changed:
        print(('differs from the generated text:' if check else 'rewritten:'), c)
    return 1 if problems or (check and changed) else 0


if __name__ == '__main__':
    sys.exit(main('--check' in sys.argv))
