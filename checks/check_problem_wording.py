"""The asset text an agent reads gives context, not a verdict. The
same traps turned up more than once in the core and in the assets, so they are a check, by class, over the whole set:

1. No closing phrase: words that settle the question for the agent ("neither is an error", "not robust", "is not the
   answer", "as less certain", "either is fine", "not a change between", and "is the reading" followed in its sentence
   by words that set the other reading aside). Where the data cannot tell, the text says what it does not tell; where
   two readings answer one question, it says what each answers. FAIL.
2. No numbers of one run: "in a recorded run" or "in recorded runs" followed by a number (check_no_run_results covers
   the YAML in general terms; this also reads the queries' Python). FAIL.
3. A beside reading whose answers say it is another question ("not how far", "other direction", "another question"):
   it may belong in also:, the main reading of another comparison. WARN.
4. A problem whose `when` holds a number other than 0 and has no `when_source:`: the threshold's source, or that none
   sets it, is said with the condition (C19). WARN.

Read: the measures', queries' and method notes' YAML (problems' means and action, readings' answers, parameters'
decision, read_first, a method note's says), and every string of a query's Python outside docstrings (problem calls and
the answer block), a string built with + or an f-string read as one sentence with {} for what is filled in. The
phrase lists live here: add a phrase of the same kind when one turns up.

A file another package is rewriting is listed in PENDING with that package: its hits print but do not fail, and an
entry whose file is clean says it can go. Also the recipes' method flag text (C4: the |perm_z_mean| > 1 cut is the
library's, and no order of reporting). Reads text and calls one recipe helper, well under a second."""
import ast
import glob
import re
import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[1]

CLOSING = [
    r'neither is (?:an )?error',
    r'\bnot robust\b',
    r'\bis not the answer\b',
    r'\bas less certain\b',
    r'\beither is fine\b',
    r'\bnot a change between\b',
    # "is the reading" (not "the reading's") and, later in its sentence, words that set the other one aside; or a
    # ranking of it ("the reading to report / lead with")
    r"\bis the reading\b(?!'|s\b)(?=[^.;]*\b(?:not|rather than|instead|the other|never)\b)",
    r'\bis the reading to (?:report|lead with|give|use)\b',
]
RUN_NUMBER = r'\bin (?:a |one )?recorded runs?\b[^.;]{0,80}?\d'
OTHER_QUESTION = r'\bnot how far\b|\bother direction\b|\banother question\b'
FIELDS = {'means', 'action', 'answers', 'decision', 'read_first', 'says'}

# files another change is rewriting: {path: change}. Their hits print and do not fail; remove an entry once that
# change has merged and its file is clean (the check says when).
PENDING = {}


def closing(text):
    """The closing phrases in a text, as matched."""
    return [m.group(0) for p in CLOSING for m in re.finditer(p, ' '.join(str(text).split()), re.I)]


def run_number(text):
    m = re.search(RUN_NUMBER, ' '.join(str(text).split()), re.I)
    return m.group(0) if m else None


def other_question(text):
    m = re.search(OTHER_QUESTION, str(text), re.I)
    return m.group(0) if m else None


def numbers_in_when(when):
    """The numbers of a `when` other than 0 (a digit inside a column name, reach_3prime, is no number)."""
    found = re.findall(r'(?<![\w.])(\d+(?:\.\d+)?(?:e[+-]?\d+)?)(?![\w.])', str(when), re.I)
    return [n for n in found if float(n) != 0]


def needs_when_source(spec):
    return bool(numbers_in_when(spec.get('when', ''))) and not str(spec.get('when_source') or '').strip()


# ------------------------------------------------------------------------------------------- one case each way
assert closing('both readings are defined, neither is an error') == ['neither is an error']
assert closing('report the change as not robust.') and closing('the ratio is not the answer, the O/E is')
assert closing('report the unpaired classes as less certain') and closing('either is fine here')
assert closing('mostly the sign noise of one map, not a change between the conditions')
assert closing('a direction that holds on most chromosomes is the reading; the other comes from the classes') == []  # ;
assert closing('the fixed one is the reading, not the pooled one')
assert closing('noise adds variance, so this is the reading to report')
assert closing("the same kind is the reading's own negative control") == []
assert closing('This is the reading of Lun and Smyth 2015 Fig. 5') == []
assert closing('they cannot be told from the sign noise of one map; the switches on both halves are the part beyond '
               'it') == []
assert closing('whether the direction depends on X is not known from this call') == []
assert closing('a robust reading') == [] and closing('not robustly tested') == []
assert run_number('in recorded runs the counts varied between chromosomes 9.5 to 41')
assert run_number('in a recorded run 56 % against 92 %')
assert run_number('a recorded run differs; say why in general terms') is None
assert run_number('in recorded runs the counts varied') is None
assert other_question('how strong the stripe is, not how far it reaches') == 'not how far'
assert other_question('the other direction: the share of the calls') and other_question('another question: which')
assert other_question('the same at full depth') is None
assert numbers_in_when('band == None and band_high_bp > 1000000') == ['1000000']
assert numbers_in_when('reach_3prime_lower_bound_bp > 0') == []
assert numbers_in_when('grouping == own and units_per_condition <= 1') == ['1']
assert needs_when_source({'when': 'x > 1e6'}) and not needs_when_source({'when': 'x > 1e6', 'when_source': 'no source'})
assert not needs_when_source({'when': 'n_with_p == 0'})
assert not needs_when_source({'when': 'x > 2', 'when_source': '2: Rao et al. 2014'})

# C4: the recipes' method flag (an off-centre permutation null) names its |perm_z_mean| > 1 cut as the library's and
# orders no report
sys.path.insert(0, str(root / 'recipes'))
from _spatial import method_flags  # noqa: E402

flag = ' '.join(method_flags([{'class_a': 'A', 'perm_z_mean': 2.4}])['genomic_objects_not_independent'])
assert 'a library convention, not a field standard' in flag and 'before the association' not in flag, flag
assert not closing(flag), flag
assert method_flags([{'class_a': 'A', 'perm_z_mean': 0.4}]) == {}


# --------------------------------------------------------------------------------------------------- the set
def yaml_texts(rel, node, where=''):
    """(where, field, text) of the fields read in a YAML tree; readings under beside carry 'beside'."""
    if isinstance(node, dict):
        for k, v in node.items():
            w = f'{where}.{k}' if where else str(k)
            if k in FIELDS:
                for i, t in enumerate(v if isinstance(v, list) else [v]):
                    if isinstance(t, str):
                        yield (w + (f'[{i}]' if isinstance(v, list) else ''), k, t)
            if isinstance(v, (dict, list)):
                yield from yaml_texts(rel, v, w)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from yaml_texts(rel, v, f'{where}[{i}]')


def problems_of(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == 'problems' and isinstance(v, list):
                yield from (p for p in v if isinstance(p, dict) and 'when' in p)
            elif isinstance(v, (dict, list)):
                yield from problems_of(v)
    elif isinstance(node, list):
        for v in node:
            yield from problems_of(v)


def render(node):
    """A string expression as one text: constants as they are, anything filled in as {} (an f-string's values, the
    calls and names of a + chain); None when the expression holds no string."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        return ''.join(v.value if isinstance(v, ast.Constant) else '{}' for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = render(node.left), render(node.right)
        if a is None and b is None:
            return None
        return (a if a is not None else '{}') + (b if b is not None else '{}')
    return None


def py_texts(path):
    """(line, text) of every string expression of a Python file outside docstrings."""
    tree = ast.parse(Path(path).read_text())
    docs = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body and \
                isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
            docs.add(id(n.body[0].value))
    seen = set()

    def visit(n):
        if id(n) in docs:
            return
        text = render(n) if isinstance(n, (ast.Constant, ast.JoinedStr, ast.BinOp)) else None
        if text is not None:
            seen.add(id(n))
            yield n.lineno, text
            if not isinstance(n, ast.BinOp):
                return
        for c in ast.iter_child_nodes(n):
            if text is not None and isinstance(c, (ast.Constant, ast.JoinedStr, ast.BinOp)):
                continue            # part of the text just read
            yield from visit(c)

    yield from visit(tree)


fails, pending, warns = [], [], []
files = sorted(glob.glob(str(root / 'measures' / '*.yaml')) + glob.glob(str(root / 'queries' / '*.yaml'))
               + glob.glob(str(root / 'methods' / '*.yaml')))
hit_files = set()
for f in files:
    rel = Path(f).relative_to(root).as_posix()
    data = yaml.safe_load(open(f)) or {}
    for where, field, text in yaml_texts(rel, data):
        for what in closing(text) + ([run_number(text)] if run_number(text) else []):
            (pending if rel in PENDING else fails).append(f'{rel} {where}: "{what}"' + (
                f' (pending: {PENDING[rel]})' if rel in PENDING else ''))
            hit_files.add(rel)
        if field == 'answers' and '.beside[' in where and other_question(text):
            warns.append(f'{rel} {where}: a beside reading says "{other_question(text)}": another question may be an '
                         'also: reading, not a fork')
    for spec in problems_of(data):
        if needs_when_source(spec):
            warns.append(f'{rel} problem {spec.get("object", "?")!r}: when {spec["when"]!r} holds '
                         f'{", ".join(numbers_in_when(spec["when"]))} and no when_source: (where the number comes '
                         'from, or that no source sets it)' + (f' (pending: {PENDING[rel]})' if rel in PENDING else ''))
for f in sorted(glob.glob(str(root / 'queries' / '*.py'))):
    rel = Path(f).relative_to(root).as_posix()
    for line, text in py_texts(f):
        for what in closing(text) + ([run_number(text)] if run_number(text) else []):
            (pending if rel in PENDING else fails).append(f'{rel}:{line}: "{what}"' + (
                f' (pending: {PENDING[rel]})' if rel in PENDING else ''))
            hit_files.add(rel)
clean = sorted(f for f in PENDING if (root / f).is_file() and f not in hit_files)

for w in warns:
    print('WARN', w)
for p in pending:
    print('PENDING', p)
for f in clean:
    print(f'NOTE {f} has no closing phrase now: its PENDING entry ({PENDING[f]}) can go once that package has merged')
if fails:
    print('closing phrases or one run\'s numbers in agent text (say what the data do and do not tell; the run goes in '
          'the lab records):')
    print('\n'.join(fails))
    sys.exit(1)
print(f'ok: {len(files)} YAML and {len(glob.glob(str(root / "queries" / "*.py")))} query files, no closing phrase '
      f'outside the pending files ({len(pending)} there), {len(warns)} warnings')
