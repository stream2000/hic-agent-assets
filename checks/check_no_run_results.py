"""No definition text carries the result of one run (a question's own numbers were twice written into
a measure's answers, 'in a recorded run 56 % against 92 %' and '141 sites lay in 120 bins'; an agent reading the
definition page of that question then reads its answer). Every string of a measure, query, method note, keyword or
parameter YAML is searched for words that point at a run (a recorded run or analysis, a question and run number,
capital Q, two digits, r and the run, or a question id alone, capital Q and two digits, so a lower-case quartile
passes: the numbers that follow it are that question's). A definition says why a reading can differ, in general
terms; the run that showed it goes in the evaluation's records. Reads
YAML only, well under a second."""
import glob
import re
import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[1]
RUN = re.compile(r'recorded (?:run|analys[ie]s|call)|\bin (?:a|one) (?:real |past )?run\b|\bQ\d\d r\d+\b|(?-i:\bQ\d\d\b)', re.I)
bad = []


def walk(where, node):
    if isinstance(node, dict):
        for k, v in node.items():
            walk(f'{where}.{k}', v)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            walk(f'{where}[{i}]', v)
    elif isinstance(node, str):
        m = RUN.search(node)
        if m:
            bad.append(f'{where}: "{node[max(0, m.start() - 60):m.end() + 60]}"')


files = [f for d in ('measures', 'queries', 'methods') for f in sorted(glob.glob(str(root / d / '*.yaml')))]
files += [str(root / n) for n in ('keywords.yaml', 'parameters.yaml') if (root / n).is_file()]
for f in files:
    walk(Path(f).relative_to(root).as_posix(), yaml.safe_load(open(f)) or {})
if bad:
    print('definition text names a run (say the cause in general terms; the run goes in the lab records):')
    print('\n'.join(bad))
    sys.exit(1)
print(f'ok: {len(files)} YAML files, no run named in definition text')
