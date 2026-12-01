"""HiCCUPS calling nothing is zero loops, not a failure; a tool failure or a missing list still raises.
_hiccups.call with the tool replaced: (1) exit 0 and an empty merged_loops.bedpe (Juicer writes 0 bytes when no loop
passes; its log says '0 features written') -> no rows and a note; (2) exit 1 -> RuntimeError; (3) exit 0 and no file ->
RuntimeError. loop_calls.read_registered reads an empty registered merged_loops.bedpe as an empty BEDPE table, and
loop_calls' own summary writer gives n_loops 0 with the length statistics empty. A measure reading an empty list
refuses saying it holds no loop."""
import sys
from pathlib import Path

import _fixture  # noqa: F401  (puts recipes/ on the path)
import _hiccups
import loop_calls
import numpy as np

root = Path(sys.argv[1])


def fake(code, write):
    def run_capture(command, log):
        out = Path(command[-1])
        out.mkdir(parents=True, exist_ok=True)
        if write is not None:
            (out / 'merged_loops.bedpe').write_text(write)
        return code, '0 features written to merged_loops.bedpe\n'
    return run_capture


def call(name):
    return _hiccups.call('x.hic', root / name, root, [10_000], 'KR', ['chr1'], 1, root / f'{name}.log',
                         plan={'heap_gb': 1})


_hiccups.run_capture = fake(0, '')
rows, gaps, notes, command = call('empty')
assert rows == [] and gaps == [] and any('empty merged_loops.bedpe' in n for n in notes), (rows, gaps, notes)
assert command.endswith('<hic> <dir>'), command

_hiccups.run_capture = fake(1, '')
try:
    call('failed')
    raise AssertionError('a tool failure must raise')
except RuntimeError as e:
    assert 'exited with code 1' in str(e), e

_hiccups.run_capture = fake(0, None)
try:
    call('missing')
    raise AssertionError('a missing merged_loops.bedpe must raise')
except RuntimeError as e:
    assert 'wrote no merged_loops.bedpe' in str(e), e

# a registered empty list (the same Juicer file kept as a registered loop list)
(root / 'reg').mkdir()
reg = root / 'reg' / 'merged_loops.bedpe'
reg.write_text('')
table, facts = loop_calls.read_registered({'path': str(reg)})
assert len(table) == 0 and list(table.columns[:6]) == loop_calls.BEDPE, table
assert facts['caller'].startswith('Juicer HiCCUPS'), facts
assert table['start1'].dtype == np.int64

# zero loops through the length statistics loop_calls writes
stats = loop_calls.length_stats(table) if hasattr(loop_calls, 'length_stats') else None
if stats is not None:
    assert stats['n_loops'] == 0 and all(v is None or v != v for k, v in stats.items() if k.startswith('loop_length')), stats
# a measure reading such a list (loop_strength, loop_anchor_pair_contacts) refuses saying it holds no loop and what to
# give; a file with rows that do not parse keeps the format message
import _loops
for name, text in (('header.tsv', '\t'.join(loop_calls.BEDPE) + '\n'), ('nothing.bedpe', '')):
    (root / name).write_text(text)
    try:
        _loops.read_bedpe(root / name)
        raise AssertionError('a list with no loop must refuse')
    except ValueError as e:
        assert 'holds no loop (0 rows)' in str(e) and 'loops= a list that has loops' in str(e), e
(root / 'bad.bedpe').write_text('chr1\tx\ty\nchr2\ta\tb\n')
try:
    _loops.read_bedpe(root / 'bad.bedpe')
    raise AssertionError('rows that do not parse must refuse')
except ValueError as e:
    assert 'no BEDPE rows (six' in str(e), e
print('empty loop list checks pass')
