"""Point and interval containment, including reuse of a completed reference without any input maps."""
import sys
from pathlib import Path

import pandas as pd

from _fixture import job, parameters, result_table
from reference_boundaries import containing_domains, locus_interval


def lookup(text):
    locus = locus_interval(text, {'chr1': 5000, 'chr2': 5000}, ['chr1'])
    domains = pd.DataFrame([('chr1', 0, 2000), ('chr1', 1000, 2000), ('chr1', 2000, 3000), ('chr2', 0, 5000)],
                           columns=['chrom', 'start', 'end'])
    return containing_domains(domains, locus).index.tolist()


assert lookup('1:1,000') == [0, 1]
assert lookup('chr1:1000-2000') == [0, 1]
assert lookup('chr1:2000') == [2]
assert lookup('chr1:1999-2001') == []
assert lookup('chr1:3000') == []
for text in ['chr2:1', 'chr1:5000', 'chr1:1-1', 'chr1:20-10', 'chr1', 'chr1:-1']:
    try:
        lookup(text)
    except ValueError:
        continue
    raise AssertionError(text)


# A previous result supplies the full tables. A chromosome with no domains still has track bins.
root = Path(sys.argv[1])
inputs = {}
for key, text in {
    'reference': 'chrom\tstart\tend\tselected_on\n1\t1000\t2000\ta;b\n1\t2000\t3000\ta;b\n',
    'ref_boundaries': 'chrom\tstart\n1\t1000\n1\t2000\n1\t3000\n',
    'ref_track': 'chrom\tstart\tend\n1\t0\t5000\n2\t0\t4000\n',
    'ref_summary': 'n_called\tn_evaluable\tn_domains\tn_members\tcontact_shares\n3\t2\t2\t2\tA 60.0%; B 40.0%\n',
    'ref_parts': 'part\tn_called\nautosomes\t3\n',
}.items():
    path = root / f'{key}.tsv'
    path.write_text(text)
    inputs[key] = str(path)


def search(text):
    return job(root / text, 'reference_boundaries.py', inputs,
               parameters('reference_boundaries', mode='lookup', locus=text))


point = search('chr1:2000')
assert point['facts']['n_containing'] == 1 and point['facts']['n_called'] == 3
assert point['facts']['chroms'] == ['1', '2'] and 'A 60.0%' in point['facts']['on_these_data'][0]
assert '1:2000-3000' in point['facts']['on_these_data'][1]
assert result_table(point, 'containing').selected_on.tolist() == ['a;b']
for text in ('1:1999-2001', 'chr2:100'):
    empty = search(text)
    assert empty['facts']['n_containing'] == 0 and result_table(empty, 'containing').empty
    assert '0 matches' in empty['facts']['on_these_data'][1]
    for table in ('boundaries', 'domains', 'summary', 'track', 'parts'):
        assert empty['tables'][table] == point['tables'][table]
assert len(result_table(point, 'containing')) == 1 and len(result_table(point, 'domains')) == 2
for text, why in [('chr3:1', 'outside the chromosomes searched'), ('chr2:4000', 'length of 2')]:
    try:
        search(text)
    except ValueError as exc:
        assert why in str(exc), exc
    else:
        raise AssertionError(text)
