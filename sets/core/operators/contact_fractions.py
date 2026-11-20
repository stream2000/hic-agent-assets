"""Per sample, the share of contacts between chromosomes (trans fraction) and the split of the cis contacts at 20 kb,
read from what the qc family already computed: the matrix QC table of each sample (matrix_qc: cis_fraction over every
chromosome of the file, cis_share_lt_20kb over the analysed chromosomes at its distance resolution) and, when the
dataset registers alignment / pair statistics reports, the library table (library_stats: cis_fraction,
long_range_fraction and long_short_ratio from pairtools / Juicer / HiC-Pro / CustardPy counts). Nothing is recomputed
from pixels or pairs; numerators and denominators are carried, and both sources are given side by side."""
import numpy as np
import pandas as pd

from ._common import output, read_table, write_table

FOLDER = 'result/contact_fractions'
COLUMNS = ['sample', 'condition', 'source', 'metric', 'value', 'numerator', 'denominator', 'bin_size', 'detail',
           'definition']
SHORT = 'cis_share_lt_20kb'
CUT = 20000
FINEST_USEFUL = CUT // 2   # bins of at most 10 kb keep the 20 kb cut to two bins (matrix_qc distance_resolution)
DEFINITIONS = {
    'trans_fraction': 'contacts whose two ends are on different chromosomes over all contacts',
    'cis_long_fraction': 'cis contacts at least 20 kb apart over all cis contacts',
    'cis_long_short_ratio': 'cis contacts at least 20 kb apart over cis contacts closer than 20 kb',
}
METRICS = list(DEFINITIONS)


def _frac(num, den):
    return num / den if den else np.nan


def qc_rows(obj, has_report=False):
    path = obj.path
    if path.is_dir():
        path = (sorted(path.rglob('qc_metrics.parquet')) or sorted(path.rglob('qc_metrics.tsv')))[0]
    frame, _ = read_table(path)
    frame = frame[frame.chrom.astype(str) == 'ALL']
    sample = obj.facts.get('sample') or str(frame['sample'].iloc[0])
    condition = obj.facts.get('condition') or str(frame['condition'].iloc[0])
    rows = []
    cis = frame[frame.metric == 'cis_fraction']
    if len(cis):
        r = cis.iloc[0]
        total, n_cis = int(r.denominator), int(r.numerator)
        rows.append(dict(sample=sample, condition=condition, source='matrix', metric='trans_fraction',
                         value=_frac(total - n_cis, total), numerator=total - n_cis, denominator=total,
                         bin_size=int(r.bin_size),
                         detail='raw counts of the matrix, every chromosome of the file, the main diagonal included'))
    short = frame[frame.metric == SHORT]
    if len(short):
        r = short.iloc[0]
        if int(r.bin_size) > FINEST_USEFUL:
            # a bin as wide as the cut puts every pair of one bin on the short side: not the 20 kb split
            why = (f'not given from the matrix: its finest bins here are {int(r.bin_size)} bp, wider than {FINEST_USEFUL} bp, '
                   'so the 20 kb cut cannot be read from bin starts; '
                   + ('the exact cut is the source=report row of this sample' if has_report else
                      'there are no report rows for this sample either (no alignment / pair statistics report is '
                      'registered with it), so it has no 20 kb value; a report registered for the sample gives the exact '
                      f'cut, and a map with bins of at most {FINEST_USEFUL} bp gives the matrix value'))
            for metric in ('cis_long_fraction', 'cis_long_short_ratio'):
                rows.append(dict(sample=sample, condition=condition, source='matrix', metric=metric, value=np.nan,
                                 numerator=None, denominator=None, bin_size=int(r.bin_size), detail=why))
            return sample, rows
        n_short, n_cis = int(r.numerator), int(r.denominator)
        n_long = n_cis - n_short
        detail = (f'raw cis counts of the analysed chromosomes at {int(r.bin_size)} bp bins, distance = difference of the '
                  f'two bin starts (a pair counts as < 20 kb only when its bins start less than 20 kb apart, so pairs up '
                  f'to one bin closer than 20 kb can count as >= 20 kb, and no pair at >= 20 kb counts as < 20 kb: the '
                  f'matrix can only overstate the >= 20 kb share)')
        rows.append(dict(sample=sample, condition=condition, source='matrix', metric='cis_long_fraction',
                         value=_frac(n_long, n_cis), numerator=n_long, denominator=n_cis, bin_size=int(r.bin_size),
                         detail=detail))
        rows.append(dict(sample=sample, condition=condition, source='matrix', metric='cis_long_short_ratio',
                         value=_frac(n_long, n_short), numerator=n_long, denominator=n_short, bin_size=int(r.bin_size),
                         detail=detail))
    return sample, rows


def report_rows(frame):
    rows = []
    for (sample, condition), part in frame.groupby(['sample', 'condition'], dropna=False, sort=False):
        by = {r.metric: r for r in part.itertuples()}
        detail = lambda r: f'{r.format} report: {r.source}'
        if 'cis_fraction' in by:
            r = by['cis_fraction']
            both, n_cis = float(r.denominator), float(r.numerator)
            rows.append(dict(sample=sample, condition=condition, source='report', metric='trans_fraction',
                             value=_frac(both - n_cis, both), numerator=both - n_cis, denominator=both, bin_size=None,
                             detail=detail(r) + ' (deduplicated cis + trans pairs)'))
        for ours, theirs in (('cis_long_fraction', 'long_range_fraction'), ('cis_long_short_ratio', 'long_short_ratio')):
            if theirs in by:
                r = by[theirs]
                rows.append(dict(sample=sample, condition=condition, source='report', metric=ours, value=float(r.value),
                                 numerator=r.numerator, denominator=r.denominator, bin_size=None,
                                 detail=detail(r) + ' (pair distances, the tool\'s own 20 kb cut)'))
    return rows


def run(ctx, inputs, params):
    report = []
    for obj in inputs.get('library') or []:
        frame, _ = read_table(obj.path)
        report += report_rows(frame)
    reported = {r['sample'] for r in report}
    rows = []
    for obj in inputs['metrics']:
        sample = obj.facts.get('sample')
        rows += qc_rows(obj, has_report=sample in reported)[1]
    rows += report
    table = pd.DataFrame(rows, columns=COLUMNS)
    if len(table):
        table['definition'] = table.metric.map(DEFINITIONS)
        table['metric'] = pd.Categorical(table.metric, METRICS)
        table = table.sort_values(['sample', 'metric', 'source'], kind='stable')
        table['metric'] = table.metric.astype(str)
    (ctx.staging / FOLDER).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, f'{FOLDER}/fractions.parquet', table, tsv=True)
    (ctx.staging / FOLDER / 'README.md').write_text(
        'fractions.tsv: per sample, metric and source (matrix: the sample\'s contact matrix through matrix QC; report: '
        'the alignment / pair statistics report the dataset registers, through library_stats), the value with its '
        'numerator and denominator. trans_fraction: contacts between different chromosomes over all contacts. '
        'cis_long_fraction and cis_long_short_ratio: cis contacts at least 20 kb apart over all cis contacts, and over '
        'those closer than 20 kb. The two sources differ where filters stand between the report and the matrix '
        '(mapping quality, chromosomes kept) and, for the 20 kb split, because the matrix knows only the bin starts '
        'of a pair (detail says at which bin size); the report gives the tools\' own count at the exact 20 kb cut.\n')
    return output('fractions', path, facts={})
