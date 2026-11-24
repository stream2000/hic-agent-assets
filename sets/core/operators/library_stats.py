"""Library-level QC read from each sample's registered alignment / pair statistics reports (alignment_stats), and the
layout of the registered sequencing batches against the conditions (batch).

Formats are recognised from the file's own keys, not from its name:
- pairtools stats (also distiller and CustardPy qc_report/pairtools*.stats.txt): `key<TAB>value` lines with total,
  total_mapped, total_dups, total_nodups, cis, trans, cis_20kb+;
- CustardPy get_qc.py summary (qc_report/mapping_stats.txt): `Total Read Pairs   520,547,409  100%` lines;
- Juicer inter.txt / inter_30.txt: `Sequenced Read Pairs:  497,193,265` lines;
- HiC-Pro .mpairstat (Total_pairs_processed, Reported_pairs) and .mergestat / allValidPairs.mergestat
  (valid_interaction, valid_interaction_rmdup, cis_interaction, trans_interaction, cis_longRange, cis_shortRange).
Several reports of one sample are read in the registered order; a count the first one gives is not replaced.

One number is read from the matrix itself, not from a report: bins_kept_fraction, the share of the matrix's bins that
carry a finite value in its balancing weight column (the bins the balancing kept; the rest are masked). It is given
for every sample whether or not a report is registered, and it is a level: no pass mark is set on it."""
import itertools
import os
import re
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from ._common import output, write_table
from ._limits import DataUnavailable

LONG = 20000   # the long-range cut every supported tool reports (pairtools cis_20kb+, Juicer >20Kb, HiC-Pro, CustardPy)

# per format: normalised count -> the tool's key
KEYS = {
    'pairtools': {'total': 'total', 'mapped': 'total_mapped', 'dups': 'total_dups', 'nodups': 'total_nodups',
                  'cis': 'cis', 'trans': 'trans', 'cis_long': 'cis_20kb+'},
    'custardpy': {'total': 'Total Read Pairs', 'mapped': 'Mapped Read Pairs', 'dups': 'PCR Dup Read Pairs',
                  'nodups': 'No-Dup Read Pairs', 'cis': 'No-Dup Cis Read Pairs', 'trans': 'No-Dup Trans Read Pairs',
                  'cis_long': 'No-Dup Cis Read Pairs >= 20kb'},
    'juicer': {'total': 'Sequenced Read Pairs', 'mapped': 'Alignable (Normal+Chimeric Paired)',
               'dups': ('PCR Duplicates', 'Optical Duplicates'), 'nodups': 'Hi-C Contacts',
               'cis': 'Intra-chromosomal', 'trans': 'Inter-chromosomal', 'cis_long': 'Long Range (>20Kb)'},
    'hicpro': {'total': 'Total_pairs_processed', 'mapped': 'Reported_pairs', 'valid': 'valid_interaction',
               'nodups': 'valid_interaction_rmdup', 'cis': 'cis_interaction', 'trans': 'trans_interaction',
               'cis_long': 'cis_longRange'},
}

DEFINITIONS = {
    'total_pairs': 'sequenced read pairs (pairtools total, Juicer Sequenced Read Pairs, HiC-Pro Total_pairs_processed, '
                   'CustardPy Total Read Pairs)',
    'mapped_fraction': 'read pairs with both sides mapped over all read pairs (pairtools total_mapped; Juicer Normal + '
                       'Chimeric Paired; HiC-Pro Reported_pairs)',
    'duplicate_fraction': 'PCR (and optical) duplicate pairs over the pairs that were deduplicated: mapped pairs for '
                          'pairtools, Juicer and CustardPy; valid pairs for HiC-Pro (valid_interaction - '
                          'valid_interaction_rmdup)',
    'valid_pairs': 'deduplicated pairs that make contacts (pairtools total_nodups, Juicer Hi-C Contacts, HiC-Pro '
                   'valid_interaction_rmdup, CustardPy No-Dup Read Pairs)',
    'cis_fraction': 'cis (both ends on one chromosome) over cis + trans deduplicated pairs; from the alignment '
                    'statistics, not from the matrix',
    'long_range_fraction': f'cis pairs at least {LONG // 1000} kb apart over all cis pairs',
    'long_short_ratio': f'cis pairs at least {LONG // 1000} kb apart over cis pairs closer than {LONG // 1000} kb',
}
METRICS = list(DEFINITIONS)   # the metrics read from the statistics reports
BINS_KEPT = 'bins_kept_fraction'
DEFINITIONS[BINS_KEPT] = ('bins with a finite value in the matrix\'s balancing weight column over all bins of that matrix '
                          '(the bins the balancing kept; the others are masked), at the one resolution the step was '
                          'given and over every chromosome of the file; read from the matrix, not from a report; a level, '
                          'with no pass mark')


def _number(text):
    text = text.strip().replace(',', '')
    try:
        value = float(text)
    except ValueError:
        return None
    return value if np.isfinite(value) else None


def read_report(path):
    """(format, {tool key: number}) of one statistics report; ValueError when no supported format matches."""
    lines = Path(path).read_text(errors='replace').splitlines()
    tab = {}
    for line in lines:
        parts = re.split(r'\t+|\s{2,}', line.strip())
        if len(parts) >= 2 and not line.startswith('#'):
            value = _number(parts[1])
            if value is not None:
                tab.setdefault(parts[0].strip(), value)
    if {'total', 'total_mapped', 'cis', 'trans'} <= tab.keys():
        return 'pairtools', tab
    if 'Total Read Pairs' in tab:
        return 'custardpy', tab
    if {'Total_pairs_processed', 'valid_interaction'} & tab.keys():
        return 'hicpro', tab
    colon = {}
    for line in lines:
        hit = re.match(r'\s*([^:]+?):\s+([\d,]+)', line)
        if hit:
            colon.setdefault(hit.group(1).strip(), _number(hit.group(2)))
    if 'Sequenced Read Pairs' in colon:
        return 'juicer', colon
    raise ValueError(f'{path}: not a recognised alignment statistics report (pairtools stats, CustardPy '
                     'mapping_stats.txt, Juicer inter.txt, HiC-Pro .mpairstat / .mergestat)')


def counts(fmt, raw):
    """The normalised counts a report gives (missing ones left out)."""
    out = {}
    for name, key in KEYS[fmt].items():
        keys = key if isinstance(key, tuple) else (key,)
        values = [raw.get(k) for k in keys]
        if all(v is None for v in values):
            continue
        out[name] = sum(v for v in values if v is not None)
    if fmt == 'hicpro' and 'valid' in out and 'nodups' in out:
        out['dups'] = out['valid'] - out['nodups']
    return out


def metrics(c, fmt):
    """[(metric, value, numerator, denominator)] from normalised counts."""
    def frac(a, b):
        return (c[a] / c[b] if c[b] else np.nan, c[a], c[b]) if a in c and b in c else None
    rows = {'total_pairs': (c['total'], None, None) if 'total' in c else None,
            'mapped_fraction': frac('mapped', 'total'),
            'duplicate_fraction': frac('dups', 'valid' if fmt == 'hicpro' else 'mapped'),
            'valid_pairs': (c['nodups'], None, None) if 'nodups' in c else None}
    if 'cis' in c and 'trans' in c:
        both = c['cis'] + c['trans']
        rows['cis_fraction'] = (c['cis'] / both if both else np.nan, c['cis'], both)
    rows['long_range_fraction'] = frac('cis_long', 'cis')
    if 'cis_long' in c and 'cis' in c:
        short = c['cis'] - c['cis_long']
        rows['long_short_ratio'] = (c['cis_long'] / short if short else np.nan, c['cis_long'], short)
    return [(m, *rows[m]) for m in METRICS if rows.get(m) is not None]


def bins_kept(obj, weight):
    """(value, kept bins, bins, note) of one matrix: the share of its bins with a finite value in the weight column.
    The value is NaN, with the reason in the note, when the matrix cannot be opened or has no such column: a matrix whose
    kept bins cannot be counted is never given a share."""
    if not Path(obj.path).exists():
        return np.nan, None, None, f'the matrix file is not at {obj.path}'
    try:
        bins = cooler.Cooler(obj.uri).bins()[:]
    except (OSError, ValueError, KeyError) as error:
        return np.nan, None, None, f'the matrix could not be opened ({error})'
    if weight not in bins:
        return np.nan, None, len(bins), f"the matrix has no weight column '{weight}'"
    kept = int(np.isfinite(bins[weight]).sum())
    return (kept / len(bins) if len(bins) else np.nan), kept, len(bins), ''


def batches_of(value):
    """A registered batch as a set of labels (a sample sequenced on several runs lists them all)."""
    if value in (None, '', []):
        return set()
    return {str(v) for v in (value if isinstance(value, list) else [value])}


def layout(samples):
    """The layout of batches against conditions over the samples with both: rows for the dataset and for each ordered
    condition pair. samples: {sample: (condition, set of batches)}.
    - confounded: no batch holds two conditions, so every condition difference is also a batch difference;
    - crossed: every batch holds every condition, so conditions can be compared within each batch;
    - partial: some batch holds two conditions, but not every batch holds every condition;
    - not_evaluable: fewer than two conditions among the samples with a batch.
    A pair: no_shared_batch (the two conditions never share a batch: their difference cannot be told from a batch
    difference), shared_in_every_batch (every batch holding either holds both), some_shared_batch otherwise."""
    known = {s: (c, b) for s, (c, b) in samples.items() if b and c is not None}
    holds = {}
    for c, bs in known.values():
        for b in bs:
            holds.setdefault(b, set()).add(c)
    conditions = sorted({c for c, _ in known.values()})
    unknown = sorted(set(samples) - set(known))
    text = ' | '.join(f"{b}: {', '.join(sorted(cs))}" for b, cs in sorted(holds.items()))
    base = dict(n_batches=len(holds), n_conditions=len(conditions), n_samples=len(known),
                samples_without_batch=', '.join(unknown), layout=text)
    if len(conditions) < 2:
        status, reason = 'not_evaluable', 'fewer than two conditions among the samples with a registered batch'
    elif all(len(cs) == 1 for cs in holds.values()):
        status, reason = 'confounded', 'no batch holds two conditions: condition and batch differences cannot be told apart'
    elif all(len(cs) == len(conditions) for cs in holds.values()):
        status, reason = 'crossed', 'every batch holds every condition: conditions can be compared within each batch'
    else:
        status, reason = 'partial', 'some batches hold several conditions, others only one'
    rows = [dict(level='dataset', condition_a='', condition_b='', status=status, shared_batches='', reason=reason, **base)]
    for a, b in itertools.permutations(conditions, 2):
        either = {x for x, cs in holds.items() if a in cs or b in cs}
        shared = sorted(x for x in either if {a, b} <= holds[x])
        pair = ('no_shared_batch' if not shared else 'shared_in_every_batch' if len(shared) == len(either)
                else 'some_shared_batch')
        rows.append(dict(level='pair', condition_a=a, condition_b=b, status=pair, shared_batches=', '.join(shared),
                         reason=f'{len(shared)} of the {len(either)} batches holding {a} or {b} hold both', **base))
    return rows


LIBRARY_COLUMNS = ['sample', 'condition', 'batch', 'metric', 'value', 'numerator', 'denominator', 'format', 'source',
                   'definition']
DESIGN_COLUMNS = ['level', 'condition_a', 'condition_b', 'status', 'shared_batches', 'n_batches', 'n_conditions',
                  'n_samples', 'samples_without_batch', 'layout', 'reason']


def run(ctx, inputs, params):
    rows, samples, formats, unreadable, report_rows, no_bins = [], {}, {}, [], 0, []
    weight = params.get('weight', 'weight')
    for obj in inputs['matrices']:
        sample, condition = obj.facts['sample'], obj.facts.get('condition')
        batches = batches_of(obj.facts.get('batch'))
        samples[sample] = (condition, batches)
        have, origin = {}, {}
        for record in obj.facts.get('alignment_stats') or []:
            if not os.access(record['path'], os.R_OK):
                # registered but missing: that sample's rows are left out and said, not a failed run (the plan said it)
                unreadable.append(record['path'])
                continue
            fmt, raw = read_report(record['path'])
            for name, value in counts(fmt, raw).items():
                if name not in have:
                    have[name], origin[name] = value, (fmt, record['path'])
            formats.setdefault(sample, []).append(f"{fmt}: {record['path']}")
        if have:
            fmt = origin.get('total', next(iter(origin.values())))[0]
            for metric, value, numerator, denominator in metrics(have, fmt):
                report_rows += 1
                rows.append(dict(sample=sample, condition=condition, batch=', '.join(sorted(batches)), metric=metric,
                                 value=float(value), numerator=numerator, denominator=denominator, format=fmt,
                                 source='; '.join(formats[sample]), definition=DEFINITIONS[metric]))
        value, kept, total, note = bins_kept(obj, weight)
        if note:
            no_bins.append(f'{sample} ({note})')
        rows.append(dict(sample=sample, condition=condition, batch=', '.join(sorted(batches)), metric=BINS_KEPT,
                         value=float(value), numerator=kept, denominator=total, format='matrix',
                         source=f"{obj.uri}, weight column '{weight}'" + (f': {note}' if note else ''),
                         definition=DEFINITIONS[BINS_KEPT]))
    if unreadable and not report_rows and not any(b for _, b in samples.values()):
        raise DataUnavailable(
            f'library QC: none of the {len(unreadable)} registered alignment / pair statistics reports is at its path '
            f'(e.g. {unreadable[0]}), and no batch is registered; correct the paths in the registry')
    if any(b for _, b in samples.values()):
        design = layout(samples)
    else:
        design = [dict(level='dataset', condition_a='', condition_b='', status='no_batch', shared_batches='',
                       n_batches=0, n_conditions=len({c for c, _ in samples.values()}), n_samples=0,
                       samples_without_batch=', '.join(samples), layout='',
                       reason='the dataset registers no batch for these samples; the layout cannot be read')]
    folder = 'result/library_stats'
    (ctx.staging / folder).mkdir(parents=True, exist_ok=True)
    library = write_table(ctx, f'{folder}/library.parquet', pd.DataFrame(rows, columns=LIBRARY_COLUMNS), tsv=True)
    layout_path = write_table(ctx, f'{folder}/design.parquet', pd.DataFrame(design, columns=DESIGN_COLUMNS), tsv=True)
    (ctx.staging / folder / 'README.md').write_text(
        'library.tsv: one row per sample and library metric, read from the alignment / pair statistics reports the '
        'dataset registers for the sample (alignment_stats; the format and file in format and source). These numbers '
        'describe the sequenced library before the matrix was built and are not recomputed from the matrix. '
        'bins_kept_fraction is the one exception, read from the matrix itself (format matrix): the share of its bins '
        'with a finite value in the balancing weight column (parameter weight), kept bins over all bins, for every '
        'sample; it is a level, no pass mark is set on it, and a matrix that cannot be opened or has no such column has '
        'value NaN with the reason in source. '
        'design.tsv: the registered sequencing or library batches (batch) against the conditions: level=dataset '
        'confounded / partial / crossed / not_evaluable, level=pair for each ordered pair of conditions whether they '
        'share a batch. Batches are taken as registered, never guessed from names or numbers.\n'
        + (f'Not read, these registered reports are missing (a sample none of whose '
           f'reports can be read has no report rows in library.tsv): {", ".join(unreadable)}\n' if unreadable else '')
        + (f'No bins_kept_fraction (value NaN): {"; ".join(no_bins)}\n' if no_bins else ''))
    out = output('library', library, facts={})
    out.files['design'] = layout_path
    out.stats['settings'] = {'long_range_cut': f'{LONG} bp'}
    if unreadable:
        out.stats['unreadable_reports'] = unreadable
    if no_bins:
        out.stats['no_bins_kept'] = no_bins
    return out
