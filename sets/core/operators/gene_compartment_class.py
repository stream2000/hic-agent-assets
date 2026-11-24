"""Adapter: each gene of a gene table placed at its TSS in the Hi-C bins and given that bin's compartment class.

A gene's position is its transcription start site: the start of a '+' gene, end - 1 of a '-' gene (0-based); its bin
is the Hi-C bin containing that base. From a pc1_track (one Hi-C sample) the class is A (E1 > 0) or B (E1 < 0) of
that bin; from a compartment_bins table (one row per bin and condition: the reference condition's and the
condition's mean E1) it is the switch class "<reference>-to-<condition>" of the two signs: A-to-A, A-to-B, B-to-A,
B-to-B. A TSS in a bin without E1 (masked, outside the view, a mean with a missing replicate), or with E1 = 0, or
outside every bin, has no class (None), never a guessed one. The gene's value (expression, fold change ...) is
carried beside it unchanged. With match_condition a gene table meets only the compartments of its own
declared condition (a fold change of a condition against the reference, read against that condition's switch). Knows nothing of what the value measures."""
import numpy as np
import pandas as pd

from ._common import COORDS, outputs, read_table, write_table
from ._columns import column_of
from ._interval_classes import class_intervals

COLUMNS = ['sample', 'condition', 'reference_condition', 'gene_set', 'gene_set_condition', 'gene_id', 'chrom', 'tss',
           'bin_start', 'bin_end', 'e1', 'reference_e1', 'class', 'value']


def gene_table(obj, value_column):
    """chrom, tss, gene_id, value of a registered gene table (the importer keeps the other columns beside the
    coordinates); refuses a gene without a strand: the TSS needs it."""
    frame = read_table(obj.path)[0]
    side = obj.path.parent / 'annotations.parquet'
    if side.exists():
        extra = read_table(side)[0]
        frame = pd.concat([frame.reset_index(drop=True), extra.drop(columns=[c for c in extra if c in frame]).reset_index(drop=True)], axis=1)
    name = obj.facts.get('sample') or obj.object_id
    value_column = column_of(frame.columns, value_column)
    if value_column not in frame:
        raise ValueError(f"gene table {name} has no column {value_column!r} (columns: {', '.join(map(str, frame.columns))}); "
                         f"name the value column with gene_value_column")
    if 'strand' not in frame or not frame.strand.isin(['+', '-']).all():
        bad = frame.loc[~frame.get('strand', pd.Series(index=frame.index, dtype=object)).isin(['+', '-'])]
        raise ValueError(f'gene table {name}: {len(bad)} genes without a + or - strand; the TSS needs the strand')
    ids = frame['gene_id'] if 'gene_id' in frame else frame.get('name', pd.Series(range(len(frame))))
    start, end = frame.start.to_numpy('int64'), frame.end.to_numpy('int64')
    return pd.DataFrame({'gene_id': ids.astype(str).to_numpy(), 'chrom': frame.chrom.astype(str).to_numpy(),
                         'tss': np.where(frame.strand.eq('+'), start, end - 1),
                         'value': pd.to_numeric(frame[value_column], errors='coerce').to_numpy(float)})


def at_bins(genes, bins):
    """Index into bins of the bin containing each TSS (-1 when none); bins are non-overlapping per chromosome."""
    where = np.full(len(genes), -1)
    for chrom, part in bins.groupby('chrom', sort=False):
        part = part.sort_values('start')
        at = np.flatnonzero(genes.chrom.to_numpy() == chrom)
        if not len(at):
            continue
        tss = genes.tss.to_numpy('int64')[at]
        k = np.searchsorted(part.start.to_numpy('int64'), tss, side='right') - 1
        ok = (k >= 0) & (tss < part.end.to_numpy('int64')[np.maximum(k, 0)])
        where[at[ok]] = part.index.to_numpy()[k[ok]]
    return where


def sign(values):
    v = np.asarray(values, dtype=float)
    out = np.where(v > 0, 'A', np.where(v < 0, 'B', None)).astype(object)
    out[~np.isfinite(v)] = None
    return out


def placed(genes, bins, where, e1, reference=None):
    hit = where >= 0
    take = lambda column: np.where(hit, bins[column].reindex(where).to_numpy(), np.nan) if column else np.full(len(genes), np.nan)
    frame = genes.assign(bin_start=take('start'), bin_end=take('end'), e1=take(e1), reference_e1=take(reference))
    if e1 is None:
        frame['class'] = bins.interval_class.reindex(where).to_numpy()
        return frame
    now = sign(frame.e1)
    if reference is None:
        frame['class'] = now
    else:
        before = sign(frame.reference_e1)
        frame['class'] = [f'{a}-to-{b}' if a is not None and b is not None else None for a, b in zip(before, now)]
    return frame


def _assembly(facts):
    ref = facts.get('reference')
    return facts.get('assembly') or (ref.get('assembly') if isinstance(ref, dict) else None)


def check_same_genome(comp, bins, obj, genes):
    """Refuse a gene table on another assembly than the compartments (both known), or with no TSS on any of their
    chromosomes (another spelling, '21' against 'chr21'): never an all-unclassified table for these."""
    name = obj.facts.get('sample') or obj.object_id
    ours, theirs = _assembly(comp.facts), _assembly(obj.facts)
    if ours and theirs and ours != theirs:
        raise ValueError(f'gene table {name} is on assembly {theirs} but the compartments are on {ours}: '
                         f'use a gene annotation of {ours}')
    on_map = set(bins.chrom)
    if len(genes) and not on_map & set(genes.chrom):
        show = lambda names: ', '.join(sorted(map(str, names))[:4]) + (' ...' if len(names) > 4 else '')
        raise ValueError(f'gene table {name} has no gene on any chromosome of the compartments (genes: '
                         f'{show(set(genes.chrom))}; compartments: {show(on_map)}): rename the chromosomes to the '
                         f"map's spelling or select chromosomes the table covers")


def labelled_groups(comp, params):
    table = class_intervals(comp, params['interval_class_column'])
    chroms = params['chroms']
    if chroms:
        table = table.loc[table.chrom.isin(chroms)]
    sample = comp.facts.get('sample') or comp.object_id
    samples = table['sample'].fillna(sample) if 'sample' in table else pd.Series(sample, index=table.index)
    for name, bins in table.groupby(samples, sort=False):
        bins = bins.sort_values(COORDS).reset_index(drop=True)
        prior_end = bins.groupby('chrom', sort=False).end.shift()
        if (bins.start < prior_end).any():
            raise ValueError(f'class intervals overlap within sample {name}: each TSS needs one class')
        yield dict(sample=name, condition=comp.facts.get('condition'), reference_condition=None), bins, None, None


def run(ctx, inputs, params):
    genes = [(obj, gene_table(obj, params['value_column'])) for obj in inputs['genes']]
    names = {}
    multiple_contrasts = sum(bool(obj.facts.get('reference_archive')) for obj, _ in genes) > 1
    for obj, _ in genes:
        name = obj.facts.get('sample') or obj.object_id
        if multiple_contrasts and obj.facts.get('reference_archive'):
            baseline = obj.facts['reference_condition']
            name = f"{name} vs {baseline} ({obj.facts['reference_archive']})"
        names[obj.object_id] = name
    rows = []
    for comp in inputs['compartments']:
        if comp.type not in ('pc1_track', 'compartment_bins'):
            groups = labelled_groups(comp, params)
        elif comp.type == 'pc1_track':
            table = read_table(comp.path)[0].assign(chrom=lambda f: f.chrom.astype(str)).reset_index(drop=True)
            groups = [(dict(sample=comp.facts['sample'], condition=comp.facts.get('condition'), reference_condition=None),
                       table[COORDS + ['E1']], 'E1', None)]
        else:
            table = read_table(comp.path)[0].assign(chrom=lambda f: f.chrom.astype(str))
            groups = [(dict(sample=None, condition=c, reference_condition=r), part.reset_index(drop=True), 'pc1', 'reference_pc1')
                      for (r, c), part in table.groupby(['reference_condition', 'condition'], sort=False)]
        for key, bins, e1, reference in groups:
            for obj, frame in genes:
                if params['match_condition'] and obj.facts.get('condition') != key['condition']:
                    continue
                if (params['match_condition'] and obj.facts.get('reference_archive') and key['reference_condition']
                        and obj.facts['reference_condition'] != key['reference_condition']):
                    continue
                check_same_genome(comp, bins, obj, frame)
                where = at_bins(frame, bins)
                rows.append(placed(frame, bins, where, e1, reference).assign(
                    gene_set=names[obj.object_id], gene_set_condition=obj.facts.get('condition'), **key))
    frame = pd.concat(rows, ignore_index=True)[COLUMNS] if rows else pd.DataFrame(columns=COLUMNS)
    unpaired = sorted(set(names.values()) - set(frame.gene_set))
    if params['match_condition'] and unpaired:
        have = sorted({str(c) for c in frame.condition.dropna()} | {str(c) for comp in inputs['compartments'] for c in
                       ([comp.facts.get('condition')] if comp.type == 'pc1_track' else [])})
        raise ValueError(f"gene tables {', '.join(unpaired)} name a condition with no compartments to compare "
                         f"(gene table conditions: {sorted({str(o.facts.get('condition')) for o, _ in genes})}; "
                         f"compartment conditions: {have or 'none'}): declare each gene table with the condition it "
                         f"measures, and select that condition")
    meta = dict(position='TSS: start of a + gene, end - 1 of a - gene (0-based); the Hi-C bin containing it',
                classes='pc1_track: A (E1 > 0), B (E1 < 0); compartment_bins: <reference>-to-<condition> of the '
                        'condition-mean E1 signs; supplied intervals: the named label at the TSS; no label = no class',
                gene_sets={names[o.object_id]: dict(condition=o.facts.get('condition'),
                           source=o.facts.get('source'), object_id=o.object_id) for o, _ in genes},
                compartments=[c.object_id for c in inputs['compartments']], value_column=params['value_column'])
    # one file per use (result_key), so the delivered path does not depend on what else a plan places
    path = write_table(ctx, f"result/gene_compartment_class/{params['result_key']}.parquet", frame, meta, tsv=True)
    return outputs({'genes': path}, {'genes': meta},
                   {'n_genes': int(len(frame)), 'n_unclassified': int(frame['class'].isna().sum())})
