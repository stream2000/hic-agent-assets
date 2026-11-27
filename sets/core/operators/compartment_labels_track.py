"""compartment_call with method=registered_labels: a registered compartment label table read as the sample's track.

The registry holds the producer's own compartment classes for a map (declare.role compartment_labels): for Nakato 2023,
CustardPy's classifyCompartment.py classes Strong A / Weak A / Weak B / Strong B (and NaN) of the Juicer VC_SQRT
eigenvector, written to Compartment.<norm>.genome.All.bed by the manuscript's makeEigen.sh. Nothing is computed from the
contact map: the classes become a signed track on the map's bins, A > 0 and B < 0, the strength kept as an ordinal code
(Strong A 2, Weak A 1, Weak B -1, Strong B -2; NaN stays NaN), the class name in `compartment_class`. A two-class table
(A / B) gives 1 / -1.

What the values are: classes, not eigenvector amplitudes. CustardPy cuts at the per-chromosome quartiles of PC1, so its
A/B line is the chromosome's median PC1, not zero: A/B transitions read on this track are class changes at that median
split and can differ from the eigenvector's sign changes (facts `value_kind`, `ab_split`; the operator's reference: has the
measured difference on the 2023 maps). A profile of this track averages class codes.

The labels' sign is the producer's; it is not flipped. The Spearman rho of the codes with the orientation track is
computed per chromosome and recorded (gc_correlation) so the orientation check reads it as for any track."""
import numpy as np
import pandas as pd

from . import _chromnames
from ._common import COORDS, data_chroms, one, outputs, read_table, write_table
from .eigs_cis import ORIENTATION_TRACKS, _spearman, orientation_mode, phasing_track

METHOD = 'registered_labels'
CODES = {'strong a': 2.0, 'weak a': 1.0, 'weak b': -1.0, 'strong b': -2.0, 'a': 1.0, 'b': -1.0}
MISSING = {'nan', 'na', 'none', ''}


def _key(text):
    return ' '.join(str(text).replace('_', ' ').split()).lower()


def code_of(label):
    """The ordinal code of one class name (case, spaces and underscores ignored; StrongA = Strong A); NaN for a missing
    class; a ValueError names a class this reader does not know."""
    key = _key(label)
    if key in MISSING:
        return np.nan
    for spelled in (key, key.replace('strong', 'strong ').replace('weak', 'weak ')):
        spelled = ' '.join(spelled.split())
        if spelled in CODES:
            return CODES[spelled]
    raise ValueError(f'unknown compartment class {label!r}: the classes read are Strong A, Weak A, Weak B, Strong B '
                     '(or A, B) and NaN')


def label_table(obj, column):
    frame = read_table(obj.path)[0].reset_index(drop=True)
    side = obj.path.parent / 'annotations.parquet'
    if side.exists():
        extra = read_table(side)[0].reset_index(drop=True)
        frame = pd.concat([frame, extra.drop(columns=[c for c in extra if c in frame])], axis=1)
    if column not in frame:
        raise ValueError(f"the compartment label set {obj.facts.get('external_set') or obj.object_id} has no column "
                         f"{column!r} (columns: {', '.join(map(str, frame.columns))})")
    # the importer reads a literal NaN class as a missing value: it is the missing class either way
    labels = frame[column].astype(object).where(frame[column].notna(), 'NaN').astype(str)
    return frame[COORDS].assign(compartment_class=labels.to_numpy())


def run(ctx, inputs, params):
    labels = one(inputs, 'labels')
    matrices = inputs.get('matrix') or []
    if len(matrices) != 1:
        raise ValueError(f'method={METHOD} reads the label set of one map; {len(matrices)} matrices are bound')
    matrix = matrices[0]
    sample = matrix.facts.get('sample')
    size = (matrix.facts.get('binning') or {}).get('bin_size')
    table = label_table(labels, params.get('label_column') or 'name')
    widths = (table.end - table.start).to_numpy()
    sizes = data_chroms(matrix) or {}
    rename = _chromnames.rename(table.chrom.astype(str).unique(), {c: sizes.get(c) for c in sizes}, None)
    table['chrom'] = table.chrom.astype(str).replace(rename)
    # every label is one bin of the map (the last bin of a chromosome may be shorter)
    lengths = table.chrom.map(sizes)
    full = widths == size
    last = table.end.to_numpy() == lengths.to_numpy(dtype=float)
    if size is None or not (full | (last & (widths < (size or 0)))).all() or (table.start % size).any():
        raise ValueError(f'the compartment labels {labels.facts.get("external_set") or labels.object_id} are not on the '
                         f'{size} bp bins of {sample}: label widths {sorted(set(widths.tolist()))[:4]}; give the labels '
                         'of this resolution, or recompute with compartment_source=cooltools')
    if params.get('chroms'):
        wanted = {_chromnames.key(c) for c in params['chroms']}
        table = table.loc[table.chrom.map(_chromnames.key).isin(wanted)]
    else:
        table = table.loc[table.chrom.isin(sizes)] if sizes else table
    order = {c: i for i, c in enumerate(dict.fromkeys([*sizes, *table.chrom.astype(str)]))}
    table = (table.assign(_at=table.chrom.astype(str).map(order)).sort_values(['_at', 'start'], kind='stable')
             .drop(columns='_at').reset_index(drop=True))
    track = table[COORDS].copy()
    track['E1'] = table.compartment_class.map(code_of).astype(float)
    for i in range(1, params.get('n_eigs', 3)):
        track[f'E{i + 1}'] = np.nan
    track['compartment_class'] = table.compartment_class.to_numpy()
    track['chrom'] = pd.Categorical(track.chrom.astype(str), categories=list(dict.fromkeys([*sizes, *track.chrom])),
                                    ordered=True)
    phase, phase_source = phasing_track(ctx, matrix, size, track, params, inputs)
    phase = phase.assign(chrom=phase.chrom.astype(str))
    merged = track[COORDS].assign(chrom=track.chrom.astype(str)).merge(phase, on=COORDS, how='left')
    correlations = {}
    for chrom in pd.unique(track.chrom.astype(str)):
        here = (track.chrom.astype(str) == chrom).to_numpy()
        rho = _spearman(track.E1.to_numpy()[here], merged.GC.to_numpy()[here])
        correlations[chrom] = {'E1': rho}
    basis = ORIENTATION_TRACKS[orientation_mode(params)]
    declared = labels.facts
    ab = ('the producer\'s class split: CustardPy classifyCompartment.py cuts at the per-chromosome quartiles of PC1, so '
          'A/B is above/below the chromosome median, not the eigenvector sign')
    facts = dict(sample=sample, condition=matrix.facts.get('condition'), method=METHOD, axis='external',
                 source_matrix=matrix.object_id, labels=labels.object_id,
                 label_set=declared.get('external_set') or labels.object_id, label_source=declared.get('source'),
                 value_kind='compartment class codes (Strong A 2, Weak A 1, Weak B -1, Strong B -2), not eigenvector '
                            'amplitudes', ab_split=ab, orientation_basis=basis, correlation_metric='spearman',
                 axis_candidates=1, gc_correlation=correlations,
                 orientation=dict(rule=f'E1 holds the registered class code; its sign is the producer\'s (A > 0), not '
                                       f'flipped; Spearman ρ with {basis} is recorded per chromosome',
                                  reason='A compartments are GC- and gene-rich', aligned='as registered'),
                 regions={'view': 'chrom', 'regions': [[c, 0, sizes.get(c), c] for c in correlations]},
                 eigvec_index={c: 1 for c in correlations}, random_seed=None,
                 counts={str(k): int(v) for k, v in track.compartment_class.value_counts().items()})
    files = {'track': write_table(ctx, 'pc1.parquet', track, facts)}
    settings = {'e1_source': f'registered compartment labels {facts["label_set"]} ({declared.get("source")}) read on the '
                             f'{size} bp bins of {sample}; nothing computed from the contact map',
                'values': facts['value_kind'], 'ab_split': ab, 'phasing_track_source': phase_source}
    unused = {k: f'method={METHOD} reads registered labels; no eigenvector is computed'
              for k in ('backend', 'weight', 'clip_percentile', 'seed', 'normalization', 'resolution', 'axis_floor',
                        'axis_margin', 'axis_dominance', 'e1_variance_fraction')}
    return outputs(files, facts={'track': facts},
                   stats={'n_bins': len(track), 'n_e2_stronger_regions': 0, 'n_axis_switched_regions': 0,
                          'settings': settings, 'unused_params': unused})
