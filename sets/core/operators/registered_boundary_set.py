"""Standard verb: a sample's registered boundary calls (the dataset's files.boundaries: the lab pipeline's strong
boundaries at one insulation window, e.g. CustardPy InsulationScore/<bin>/Boundaries.w<window>.strong.bed) as a
boundary set, in place of calling boundaries on its insulation track.

The file is BED: chrom, start, end, a label and the boundary strength. Chromosome names follow the matrix; only rows on
the analysed chromosomes are kept; nothing is re-called. The set has the columns call_boundaries writes (chrom, start,
end, strength, evaluable) and records the sample, its condition, the window and the detector. With the sample's
insulation track and support_fraction given, `evaluable` is marked exactly as call_boundaries marks it (finite score,
centre not a bad bin, enough valid pixels, window inside the chromosome: _common.evaluable_bins on the same track), so
the registered calls and the calls made here count the same bins; without them every call counts as evaluable."""
import numpy as np
import pandas as pd

from ._common import COORDS, evaluable_bins, on_analysed, output, read_table, sorted_table, write_table
from ._custardpy import matrix_names, registered_features

DETECTOR = 'CustardPy 3.5.1 insulation strong boundaries (registered, not called here)'
SOURCES = ('boundaries', 'domain_ends')


def domain_ends(obj, params):
    """(calls, record, rows in the file, detector): the ends of the sample's registered domain calls (files.features.tad,
    e.g. Juicer Arrowhead blocks) as boundary bins: every domain start and end coordinate on the analysed chromosomes,
    each taken as the bin of the matrix grid that starts at or contains it ([floor(x / bin) * bin, + bin)); a coordinate
    shared by two adjacent domains is one boundary; a domain end at the chromosome end gives no bin."""
    sample = obj.facts.get('sample')
    rows, record, n_file = registered_features(
        obj, 'tad', params.get('chroms') or (),
        missing=f"{sample}: no registered domain calls (files.features.tad); give registered_sample_boundaries: [] to "
                "call boundaries on the insulation track instead, or registered_boundary_source: boundaries to read the "
                "registered boundary calls")
    size = int(obj.facts['binning']['bin_size'])
    lengths = {str(c): int(n) for c, n in (obj.facts.get('reference') or {}).get('chroms', [])}
    ends = pd.concat([rows[['chrom1', 'start1']].set_axis(['chrom', 'x'], axis=1),
                      rows[['chrom1', 'end1']].set_axis(['chrom', 'x'], axis=1)], ignore_index=True)
    ends['start'] = (ends.x // size * size).astype('int64')
    ends = ends.loc[ends.start.lt(ends.chrom.map(lengths).fillna(np.inf))].drop_duplicates(['chrom', 'start'])
    calls = pd.DataFrame({'chrom': ends.chrom.astype(str), 'start': ends.start,
                          'end': np.minimum(ends.start + size, ends.chrom.map(lengths).fillna(np.inf)).astype('int64'),
                          'strength': float('nan')})
    tool = record.get('algorithm') or 'registered domain caller'
    detector = (f'ends of the registered domain calls ({tool}, files.features.tad; not called here): each domain start '
                f'and end as the {size} bp bin starting at or containing it')
    return calls, record, n_file, detector


def one_sample(obj, params, window, source):
    """(calls, record, rows in the file, detector) of one sample's registered calls."""
    sample = obj.facts.get('sample')
    if source == 'domain_ends':
        calls, record, n_file, detector = domain_ends(obj, params)
    else:
        detector = DETECTOR
        record = next((b for b in obj.facts.get('boundaries') or [] if int(b['window']) == window), None)
        if record is None:
            raise ValueError(f"{sample}: no registered boundary calls at window {window} and this bin size "
                             f"(files.boundaries); give registered_sample_boundaries: [] to call boundaries instead")
        frame = pd.read_csv(record['path'], sep='\t', header=None, comment='#')
        frame = frame.loc[~frame[0].astype(str).str.startswith(('track', 'browser'))]
        calls = pd.DataFrame({'chrom': frame[0].astype(str), 'start': frame[1].astype('int64'),
                              'end': frame[2].astype('int64'),
                              'strength': pd.to_numeric(frame[4], errors='coerce') if frame.shape[1] > 4 else float('nan')})
        matrix_chroms = [str(c) for c, _ in (obj.facts.get('reference') or {}).get('chroms', [])]
        calls['chrom'] = calls.chrom.map(matrix_names(calls.chrom, matrix_chroms))
        calls = on_analysed(calls, [str(c) for c in params.get('chroms') or []] or matrix_chroms,
                            f"the registered boundary calls of {sample} ({record['path']})")
        n_file = len(frame)
    return calls, record, n_file, detector


def run(ctx, inputs, params):
    """One matrix: that sample's registered calls. Several matrices (the control replicates, with the pooled control
    map's insulation track): the reference positions, the union of the replicates' registered calls (a bin called in
    any replicate once, the largest strength kept), evaluable on that track."""
    window = int(params['window'])
    source = params.get('source', 'boundaries')
    if source not in SOURCES:
        raise ValueError(f"source must be one of {', '.join(SOURCES)}, got {source!r}")
    objs = inputs['matrix']
    found = [one_sample(obj, params, window, source) for obj in objs]
    if len(objs) == 1:
        calls, record, n_file, detector = found[0]
        obj = objs[0]
        sample, condition = obj.facts.get('sample'), obj.facts.get('condition')
        called_on = [{'sample': sample, 'condition': condition, 'matrix': obj.object_id,
                      'members': obj.facts.get('members') or [sample]}]
        paths, hashes = record['path'], record.get('sha256')
    else:
        calls = (pd.concat([f[0] for f in found], ignore_index=True)
                 .sort_values('strength', ascending=False, na_position='last')
                 .drop_duplicates(COORDS).reset_index(drop=True))
        record, n_file, detector = {}, sum(int(f[2]) for f in found), found[0][3] + (
            f'; the union over the {len(objs)} replicates ({", ".join(str(o.facts.get("sample")) for o in objs)})')
        tracks_in = inputs.get('track') or []
        sample = tracks_in[0].facts.get('sample') if tracks_in else 'pooled_reference'
        conditions = sorted({str(o.facts.get('condition')) for o in objs})
        condition = conditions[0] if len(conditions) == 1 else None
        called_on = [{'sample': o.facts.get('sample'), 'condition': o.facts.get('condition'), 'matrix': o.object_id,
                      'members': o.facts.get('members') or [o.facts.get('sample')]} for o in objs]
        paths, hashes = [f[1]['path'] for f in found], [f[1].get('sha256') for f in found]
    support_fraction = params.get('support_fraction')
    tracks = inputs.get('track') or []
    if tracks and support_fraction is not None:
        frame_t = read_table(tracks[0].path)[0]
        flags = frame_t[COORDS].assign(evaluable=evaluable_bins(ctx, tracks[0], frame_t, window, support_fraction))
        calls = calls.merge(flags, on=COORDS, how='left')
        # a registered call on no bin of the track (another bin grid) cannot be measured here: not evaluable
        calls['evaluable'] = calls.evaluable.fillna(False).astype(bool)
        filtered = f'evaluable as call_boundaries marks it on this sample\'s insulation track (support_fraction {support_fraction})'
    else:
        calls = calls.assign(evaluable=True)
        filtered = 'every registered call counts as evaluable'
    calls = sorted_table(calls).reset_index(drop=True)
    facts = {'called_on': called_on, 'sample': sample, 'condition': condition, 'detector': detector,
             'derivation': {'method': 'registered boundary calls' if source == 'boundaries' else 'registered domain ends',
                            'window': window,
                            'detector': detector + (f', evaluable at support_fraction {support_fraction}'
                                                    if tracks and support_fraction is not None else ''),
                            'support_fraction': support_fraction, 'evaluable': filtered,
                            'path': paths, 'sha256': hashes, 'n_in_file': int(n_file),
                            'steps': [], 'external': False}}
    path = write_table(ctx, 'boundaries.parquet', calls, facts)
    calls[COORDS].to_csv(ctx.staging / 'boundaries.bed', sep='\t', index=False, header=False)
    return output('boundaries', path, facts=facts, stats={'n_boundaries': len(calls),
                                                          'n_in_file': int(n_file),
                                                          'n_evaluable': int(calls.evaluable.sum())})
