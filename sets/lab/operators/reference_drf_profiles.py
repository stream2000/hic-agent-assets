"""Selected segments against reference transitions and aligned two-sided tracks."""
import numpy as np
import pandas as pd

from ._common import COORDS, one, outputs, read_table, write_table
from . import _chromnames

PROFILE_COLUMNS = ['segment_id', 'selection_condition', 'chrom', 'anchor', 'offset_bp', 'start', 'end', 'sample', 'condition', 'metric', 'value', 'evaluable', 'selection_sample_overlap']


def local_profiles(segments, readings, flank_bins, bin_size, selection_samples):
    if flank_bins < 1:
        raise ValueError('profile_flank_bins must include both sides (>=1)')
    rows = []
    # each track as the segments spell their chromosomes (a sample's PC1 may spell chr1 where the reference spells 1)
    seg_names = list(segments.chrom.astype(str).unique())
    readings = [(sample, condition, metric, frame.assign(chrom=frame.chrom.astype(str).replace(
                    _chromnames.rename(list(frame.chrom.astype(str).unique()), seg_names))), value_column, valid_column)
                for sample, condition, metric, frame, value_column, valid_column in readings]
    for segment in segments.itertuples():
        anchor = ((segment.start+segment.end)//(2*bin_size))*bin_size
        for sample, condition, metric, frame, value_column, valid_column in readings:
            track = frame.loc[frame.chrom.eq(segment.chrom)].set_index('start')
            if track.index.has_duplicates:
                raise ValueError('profiles require one reading per genomic bin per sample')
            for offset in range(-flank_bins, flank_bins+1):
                start = anchor+offset*bin_size
                row = track.loc[start] if start in track.index else None
                if row is not None and not start < int(row.end) <= start+bin_size:
                    raise ValueError('profile tracks must use the declared bin_size; rebin explicitly')
                value = float(row[value_column]) if row is not None else np.nan
                valid = bool(row[valid_column]) if row is not None and valid_column else np.isfinite(value)
                rows.append(dict(segment_id=segment.segment_id, selection_condition=segment.condition, chrom=segment.chrom,
                    anchor=anchor, offset_bp=offset*bin_size, start=start, end=int(row.end) if row is not None else start+bin_size, sample=sample,
                    condition=condition, metric=metric, value=value, evaluable=valid,
                    selection_sample_overlap=sample in selection_samples))
    return pd.DataFrame(rows, columns=PROFILE_COLUMNS)


def run(ctx, inputs, params):
    obj = one(inputs, 'segments')
    segment, meta = read_table(obj.path)
    readings = []
    seen_tracks = {}
    for track in inputs['tracks']:
        table = read_table(track.path)[0]
        sample = track.facts['sample']
        if sample in seen_tracks:
            if not table.equals(seen_tracks[sample]):
                raise ValueError('two different PC1 tracks supplied for the same sample')
            continue
        seen_tracks[sample] = table
        readings.append((track.facts['sample'], track.facts.get('condition'), 'pc1',
                         table, params['value_column'], None))
    for value in inputs['values']:
        readings.append((value.facts['sample'], value.facts.get('condition'), 'custardpy_reference_drf',
                         read_table(value.path)[0], 'value', 'evaluable'))
    facts = {**meta, **obj.facts, 'track_sources': [o.object_id for o in inputs['tracks']],
        'anchor_rule': 'segment midpoint snapped down to declared bin grid; genomic orientation',
        'chrom_spelling': 'as the segments spell them',
        'profile_flank_bins': params['profile_flank_bins']}
    overlapping=set(facts['selection_samples'])
    for source in inputs['tracks']+inputs['values']:
        members=set(source.facts.get('members') or source.facts.get('source_samples') or [source.facts['sample']])
        if members & overlapping:
            overlapping.add(source.facts['sample'])
    facts['selection_overlap_rule']='direct sample or shared declared source members with the selecting groups/baseline'
    tables = {'profiles': local_profiles(segment, readings, params['profile_flank_bins'], params['bin_size'], overlapping)}
    dest = 'result/reference_drf_profiles/'
    (ctx.staging/dest).mkdir(parents=True, exist_ok=True)
    files = {name: write_table(ctx, dest+name+'.parquet', frame, facts, tsv=True) for name, frame in tables.items()}
    return outputs(files, facts={name: facts for name in files}, stats={'n_profile_rows': len(tables['profiles']),
        'n_segments': len(segment)})
