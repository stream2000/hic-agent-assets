"""Standard verb: one loop set in which every loop appears once (loop deduplication), from one set or the union of several,
optionally subtracting an excluded set (gained / condition-specific loops: called in B, not in A) and/or classifying by
loop length (distance_classes, e.g. 300 kb and 600 kb; Wutz 2017 Fig. 9D-F).

The input sets are read in order and concatenated; a loop is kept unless an already kept loop has the same
chromosomes and both anchor starts within match_tolerance_bins x bin_size (inclusive) -- the loop pairing rule of
match_loops and union_loops (interval_relations.loop_pairs). With one set this removes the duplicates the set
carries (an external loop list may list one loop several times); with several sets it is their union with each
loop kept once. Each kept loop records how many input sets have a loop within the tolerance (n_sets) and which
samples (samples). Only intra-chromosomal loops are kept (every loop measure here is cis)."""
import re

import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table
from .interval_relations import loop_anchor_widths, loop_length, loop_match_options, loop_matching_reading, loop_pairs
from .loop_detector import detector_of, joined, source_of
from .measure_features import feature_ids
from .overview_science import BEDPE

_BP_TOKEN = re.compile(r'^\s*(\d+(?:\.\d+)?)\s*(bp|kb|mb)?\s*$', re.I)
_BP_SCALE = {'': 1, 'bp': 1, 'kb': 1_000, 'mb': 1_000_000}


def _fmt_bp(bp):
    bp = float(bp)
    if bp >= 1_000_000 and bp % 1_000_000 == 0:
        return f'{int(bp // 1_000_000)}Mb'
    if bp >= 1_000 and bp % 1_000 == 0:
        return f'{int(bp // 1_000)}kb'
    return f'{int(bp)}bp' if bp.is_integer() else f'{bp:g}bp'


def _parse_bp(text):
    m = _BP_TOKEN.match(str(text))
    if not m:
        raise ValueError(f'fixed_loops: cannot parse distance value {text!r}')
    return float(m.group(1)) * _BP_SCALE[(m.group(2) or '').lower()]


def parse_distance_classes(specs, tolerance_bp=50000):
    """Parse distance_classes into [(label, low_bp, high_bp), ...].

    Each entry may be:
    - a 2-element [low_bp, high_bp] sequence (high_bp < 0 means open upper bound);
    - a scalar length in bp (e.g. 300000), expanded to [max(0, target - tolerance_bp), target + tolerance_bp];
    - a string: '300kb', '250kb-350kb', '250000-350000', '600kb+' or '>=600kb'.
    """
    tol = float(tolerance_bp)
    if tol < 0:
        raise ValueError(f'fixed_loops: distance_class_tolerance_bp must be non-negative (got {tolerance_bp})')
    out = []
    for item in specs or []:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            low, high = float(item[0]), float(item[1])
            upper = np.inf if high < 0 else high
            if upper < low:
                raise ValueError(f'fixed_loops: distance class upper bound {high} < lower bound {low}')
            label = f'>={_fmt_bp(low)}' if high < 0 else f'{_fmt_bp(low)}-{_fmt_bp(high)}'
            out.append((label, low, upper))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            target = float(item)
            if target < 0:
                raise ValueError(f'fixed_loops: negative distance class target {item}')
            out.append((_fmt_bp(target), max(0.0, target - tol), target + tol))
        elif isinstance(item, str):
            raw = item.strip()
            if raw.startswith('>='):
                low = _parse_bp(raw[2:])
                out.append((f'>={_fmt_bp(low)}', low, np.inf))
            elif raw.endswith('+'):
                low = _parse_bp(raw[:-1])
                out.append((f'>={_fmt_bp(low)}', low, np.inf))
            elif '-' in raw:
                left, right = raw.split('-', 1)
                low, high = _parse_bp(left), _parse_bp(right)
                if high < low:
                    raise ValueError(f'fixed_loops: distance class {raw!r} has upper < lower')
                out.append((f'{_fmt_bp(low)}-{_fmt_bp(high)}', low, high))
            else:
                target = _parse_bp(raw)
                out.append((_fmt_bp(target), max(0.0, target - tol), target + tol))
        else:
            raise ValueError(f'fixed_loops: invalid distance class specification {item!r}')
    return out


def assign_distance_classes(frame, classes):
    """Return (distance_class array, length_bp array) for each row of frame against parsed classes."""
    lengths = np.asarray(loop_length(frame), float) if len(frame) else np.array([], float)
    labels = np.full(len(frame), '', dtype=object)
    for name, low, high in classes:
        hit = (labels == '') & (lengths >= low) & (lengths <= high)
        labels[hit] = name
    return labels, lengths


def _cis_bedpe(obj):
    frame = read_table(obj.path)[0][BEDPE].copy()
    frame[['chrom1', 'chrom2']] = frame[['chrom1', 'chrom2']].astype(str)
    frame = frame.loc[frame.chrom1.eq(frame.chrom2)].reset_index(drop=True)
    return frame.astype({c: 'int64' for c in BEDPE if c.startswith(('start', 'end'))})


def dedup(frame, tolerance):
    """Keep exact coordinate identities, or collapse nearby starts at an explicit radius."""
    if tolerance is None or frame.empty:
        return frame.drop_duplicates(subset=BEDPE).reset_index(drop=True)
    pairs = loop_pairs(frame, frame, tolerance)
    pairs = pairs.loc[pairs.i < pairs.j]
    earlier = {}
    for i, j in zip(pairs.i, pairs.j):
        earlier.setdefault(int(j), []).append(int(i))
    kept = np.zeros(len(frame), bool)
    for row in range(len(frame)):
        kept[row] = not any(kept[i] for i in earlier.get(row, ()))
    return frame.loc[kept].reset_index(drop=True)


def run(ctx, inputs, params):
    match = loop_match_options(params)
    tolerance = match['tolerance_bp']
    include_conds = list(params.get('include_conditions') or [])
    reference = params.get('leave_out_condition')
    exclude_objs = list(inputs.get('exclude') or [])
    distance_specs = list(params.get('distance_classes') or [])
    parsed_classes = parse_distance_classes(distance_specs, params.get('distance_class_tolerance_bp', 50000))

    selected_objs = []
    for obj in inputs['sets']:
        cond = obj.facts.get('condition')
        if include_conds and cond not in include_conds:
            continue
        if reference and cond == reference:
            continue
        selected_objs.append(obj)

    tables = [(obj.facts.get('sample'), _cis_bedpe(obj)) for obj in selected_objs]
    if tables:
        every = pd.concat([frame for _, frame in tables], ignore_index=True)
    else:
        every = pd.DataFrame(columns=BEDPE).astype({c: 'int64' for c in BEDPE if c.startswith(('start', 'end'))})
    collapse_bins = params.get('collapse_tolerance_bins')
    collapse_bp = collapse_bins * params['bin_size'] if collapse_bins is not None else None
    kept = dedup(every, collapse_bp)

    n_excluded = 0
    matching_reading = None
    if exclude_objs and len(kept):
        excl_frames = [_cis_bedpe(obj) for obj in exclude_objs]
        excl = pd.concat(excl_frames, ignore_index=True)
        if len(excl):
            matching_reading = loop_matching_reading(loop_anchor_widths((kept, excl)), **match)
            matched = loop_pairs(kept, excl, **match)['i'].unique()
            n_excluded = int(len(matched))
            if n_excluded:
                mask = np.ones(len(kept), dtype=bool)
                mask[matched] = False
                kept = kept.loc[mask].reset_index(drop=True)

    n_before_distance = len(kept)
    class_counts = {}
    if parsed_classes:
        labels, lengths = assign_distance_classes(kept, parsed_classes)
        kept = kept.assign(distance_class=labels, length_bp=lengths)
        kept = kept.loc[kept['distance_class'].ne('')].reset_index(drop=True)
        class_counts = {name: int((kept['distance_class'] == name).sum()) for name, _, _ in parsed_classes}

    membership = (pd.MultiIndex.from_frame(kept[BEDPE]) if collapse_bp is None else None)
    present = [
        membership.isin(pd.MultiIndex.from_frame(frame[BEDPE])) if membership is not None else
        np.isin(np.arange(len(kept)), loop_pairs(kept, frame, collapse_bp)['i'])
        for _, frame in tables
    ]
    kept['n_sets'] = np.sum(present, axis=0) if present else np.zeros(len(kept), dtype=int)
    kept['samples'] = [','.join(str(sample) for (sample, _), mask in zip(tables, present) if mask[i])
                       for i in range(len(kept))]
    # Input order is kept (not sorted): measure_loops draws the shifted controls loop by loop in table order, so the
    # same set in the same order gives the same controls as the main library's measure_loops on the raw set.
    kept['feature_id'] = feature_ids(kept) if len(kept) else pd.Series([], dtype=object)

    source_objs = selected_objs or list(inputs['sets'])
    first = source_objs[0].facts
    gained = bool(exclude_objs or include_conds or reference)
    single = len(inputs['sets']) == 1 and not gained
    called_on = [c for o in source_objs for c in o.facts.get('called_on', [])]
    kept_conds = list(dict.fromkeys(o.facts.get('condition') for o in selected_objs if o.facts.get('condition')))
    if single:
        base_facts = dict(first)
    elif gained:
        gained_name = f"gained_{'_'.join(include_conds)}" if include_conds else 'gained'
        base_facts = dict(sample=gained_name, condition=','.join(kept_conds) or 'gained',
                          reference=first.get('reference'), binning=first.get('binning'), set_kind='gained')
    else:
        base_facts = dict(sample='union', condition='union', reference=first.get('reference'), binning=first.get('binning'))

    method = ('loops deduplicated' if single else
              'gained loops (in selected sets, not in exclude)' if exclude_objs else
              'union of loop sets, loops deduplicated')
    facts = dict(base_facts,
                 called_on=called_on, detector=joined(detector_of(o.facts) for o in source_objs),
                 loop_source=joined(source_of(o.facts) for o in source_objs),
                 derivation=dict(method=method, tolerance_bp=tolerance, collapse_tolerance_bp=collapse_bp, n_input=len(every), n_kept=len(kept),
                                 sets=[s for s, _ in tables], source=first.get('derivation'),
                                 **({'excluded_sets': [o.facts.get('sample') for o in exclude_objs], 'n_excluded': n_excluded}
                                    if exclude_objs else {}),
                                 **({'include_conditions': include_conds} if include_conds else {}),
                                 **({'condition_left_out': reference} if reference else {}),
                                 **({'distance_classes': class_counts, 'n_before_distance_filter': n_before_distance}
                                    if parsed_classes else {})))
    if parsed_classes:
        facts['distance_classes'] = class_counts

    # One subdirectory per analysis, depth draw and (one input set) sample: the same step on several samples or
    # draws would otherwise write one file and the delivery would keep only the last.
    where = ('result/fixed_loops/' + (params['result_key'] + '/' if params['result_key'] else '')
             + (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else '')
             + (f"{first.get('sample') or 'set'}/" if single else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    path = write_table(ctx, where + 'loops.parquet', with_identity(kept, identity(params)), facts, tsv=True)
    kept[BEDPE].to_csv(ctx.staging / where / 'loops.bedpe', sep='\t', index=False, header=False)
    stats = {'n_input': len(every), 'n_loops': len(kept), 'n_duplicates': max(0, len(every) - n_before_distance - n_excluded)}
    if exclude_objs:
        stats['n_excluded'] = n_excluded
    if matching_reading:
        stats['settings'] = {'Loop matching': matching_reading}
    if parsed_classes:
        stats['distance_classes'] = class_counts
    return outputs({'loops': path}, facts={'loops': facts}, stats=stats)
