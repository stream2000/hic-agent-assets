"""Descriptive cosine of local relative contact matrices on a declared selected set."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd

from . import _juicer
from ._common import one, outputs, read_table, write_table
from ._drf_tiles import relative_tile
from .reference_drf import bins_of, chromosome_pairs, image_commands, load_cis, open_map, prepared_reference, same_bins, sizes_of, unused

PAIR_COLUMNS = ['segment_id', 'selection_condition', 'chrom', 'start', 'end', 'level', 'sample_a', 'sample_b',
    'label_a', 'label_b', 'condition_a', 'condition_b', 'cosine', 'pearson_of_cosine', 'similarity', 'n_pixels',
    'norm_a', 'norm_b', 'status', 'same_condition', 'selection_sample_overlap', 'selection_samples']
SUMMARY_COLUMNS = ['level', 'sample_a', 'sample_b', 'label_a', 'label_b', 'n_segments', 'n_estimable', 'median_cosine',
    'q25', 'q75', 'median_pearson_of_cosine', 'median_similarity']
MAP_WORKERS = 8
SIMILARITIES = ('cosine', 'cosine_then_pearson')


def pearson_of_cosine(names, cosines):
    """Fig. 7e of Nakato 2023 as the authors' notebook computes it (Fig4E_Cosim_diffDRFregions.ipynb): the matrix of the
    cosines of all pairs of the selected samples in one region (1 on the diagonal), then csim.corr(): the Pearson
    correlation between the columns of that matrix, over its rows. {(a, b): r}; NaN where fewer than three samples
    (two samples give -1 whatever the data) or too few finite cosines."""
    n = len(names)
    if n < 3:
        return {}
    matrix = np.eye(n)
    for (a, b), value in cosines.items():
        i, j = names.index(a), names.index(b)
        matrix[i, j] = matrix[j, i] = value
    corr = pd.DataFrame(matrix).corr().to_numpy()
    return {(a, b): float(corr[i, j]) for i, a in enumerate(names) for j, b in enumerate(names) if i < j}


def chosen_similarity(cosine_value, pearson_value, similarity):
    return cosine_value if similarity == 'cosine' else pearson_value


def pick(objects, samples):
    """The matrices the similarity is read on, in the order of `samples` when it is given (the template then binds
    exactly those); each sample once."""
    unique = {}
    for obj in objects:
        if unique.setdefault(obj.facts['sample'], obj).object_id != obj.object_id:
            raise ValueError(f"two different matrices for sample {obj.facts['sample']} in cosine")
    if not samples:
        return list(unique.values())
    missing = [s for s in samples if s not in unique]
    if missing:
        raise ValueError(f'similarity_samples {missing} have no matrix among the inputs; the inputs are {sorted(unique)}')
    return [unique[s] for s in samples]


def cosine(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = np.asarray(a)[valid], np.asarray(b)[valid]
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    value = float(np.clip(np.dot(a, b)/(na*nb), -1, 1)) if na > 0 and nb > 0 else np.nan
    return value, int(valid.sum()), na, nb


def run(ctx, inputs, params):
    obj, ref = one(inputs, 'segments'), one(inputs, 'reference_matrix')
    segments, meta = read_table(obj.path)
    facts = {**meta, **obj.facts, 'reference_sample': ref.facts['sample'],
        'reference_object': ref.object_id, 'similarity_metric': 'cosine of flattened smoothed log1p RPM relative contact square',
        'cosine_flank_bp': params['cosine_flank_bp'], 'cosine_geometry': params['cosine_geometry'],
        'selection_is_independent_validation': False,
        'group_rule': 'mean relative matrix of the selection samples (the script\'s treated and control groups) per condition, then cosine',
        'edge_policy': 'clip square to chromosome endpoints; record actual bounds',
        'diagonal_policy': 'both triangles and diagonal retained, as flattened local relative matrices'}
    if params['cosine_geometry'] not in ('segment', 'center_window'):
        raise ValueError('cosine_geometry must be segment or center_window')
    if params['cosine_geometry'] == 'center_window' and params['cosine_flank_bp'] <= 0:
        raise ValueError('cosine_flank_bp must be positive')
    if params['similarity'] not in SIMILARITIES:
        raise ValueError(f'similarity must be one of {SIMILARITIES}')
    norm = params.get('normalization')
    fast_gzip = params.get('dense_gzip_level', 9) == 1
    rclr = open_map(ref, 'reference_drf_cosine', ctx, norm, fast_gzip=fast_gzip)
    prepared_reference(rclr, inputs)
    samples = [(o, open_map(o, 'reference_drf_cosine', ctx, norm, fast_gzip=fast_gzip)) for o in pick(inputs['matrices'], params['similarity_samples'])]
    # Only parallelize the .hic path, whose concurrent dense reads are
    # covered by the format-specific memory declaration.
    all_hic = all(isinstance(m, _juicer.DenseMap) and m.format == _juicer.HIC
                  for m in (rclr, *(clr for _, clr in samples)))
    workers = min(MAP_WORKERS, ctx.nproc, ctx.job_cores or ctx.nproc, len(samples)) if all_hic else 1
    rsizes = sizes_of(rclr)
    facts['chrom_spelling'] = 'as the segments table spells them; each map read under its own name'
    names = [o.facts['sample'] for o, _ in samples]
    labels = {sample: label for label, sample in params['similarity_labels'].items()}
    if len(labels) != len(params['similarity_labels']):
        raise ValueError('similarity_labels maps two labels to one sample')
    unknown = [s for s in labels if s not in names]
    if unknown:
        raise ValueError(f'similarity_labels names samples {unknown} that are not among the similarity samples {names}')
    label_of = lambda name: labels.get(name, name)
    facts['similarity'] = params['similarity']
    facts['similarity_definitions'] = {'cosine': 'cosine of the flattened local relative-contact squares of two samples',
        'cosine_then_pearson': 'Pearson correlation, over the samples, between the columns of the region\'s matrix of pairwise '
                               'cosines with 1 on the diagonal (the authors\' notebook: csim.corr())'}
    facts['similarity_labels'] = {label_of(n): n for n in names}
    selected = set(facts['selection_samples'])
    lineage = {o.facts['sample']: set(o.facts.get('members') or o.facts.get('source_samples') or [o.facts['sample']])
               for o, _ in samples}
    included = selected     # the samples the script's treated and control groups hold (every one counts in n, as in the script)
    rows = []
    halo = 2*(params['median_size']//2)
    for chrom, segs in segments.groupby('chrom', sort=False, observed=True):
        (rchrom, _), = chromosome_pairs(rsizes, {}, [chrom], from_reference=True)
        if rchrom not in rsizes:
            raise ValueError(f'segments on {chrom}, which the reference matrix does not have')
        refmat, refgood, _ = load_cis(rclr, rchrom, params['weight'], params['rpm_target'])
        n, res = refmat.shape[0], rclr.binsize
        ref_bins = bins_of(rclr, rchrom).reset_index(drop=True)
        # Sparse chromosome maps live only while this chromosome's windows are read.
        def load_sample(entry):
            o, clr = entry
            sizes = sizes_of(clr)
            (_, schrom), = chromosome_pairs(rsizes, sizes, [rchrom], from_reference=True)
            if clr.binsize != res or schrom not in sizes or not same_bins(bins_of(clr, schrom), ref_bins):
                raise ValueError('cosine sample/reference matrices must share exact genomic bins')
            mat, good, _ = load_cis(clr, schrom, params['weight'], params['rpm_target'])
            return o, mat, good & refgood

        maps = []
        if workers > 1:
            # Preserve sample order for condition means, pair rows and summaries.
            with ThreadPoolExecutor(workers) as pool:
                maps.extend(pool.map(load_sample, samples))
        else:
            maps.extend(map(load_sample, samples))
        for segment in segs.itertuples():
            if params['cosine_geometry'] == 'segment':
                if segment.start % res or segment.end % res:
                    raise ValueError('segment cosine requires bin-aligned selected segment endpoints')
                start, end = max(0, segment.start//res), min(n, segment.end//res)
            else:
                center = ((segment.start+segment.end)//(2*res))
                flank = int(params['cosine_flank_bp']/res)
                if flank < 1:
                    raise ValueError('cosine_flank_bp must span at least one bin')
                start, end = max(0, center-flank), min(n, center+flank)
            low, high = max(0, start-halo), min(n, end+halo)
            readings = []
            for o, mat, good in maps:
                tile = relative_tile(mat, refmat, slice(low, high), slice(low, high), params['median_size'])
                square = tile[start-low:end-low, start-low:end-low].copy()
                valid = good[start:end]
                square[~(valid[:,None] & valid[None,:])] = np.nan
                vector = square.ravel()
                readings.append((o.facts['sample'], o.facts['condition'], vector))
            grouped = []
            for condition in sorted({condition for name, condition, _ in readings if name in included}):
                vectors = [v for name, c, v in readings if c == condition and name in included]
                grouped.append((condition, condition, np.mean(vectors, axis=0)))
            for level, values in [('sample', readings), ('condition', grouped)]:
                computed = [(a, ca, va, b, cb, vb, *cosine(va, vb)) for (a, ca, va), (b, cb, vb) in combinations(values, 2)]
                correlated = pearson_of_cosine([name for name, _, _ in values], {(a, b): c[0] for a, _, _, b, _, _, *c in computed})
                for a, ca, va, b, cb, vb, value, used, na, nb in computed:
                    r = correlated.get((a, b), np.nan)
                    overlap = (bool((lineage[a] | lineage[b]) & selected) or a in selected or b in selected) if level == 'sample' else any(
                        name in selected and condition in (ca, cb) for name, condition, _ in readings)
                    rows.append(dict(segment_id=segment.segment_id, selection_condition=segment.condition, chrom=chrom,
                        start=start*res, end=end*res, level=level, sample_a=a, sample_b=b,
                        label_a=label_of(a) if level == 'sample' else a, label_b=label_of(b) if level == 'sample' else b,
                        condition_a=ca, condition_b=cb, cosine=value, pearson_of_cosine=r,
                        similarity=chosen_similarity(value, r, params['similarity']), n_pixels=used, norm_a=na, norm_b=nb, status='estimable' if np.isfinite(value) else 'zero_norm_or_no_support',
                        same_condition=ca == cb, selection_sample_overlap=overlap,
                        selection_samples=','.join(facts['selection_samples'])))
    pairs = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    summary_rows = []
    for (level, a, b), part in pairs.groupby(['level', 'sample_a', 'sample_b'], sort=False):
        finite = part.cosine.dropna()
        correlated = part.pearson_of_cosine.dropna()
        median_cosine = float(finite.median()) if len(finite) else np.nan
        median_pearson = float(correlated.median()) if len(correlated) else np.nan
        summary_rows.append(dict(level=level, sample_a=a, sample_b=b, label_a=part.label_a.iloc[0], label_b=part.label_b.iloc[0],
            n_segments=len(part), n_estimable=len(finite), median_cosine=median_cosine,
            q25=float(finite.quantile(.25)) if len(finite) else np.nan, q75=float(finite.quantile(.75)) if len(finite) else np.nan,
            median_pearson_of_cosine=median_pearson,
            median_similarity=chosen_similarity(median_cosine, median_pearson, params['similarity'])))
    summary = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    tables = {'pairs': pairs, 'summary': summary}
    dest = 'result/reference_drf_cosine/'
    (ctx.staging/dest).mkdir(parents=True, exist_ok=True)
    files = {name: write_table(ctx, dest+name+'.parquet', frame, facts, tsv=True) for name, frame in tables.items()}
    maps = (rclr, *[c for _, c in samples])
    skipped = unused(params, maps)
    if params['cosine_geometry'] == 'segment':
        skipped['cosine_flank_bp'] = 'segment geometry uses selected bin-aligned bounds, without a flank'
    return outputs(files, facts={name: facts for name in files}, stats={'n_segments': len(segments),
        'n_pairs': len(pairs), 'n_unestimable': int(pairs.cosine.isna().sum()),
        **({'unused_params': skipped} if skipped else {}),
        **({'container_commands': image_commands(*maps)} if image_commands(*maps) else {}),
        **({'effective_params': {'weight': 'weight'}} if params['weight'] is True else {})})
