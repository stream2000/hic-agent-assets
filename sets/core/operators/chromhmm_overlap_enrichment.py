"""Run ChromHMM on a BED partition and expose its printed results in a long table."""
import csv
from itertools import chain

import bioframe
import pandas as pd

from ._common import COORDS, coordinates, outputs, read_table, sorted_table, write_table


COLUMNS = ['sample', 'fit', 'class', 'annotation', 'covered_bases', 'fold_enrichment', 'genome_share']
FLAGS = {'bin_resolution': '-binres', 'center': '-center', 'multicount': '-multicount',
         'low_memory': '-lowmem', 'uniform_scale': '-uniformscale'}


def labelled_partitions(obj):
    frame = coordinates(read_table(obj.path)[0])
    if 'name' not in frame:
        side = obj.path.with_name('annotations.parquet')
        if side.is_file():
            fields = read_table(side)[0]
            mapping = (obj.facts.get('derivation') or {}).get('options', {}).get('columns', {})
            for key in ('name', 'sample', 'fit'):
                source = str(mapping.get(key, key))
                if source in fields:
                    frame[key] = fields[source].to_numpy()
    if 'name' not in frame or frame.name.isna().any() or frame.name.astype(str).str.strip().eq('').any():
        raise ValueError('The labelled domain set requires a nonempty name column with the class of every interval.')
    frame['name'] = frame.name.astype(str)
    for column in ('sample', 'fit'):
        default = obj.facts.get(column) or ''
        frame[column] = frame[column].fillna(default) if column in frame else default
    return frame.groupby(['sample', 'fit'], sort=False)


def class_widths(segments, size):
    ordered = sorted_table(segments)
    previous_end = ordered.groupby('chrom', sort=False).end.shift()
    if (ordered.start.lt(0) | ordered.start.ge(ordered.end) | ordered.start.lt(previous_end)).any():
        raise ValueError('Labelled segments must be a non-overlapping partition within each sample and fit.')
    # ChromHMM includes the last occupied bin even if a chromosome ends partway through it.
    end = ((ordered.end + size - 1) // size) * size
    return (end - ordered.start).groupby(ordered.name, sort=False).sum()


def annotation_positions(frame, params):
    bases = frame.assign(start=frame.start - params['start_offset'], end=frame.end - params['end_offset'] + 1)
    if (bases.start.lt(0) | bases.start.ge(bases.end)).any():
        raise ValueError('ChromHMM annotation offsets must give nonnegative starts and positive interval widths.')
    if params['center']:
        middle = (bases.start + bases.end - 1) // 2
        effective = bases.assign(start=middle, end=middle + 1)
    elif params['bin_resolution']:
        size = params['bin_size']
        effective = bases.assign(start=(bases.start // size) * size, end=((bases.end + size - 1) // size) * size)
    else:
        effective = bases
    return bases, effective


def measure_partition(ctx, work, segments, annotations, params):
    size = params['bin_size']
    if size < 1:
        raise ValueError('ChromHMM bin size must be a positive number of bases.')
    if segments.start.mod(size).ne(0).any():
        raise ValueError('Segment starts must align to the ChromHMM bin size. Use bin_size=1 for arbitrary intervals.')
    widths = class_widths(segments, size)
    labels = {name: f'S{i}' for i, name in enumerate(widths.index)}
    codes = {code: name for name, code in labels.items()}
    share = (100 * (widths / widths.sum())).round(5) / 100
    overlap, used, folds = {}, {}, {}
    directory = work / 'annotations'
    directory.mkdir(parents=True)
    bed = work / 'segments.bed'
    segments.assign(name=segments.name.map(labels))[COORDS + ['name']].to_csv(
        bed, sep='\t', header=False, index=False)
    grid = segments.assign(end=((segments.end + size - 1) // size) * size)
    for i, (name, frame, bases, effective) in enumerate(annotations):
        covered = bioframe.coverage(segments, bases).coverage if len(bases) else 0
        overlap[name] = segments.assign(coverage=covered).groupby('name', sort=False).coverage.sum()
        # ChromHMM rejects the entire directory if an annotation has no assigned positions.
        # Keep that annotation's coverage and an undefined fold in the delivered table.
        if len(effective) and bioframe.coverage(grid, effective).coverage.any():
            filename = f'A{i:06d}.bed'
            frame.to_csv(directory / filename, sep='\t', header=False, index=False)
            used[filename] = name
    if used:
        prefix = work / 'fold'
        options = [flag for param, flag in FLAGS.items() if params[param]]
        log, _ = ctx.container.run('overlap', dict(bin_size=size, start=params['start_offset'],
                                                  end=params['end_offset'], flags=options,
                                                  segments=bed, annotations=directory, prefix=prefix),
                                   log_name=f'overlap-{work.name}')
        table = prefix.with_suffix('.txt')
        if not table.is_file():
            raise ctx.container.error('ChromHMM OverlapEnrichment produced no fold table', log)
        with table.open(newline='') as handle:
            reader = csv.DictReader(handle, delimiter='\t')
            state = reader.fieldnames[0]
            for row in reader:
                if row[state] == 'Base':
                    continue
                name = codes[row[state]]
                if 'Genome %' in row:
                    share.loc[name] = float(row['Genome %']) / 100
                for filename, annotation in used.items():
                    folds[name, annotation] = float(row[filename])
    for name in widths.index:
        for annotation, counts in overlap.items():
            yield name, annotation, int(counts.loc[name]), folds.get((name, annotation), float('nan')), share.loc[name]


def run(ctx, inputs, params):
    annotations = []
    for obj in inputs['annotations']:
        name = obj.facts.get('external_set') or obj.facts.get('role') or obj.facts["content_hash"].split(":")[-1][:12]
        if any(name == entry[0] for entry in annotations):
            raise ValueError(f'Give the annotation sets distinct names or roles. More than one uses {name!r}.')
        frame = coordinates(read_table(obj.path)[0])[COORDS]
        annotations.append((name, frame, *annotation_positions(frame, params)))

    partitions = chain.from_iterable(labelled_partitions(obj) for obj in inputs['segments'])
    rows, n_partitions = [], 0
    for (sample, fit), segments in partitions:
        rows.extend((sample, fit, *row)
                    for row in measure_partition(ctx, ctx.tmp / str(n_partitions), segments, annotations, params))
        n_partitions += 1
    table = pd.DataFrame(rows, columns=COLUMNS)
    path = write_table(ctx, 'result/chromhmm_overlap_enrichment/enrichment.parquet', table, tsv=True)
    return outputs({'enrichment': path}, stats={'n_partitions': n_partitions, 'n_annotations': len(annotations)})
