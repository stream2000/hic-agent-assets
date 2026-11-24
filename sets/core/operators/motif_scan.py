"""Standard verb: the sites of one motif (for example CTCF, JASPAR MA0139.1) in and around a set of peaks, scanned with
FIMO (MEME suite 5.5.1) in its registered image.

peaks: one or more peak sets (any conditions, any factors). Their intervals are pooled, each widened by the motif width
minus one on both sides (clipped to the chromosome) and merged, so every site that overlaps a peak by at least one base
lies wholly inside a scanned region: the sites found are those of a genome-wide scan that overlap a peak (the way a
genome-wide FIMO table is intersected with peaks), at a fraction of its cost. The sequences come from the assembly's
registered genome FASTA through its .fai index (samtools faidx semantics). The motif's JASPAR count matrix is a file of
the asset set (references/motifs/<motif>.jaspar), converted with jaspar2meme and scanned with fimo --text --thresh
<p_threshold>, both strands, every other option at FIMO's default (pseudocount 0.1, its built-in DNA background). Output: one motif_set, coordinates 0-based half-open in
the peaks' chromosome spelling; strand, score, p_value and the matched sequence in annotations.parquet beside it."""
import json
from pathlib import Path

import bioframe
import pandas as pd

from . import _chromnames
from ._common import COORDS, read_table, reference, write_table, outputs

MOTIFS = Path(__file__).resolve().parents[1] / 'references' / 'motifs'
FIMO_COLUMNS = ['motif_id', 'motif_alt_id', 'sequence_name', 'start', 'stop', 'strand', 'score', 'p_value', 'q_value',
                'matched_sequence']


def jaspar_width(path):
    """Columns of a JASPAR count matrix (the motif width)."""
    rows = [line for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith('>')]
    return len(rows[0].split('[', 1)[1].split(']', 1)[0].split())


def fai_index(path):
    """{name: (length, offset, bases per line, bytes per line)} of a FASTA .fai."""
    out = {}
    for line in Path(path).read_text().splitlines():
        name, length, offset, bases, width = line.split('\t')[:5]
        out[name] = (int(length), int(offset), int(bases), int(width))
    return out


def fetch(handle, entry, start, end):
    """Bases start..end (0-based half-open) of one sequence, read through its .fai entry (as samtools faidx does)."""
    _, offset, bases, width = entry
    first = offset + (start // bases) * width + start % bases
    last = offset + ((end - 1) // bases) * width + (end - 1) % bases
    handle.seek(first)
    return handle.read(last - first + 1).replace(b'\n', b'').replace(b'\r', b'').decode()


def scan_regions(peaks, width, lengths):
    """The pooled peaks widened by width - 1 on each side, clipped to [0, length) and merged."""
    pad = width - 1
    frame = peaks.assign(start=(peaks.start - pad).clip(lower=0),
                         end=[min(e + pad, lengths[c]) for c, e in zip(peaks.chrom, peaks.end)])
    return bioframe.merge(frame[COORDS], min_dist=0)[COORDS].sort_values(COORDS).reset_index(drop=True)


def parse(text, regions, back):
    """FIMO --text output -> sites in genome coordinates: the sequence name is the region's row number; FIMO's start
    and stop are 1-based and inclusive within that sequence."""
    rows = [line.split('\t') for line in text.splitlines() if line and not line.startswith(('#', 'motif_id'))]
    hits = pd.DataFrame(rows, columns=FIMO_COLUMNS[:len(rows[0])] if rows else FIMO_COLUMNS)
    if hits.empty:
        return pd.DataFrame(columns=COORDS + ['strand', 'score', 'p_value', 'matched_sequence', 'motif_id'])
    region = regions.iloc[hits.sequence_name.astype(int).to_numpy()].reset_index(drop=True)
    sites = pd.DataFrame({'chrom': region.chrom.map(lambda c: back.get(c, c)),
                          'start': region.start.to_numpy() + hits.start.astype(int).to_numpy() - 1,
                          'end': region.start.to_numpy() + hits.stop.astype(int).to_numpy(),
                          'strand': hits.strand.to_numpy(), 'score': hits.score.astype(float).to_numpy(),
                          'p_value': hits.p_value.astype(float).to_numpy(),
                          'matched_sequence': hits.matched_sequence.to_numpy(), 'motif_id': hits.motif_id.to_numpy()})
    return sites.sort_values(COORDS + ['strand']).drop_duplicates(COORDS + ['strand']).reset_index(drop=True)


def run(ctx, inputs, params):
    motif = params['motif']
    matrix = MOTIFS / f'{motif}.jaspar'
    if not matrix.is_file():
        known = sorted(p.stem for p in MOTIFS.glob('*.jaspar'))
        raise ValueError(f'motif {motif!r} is not a registered motif matrix; registered: {", ".join(known)}')
    objs = inputs['peaks']
    peaks = pd.concat([read_table(o.path)[0][COORDS] for o in objs], ignore_index=True).drop_duplicates()
    ref = reference(ctx, objs[0])
    index = fai_index(ref['fai'])
    lengths = {name: entry[0] for name, entry in index.items()}
    to_fasta = _chromnames.rename(sorted(peaks.chrom.astype(str).unique()), lengths)
    peaks = peaks.assign(chrom=peaks.chrom.astype(str).map(lambda c: to_fasta.get(c, c)))
    missing = sorted(set(peaks.chrom) - set(lengths))
    peaks = peaks.loc[peaks.chrom.isin(lengths)]
    width = jaspar_width(matrix)
    regions = scan_regions(peaks, width, lengths)
    work = ctx.tmp / 'motif_scan'
    work.mkdir(parents=True, exist_ok=True)
    fasta = work / 'regions.fa'
    with open(ref['fasta'], 'rb') as genome, open(fasta, 'w') as out:
        for i, (chrom, start, end) in enumerate(regions[COORDS].itertuples(index=False)):
            out.write(f'>{i}\n{fetch(genome, index[chrom], int(start), int(end))}\n')
    meme = work / f'{motif}.meme'
    hits = work / 'fimo.tsv'
    _, convert = ctx.container.run('convert', dict(jaspar=matrix, out=meme), read=[matrix])
    _, scan = ctx.container.run('scan', dict(threshold=repr(float(params['p_threshold'])), meme=meme, fasta=fasta,
                                             out=hits))
    text = hits.read_text()
    back = {v: k for k, v in to_fasta.items()}
    sites = parse(text, regions, back)
    version, _ = ctx.container.run('version', {}, log_name='version')
    fimo_version = Path(version).read_text().splitlines()[-1].strip()
    facts = {'motif': motif, 'motif_file': matrix.name, 'motif_width': width, 'p_threshold': float(params['p_threshold']),
             'tool': f'FIMO {fimo_version} (MEME suite), fimo --text --thresh {params["p_threshold"]}, both strands, '
                     'other options at their defaults; matrix converted with jaspar2meme -bundle',
             'image': ctx.container.provenance(), 'scanned': 'the peaks widened by the motif width - 1 on each side, merged',
             'n_regions': len(regions), 'scanned_bp': int((regions.end - regions.start).sum()),
             'condition': 'motif scan', 'source': f'FIMO scan of {motif}',
             'coordinate_system': '0-based half-open'}
    path = write_table(ctx, 'motifs/coordinates.parquet', sites[COORDS], facts)
    write_table(ctx, 'motifs/annotations.parquet', sites.drop(columns=COORDS))
    (work / 'commands.json').write_text(json.dumps({'convert': convert, 'scan': scan}))
    return outputs({'motifs': path}, facts={'motifs': facts},
                   stats={'n_sites': len(sites), 'n_regions': len(regions), 'scanned_bp': facts['scanned_bp'],
                          **({'chroms_not_in_fasta': missing} if missing else {})})
