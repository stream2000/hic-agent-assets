"""The pipeline QC a pipeline leaves beside its map, read without its map: pairtools dedup stats, CustardPy's
mapping_stats.txt and Juicer's statistics (pipeline_stats), the library's QC columns from them (pipeline_qc), and the
shares with the counts they are shares of (qc_shares). Standard library only: library_batches reads it in its image
(through _qc), and hicrun reads it on the host (compare's library problem, hicrun.design)."""
import bisect
import math
import re


def label_bp(bp):
    """20000 -> 20kb, 1000000 -> 1mb: the band names of the distance shares."""
    return f"{bp // 1_000_000}mb" if bp % 1_000_000 == 0 else f"{bp // 1000}kb"



# ----------------------------------------------------------------------------------------- pipeline QC beside the map
# One reader for the statistics a pipeline leaves beside its map (pipeline_stats):
# - pairtools dedup --output-stats: `key<TAB>value` lines (CustardPy custardpy_cooler_subfunc.sh:34-37,
#   qc_report/pairtools_dedup.stats.txt), with the deduplicated cis pairs by distance and strand (`dist_freq/<lo>-<hi>/
#   <strands>`);
# - CustardPy's table qc_report/mapping_stats.txt, made from that file by get_qc.py (subfunc.sh:43): the same counts by
#   label, no distances;
# - Juicer's statistics (juicer.sh: inter.txt from the read pairs, duplicates and LibraryComplexity, copied to
#   inter_30.txt, to which `pre -s` adds the contacts of the MAPQ >= 30 map): `Label: 1,234 (x% / y%)` lines.
PAIRTOOLS_KEYS = ('total', 'total_unmapped', 'total_mapped', 'total_dups', 'total_nodups', 'cis', 'trans', 'cis_1kb+')
MAPPING_STATS_LABELS = {      # get_qc.py:20-56, the row labels of each count
    'Total Read Pairs': 'total', 'Unmapped Read Pairs': 'total_unmapped', 'Mapped Read Pairs': 'total_mapped',
    'PCR Dup Read Pairs': 'total_dups', 'No-Dup Read Pairs': 'total_nodups', 'No-Dup Cis Read Pairs': 'cis',
    'No-Dup Trans Read Pairs': 'trans', 'No-Dup Cis Read Pairs >= 1kb': 'cis_1kb+'}
JUICER_LABELS = ('Sequenced Read Pairs', 'Alignable (Normal+Chimeric Paired)', 'Unique Reads', 'PCR Duplicates',
                 'Optical Duplicates', 'Hi-C Contacts', 'Inter-chromosomal', 'Intra-chromosomal')
PIPELINE_QC = ('pairs_total', 'mapped_fraction', 'dup_fraction', 'valid_pairs', 'valid_fraction', 'pairs_cis_fraction')
# what each column is in each format (the facts name the format and file of each sample)
QC_FIELDS = {
    'pairtools': dict(pairs_total='total', mapped_fraction='total_mapped / total',
                      dup_fraction='total_dups / total_mapped (summary/frac_dups)',
                      valid_pairs='trans + cis_1kb+', valid_fraction='(trans + cis_1kb+) / total_nodups',
                      pairs_cis_fraction='cis / (cis + trans) (summary/frac_cis)'),
    'mapping_stats': dict(pairs_total='Total Read Pairs', mapped_fraction='Mapped Read Pairs / Total Read Pairs',
                          dup_fraction='PCR Dup Read Pairs / Mapped Read Pairs',
                          valid_pairs='No-Dup Cis Read Pairs >= 1kb + No-Dup Trans Read Pairs',
                          valid_fraction='that sum / No-Dup Read Pairs',
                          pairs_cis_fraction='No-Dup Cis Read Pairs / (No-Dup Cis + No-Dup Trans Read Pairs)'),
    'juicer': dict(pairs_total='Sequenced Read Pairs',
                   mapped_fraction='Alignable (Normal+Chimeric Paired) / Sequenced Read Pairs (before the MAPQ filter)',
                   dup_fraction='(PCR Duplicates + Optical Duplicates) / (Unique Reads + PCR + Optical Duplicates)',
                   valid_pairs='Hi-C Contacts (unique pairs, MAPQ >= 30 in inter_30.txt, not within one fragment)',
                   valid_fraction='Hi-C Contacts / Unique Reads',
                   pairs_cis_fraction='Intra-chromosomal / (Intra- + Inter-chromosomal)')}
# Pair orientation by distance as MultiQC's pairtools module reports it (MultiQC 1.24, modules/pairtools/utils.py):
# each dist_freq range goes to the band holding its geometric mean (0 for a range from 0, the lower end for the open
# last one; utils.py:87-97, 201-203), the bands cut at these edges (utils.py:115), the strands named as in
# params.yml (++ FF, +- FR, -+ RF, -- RR; FR = inward, RF = outward).
ORIENTATION_EDGES = (0, 100, 500, 1000, 2000, 5000, 10000, 15000, 20000)
QC_FORMATS = {'pairtools': 'the pairtools stats', 'mapping_stats': "CustardPy's mapping_stats.txt",
              'juicer': "Juicer's statistics"}
STRANDS = {'++': 'ff', '+-': 'fr', '-+': 'rf', '--': 'rr'}


def _bp(bp):
    return f'{bp}bp' if bp < 1000 else label_bp(bp) if bp % 1000 == 0 else f'{bp / 1000:g}kb'


ORIENTATION_BANDS = ([f'{_bp(a)}_{_bp(b)}' if a else f'lt_{_bp(b)}' for a, b in zip(ORIENTATION_EDGES[:-1],
                                                                                  ORIENTATION_EDGES[1:])]
                     + [f'ge_{_bp(ORIENTATION_EDGES[-1])}'])


def _count(text):
    return int(float(text.replace(',', '')))


def pipeline_stats(path):
    """(format, {field: count}, orientation) of a pipeline's statistics file: format 'pairtools' (dedup stats: the
    PAIRTOOLS_KEYS; orientation {band: {ff, fr, rf, rr}} of the deduplicated cis pairs, None when it has no dist_freq
    lines), 'mapping_stats' (CustardPy's table, by its labels mapped to the pairtools keys) or 'juicer' (the
    JUICER_LABELS); ValueError naming what is missing for any other file."""
    pairs, table, juicer, dist = {}, {}, {}, {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) == 2 and parts[0] in PAIRTOOLS_KEYS:
                pairs[parts[0]] = _count(parts[1])
                continue
            if len(parts) == 2 and parts[0].startswith('dist_freq/'):
                key = parts[0].split('/')
                if len(key) == 3 and key[2] in STRANDS:
                    lo, _, hi = key[1].rstrip('+').partition('-')
                    lo, hi = int(lo), (int(hi) if hi else None)
                    middle = 0 if lo == 0 else lo if hi is None else (lo * hi) ** 0.5
                    band = ORIENTATION_BANDS[bisect.bisect_right(ORIENTATION_EDGES, middle) - 1]
                    counts = dist.setdefault(band, dict.fromkeys(STRANDS.values(), 0))
                    counts[STRANDS[key[2]]] += _count(parts[1])
                continue
            label = re.match(r'^(.*?)\s{2,}([\d,]+)\s+[\d.]+%\s*$', line)
            if label and label[1].strip() in MAPPING_STATS_LABELS:
                table[MAPPING_STATS_LABELS[label[1].strip()]] = _count(label[2])
                continue
            label = re.match(r'^\s*([^:]+?):\s+([\d,]+)(\s|$)', line)
            if label and label[1] in JUICER_LABELS:
                juicer.setdefault(label[1], _count(label[2]))
    for kind, counts, keys in (('pairtools', pairs, PAIRTOOLS_KEYS), ('mapping_stats', table, PAIRTOOLS_KEYS),
                               ('juicer', juicer, JUICER_LABELS)):
        if counts and all(k in counts for k in keys):
            return kind, counts, ({b: dist[b] for b in ORIENTATION_BANDS if b in dist} or None
                                  if kind == 'pairtools' else None)
    seen = max((pairs, PAIRTOOLS_KEYS), (table, PAIRTOOLS_KEYS), (juicer, JUICER_LABELS), key=lambda x: len(x[0]))
    missing = [k for k in seen[1] if k not in seen[0]]
    raise ValueError(f'{path}: not a pairtools dedup stats file, a CustardPy mapping_stats.txt or Juicer statistics '
                     f'(no {", ".join(missing)})')


def pipeline_qc(kind, c):
    """The library's pipeline QC from pipeline_stats (QC_FIELDS gives each column in each format). pairtools and
    CustardPy: pairs_total = all read pairs parsed; mapped_fraction = pairs with both sides mapped (MAPQ >= 30 in
    CustardPy) / all (get_qc.py:25-28); dup_fraction = duplicates / mapped pairs (pairtools summary/frac_dups;
    get_qc.py:29-30 prints them over all pairs); valid_pairs = trans + cis >= 1 kb of the deduplicated pairs,
    valid_fraction = valid_pairs / deduplicated pairs (get_qc.py:51-52); pairs_cis_fraction = cis / (cis + trans) of
    the deduplicated pairs (pairtools summary/frac_cis). Juicer: the same questions from its own lines (alignable
    pairs before the MAPQ filter; duplicates over alignable pairs, which are the unique pairs and both duplicate
    kinds; valid pairs = Hi-C Contacts, the unique pairs past the MAPQ filter and not within one restriction
    fragment)."""
    ratio = lambda a, b: a / b if b else math.nan
    if kind == 'juicer':
        dups = c['PCR Duplicates'] + c['Optical Duplicates']
        intra, inter = c['Intra-chromosomal'], c['Inter-chromosomal']
        return dict(pairs_total=c['Sequenced Read Pairs'],
                    mapped_fraction=ratio(c['Alignable (Normal+Chimeric Paired)'], c['Sequenced Read Pairs']),
                    dup_fraction=ratio(dups, c['Unique Reads'] + dups),
                    valid_pairs=c['Hi-C Contacts'], valid_fraction=ratio(c['Hi-C Contacts'], c['Unique Reads']),
                    pairs_cis_fraction=ratio(intra, intra + inter))
    valid = c['trans'] + c['cis_1kb+']
    return dict(pairs_total=c['total'], mapped_fraction=ratio(c['total_mapped'], c['total']),
                dup_fraction=ratio(c['total_dups'], c['total_mapped']), valid_pairs=valid,
                valid_fraction=ratio(valid, c['total_nodups']), pairs_cis_fraction=ratio(c['cis'], c['cis'] + c['trans']))


def qc_shares(kind, c):
    """{column: (share, count it is a share of)} of the pipeline QC shares (pipeline_qc), for a counting noise: the
    cis share of the deduplicated pairs, the duplicate share of the mapped pairs, the valid share of the deduplicated
    pairs (Juicer: of the unique reads)."""
    qc = pipeline_qc(kind, c)
    if kind == 'juicer':
        dups = c['PCR Duplicates'] + c['Optical Duplicates']
        n = dict(pairs_cis_fraction=c['Intra-chromosomal'] + c['Inter-chromosomal'],
                 dup_fraction=c['Unique Reads'] + dups, valid_fraction=c['Unique Reads'])
    else:
        n = dict(pairs_cis_fraction=c['cis'] + c['trans'], dup_fraction=c['total_mapped'],
                 valid_fraction=c['total_nodups'])
    return {k: (qc[k], n[k]) for k in n}
