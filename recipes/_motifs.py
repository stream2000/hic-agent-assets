"""Motif family helpers: a numpy port of FIMO (MEME suite 5.5.1) for one DNA motif, the peak combination
(ENCODE naive overlap) and the region scan around the peaks.

FIMO 5.5.1 as run with fimo --text --thresh 1e-4 <motif.meme> <seq.fa>, every other option at its
default, reproduced here and checked against the fimo binary (the reference run: every window of test
sequences for seven motifs, and the genome-wide chr21-22 CTCF scan, same sites, scores and p-values):
- background: MEME's built-in DNA non-redundant-database frequencies (A 0.281774, C 0.222020, G 0.228876, T 0.267330),
  made strand-symmetric because both strands are scanned (A = T = 0.274552, C = G = 0.225448);
- the motif's letter-probability matrix with the pseudocount 0.1 (--motif-pseudo):
  q = (p * nsites + 0.1 * bg) / (nsites + 0.1);
- log-odds L = log2(q / bg); integer matrix M = floor((L - o) * s + 0.5) with o = floor(min L) and
  s = floor(1000 / (max L - o)) (PSSM range 1000); reported score = sum M / s + w * o;
- p-value = P(S >= score) of the integer score under the background (exact convolution over the positions);
- a site is reported when p < threshold (strict), on both strands (the reverse strand with the complemented, reversed
  matrix); a window with any letter other than A, C, G, T (either case) is not scored (FIMO skips it);
- coordinates 0-based half-open here (FIMO prints 1-based inclusive); the matched sequence is read on the site's
  strand (on '-' reverse-complemented and upper-case, as FIMO prints it).

One scan and one orientation for the two callers (anchor_motif_orientation on loop anchors, _sites.motif_strands on
site sets): scan_peaks (the motif sites in a set of peaks), sites_in (the sites each peak holds), widened (an interval
widened by flank_bins of its own width) and orientation (a strand from the sites found, by a rule); each caller keeps
its own rule, peak rule and handling of a chromosome the genome lacks."""
from pathlib import Path

import bioframe
import numpy as np
import pandas as pd

NRDB = np.array([0.281774, 0.222020, 0.228876, 0.267330])      # MEME 5.5.1 DNA --nrdb-- background, A C G T
FIMO_BG = (NRDB + NRDB[::-1]) / 2                               # strand-symmetric (both strands scanned)
PSEUDOCOUNT = 0.1                                               # fimo --motif-pseudo default
PSSM_RANGE = 1000
COORDS = ['chrom', 'start', 'end']
CODE = np.full(256, 4, dtype=np.int8)
COMPLEMENT = str.maketrans('ACGTacgtNn', 'TGCATGCANN')     # FIMO prints the '-' strand upper-case
for i, c in enumerate('ACGT'):
    CODE[ord(c)] = CODE[ord(c.lower())] = i


class TwoBit:
    """A UCSC .2bit genome read as pyfaidx.Fasta(as_raw=True, sequence_always_upper=False) reads a FASTA: keys(),
    fa[name] (with len()) and fa[name][start:end] as a str, soft-masked bases lower case and N blocks as 'N' (the
    format of twoBitToFa, kent source twoBit.c: a header, an index of names and offsets, then per sequence its size,
    N blocks, mask blocks and the bases packed four to a byte, T C A G = 0 1 2 3, first base in the high bits)."""

    def __init__(self, path):
        import struct
        self.path = str(path)
        self._fh = open(self.path, 'rb')
        head = self._fh.read(16)
        sig = struct.unpack('<I', head[:4])[0]
        self._e = '<' if sig == 0x1A412743 else '>'
        if struct.unpack(self._e + 'I', head[:4])[0] != 0x1A412743:
            raise ValueError(f'{self.path}: not a .2bit file')
        version, count, _ = struct.unpack(self._e + 'III', head[4:16])
        if version not in (0, 1):
            raise ValueError(f'{self.path}: .2bit version {version} is not read')
        off_fmt = 'Q' if version == 1 else 'I'
        self._offsets = {}
        for _ in range(count):
            n = self._fh.read(1)[0]
            name = self._fh.read(n).decode()
            self._offsets[name] = struct.unpack(self._e + off_fmt, self._fh.read(struct.calcsize(off_fmt)))[0]
        self._records = {}

    def keys(self):
        return list(self._offsets)

    def _record(self, name):
        import struct
        if name not in self._records:
            fh, e = self._fh, self._e
            fh.seek(self._offsets[name])
            size, n_n = struct.unpack(e + 'II', fh.read(8))
            n_starts = np.frombuffer(fh.read(4 * n_n), dtype=e + 'u4').astype(np.int64)
            n_sizes = np.frombuffer(fh.read(4 * n_n), dtype=e + 'u4').astype(np.int64)
            n_m = struct.unpack(e + 'I', fh.read(4))[0]
            m_starts = np.frombuffer(fh.read(4 * n_m), dtype=e + 'u4').astype(np.int64)
            m_sizes = np.frombuffer(fh.read(4 * n_m), dtype=e + 'u4').astype(np.int64)
            fh.read(4)
            self._records[name] = (size, fh.tell(), (n_starts, n_sizes), (m_starts, m_sizes))
        return self._records[name]

    def fetch(self, name, start, end):
        size, dna, (ns, nl), (ms, ml) = self._record(name)
        start, end = max(0, int(start)), min(size, int(end))
        if end <= start:
            return ''
        first, last = start // 4, (end - 1) // 4
        self._fh.seek(dna + first)
        packed = np.frombuffer(self._fh.read(last - first + 1), dtype=np.uint8)
        codes = np.stack([(packed >> s) & 3 for s in (6, 4, 2, 0)], axis=1).ravel()[start - 4 * first:end - 4 * first]
        letters = np.frombuffer(b'TCAG', dtype=np.uint8)[codes]
        for (bs, be), fill in (((ns, ns + nl), ord('N')), ((ms, ms + ml), None)):
            # the blocks (sorted, not overlapping) that end after start and begin before end
            for k in range(np.searchsorted(be, start, side='right'), np.searchsorted(bs, end, side='left')):
                lo, hi = max(int(bs[k]), start), min(int(be[k]), end)
                if lo < hi:
                    seg = slice(lo - start, hi - start)
                    letters[seg] = fill if fill is not None else letters[seg] + 32    # soft mask: lower case
        return letters.tobytes().decode()

    def __getitem__(self, name):
        if name not in self._offsets:
            raise KeyError(name)
        return _TwoBitSeq(self, name)


class _TwoBitSeq:
    def __init__(self, tb, name):
        self.tb, self.name = tb, name

    def __len__(self):
        return self.tb._record(self.name)[0]

    def __getitem__(self, sl):
        if not isinstance(sl, slice) or sl.step not in (None, 1):
            raise TypeError('a .2bit sequence is read by a slice [start:end]')
        return self.tb.fetch(self.name, 0 if sl.start is None else sl.start, len(self) if sl.stop is None else sl.stop)


def open_genome(path):
    """The assembly sequence: a .2bit file (TwoBit) or a FASTA with its .fai (pyfaidx), both read the same way."""
    if str(path).endswith('.2bit'):
        return TwoBit(path)
    import pyfaidx
    return pyfaidx.Fasta(str(path), as_raw=True, sequence_always_upper=False, rebuild=False)


def read_meme(path):
    """(name, alt name, probabilities w x 4, nsites) of the first motif of a MEME text file (jaspar2meme output)."""
    text = open(path).read()
    head = text.split('MOTIF', 1)[1].split('\n', 1)[0].split()
    block = text.split('letter-probability matrix:', 1)[1]
    first, body = block.split('\n', 1)
    fields = dict(zip(first.replace('=', ' ').split()[::2], first.replace('=', ' ').split()[1::2]))
    w = int(fields['w'])
    rows = [[float(x) for x in line.split()] for line in body.splitlines() if line.strip()][:w]
    P = np.array(rows, dtype=float)
    if P.shape != (w, 4):
        raise ValueError(f'{path}: expected a {w} x 4 letter-probability matrix')
    return head[0], (head[1] if len(head) > 1 else ''), P, float(fields['nsites'])


class Fimo:
    """One motif scored as FIMO 5.5.1 scores it."""

    def __init__(self, P, nsites, bg=FIMO_BG, pseudocount=PSEUDOCOUNT, pssm_range=PSSM_RANGE):
        q = (P * nsites + pseudocount * bg) / (nsites + pseudocount)
        L = np.log2(q / bg)
        self.width = len(L)
        self.offset = float(np.floor(L.min()))
        self.scale = float(np.floor(pssm_range / (L.max() - self.offset)))
        self.forward = np.floor((L - self.offset) * self.scale + 0.5).astype(np.int64)
        self.reverse = self.forward[::-1, ::-1].copy()            # reverse complement (A<->T, C<->G)
        pdf = np.array([1.0])
        for row in self.forward:
            new = np.zeros(len(pdf) + int(row.max()))
            for a in range(4):
                new[row[a]:row[a] + len(pdf)] += bg[a] * pdf
            pdf = new
        self.pvalue = np.cumsum(pdf[::-1])[::-1]                   # P(S >= s), s = 0 .. w * max

    def score_of(self, total):
        return total / self.scale + self.width * self.offset

    def scan(self, seq, threshold):
        """Sites of one sequence (str): [(start, end, strand, score, p_value, matched)] with p < threshold."""
        raw = np.frombuffer(seq.encode('ascii', 'replace'), dtype=np.uint8)
        codes = CODE[raw]
        w = self.width
        n = len(codes) - w + 1
        if n <= 0:
            return []
        bad = (codes == 4).astype(np.int64)
        windows_bad = np.convolve(bad, np.ones(w, dtype=np.int64), mode='valid') > 0
        c = np.where(codes == 4, 0, codes)
        out = []
        for strand, M in (('+', self.forward), ('-', self.reverse)):
            total = np.zeros(n, dtype=np.int64)
            for i in range(w):
                total += M[i][c[i:i + n]]
            p = self.pvalue[total]
            keep = np.flatnonzero((p < threshold) & ~windows_bad)
            out += [(int(k), int(k) + w, strand, float(self.score_of(total[k])), float(p[k]),
                     seq[k:k + w] if strand == '+' else seq[k:k + w][::-1].translate(COMPLEMENT)) for k in keep]
        return out


def merge_intervals(frame):
    """bioframe.merge (overlapping and book-ended intervals joined), sorted by chrom, start, end."""
    if not len(frame):
        return pd.DataFrame(columns=COORDS)
    return bioframe.merge(frame[COORDS], min_dist=0)[COORDS].sort_values(COORDS, kind='stable').reset_index(drop=True)


def reproducible(replicates, fraction=0.5):
    """A peak is kept when, in every other replicate, a peak overlaps it by at least
    `fraction` of either peak's length (ENCODE naive overlap); the kept peaks of all replicates are merged."""
    reps = [r[COORDS].reset_index(drop=True) for r in replicates]
    kept = []
    for i, peaks in enumerate(reps):
        flag = np.ones(len(peaks), dtype=bool)
        for j, other in enumerate(reps):
            if i == j:
                continue
            ok = np.zeros(len(peaks), dtype=bool)
            if len(peaks) and len(other):
                pairs = bioframe.overlap(peaks, other, how='inner', return_index=True, return_overlap=True)
                ov = pairs.overlap_end - pairs.overlap_start
                enough = (ov >= fraction * (pairs.end - pairs.start)) | (ov >= fraction * (pairs.end_ - pairs.start_))
                ok[pairs.loc[enough, 'index'].to_numpy(dtype=int)] = True
            flag &= ok
        kept.append(peaks.loc[flag])
    frame = pd.concat(kept, ignore_index=True)
    return merge_intervals(frame) if len(frame) else frame


def read_peaks(path):
    """chrom, start, end of a BED / narrowPeak (header, track, browser and # lines skipped)."""
    rows = []
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith(('#', 'track', 'browser')):
                continue
            f = line.split('\t') if '\t' in line else line.split()
            try:
                rows.append((f[0], int(float(f[1])), int(float(f[2]))))
            except (ValueError, IndexError):
                continue
    if not rows:
        raise ValueError(f'{path}: no peaks (chrom start end)')
    return pd.DataFrame(rows, columns=COORDS).drop_duplicates().reset_index(drop=True)


def scan_regions(peaks, width, lengths):
    """The pooled peaks widened by width - 1 on each side, clipped to the chromosome and
    merged, so every site overlapping a peak by one base lies wholly inside a region."""
    pad = width - 1
    frame = peaks.assign(start=(peaks.start - pad).clip(lower=0),
                         end=[min(e + pad, lengths[c]) for c, e in zip(peaks.chrom, peaks.end)])
    return merge_intervals(frame[COORDS])


FIMO_TOOL = ('FIMO 5.5.1 scoring (numpy port, _motifs.Fimo): built-in DNA background made strand-symmetric, '
             'pseudocount 0.1, PSSM range 1000, exact p-values, p < threshold, both strands')


def scan_peaks(peaks, genome, motif_path, threshold, missing='skip', what='peaks'):
    """The motif's sites in the peaks: (sites, facts, mapping). FIMO on the pooled peaks (chrom, start, end in any
    spelling, mapped to the genome's names) widened by the motif width - 1, clipped and merged, p < threshold, both
    strands; the sites (chrom, start, end, strand, score, p_value, matched_sequence) in the genome's spelling, sorted,
    once per position and strand. A peak chromosome the genome has no sequence for: missing='skip' leaves it out
    (facts peak_chroms_not_in_genome), 'raise' refuses. mapping: the peaks' chromosome names -> the genome's."""
    from _hic import name_map
    name, alt, P, nsites = read_meme(motif_path)
    fimo = Fimo(P, nsites)
    fa = open_genome(genome)          # a .2bit, or a FASTA with its .fai
    lengths = {k: len(fa[k]) for k in fa.keys()}
    mapping = name_map(peaks.chrom.astype(str).unique(), list(lengths), join=('peaks', 'genome'))
    pooled = peaks[COORDS].drop_duplicates()
    pooled = pooled.assign(chrom=pooled.chrom.astype(str).map(lambda c: mapping.get(c, c)))
    absent = sorted(set(pooled.chrom) - set(lengths))
    if absent and missing == 'raise':
        raise ValueError(f'the genome FASTA has no sequence for chromosomes {absent[:10]} of the {what}')
    regions = scan_regions(pooled.loc[pooled.chrom.isin(lengths)], fimo.width, lengths)
    rows = []
    for chrom, start, end in regions[COORDS].itertuples(index=False):
        seq = fa[chrom][int(start):int(end)]
        for s, e, strand, score, p, matched in fimo.scan(seq, threshold):
            rows.append((chrom, int(start) + s, int(start) + e, strand, score, p, matched))
    sites = pd.DataFrame(rows, columns=COORDS + ['strand', 'score', 'p_value', 'matched_sequence'])
    sites = sites.sort_values(COORDS + ['strand']).drop_duplicates(COORDS + ['strand']).reset_index(drop=True)
    facts = {'motif': name, 'motif_alt': alt, 'motif_file': Path(motif_path).name, 'motif_width': fimo.width,
             'p_threshold': threshold, 'scale': fimo.scale, 'offset': fimo.offset, 'tool': FIMO_TOOL,
             'n_regions': int(len(regions)), 'scanned_bp': int((regions.end - regions.start).sum()),
             'n_sites': int(len(sites))}
    if absent:
        facts['peak_chroms_not_in_genome'] = absent
    return sites, facts, mapping


def sites_in(peaks, sites):
    """{peak row: the site rows overlapping it by one base or more} (a site belongs to every peak it overlaps)."""
    if not len(peaks) or not len(sites):
        return {}
    hits = bioframe.overlap(peaks[COORDS], sites[COORDS], how='inner', return_index=True, return_input=False)
    out = {}
    for a, m in zip(hits['index'], hits['index_']):
        out.setdefault(int(a), set()).add(int(m))
    return out


def widened(frame, flank_bins):
    """Each interval widened by flank_bins times its own width on both sides (start clipped at 0)."""
    pad = (frame.end - frame.start) * int(flank_bins)
    return frame.assign(start=(frame.start - pad).clip(lower=0), end=frame.end + pad)


def orientation(found, rule, strand, score):
    """The strand of a set of sites (row numbers into strand / score): 'none' without one; unanimous: '+' or '-' when
    all agree, else 'both'; best_score: the same over the highest-scoring sites; single: the one site's strand, more
    than one 'several'."""
    if not found:
        return 'none'
    found = sorted(found)
    if rule == 'single':
        return strand[found[0]] if len(found) == 1 else 'several'
    if rule == 'best_score':
        s = score[found]
        found = [m for m, x in zip(found, s) if x == s.max()]
    kinds = set(strand[found])
    return kinds.pop() if len(kinds) == 1 else 'both'
