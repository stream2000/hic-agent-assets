"""Motif family helpers: a numpy port of FIMO (MEME suite 5.5.1) for one DNA motif, the peak combination of the old
library (combine_peaks / peak_consensus) and the region scan of the old motif_scan.

FIMO 5.5.1 as run by the old library (fimo --text --thresh 1e-4 <motif.meme> <seq.fa>, every other option at its
default), reproduced here and checked against the fimo binary (golden anchor_motif_orientation: every window of test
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
  strand (on '-' reverse-complemented and upper-case, as FIMO prints it)."""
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
    """Old peak_consensus.reproducible: a peak is kept when, in every other replicate, a peak overlaps it by at least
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
    """Old motif_scan.scan_regions: the pooled peaks widened by width - 1 on each side, clipped to the chromosome and
    merged, so every site overlapping a peak by one base lies wholly inside a region."""
    pad = width - 1
    frame = peaks.assign(start=(peaks.start - pad).clip(lower=0),
                         end=[min(e + pad, lengths[c]) for c, e in zip(peaks.chrom, peaks.end)])
    return merge_intervals(frame[COORDS])
