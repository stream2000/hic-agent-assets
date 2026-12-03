"""GC- or gene-phased cis eigenvectors shared by the sample and pooled compartment recipes."""
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _hic import _bare, arms_view, gc_track, select_chroms, weight_facts, weight_ignore_diags

SEED = 42    # scipy's iterative eigensolver uses the numpy RNG
# one-sided axes: a region whose axis holds fewer than this share of its bins on one side is no checkerboard (one of
# the two shapes of the problem 'axis is not a checkerboard'). The cutoff is to be set on the data (the minority shares
# over the compartment questions' outputs); until then the value used so far. compartment_eigenvector one_sided_share
ONE_SIDED_SHARE = 0.1
# the genome-wide trans eigenvector (cooltools eigs_trans routine trans_eig) holds several dense copies of the
# genome-wide matrix: a map with more bins than this is summed into blocks of whole bins per chromosome first (memory
# of the job, not a scientific setting; the facts give the bin size used)
TRANS_MAX_BINS = 12000
# the anchor tracks an axis can be chosen and signed by, beside GC and genes per bin: the correlation each uses
# (trans: Spearman, as GC and genes; reference: Pearson, as two E1 tracks are compared, e1_concordance axis_match)
ANCHORS = {'trans': 'spearman', 'reference': 'pearson'}
# the two-block fit of a vector (an arm-wide step, a translocation or a copy-number block rather than a checkerboard:
# Lieberman-Aiden et al. 2009 found PC1 of two chromosomes to be their two arms; cooltools' eigdecomp docstring warns
# the same): the share of the vector's variance two means split at one breakpoint explain, the breakpoint searched
# within the middle 80 % of the region's bins, with this many bins or more (the definition the decision review
# computed its distributions with)
TWO_BLOCK_MIN_BINS = 50
TWO_BLOCK_EDGE = 0.1


def two_block(values, starts):
    """(R2, breakpoint) of the best two-mean fit of a vector in genomic order over its finite bins: R2 the share of
    variance explained (0-1), the breakpoint the start of the first bin of the second block; (None, None) under
    TWO_BLOCK_MIN_BINS bins or a constant vector."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    x, pos = v[ok], np.asarray(starts)[ok]
    n = len(x)
    if n < TWO_BLOCK_MIN_BINS:
        return None, None
    total = float(((x - x.mean()) ** 2).sum())
    if total <= 0:
        return None, None
    cs = np.cumsum(x)
    k = np.arange(int(n * TWO_BLOCK_EDGE), int(n * (1 - TWO_BLOCK_EDGE)))
    m1, m2 = cs[k - 1] / k, (cs[-1] - cs[k - 1]) / (n - k)
    between = k * (m1 - x.mean()) ** 2 + (n - k) * (m2 - x.mean()) ** 2
    i = int(np.argmax(between))
    return float(between[i] / total), int(pos[k[i]])


def peak_density(path, bins):
    """Peaks per bin, each peak counted in the bin holding its midpoint: a per-bin phasing track for cooltools'
    Spearman sign rule (HOMER runHiCpca.pl -active sets the sign from how the peaks fall in positive and negative
    regions). Chromosome names matched with or without a chr prefix."""
    head = pd.read_csv(path, sep='\t', nrows=1, header=None, comment='#')
    has_header = not str(head.iloc[0, 1]).lstrip('-').isdigit()
    peaks = pd.read_csv(path, sep='\t', header=0 if has_header else None, comment='#', usecols=[0, 1, 2])
    peaks.columns = ['chrom', 'start', 'end']
    mid = (peaks.start.to_numpy(np.int64) + peaks.end.to_numpy(np.int64)) // 2
    pchrom = np.array([_bare(c) for c in peaks.chrom.astype(str)])
    counts = np.zeros(len(bins))
    bchrom = np.array([_bare(c) for c in bins.chrom.astype(str)])
    for c in np.unique(bchrom):
        rows = np.flatnonzero(bchrom == c)
        starts = bins.start.to_numpy(np.int64)[rows]
        ends = bins.end.to_numpy(np.int64)[rows]
        m = mid[pchrom == c]
        i = np.searchsorted(starts, m, side='right') - 1
        ok = (i >= 0) & (m < ends[np.clip(i, 0, None)])
        np.add.at(counts, rows[i[ok]], 1.0)
    return counts


def _phase_track(clr, chroms, orientation, references, genes_path, peaks_path=None):
    gc, sources = gc_track(clr, references.get('gc'), chroms, references.get('fasta'))
    gc['phase'] = gc.GC
    if orientation == 'gene_density' and not genes_path:
        raise ValueError('orientation gene_density needs a gene annotation: give genes=<GTF or gene table>')
    if orientation == 'peaks' and not peaks_path:
        raise ValueError('orientation peaks needs a peak set: give peaks=<BED of peaks of an active mark>')
    if genes_path and len(gc):
        # genes per bin whenever an annotation is given: the phasing track for gene_density, and the gene rho of
        # every vector (facts gene_rhos) under either orientation
        from _genes import gene_density, read_genes
        genes = read_genes(genes_path)
        gc['genes'] = gene_density(genes, gc[['chrom', 'start', 'end']]).genes
        kind = _gene_types(genes)
        track = {'file': Path(str(genes_path)).name, 'genes': int(len(genes)), 'counted': 'every gene row (TSS)'}
        if kind is not None and (kind == 'protein_coding').any():
            # protein-coding genes per bin beside every gene: a gene annotation's lncRNA and pseudogene rows can move
            # which vector follows gene density; the axis check reads both (the choice of track is stated)
            gc['genes_protein_coding'] = gene_density(genes[kind == 'protein_coding'], gc[['chrom', 'start', 'end']]).genes
            track['protein_coding'] = int((kind == 'protein_coding').sum())
        gc.attrs['gene_track'] = track
        if orientation == 'gene_density':
            gc['phase'] = gc.genes
    if peaks_path and len(gc):
        gc['peaks'] = peak_density(peaks_path, gc)
        if orientation == 'peaks':
            gc['phase'] = gc.peaks
    return gc, sources


def _gene_types(genes):
    """The gene type of every row (gene_type, GENCODE; gene_biotype, Ensembl), or None when the annotation has neither."""
    for col in ('gene_type', 'gene_biotype', 'biotype', 'type'):
        if col in genes and genes[col].astype(str).str.len().gt(0).any():
            return genes[col].astype(str)
    return None


def _track_rhos(part, raw, track='genes', method='spearman', among=None):
    """Signed Spearman rho (method pearson: Pearson r) of a per-bin track (genes per bin, GC, an anchor track) with each
    vector as phased (so sign(rho) x vector rises with the track), None with 10 or fewer bins or a constant track; and
    the vector with the largest |rho| among `among` (the region's vectors with a positive eigenvalue; every vector when
    None)."""
    rhos = {}
    for col in raw:
        ok = np.isfinite(part[col]) & np.isfinite(part[track])
        rho = None
        if ok.sum() > 10 and part[track][ok].nunique() > 1 and part[col][ok].nunique() > 1:
            x, y = part[track][ok].to_numpy(float), part[col][ok].to_numpy(float)
            corr = float(spearmanr(x, y).statistic if method == 'spearman' else np.corrcoef(x, y)[0, 1])
            rho = corr if np.isfinite(corr) else None
        rhos[col] = rho
    finite = {k: abs(v) for k, v in rhos.items() if v is not None and (among is None or k in among)}
    return rhos, (max(finite, key=finite.get) if finite else None)


def _fmt(rho):
    return 'n/a' if rho is None else f'{rho:+.2f}'


def _num(x):
    """A finite float, else None."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _gene_rhos(part, raw, among=None):
    return _track_rhos(part, raw, 'genes', among=among)


def axis_table(table, regions, raw):
    """One row per region: the chosen vector, each vector's signed Spearman rho with GC and with genes per bin (when an
    annotation was given), and the vector each track follows best: the GC and gene-density axis checks side by side."""
    rows = []
    for r in regions:
        part = table.loc[(table.chrom == r['chrom']) & (table.start >= r['start']) & (table.start < r['end'])]
        part = part.sort_values('start')
        starts = part.start.to_numpy()
        tracks = [t for t in ('GC', 'genes', 'genes_protein_coding', *ANCHORS) if t in part]
        part = part[[f'{c}_raw' for c in raw] + tracks].rename(columns={f'{c}_raw': c for c in raw})
        row = {'region': r['region'], 'chrom': r['chrom'], 'start': r['start'], 'end': r['end'], 'chosen': r['chosen'],
               'A_fraction': r.get('A_fraction'), 'minority_share': r.get('minority_share'),
               'n_A_bins': r.get('n_A_bins'), 'n_B_bins': r.get('n_B_bins'), 'one_sided': r.get('one_sided'),
               'axis_step_r2': r.get('step_r2'), 'axis_step_break': r.get('step_break'),
               'two_block': r.get('two_block'), 'not_checkerboard': r.get('not_checkerboard')}
        # per vector: its signed eigenvalue, its rank by signed value (1 = the largest; the |eigenvalue| rank is its
        # number), and its two-block fit; the ratio of the second to the first eigenvalue as a fact
        lams = r.get('eigvals') or {}
        order = sorted((c for c in raw if lams.get(c) is not None), key=lambda c: -lams[c])
        for c in raw:
            row[f'eigval_{c}'] = lams.get(c)
            row[f'eigval_rank_{c}'] = order.index(c) + 1 if c in order else None
            row[f'step_r2_{c}'], row[f'step_break_{c}'] = two_block(part[c].to_numpy(float), starts)
        if lams.get('E1') and lams.get('E2') is not None:
            row['eigval_ratio_2_1'] = lams['E2'] / lams['E1']
        for track, name, method in (('GC', 'gc', 'spearman'), ('genes', 'gene', 'spearman'),
                                    ('genes_protein_coding', 'pc_gene', 'spearman'),
                                    ('trans', 'trans', ANCHORS['trans']), ('reference', 'reference', ANCHORS['reference'])):
            if track in part:
                rhos, best = _track_rhos(part, raw, track, method, r.get('candidates'))
                row.update({f'{name}_rho_{c}': rhos[c] for c in raw})
                row[f'best_{name}_vector'] = best
        if r.get('anchor') is not None:
            row['axis_anchor_r'] = r.get('anchor_r')
        rows.append(row)
    return pd.DataFrame(rows)


def _source_notes(sources):
    notes = []
    fasta = [chrom for chrom, info in sources.items() if info['source'] == 'fasta']
    if fasta:
        notes.append('GC computed from indexed FASTA for ' + ', '.join(fasta) + '.')
    aliases = [f'{chrom} → {info["contig"]}' for chrom, info in sources.items() if chrom != info['contig']]
    if aliases:
        notes.append('GC reference contig aliases at equal length: ' + ', '.join(aliases) + '.')
    return notes


def _phase_region(part, raw, axis, candidates=None):
    """Phase by Spearman as in cooltools 0.7.0. An unphased vector's first largest |loading| sets its sign. The axis is
    the first of `candidates` (the vectors with a positive eigenvalue, in eigenvalue order; every vector when None), or
    with axis gc the candidate with the largest |rho| with GC."""
    vectors = part[raw].copy()
    candidates = list(raw) if candidates is None else [c for c in raw if c in candidates]
    rhos = {}
    signed = {}
    for col in raw:
        values = vectors[col]
        ok = np.isfinite(values) & np.isfinite(part.phase)
        rho = None
        if ok.sum() > 1 and part.phase[ok].nunique() > 1 and values[ok].nunique() > 1:
            corr = float(spearmanr(part.phase[ok], values[ok]).statistic)
            if np.isfinite(corr) and corr != 0:
                rho = corr
        if rho is not None:
            vectors[col] *= np.sign(rho)
        elif values.notna().any():
            peak = values.abs().idxmax()
            if values.loc[peak] < 0:
                vectors[col] *= -1
        rhos[col] = abs(rho) if rho is not None and ok.sum() > 10 else None
        signed[col] = rho is not None
    finite = {k: v for k, v in rhos.items() if v is not None and k in candidates}
    best = max(finite, key=finite.get) if finite else None
    # no vector with a positive eigenvalue (a region too small to decompose has none finite): E1, empty there
    first = candidates[0] if candidates else 'E1'
    chosen = (best or first) if axis == 'gc' else first
    n_bins = int(vectors[chosen].notna().sum())
    return vectors, {'chosen': chosen if n_bins else None, 'rho': rhos[chosen], 'rhos': rhos, 'signed': signed,
                     'best_gc_vector': best, 'n_bins': n_bins,
                     'phased': bool(n_bins and signed[chosen]),
                     'fallback_axis': axis == 'gc' and best is None and n_bins > 0}


def _summary(table, regions):
    n = int(table.E1.notna().sum())
    rhos = [abs(r['rho']) for r in regions if r['rho'] is not None]
    return {'bins_with_E1': n, 'A_fraction': float((table.E1 > 0).sum() / n) if n else np.nan,
            'regions': len(regions), 'regions_without_E1': sum(r['chosen'] is None for r in regions),
            'regions_off_axis': sum(bool(r['best_gc_vector']) and r['best_gc_vector'] != r['chosen'] for r in regions),
            'regions_weak': sum(rho < 0.2 for rho in rhos),
            'median_gc_rho': float(np.median(rhos)) if rhos else np.nan}


def trans_eigenvector(clr, chroms, weight, n_eigs=3, max_bins=TRANS_MAX_BINS):
    """(per-bin table chrom/start/end/value, facts) of the genome-wide trans eigenvector of the map over `chroms`
    (cooltools 0.7.0 eigs_trans: its routine trans_eig on the balanced inter-chromosomal matrix, cis blocks replaced
    and the matrix balanced again inside the routine), unphased: `value` is trans E1 in eigenvalue order, the sign set
    later over the whole genome by the orientation track. A map with more bins than max_bins is summed into blocks of
    whole bins per chromosome first (each bin takes its block's value; the facts give the block size). None and the
    reason when fewer than two chromosomes have bins. weight None reads the stored values."""
    from cooltools.api.eigdecomp import trans_eig
    from scipy import sparse
    spans = [(c, *clr.extent(c)) for c in chroms]
    spans = [(c, lo, hi) for c, lo, hi in spans if hi > lo]
    if len(spans) < 2:
        return None, {'why_not': 'fewer than two chromosomes: no trans contacts to read'}
    n = sum(hi - lo for _, lo, hi in spans)
    k = max(1, int(np.ceil(n / max_bins)))
    # each selected bin's block: whole bins of one chromosome, k at a time
    fine = np.concatenate([np.arange(lo, hi) for _, lo, hi in spans])
    block = np.concatenate([(np.arange(hi - lo) // k) for _, lo, hi in spans])
    starts = np.cumsum([0] + [int(np.ceil((hi - lo) / k)) for _, lo, hi in spans])
    block = block + np.repeat(starts[:-1], [hi - lo for _, lo, hi in spans])
    m = int(starts[-1])
    index = np.full(len(clr.bins()), -1, dtype=np.int64)
    index[fine] = block
    # cooler returns both triangles of a rectangle, so the rows of every chromosome against all columns fill the
    # whole symmetric matrix once; cis blocks are read too and set aside by trans_eig itself
    summed = sparse.csr_matrix((m, m))
    matrix = clr.matrix(balance=weight if weight else False, sparse=True)
    first, last = min(lo for _, lo, _ in spans), max(hi for _, _, hi in spans)
    for _, lo, hi in spans:
        for r0 in range(lo, hi, 2000):
            part = sparse.coo_matrix(matrix[r0:min(hi, r0 + 2000), first:last])
            rows, cols, vals = index[part.row + r0], index[part.col + first], part.data
            ok = (rows >= 0) & (cols >= 0) & np.isfinite(vals)
            summed = summed + sparse.coo_matrix((vals[ok], (rows[ok], cols[ok])), shape=(m, m)).tocsr()
    A = summed.toarray()
    del summed
    eigvals, eigvecs = trans_eig(A, list(starts), n_eigs=n_eigs)
    bins = clr.bins()[:][['chrom', 'start', 'end']].iloc[fine].reset_index(drop=True)
    bins['chrom'] = bins.chrom.astype(str)
    out = bins.assign(value=np.asarray(eigvecs[0])[block])
    for i in range(1, len(eigvecs)):
        out[f'E{i + 1}'] = np.asarray(eigvecs[i])[block]
    out.loc[~np.isfinite(out.value) | (out.value == 0), 'value'] = np.nan
    return out, {'chromosomes': [c for c, _, _ in spans], 'bin_size': int(clr.binsize) * k, 'blocks': m,
                 'summed_bins': k, 'eigenvalues': [float(v) for v in np.asarray(eigvals).ravel()],
                 'tool': 'cooltools 0.7.0 trans_eig (the routine of eigs_trans) on the '
                         + (f'{weight}-balanced' if weight else 'stored') + ' inter-chromosomal matrix'
                         + (f', {k} bins summed per block (more than {max_bins} bins)' if k > 1 else '')}


def stored_value_eigs(clr, view, n_eigs, ignore_diags, clip_percentile):
    """cooltools eigs_cis on the stored pixel values (weight NONE): eigs_cis refuses clr_weight_name=None (0.7.0), so
    each view region's stored matrix goes to cooltools cis_eig, the routine eigs_cis runs per region, unphased (the
    sign is set afterwards as for balanced maps). Returns (eigenvalue table as eigs_cis gives it: the view with
    eigval1.., the per-bin vectors)."""
    from cooltools.api.eigdecomp import cis_eig
    bins = clr.bins()[:][['chrom', 'start', 'end']]
    raw = [f'E{i + 1}' for i in range(n_eigs)]
    parts, vals = [], view.copy()
    for i in range(n_eigs):
        vals[f'eigval{i + 1}'] = np.nan
    for k, region in enumerate(view.itertuples()):
        span = (region.chrom, int(region.start), int(region.end))
        lo, hi = clr.extent(span)
        lams, vecs = cis_eig(clr.matrix(balance=False).fetch(span).astype(float), n_eigs=n_eigs,
                             ignore_diags=ignore_diags, clip_percentile=clip_percentile)
        vals.iloc[k, [vals.columns.get_loc(f'eigval{i + 1}') for i in range(n_eigs)]] = np.asarray(lams, float)
        part = bins.iloc[lo:hi].copy()
        part[raw] = np.asarray(vecs).T
        parts.append(part)
    return vals, pd.concat(parts, ignore_index=True)


def eigenvector(clr, p, references, genes_path=None, *, bad_chroms=(), peaks_path=None, anchors=None):
    """Return per-bin vectors, facts, first-screen notes and aggregate readings. `anchors`: {name: per-bin table
    chrom/start/end/value} of the anchor tracks of ANCHORS given (trans_anchor, reference_track); axis=<name> chooses
    and signs each region's axis by that track, and every anchor's correlation with each vector is written beside the
    GC and gene rho."""
    anchors = anchors or {}
    chroms = select_chroms(clr, p['chroms'])
    notes = []
    if not chroms:
        notes.append('The chromosome selection is empty. Give chroms=all or select contigs by name to read this map.')
    view = arms_view(clr, references.get('arms'), chroms, p['view'], notes=notes)
    whole = view.loc[view.name.eq(view.chrom), 'chrom'].tolist()
    view_used = 'chrom' if p['view'] == 'chrom' or len(whole) == len(chroms) else 'arms'
    orientation = p.get('orientation', 'gc')
    if orientation not in ('gc', 'gene_density', 'peaks'):
        raise ValueError(f'orientation is gc, gene_density or peaks, got {orientation!r}')
    gc, sources = _phase_track(clr, chroms, orientation, references, genes_path, peaks_path)
    notes += _source_notes(sources)
    n_eigs = int(p['n_eigs'])
    if n_eigs < 1:
        raise ValueError('n_eigs must be at least 1')
    raw = [f'E{i + 1}' for i in range(n_eigs)]
    weight = None if str(p['weight']).upper() == 'NONE' else p['weight']
    ignore_diags = p.get('ignore_diags')
    if ignore_diags is None:
        # cooler balance default 2 for stored values (cooltools eigs_cis reads it from the weight column otherwise)
        ignore_diags = weight_ignore_diags(clr, weight) if weight else 2
    no_gc, usable = [], []
    for region in view.itertuples():
        phase = gc.loc[(gc.chrom == region.chrom) & (gc.start >= region.start) & (gc.start < region.end), 'phase']
        # In an otherwise matched sequence, skip arms whose phasing track has too few covered bins.
        if orientation == 'gc' and region.name != region.chrom and region.chrom in sources and phase.notna().sum() < 10:
            no_gc.append(region.name)
        else:
            usable.append(region.Index)
    view = view.loc[usable].reset_index(drop=True)
    np.random.seed(SEED)
    table = gc.copy()
    # the signed eigenvalue of every vector per region (cooltools cis_eig returns them signed, in |eigenvalue| order;
    # E<k> = unit vector x sqrt(|eigenvalue|)): a vector with an eigenvalue at or below 0 is no checkerboard (the O/E
    # it carries is anti-correlated between its two sides), so it is no candidate for the axis
    eigvals = {}
    if len(view):
        if weight:
            lam_table, eigvecs = cooltools.eigs_cis(clr, view_df=view, n_eigs=n_eigs, clr_weight_name=weight,
                                                    ignore_diags=int(ignore_diags), clip_percentile=p['clip_percentile'],
                                                    sort_metric=None)
        else:
            lam_table, eigvecs = stored_value_eigs(clr, view, n_eigs, int(ignore_diags), p['clip_percentile'])
        for row in lam_table.itertuples(index=False):
            eigvals[row.name] = {c: _num(getattr(row, f'eigval{i + 1}')) for i, c in enumerate(raw)}
        table = table.merge(eigvecs[['chrom', 'start', 'end'] + raw], on=['chrom', 'start', 'end'], how='left')
    else:
        table[raw] = np.nan
    for name, track in anchors.items():
        if name not in ANCHORS:
            raise ValueError(f'anchor tracks are {sorted(ANCHORS)}, got {name!r}')
        part = track[['chrom', 'start', 'end', 'value']].rename(columns={'value': name})
        part = part.assign(chrom=part.chrom.astype(str)).drop_duplicates(['chrom', 'start', 'end'])
        table = table.merge(part, on=['chrom', 'start', 'end'], how='left')
    trans_sign = None
    if 'trans' in table:
        # the trans eigenvector is one vector over the genome: its sign is set once, by the orientation track over
        # every bin (Spearman, as cooltools phases), so each region's A is the side that contacts A on other chromosomes
        ok = np.isfinite(table.trans) & np.isfinite(table.phase)
        rho = float(spearmanr(table.phase[ok], table.trans[ok]).statistic) if ok.sum() > 10 else float('nan')
        if np.isfinite(rho) and rho != 0:
            table['trans'] *= np.sign(rho)
        else:
            notes.append(f'The {orientation} track gives no usable sign to the trans eigenvector: its sign, and so the A '
                         'side of every axis it chose, is that of the eigensolver.')
        trans_sign = {'rho_with_orientation_track': rho if np.isfinite(rho) else None, 'track': orientation}
    chosen_track = pd.Series(np.nan, index=table.index)
    # the view region each bin was decomposed in (an arm, or the whole chromosome): a comparison of two maps reads the
    # vectors region by region on these, not on an arms table it guesses (e1_concordance axis_match)
    region_of = pd.Series(np.nan, index=table.index, dtype=object)
    phased = pd.Series(pd.NA, index=table.index, dtype='boolean')
    regions = []
    axis = p['axis']
    if axis not in ('E1', 'gc', 'genes', *ANCHORS):
        raise ValueError(f'axis is E1, genes, gc, trans or reference, got {axis!r}')
    anchored = axis in ANCHORS
    if anchored and axis not in table:
        raise ValueError({'trans': 'axis=trans chooses the vector by the genome-wide trans eigenvector, which this map '
                                   'does not give (fewer than two chromosomes with trans contacts)',
                          'reference': 'axis=reference chooses the vector by a reference track: give reference_track= '
                                       '(a compartment_baseline or compartment_eigenvector table)'}[axis])
    one_sided_share = float(p.get('one_sided_share', ONE_SIDED_SHARE))
    # the other shape: an axis that is two blocks (two_block). No cutoff until it is set on the data: null reports the
    # fit of every region's axis as a fact and flags none
    two_block_r2 = p.get('two_block_r2')
    two_block_r2 = None if two_block_r2 in (None, '', 'null') else float(two_block_r2)
    # axis genes: per region the leading vector with the largest |Spearman rho| with genes per bin, signed so that it
    # rises with gene density (cooltools eigs_cis phasing_track=genes, sort_metric=spearmanr). The default E1 keeps
    # the first eigenvector; the gene and GC rho of every vector are facts (axes.tsv), no rule for choosing the axis
    if axis == 'genes' and 'genes' not in table:
        raise ValueError('axis=genes chooses the vector by genes per bin: give genes= (a GTF/GFF or gene table)')
    by_genes = axis == 'genes'
    # the track neither the sign nor the vector choice used: GC when genes chose and signed the axis; under an anchor
    # axis (trans, reference) genes per bin when given, else GC
    check = (('genes' if 'genes' in table else 'GC') if anchored else
             'GC' if by_genes or orientation != 'gc' else 'genes')
    for region in view.itertuples():
        within = (table.chrom == region.chrom) & (table.start >= region.start) & (table.start < region.end)
        lams = eigvals.get(region.name, {})
        region_of.loc[within] = region.name
        candidates = [c for c in raw if lams.get(c) is not None and lams[c] > 0]
        vectors, info = _phase_region(table.loc[within], raw, 'gc' if axis == 'gc' else 'E1', candidates)
        info.update(eigvals=lams, candidates=candidates)
        if axis == 'E1' and info['chosen'] not in (None, 'E1'):
            info['axis_from'] = f"{info['chosen']}: E1 has eigenvalue {_fmt(lams.get('E1'))} (not positive)"
        table.loc[within, raw] = vectors
        gene_rhos = best_gene = None
        if 'genes' in table:
            gene_rhos, best_gene = _gene_rhos(vectors.assign(genes=table.loc[within, 'genes']), raw, candidates)
        sign = 1.0
        if by_genes:
            if best_gene and info['n_bins']:
                info.update(chosen=best_gene, rho=info['rhos'][best_gene], phased=True, axis_from='genes')
                sign = 1.0 if gene_rhos[best_gene] >= 0 else -1.0
                info['n_bins'] = int(vectors[best_gene].notna().sum())
            else:
                info['axis_from'] = 'E1: genes per bin cannot rank the vectors here'
        anchor_rhos = {}
        for name in ANCHORS:
            if name in table:
                anchor_rhos[name] = _track_rhos(vectors.assign(**{name: table.loc[within, name]}), raw, name,
                                                ANCHORS[name], candidates)
        if anchored:
            rhos_a, best_a = anchor_rhos[axis]
            if best_a and info['n_bins']:
                if axis == 'reference':
                    # two steps: the reference picks the vector (the one most like it), the orientation track signs it
                    # as every region; the r of the axis with the reference keeps its own sign (a negative r: the
                    # reference and the orientation track give the pattern opposite signs there)
                    info.update(chosen=best_a, rho=info['rhos'][best_a], phased=info['signed'][best_a], axis_from=axis)
                else:
                    info.update(chosen=best_a, rho=info['rhos'][best_a], phased=True, axis_from=axis)
                    sign = 1.0 if rhos_a[best_a] >= 0 else -1.0
                info['n_bins'] = int(vectors[best_a].notna().sum())
            else:
                info['axis_from'] = f'E1: the {axis} track cannot rank the vectors here'
                info['anchor_fallback'] = True
        a_fraction = step_r2 = step_break = None
        n_a = n_b = 0
        if info['chosen']:
            chosen_track.loc[within] = sign * vectors[info['chosen']]
            phased.loc[vectors.index[vectors[info['chosen']].notna()]] = info['phased']
            used = chosen_track.loc[within].dropna()
            a_fraction = float((used > 0).mean()) if len(used) else None
            n_a, n_b = int((used > 0).sum()), int((used < 0).sum())
            order = table.loc[within, 'start'].sort_values().index
            step_r2, step_break = two_block(chosen_track.loc[order].to_numpy(float), table.loc[order, 'start'].to_numpy())
        minority = None if a_fraction is None else min(a_fraction, 1 - a_fraction)
        one_sided = None if minority is None else bool(minority < one_sided_share)
        two = None if two_block_r2 is None or step_r2 is None else bool(step_r2 >= two_block_r2)
        entry = {'region': region.name, 'chrom': region.chrom, 'start': int(region.start), 'end': int(region.end), **info,
                 'A_fraction': a_fraction, 'minority_share': minority, 'n_A_bins': n_a, 'n_B_bins': n_b,
                 'one_sided': one_sided, 'step_r2': step_r2, 'step_break': step_break, 'two_block': two,
                 'not_checkerboard': bool(one_sided or two)}
        for name, (rhos_a, best_a) in anchor_rhos.items():
            entry[f'{name}_rhos'], entry[f'best_{name}_vector'] = rhos_a, best_a
        if anchored:
            # the signed correlation of the axis as written with the anchor that chose it (positive where it chose)
            rho_a = anchor_rhos[axis][0].get(info['chosen']) if info['chosen'] else None
            entry['anchor'], entry['anchor_r'] = axis, None if rho_a is None else sign * rho_a
        if 'genes' in table:
            entry['gene_rhos'], entry['best_gene_vector'] = gene_rhos, best_gene
        if 'genes_protein_coding' in table:
            entry['gene_rhos_protein_coding'], entry['best_gene_vector_protein_coding'] = _track_rhos(
                vectors.assign(genes_protein_coding=table.loc[within, 'genes_protein_coding']), raw,
                'genes_protein_coding', among=candidates)
        if check in table and table.loc[within, check].notna().any():
            # the track the sign and the vector choice did not use: this reading can disagree with the axis
            check_rhos, _ = _track_rhos(vectors.assign(**{check: table.loc[within, check]}), raw, check)
            rho = check_rhos[info['chosen']] if info['chosen'] else None
            entry['check_rho'] = None if rho is None else sign * rho
        regions.append(entry)
    table = table.drop(columns='phase').rename(columns={col: f'{col}_raw' for col in raw})
    table['E1'] = chosen_track
    table['orientation_phased'] = phased
    table['ice_nonconverged'] = table.chrom.isin(bad_chroms)
    extra = [c for c in ('genes', 'genes_protein_coding', 'peaks', *ANCHORS) if c in table]
    table['region'] = region_of
    table = table[['chrom', 'start', 'end', 'E1', *[f'{col}_raw' for col in raw], 'GC', *extra, 'orientation_phased',
                   'ice_nonconverged', 'region']]

    unphased = [r['region'] for r in regions if r['chosen'] and not r['phased']]
    fallback_axis = [r['region'] for r in regions if r['fallback_axis']]
    if unphased:
        notes.append(f'No usable {orientation} sign for ' + ', '.join(unphased) +
                     '. The first bin with the largest absolute loading is set positive. Its sign has no A/B assignment.')
    if fallback_axis:
        notes.append('Axis E1 used because the reference could not rank the axes for ' + ', '.join(fallback_axis) + '.')
    nonpositive = [r for r in regions if (r['eigvals'].get('E1') is not None and r['eigvals']['E1'] <= 0)]
    if nonpositive:
        notes.append('E1 has an eigenvalue at or below 0 (no checkerboard: a vector with a non-positive eigenvalue is no '
                     'candidate for the axis) in ' + ', '.join(
                         f"{r['region']} ({_fmt(r['eigvals']['E1'])}; axis {r['chosen'] or 'none'})" for r in nonpositive[:12])
                     + (f' and {len(nonpositive) - 12} more' if len(nonpositive) > 12 else '') + '.')
    if no_gc:
        notes.append('Arms skipped because fewer than 10 bins have GC values: ' + ', '.join(no_gc) + '.')
    # where another vector follows GC (or genes per bin) better: a fact, not a rule for the axis (by GC, 15 of 108 Q01
    # regions leave E1 and 2 should), so no note leads the reader to switch on it
    off_axis = [r['region'] for r in regions if r['best_gc_vector'] and r['best_gc_vector'] != r['chosen']]
    weak = [r['region'] for r in regions if r['rho'] is not None and abs(r['rho']) < 0.2]
    if weak:
        notes.append(f'Absolute Spearman rho is below 0.2 for ' + ', '.join(weak) + '.')
    unchecked = [r['region'] for r in regions if r['chosen'] and r['rho'] is None]
    off_genes = []
    if 'genes' in table:
        off_genes = [r for r in regions if r['chosen'] and r.get('best_gene_vector') and r['best_gene_vector'] != r['chosen']]
    checked = [r for r in regions if r['chosen'] and r.get('check_rho') is not None]
    check_name = {'genes': 'genes per bin (TSS)', 'GC': 'GC'}[check] if checked else None
    orientation_track = {'gc': 'GC', 'gene_density': 'genes per bin (TSS)', 'peaks': 'peaks per bin (midpoint)'}[orientation]
    if by_genes:
        orientation_track = 'genes per bin (TSS): axis=genes chose and signed the axis by gene density'
    if anchored:
        orientation_track = {'trans': 'the genome-wide trans eigenvector (signed once over the genome by '
                                      f'{orientation_track}): axis=trans chose and signed each region\'s axis by it',
                             'reference': f'{orientation_track}: axis=reference chose each region\'s vector by its '
                                          'Pearson r with the reference track and the orientation track signed it'}[axis]
    opposite = [r for r in checked if r['check_rho'] < 0]
    if check_name is None:
        check_text = (f'orientation checked only against the selection track ({orientation_track}), so it cannot fail'
                      + ('; give genes= (a gene annotation) for a check against gene density' if orientation == 'gc' else ''))
        notes.append(check_text[0].upper() + check_text[1:] + '.')
    else:
        check_text = (f'the axis read against {check_name}, a track the sign and the vector choice did not use (check_rho '
                      f'per region: signed Spearman rho with the axis as written)')
        if opposite:
            notes.append(f'Against {check_name}, which the orientation did not use, the axis runs the other way in '
                         + ', '.join(f"{r['region']} (rho {_fmt(r['check_rho'])})" for r in opposite[:12])
                         + (f' and {len(opposite) - 12} more' if len(opposite) > 12 else '') + '.')
    summary = _summary(table, regions)
    summary['regions_opposite_on_check_track'] = len(opposite) if check_name else np.nan
    # regions whose sign the orientation track could not set (no usable GC or gene rho): their A/B is arbitrary
    summary['regions_unphased'] = len(unphased)
    summary['regions_with_axis'] = sum(1 for r in regions if r['chosen'])
    # a region whose axis is no checkerboard, in either of two shapes: almost every bin on one side (an arm-wide trend,
    # a centromere, a map with no A/B pattern there, as mitotic chromosomes) or two blocks (an arm-wide step, a
    # translocation, a copy-number block). Both are facts of every region (axes.tsv minority_share, axis_step_r2);
    # a region counts where a cutoff is set: one_sided_share, two_block_r2 (none until it is set on the data). The axis
    # is not switched here: the vector to take instead waits for the same cutoff
    one_sided = [r for r in regions if r.get('one_sided')]
    two_blocks = [r for r in regions if r.get('two_block')]
    summary['regions_not_checkerboard'] = sum(bool(r.get('not_checkerboard')) for r in regions)
    summary['regions_one_sided'] = len(one_sided)
    summary['one_sided_share_min'] = float(min(r['minority_share'] for r in one_sided)) if one_sided else np.nan
    summary['regions_two_block'] = len(two_blocks) if two_block_r2 is not None else np.nan
    fits = [r for r in regions if r.get('step_r2') is not None]
    top = max(fits, key=lambda r: r['step_r2']) if fits else None
    summary['axis_step_r2_max'] = top['step_r2'] if top else np.nan
    summary['axis_step_r2_region'] = (f"{top['region']} (break {top['step_break']:,})" if top else '')
    if one_sided:
        notes.append(f'The axis holds almost every bin on one side (fewer than {one_sided_share:.0%} on the other; '
                     'one_sided_share) in ' + ', '.join(
                         f"{r['region']} ({r['chosen']}, A {r['A_fraction']:.1%})" for r in one_sided[:12])
                     + (f' and {len(one_sided) - 12} more' if len(one_sided) > 12 else '')
                     + ': no A/B checkerboard there, so A/B calls, switches and corner classes of these regions read '
                       'one side against a handful of bins; axes.tsv minority_share per region.')
    if two_blocks:
        notes.append(f'The axis is two blocks (two-block fit at least {two_block_r2:g}; two_block_r2) in ' + ', '.join(
            f"{r['region']} ({r['chosen']}, fit {r['step_r2']:.2f}, break {r['step_break']:,})" for r in two_blocks[:12])
            + (f' and {len(two_blocks) - 12} more' if len(two_blocks) > 12 else '')
            + ': an arm-wide step, a translocation or a copy-number block, not an A/B checkerboard; axes.tsv gives '
              'every vector\'s eigenvalue and two-block fit per region.')
    summary.update(axis_anchor_r_median=np.nan, axis_anchor_r_min=np.nan, regions_anchor_fallback=np.nan)
    if anchored:
        used = [abs(r['anchor_r']) for r in regions if r.get('anchor_r') is not None]
        summary['axis_anchor_r_median'] = float(np.median(used)) if used else np.nan
        summary['axis_anchor_r_min'] = float(min(used)) if used else np.nan
        summary['regions_anchor_fallback'] = sum(bool(r.get('anchor_fallback')) for r in regions)
        if axis == 'reference':
            against = [r for r in regions if r.get('anchor_r') is not None and r['anchor_r'] < 0]
            if against:
                notes.append('The reference track and the orientation track sign the axis oppositely in ' + ', '.join(
                    f"{r['region']} (r {_fmt(r['anchor_r'])})" for r in against[:12])
                    + (f' and {len(against) - 12} more' if len(against) > 12 else '')
                    + ': A there is the orientation track\'s side; axes.tsv axis_anchor_r.')
        fell = [r['region'] for r in regions if r.get('anchor_fallback')]
        if fell:
            notes.append(f'The {axis} track could not rank the vectors in ' + ', '.join(fell[:12])
                         + (f' and {len(fell) - 12} more' if len(fell) > 12 else '') + ': E1 there, signed by '
                         f'{orientation}.')
        not_e1 = [r for r in regions if r['chosen'] not in (None, 'E1')]
        if not_e1:
            notes.append(f'By the {axis} track another leading vector is the axis in ' + ', '.join(
                f"{r['region']} ({r['chosen']}, r {_fmt(r.get('anchor_r'))}; E1 {_fmt(r[axis + '_rhos'].get('E1'))})"
                for r in not_e1[:12]) + (f' and {len(not_e1) - 12} more' if len(not_e1) > 12 else '')
                + '; axes.tsv gives every vector\'s correlation with each anchor.')
    if bad_chroms:
        clean = _summary(table[~table.ice_nonconverged], [r for r in regions if r['chrom'] not in bad_chroms])
        summary.update({f'{k}_excluding_nonconverged': v for k, v in clean.items()})
        notes.append(f'E1 bins including / excluding chromosomes with failed ICE: '
                     f'{summary["bins_with_E1"]:,} / {clean["bins_with_E1"]:,}. '
                     f'Positive fractions: {summary["A_fraction"]:.4g} / {clean["A_fraction"]:.4g}.')
    if unphased:
        notes.append('The summary A_fraction counts positive E1 values, including conventional signs where present.')
    facts = {'bin_size': clr.binsize, 'chroms': chroms, 'n_regions': len(view),
             'view': view_used, 'whole_chromosomes': whole, 'orientation': orientation, 'gc_sources': sources,
             'rho_is_spearman_with': orientation_track,
             **({'gene_rhos_are': 'signed Spearman rho of genes per bin (TSS) with each E<i>_raw as written in the table',
                 'gene_track': gc.attrs.get('gene_track')} if 'genes' in table else {}),
             **({'gene_rhos_protein_coding_are': 'the same with protein-coding genes per bin (the annotation\'s gene type)'}
                if 'genes_protein_coding' in table else {}),
             'eigenvalues_are': 'per region (regions: eigvals) the signed eigenvalue of each E<i>_raw (cooltools cis_eig, '
                                'in |eigenvalue| order); only vectors with a positive one are candidates for the axis',
             'regions': regions, 'regions_without_gc': no_gc, 'axis_rule': p['axis'],
             'regions_where_another_vector_follows_gc_better': off_axis,
             **({'regions_where_another_vector_follows_genes_better': [r['region'] for r in off_genes]}
                if 'genes' in table else {}),
             'regions_not_E1': [r['region'] for r in regions if r['chosen'] not in (None, 'E1')],
             'regions_abs_gc_rho_below_0.2': weak,
             'orientation_check_track': check_name, 'orientation_check': check_text,
             **({'regions_opposite_sign_on_check_track': [r['region'] for r in opposite]} if check_name else {}),
             'regions_orientation_unchecked': unchecked, 'regions_unphased': unphased,
             'one_sided_share': one_sided_share, 'two_block_r2': two_block_r2,
             'axis_two_block_fit': (f'the two-block fit of each region\'s axis (axes.tsv axis_step_r2; largest '
                                    f'{top["step_r2"]:.3f} in {top["region"]}): a fact, no region is flagged by it until '
                                    'two_block_r2 is set' if two_block_r2 is None and top else None),
             **({'trans_sign': trans_sign} if trans_sign else {}),
             'regions_one_sided': [f"{r['region']} (A {r['A_fraction']:.3f})" for r in one_sided],
             'regions_two_block': [f"{r['region']} (fit {r['step_r2']:.3f}, break {r['step_break']})" for r in two_blocks],
             **({'anchors': {name: ('Spearman rho' if m == 'spearman' else 'Pearson r') + ' of the track with each '
                             'E<i>_raw as written' for name, m in ANCHORS.items() if name in table}}
                if any(name in table for name in ANCHORS) else {}),
             'ignore_diags': int(ignore_diags), 'weights': weight_facts(clr, weight, chroms) if chroms and weight else {},
             'values': 'balanced (' + weight + ')' if weight else 'stored pixel values (weight NONE, not balanced)',
             'ice_nonconverged_chromosomes': bad_chroms,
             'tool': f'cooltools {cooltools.__version__} ' + ('eigs_cis' if weight else 'cis_eig per view region (eigs_cis per-region '
                     'routine on the stored values)') + f' (eigenvalue order, seed {SEED}), cooler {cooler.__version__}'}
    return table, facts, notes, summary
