"""anchor_motif_orientation: the strand of the motif (CTCF, JASPAR MA0139.1) at the two anchors of each loop, and how
often a loop set's anchors are convergent, tandem or divergent.

Inputs: loops (a loop table, BEDPE first; a per-sample loop_calls result, one set per sample; or {name: BEDPE});
peaks (named files {name: path}; 'factor:replicate' names are replicates of one factor, combined); genome (the assembly
FASTA with its .fai, to scan the peaks); motif_sites (optional: a site table chrom, start, end, strand, score, used
instead of the scan). Params: motif, p_threshold, combine, min_peak_overlap_fraction, flank_bins, peak_rule, rule,
random_draws, random_seed.

Old library (tag compile-final-20261126; combine_peaks, motif_scan, loop_anchor_motifs), unchanged numerics:
1. peaks: the replicates of one factor combined by the ENCODE naive overlap (a peak kept when every other replicate has
   a peak overlapping it by at least 0.5 of either length; kept peaks merged); a set without replicates is its own
   definition;
2. sites: FIMO 5.5.1 (numpy port in _motifs.py, same scores and p-values) on the pooled peaks widened by the motif
   width - 1 and merged, p < p_threshold, both strands: the sites of a genome-wide scan that overlap a peak;
3. each anchor widened by flank_bins of its own width on both sides takes the peaks it overlaps and the sites in them;
   peak_rule any: eligible with a peak of any definition; all: with a peak of every definition; auto (default, the
   old default_from peaks.anchor_rules:CTCF:SMC3,RAD21,SMC1A,STAG1,STAG2): all when the factors named (the name, or
   the part before ':') include CTCF and a cohesin subunit, any otherwise;
4. rule unanimous: all sites '+' -> '+', all '-' -> '-', both -> 'both', none -> 'none'; best_score: the strand of the
   highest-scoring site(s); single: the one site's strand, more than one -> 'several';
5. a cis loop with both anchors '+' or '-' is oriented; left = the anchor with the smaller start: + - convergent,
   - + divergent, + + tandem_forward, - - tandem_reverse; shares against 25 / 50 / 25, a one-sided binomial p of the
   convergent count against 1/4 and its floor 0.25^n; chance: the set's oriented anchor strands pooled and dealt to left
   and right ends random_draws times (numpy default_rng(random_seed).permutation, one generator over the sets in order):
   random_mean, random_high (0.975 quantile), p_above_random = (1 + draws >= observed) / (1 + draws)."""
from pathlib import Path

import bioframe
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import binom, binomtest

from _hic import Timer, name_map, read_job, write_result
from _loops import BEDPE, loop_inputs, loop_length, read_calls
from _motifs import COORDS, Fimo, read_meme, read_peaks, reproducible, scan_regions

MOTIFS = Path(__file__).resolve().parent / 'motifs'
CLASSES = {('+', '-'): 'convergent', ('-', '+'): 'divergent', ('+', '+'): 'tandem_forward', ('-', '-'): 'tandem_reverse'}
EXPECTED = {'convergent': 0.25, 'tandem': 0.5, 'divergent': 0.25}


def peak_definitions(spec, combine, fraction):
    """{definition: peaks} from named files: 'factor:rep' names of one factor are replicates (combined by `combine`),
    every other name is a definition of its own."""
    if not isinstance(spec, dict) or not spec:
        raise ValueError("peaks: give named files {name: path}; name replicates of one factor 'factor:1', 'factor:2'")
    series = {}
    for name, path in spec.items():
        factor = str(name).split(':', 1)[0] if ':' in str(name) else str(name)
        series.setdefault(factor, []).append((str(name), path))
    out, made = {}, {}
    for factor, members in series.items():
        frames = [read_peaks(p) for _, p in members]
        if len(members) == 1:
            out[factor] = frames[0]
            made[factor] = f'{members[0][0]} as given'
        elif combine == 'reproducible':
            out[factor] = reproducible(frames, fraction)
            made[factor] = (f'{len(members)} replicates, ENCODE naive overlap (>= {fraction} of either peak in every other '
                            'replicate), merged')
        elif combine == 'union':
            out[factor] = pd.concat(frames, ignore_index=True).drop_duplicates().reset_index(drop=True)
            made[factor] = f'{len(members)} replicates, union of their rows'
        elif combine == 'each':
            for (name, _), f in zip(members, frames):
                out[name] = f
                made[name] = f'{name} as given'
        else:
            raise ValueError(f"combine is reproducible, union or each, got {combine!r}")
    return out, made


def respell(frame, names, column='chrom'):
    mapping = name_map(frame[column].astype(str).unique(), names)
    return frame.assign(**{column: frame[column].astype(str).map(lambda c: mapping.get(c, c))})


def scan(peaks, genome, motif_path, threshold, loop_names, tmp):
    """FIMO sites (0-based half-open, in the loops' chromosome spelling) in the pooled peaks (the peak table of every
    definition)."""
    import pyfaidx
    name, alt, P, nsites = read_meme(motif_path)
    fimo = Fimo(P, nsites)
    fa = pyfaidx.Fasta(str(genome), as_raw=True, sequence_always_upper=False, rebuild=False)
    lengths = {k: len(fa[k]) for k in fa.keys()}
    pooled = respell(peaks[COORDS].drop_duplicates(), list(lengths))
    missing = sorted(set(pooled.chrom) - set(lengths))
    pooled = pooled.loc[pooled.chrom.isin(lengths)]
    regions = scan_regions(pooled, fimo.width, lengths)
    rows = []
    for chrom, start, end in regions[COORDS].itertuples(index=False):
        seq = fa[chrom][int(start):int(end)]
        for s, e, strand, score, p, matched in fimo.scan(seq, threshold):
            rows.append((chrom, int(start) + s, int(start) + e, strand, score, p, matched))
    sites = pd.DataFrame(rows, columns=COORDS + ['strand', 'score', 'p_value', 'matched_sequence'])
    sites = sites.sort_values(COORDS + ['strand']).drop_duplicates(COORDS + ['strand']).reset_index(drop=True)
    sites = respell(sites, loop_names)
    facts = {'motif': name, 'motif_alt': alt, 'motif_file': Path(motif_path).name, 'motif_width': fimo.width,
             'p_threshold': threshold, 'scale': fimo.scale, 'offset': fimo.offset,
             'tool': ('FIMO 5.5.1 scoring (numpy port, _motifs.Fimo): built-in DNA background made strand-symmetric, '
                      'pseudocount 0.1, PSSM range 1000, exact p-values, p < threshold, both strands'),
             'n_regions': int(len(regions)), 'scanned_bp': int((regions.end - regions.start).sum()),
             'n_sites': int(len(sites))}
    if missing:
        facts['peak_chroms_not_in_genome'] = missing
    return sites, facts


def read_sites(path, loop_names):
    t = pd.read_csv(path, sep='\t')
    need = {'chrom', 'start', 'end', 'strand', 'score'}
    if not need <= set(t.columns):
        raise ValueError(f'motif_sites needs columns {sorted(need)} (it has {list(t.columns)})')
    t = t[sorted(need, key=['chrom', 'start', 'end', 'strand', 'score'].index)].copy()
    return respell(t, loop_names).reset_index(drop=True)


def orientation(found, rule, strand, score):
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


def anchor_orientation(anchors, peaks, sites_of_peak, rule, sites, peak_rule):
    """Old loop_anchor_motifs.anchor_orientation: (orientation, eligible) per anchor."""
    unique = anchors[COORDS].drop_duplicates().reset_index(drop=True)
    hits = (bioframe.overlap(unique, peaks, how='inner', return_index=True, return_input=False) if len(peaks)
            else pd.DataFrame(columns=['index', 'index_']))
    found, kinds = {}, {}
    for a, p in zip(hits['index'], hits['index_']):
        found.setdefault(a, set()).update(sites_of_peak.get(p, ()))
        kinds.setdefault(a, set()).add(peaks.definition.iat[p])
    need = set(peaks.definition) if peak_rule == 'all' else set()
    ok = np.array([i in kinds and need <= kinds[i] for i in range(len(unique))], dtype=bool)
    strand, score = sites.strand.to_numpy(), sites.score.to_numpy(float)
    orient = np.array([orientation(found.get(i, set()), rule, strand, score) if ok[i] else 'none'
                       for i in range(len(unique))], dtype=object)
    row = anchors[COORDS].merge(unique.reset_index(), on=COORDS, how='left')['index'].to_numpy()
    return orient[row], ok[row]


def log10_upper_tail(k, n, q):
    """log10 P(X >= k), X ~ Binomial(n, q), summed in log space (finite where the p itself underflows)."""
    return float(logsumexp(binom.logpmf(np.arange(k, n + 1), n, q)) / np.log(10))


def summarize(label, group, left, right, left_ok, right_ok, cls, rng, draws):
    oriented = cls != 'not_oriented'
    n = int(oriented.sum())
    count = {c: int((cls == c).sum()) for c in CLASSES.values()}
    n_tandem = count['tandem_forward'] + count['tandem_reverse']
    frac = float(count['convergent'] / n) if n else np.nan
    lo, ro = left[oriented], right[oriented]
    pooled = np.r_[lo, ro]
    chance = (np.array([((d[:len(lo)] == '+') & (d[len(lo):] == '-')).mean()
                        for d in (rng.permutation(pooled) for _ in range(draws))]) if n else np.array([]))
    motif = ['+', '-', 'both', 'several']
    return dict(sample=label, condition=group, n_loops=int(len(cls)), n_peak_eligible=int((left_ok & right_ok).sum()),
                n_anchor_with_motif=int(np.isin(left, motif).sum() + np.isin(right, motif).sum()), n_oriented=n,
                **{f'n_{c}': v for c, v in count.items()}, n_tandem=n_tandem, frac_convergent=frac,
                frac_tandem=float(n_tandem / n) if n else np.nan,
                frac_divergent=float(count['divergent'] / n) if n else np.nan,
                **{f'expected_{c}': v for c, v in EXPECTED.items()},
                p_convergent_binomial=(float(binomtest(count['convergent'], n, 0.25, alternative='greater').pvalue)
                                       if n else np.nan),
                log10_p_convergent_binomial=log10_upper_tail(count['convergent'], n, 0.25) if n else np.nan,
                p_floor=float(0.25 ** n) if n else np.nan, n_draws=int(len(chance)),
                random_mean=float(chance.mean()) if len(chance) else np.nan,
                random_high=float(np.quantile(chance, 0.975)) if len(chance) else np.nan,
                random_p_floor=1 / (1 + len(chance)) if len(chance) else np.nan,
                p_above_random=float((1 + (chance >= frac).sum()) / (1 + len(chance))) if len(chance) else np.nan,
                not_evaluable='' if n else 'no oriented loop (no loop with a single-strand motif reading at both anchors)')


COHESIN = ('SMC3', 'RAD21', 'SMC1A', 'STAG1', 'STAG2')


def resolve_peak_rule(peak_rule, names):
    """(rule, why): auto -> all when the named factors include CTCF and a cohesin subunit (old anchor_peak_rule
    default_from peaks.anchor_rules:CTCF:SMC3,RAD21,SMC1A,STAG1,STAG2; Wutz et al. 2017 Fig. 9F), else any."""
    if peak_rule != 'auto':
        return peak_rule, 'given'
    factors = {str(n).split(':', 1)[0].upper() for n in names}
    if 'CTCF' in factors and factors & set(COHESIN):
        return 'all', f'auto: CTCF and cohesin ({", ".join(sorted(factors & set(COHESIN)))}) peaks given, so all'
    return 'any', 'auto: no CTCF and cohesin pair among the factors named, so any'


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    rule, peak_rule = p['rule'], p['peak_rule']
    if rule not in ('unanimous', 'best_score', 'single'):
        raise ValueError(f'rule is unanimous, best_score or single, got {rule!r}')
    if peak_rule not in ('auto', 'any', 'all'):
        raise ValueError(f'peak_rule is auto, any or all, got {peak_rule!r}')
    peak_rule, peak_rule_why = resolve_peak_rule(peak_rule, job['inputs']['peaks'])
    sets = [(label, group, read_calls(path)) for label, group, path in loop_inputs(job['inputs']['loops'])]
    loop_names = sorted({str(c) for _, _, f in sets for c in f.chrom1.unique()})
    peaks, made = peak_definitions(job['inputs']['peaks'], p['combine'], float(p['min_peak_overlap_fraction']))
    peaks = pd.concat([respell(f, loop_names).assign(definition=d) for d, f in peaks.items()], ignore_index=True)
    peaks = peaks[COORDS + ['definition']].drop_duplicates().reset_index(drop=True)
    facts = {'peak_definitions': made, 'n_peaks': {d: int((peaks.definition == d).sum()) for d in made},
             'rule': rule, 'peak_rule': peak_rule, 'peak_rule_from': peak_rule_why, 'flank_bins': int(p['flank_bins'])}
    if job['inputs'].get('motif_sites'):
        sites = read_sites(job['inputs']['motif_sites'], loop_names)
        facts['sites'] = {'from': 'the given motif_sites table', 'n_sites': int(len(sites))}
    else:
        genome = job['inputs'].get('genome')
        if not genome:
            raise ValueError('give genome= (the assembly FASTA with its .fai) to scan the peaks, or motif_sites=')
        motif_path = MOTIFS / f'{p["motif"]}.meme'
        if not motif_path.is_file():
            raise ValueError(f'motif {p["motif"]!r} has no matrix in the asset set; there are: '
                             f'{sorted(x.stem for x in MOTIFS.glob("*.meme"))}')
        sites, facts['sites'] = scan(peaks, genome, motif_path, float(p['p_threshold']), loop_names, job['tmp'])
    inside = (bioframe.overlap(peaks, sites[COORDS], how='inner', return_index=True, return_input=False)
              if len(peaks) and len(sites) else pd.DataFrame(columns=['index', 'index_']))
    sites_of_peak = {}
    for a, m in zip(inside['index'], inside['index_']):
        sites_of_peak.setdefault(a, set()).add(m)
    in_peaks = sites.loc[sorted(set(inside['index_']))] if len(inside) else sites.iloc[:0]
    in_peaks.to_csv(out / 'sites.tsv', sep='\t', index=False)
    facts['n_sites_in_peaks'] = int(len(in_peaks))
    rng = np.random.default_rng(int(p['random_seed']))
    draws = int(p['random_draws'])
    per_loop, summary = [], []
    for label, group, loops in sets:
        loops = loops.loc[loops.chrom1.eq(loops.chrom2), BEDPE].reset_index(drop=True)
        side, ok = {}, {}
        for s in ('1', '2'):
            anchors = loops[[f'chrom{s}', f'start{s}', f'end{s}']].set_axis(COORDS, axis=1)
            pad = (anchors.end - anchors.start) * int(p['flank_bins'])
            anchors = anchors.assign(start=(anchors.start - pad).clip(lower=0), end=anchors.end + pad)
            if len(anchors):
                side[s], ok[s] = anchor_orientation(anchors, peaks, sites_of_peak, rule, sites, peak_rule)
            else:
                side[s], ok[s] = np.array([], dtype=object), np.array([], dtype=bool)
        swap = loops.start1.to_numpy() > loops.start2.to_numpy()
        left, right = np.where(swap, side['2'], side['1']), np.where(swap, side['1'], side['2'])
        lok, rok = np.where(swap, ok['2'], ok['1']), np.where(swap, ok['1'], ok['2'])
        cls = np.array([CLASSES.get((a, b), 'not_oriented') for a, b in zip(left, right)], dtype=object)
        per_loop.append(loops.assign(sample=label, condition=group, length_bp=loop_length(loops) if len(loops) else [],
                                     left_peaks=lok, right_peaks=rok, left_orientation=left, right_orientation=right,
                                     motif_class=cls))
        summary.append(summarize(label, group, left, right, lok, rok, cls, rng, draws))
    pd.DataFrame(summary).to_csv(out / 'summary.tsv', sep='\t', index=False)
    pd.concat(per_loop, ignore_index=True).to_csv(out / 'loops.tsv', sep='\t', index=False)
    facts['seconds'] = timer.seconds()
    notes = [f'{r["sample"]}: {r["not_evaluable"]}' for r in summary if r['not_evaluable']]
    if len(made) > 1:
        notes.append(f'peak_rule {peak_rule} ({peak_rule_why}): an anchor with a peak of '
                     + (f'every one of {sorted(made)} is read; peak_rule=\'any\' reads an anchor with any one'
                        if peak_rule == 'all' else
                        f'any of {sorted(made)} is read; peak_rule=\'all\' needs every one'))
    write_result(job, tables={'summary': out / 'summary.tsv', 'loops': out / 'loops.tsv', 'sites': out / 'sites.tsv'},
                 facts=facts, notes=notes)


if __name__ == '__main__':
    main()
