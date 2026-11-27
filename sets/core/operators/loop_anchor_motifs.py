"""Measurement verb: the orientation of the motif (e.g. CTCF) at the two anchors of each loop, and how often a loop's
anchors are convergent, tandem or divergent (Rao et al. 2014; Wutz et al. 2017; the lab's Juicer MotifFinder,
call_MotifFinder.sh).

loops: loop sets (fixed loop positions, gained loops, each sample's own calls, or pairs of sites). peaks: combined peaks
(combine_peaks: condition, definition columns). peaks_from reference: every set reads the reference condition's
peaks; own: a sample's own calls read the peaks of its own condition, sets without a condition the reference's;
union: overlapping peaks across all conditions merged per factor definition (bioframe.merge, Wutz 2017 MULTOVL).
motifs: one motif_set (coordinates, with the strand and score in the annotation table beside it: an imported motif
table or motif_scan). Each anchor (widened by flank_bins bins on both sides) takes the peaks it overlaps and the motif
sites overlapping those peaks. peak_rule / peak_rules: any = an anchor with a peak of any definition is eligible;
all = it needs a peak of every definition read (CTCF and SMC3 peaks both, Wutz 2017). When peak_rules holds both rules,
the first is written to summary and loops (primary) and the remaining rule(s) to summary_by_rule. rule unanimous: all
sites on '+' -> '+', all on '-' -> '-', both strands -> 'both', none -> 'none'; best_score: the strand of the
highest-scoring site (ties on both strands -> 'both'); single: the strand of the one site, more than one -> 'several'
(Rao 2014: anchors with a single CTCF motif). A cis loop whose two anchors are each '+' or '-' is oriented: left '+'
right '-' convergent, '-' '+' divergent, '+' '+' tandem_forward, '-' '-' tandem_reverse (left = the lower anchor).
Shares of the oriented loops against 25 / 50 / 25 (convergent / tandem / divergent, the four orientations equally likely)
with a one-sided binomial p of the convergent count against 1/4 (Rao 2014) and its exact p_floor (0.25^n_oriented).
Chance beside it: the strands of all oriented anchors of the set pooled and dealt at random to the left and right ends
(random_draws times): the convergent fraction expected if a motif's strand did not depend on which end of the loop it
is at, whatever the strand balance."""
from collections import Counter
from pathlib import Path

import bioframe
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from ._common import COORDS, identity, outputs, read_table, sorted_table, with_identity, write_table
from ._columns import column_of
from .fixed_loops import assign_distance_classes, parse_distance_classes
from .loop_detector import detector_of

CLASSES = {('+', '-'): 'convergent', ('-', '+'): 'divergent', ('+', '+'): 'tandem_forward', ('-', '-'): 'tandem_reverse'}
# The shares if a motif's strand did not depend on which end of the loop it is at, both strands equally common (Rao 2014:
# the four orientations equally often; Wutz 2017: 25% convergent, 50% tandem, 25% divergent).
EXPECTED = {'convergent': 0.25, 'tandem': 0.5, 'divergent': 0.25}
LOOP_COORDS = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']
VALID_PEAK_RULES = ('any', 'all')


def orientation(found, rule, sites):
    """The strand of an anchor from the motif sites (row numbers into sites) in its peaks: '+', '-', 'both' (sites on
    both strands that the rule does not resolve), 'several' (rule single: more than one site) or 'none'."""
    if not found:
        return 'none'
    if rule == 'single':
        return sites.strand.iat[next(iter(found))] if len(found) == 1 else 'several'
    found = list(found)
    if rule == 'best_score':
        scores = sites.score.to_numpy()[found]
        found = [m for m, score in zip(found, scores) if score == scores.max()]
    strands = set(sites.strand.to_numpy()[found])
    return strands.pop() if len(strands) == 1 else 'both'


def anchor_orientation(anchors, peaks, sites_of_peak, rule, sites, peak_rule):
    """(orientation, peak-eligible) of each anchor. peak_rule any: an anchor with a peak of any definition is eligible;
    all: it needs a peak of every definition of the peaks read (CTCF and SMC3, say). The motif sites are those in any of
    the peaks the anchor overlaps; an anchor that is not eligible has orientation none. Each distinct interval is
    looked at once (the anchors of site pairs repeat)."""
    if anchors.empty:
        return np.array([], dtype=object), np.array([], dtype=bool)
    unique = anchors[COORDS].drop_duplicates().reset_index(drop=True)
    hits = bioframe.overlap(unique, peaks, how='inner', return_index=True, return_input=False) if len(peaks) else pd.DataFrame(columns=['index', 'index_'])
    found, kinds = {}, {}
    for a, p in zip(hits['index'], hits['index_']):
        found.setdefault(a, set()).update(sites_of_peak.get(p, ()))
        kinds.setdefault(a, set()).add(peaks.definition.iat[p])
    need = set(peaks.definition) if peak_rule == 'all' else set()
    ok = np.array([i in kinds and need <= kinds[i] for i in range(len(unique))], dtype=bool)
    strand = np.array([orientation(found.get(i, set()), rule, sites) if ok[i] else 'none' for i in range(len(unique))],
                      dtype=object)
    row = anchors[COORDS].merge(unique.reset_index(), on=COORDS, how='left')['index'].to_numpy()
    return strand[row], ok[row]


def kind(obj):
    """site_pairs for a loop set made from a site set (site_pairs records the set it paired), else loops."""
    return 'site_pairs' if obj.facts.get('source_set') else 'loops'


def union_peaks(combined):
    """Merge overlapping peaks across all conditions per factor/definition (Wutz 2017 Methods: MULTOVL merge).

    combine_peaks names multi-replicate series '<factor>: <rule>' and single-replicate series '<factor>' (or '<rule>'
    when only one series exists in a condition). Grouping by the prefix before ': ' merges the same factor across
    conditions without collapsing distinct factors (such as CTCF and SMC3) together."""
    if combined.empty:
        return pd.DataFrame(columns=COORDS + ['definition'])
    base = combined.definition.astype(str).map(lambda d: d.split(': ', 1)[0])
    parts = []
    for name in dict.fromkeys(base):
        sub = combined.loc[base.eq(name), COORDS]
        if sub.empty:
            continue
        merged = sorted_table(bioframe.merge(sub)[COORDS]).assign(definition=name)
        parts.append(merged)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COORDS + ['definition'])


def _summarize_one(label, condition, peak_rule, distance_class, n_peaks, left, right, left_ok, right_ok, cls, rng, random_draws):
    oriented = cls != 'not_oriented'
    n = int(oriented.sum())
    n_peak_eligible = int((left_ok & right_ok).sum())
    lo, ro = left[oriented], right[oriented]
    count = {c: int((cls == c).sum()) for c in CLASSES.values()}
    n_tandem = count['tandem_forward'] + count['tandem_reverse']
    frac = float(count['convergent'] / n) if n else np.nan
    pooled = np.r_[lo, ro]
    chance = np.array([((d[:len(lo)] == '+') & (d[len(lo):] == '-')).mean()
                       for d in (rng.permutation(pooled) for _ in range(random_draws))]) if n else np.array([])
    p_floor = float(EXPECTED['convergent'] ** n) if n else np.nan
    not_evaluable = '' if n else f'1 oriented loop needed for motif orientation shares, none given (n_peak_eligible={n_peak_eligible})'
    row = dict(label, peaks_condition=condition, peak_rule=peak_rule, distance_class=distance_class,
               n_peaks=n_peaks, n_loops=len(cls), n_peak_eligible=n_peak_eligible,
               n_anchor_with_motif=int(np.isin(left, ['+', '-', 'both', 'several']).sum()
                                       + np.isin(right, ['+', '-', 'both', 'several']).sum()),
               n_oriented=n, **{f'n_{c}': v for c, v in count.items()}, n_tandem=n_tandem,
               frac_convergent=frac, frac_tandem=float(n_tandem / n) if n else np.nan,
               frac_divergent=float(count['divergent'] / n) if n else np.nan,
               **{f'expected_{c}': v for c, v in EXPECTED.items()},
               p_convergent_binomial=float(binomtest(count['convergent'], n, EXPECTED['convergent'],
                                                     alternative='greater').pvalue) if n else np.nan,
               p_floor=p_floor, not_evaluable=not_evaluable,
               n_draws=len(chance),
               random_mean=float(chance.mean()) if len(chance) else np.nan,
               random_high=float(np.quantile(chance, 0.975)) if len(chance) else np.nan,
               random_p_floor=1 / (1 + len(chance)) if len(chance) else np.nan,
               p_above_random=float((1 + (chance >= frac).sum()) / (1 + len(chance))) if len(chance) else np.nan)
    row['reading'] = ('not_evaluable' if not n else 'convergent_beyond_random'
                      if frac > row['random_high'] else 'within_random')
    return row, n


def _evaluate_rule(inputs_loops, peaks_of, sites, params, peak_rule):
    rng = np.random.default_rng(params['random_seed'])
    classes = parse_distance_classes(params.get('distance_classes') or [], params.get('distance_class_tolerance_bp', 50000))
    per_loop, summary = [], []
    positions_seen, labels, made_by = {}, [], []
    class_rows = []  # (parent_index, distance_class, summary_row)

    for obj in inputs_loops:
        loops = read_table(obj.path)[0]
        loops = loops.loc[loops.chrom1.eq(loops.chrom2)].reset_index(drop=True)
        label = dict(positions=kind(obj), loop_set=obj.facts.get('sample') or 'fixed',
                     sample=obj.facts.get('sample') or '',
                     condition=obj.facts.get('condition') or '')
        if params['peaks_from'] == 'union':
            condition = 'union'
        else:
            own = params['peaks_from'] == 'own' and label['condition']
            condition = label['condition'] if own else params['reference_condition']
        group = (*label.values(), condition)
        coordinates = frozenset(Counter(tuple(sorted((row[:3], row[3:])))
                                        for row in loops[LOOP_COORDS].itertuples(index=False, name=None)).items())
        key = (group, coordinates)
        if key in positions_seen:
            # Reserve this input's random draws so later sets retain their seeded baselines.
            n = positions_seen[key]
            if n:
                for _ in range(params['random_draws']):
                    rng.permutation(2 * n)
            continue
        parent_index = len(labels)
        labels.append(group)
        made_by.append((detector_of(obj.facts), len(loops)))
        positions_seen[key] = 0
        peaks, sites_of_peak, _ = peaks_of(condition)
        side, eligible = {}, {}
        for s in ('1', '2'):
            anchors = loops[[f'chrom{s}', f'start{s}', f'end{s}']].set_axis(COORDS, axis=1)
            pad = (anchors.end - anchors.start) * params['flank_bins']
            anchors = anchors.assign(start=(anchors.start - pad).clip(lower=0), end=anchors.end + pad)
            side[s], eligible[s] = anchor_orientation(anchors, peaks, sites_of_peak, params['rule'], sites, peak_rule)
        swap = loops.start1.to_numpy() > loops.start2.to_numpy()
        left, right = np.where(swap, side['2'], side['1']), np.where(swap, side['1'], side['2'])
        left_ok, right_ok = np.where(swap, eligible['2'], eligible['1']), np.where(swap, eligible['1'], eligible['2'])
        cls = np.array([CLASSES.get((a, b), 'not_oriented') for a, b in zip(left, right)], dtype=object)
        if classes:
            dclasses = assign_distance_classes(loops, classes)[0].astype(str)
        elif 'distance_class' in loops:
            dclasses = loops['distance_class'].astype(str).to_numpy()
        else:
            dclasses = None
        extra_cols = {'distance_class': dclasses} if dclasses is not None else {}
        per_loop.append(loops[LOOP_COORDS].assign(
            **label, peaks_condition=condition, peak_rule=peak_rule, left_peaks=left_ok, right_peaks=right_ok,
            left_orientation=left, right_orientation=right, motif_class=cls, **extra_cols))
        if not params.get('summarize', True):
            continue
        row, n = _summarize_one(label, condition, peak_rule, '', len(peaks), left, right, left_ok, right_ok, cls,
                                rng, params['random_draws'])
        positions_seen[key] = n
        summary.append(row)
        # When the loop set carries declared distance classes (fixed_loops distance_classes), also summarize each class.
        if dclasses is not None:
            for dcls in dict.fromkeys(c for c in dclasses if c):
                mask = dclasses == dcls
                crow, _ = _summarize_one(label, condition, peak_rule, dcls, len(peaks),
                                         left[mask], right[mask], left_ok[mask], right_ok[mask], cls[mask],
                                         rng, params['random_draws'])
                class_rows.append((parent_index, dcls, crow))

    # Distinct position sets with the same sample and peak selection need distinct labels: named by the caller that made
    # them and their size ("Control (HiCCUPS, 26236 loops)"); the ordinal only tells apart sets that agree in both
    totals = Counter(labels)
    names = {index: f'{group[1]} ({made_by[index][0]}, {made_by[index][1]} loops)'
             for index, group in enumerate(labels) if totals[group] > 1}
    same, numbered = Counter(names.values()), Counter()
    resolved_names = {index: labels[index][1] for index in range(len(labels))}
    for index, name in names.items():
        if same[name] > 1:
            numbered[name] += 1
            name = f'{name[:-1]}, position set {numbered[name]})'
        resolved_names[index] = name
        per_loop[index]['loop_set'] = name
        if summary:
            summary[index]['loop_set'] = name
    for parent_index, dcls, crow in class_rows:
        crow['loop_set'] = f'{resolved_names[parent_index]} [{dcls}]'
        summary.append(crow)
    return per_loop, summary


def run(ctx, inputs, params):
    raw_rules = params.get('peak_rules') or [params['peak_rule']]
    peak_rules = list(dict.fromkeys(raw_rules))
    unknown = [r for r in peak_rules if r not in VALID_PEAK_RULES]
    if unknown:
        raise ValueError(f'loop_anchor_motifs: unknown peak_rule(s) {unknown}; choose from {VALID_PEAK_RULES}')
    if params['peaks_from'] not in ('reference', 'own', 'union'):
        raise ValueError(f"loop_anchor_motifs: unknown peaks_from {params['peaks_from']!r}")

    combined = pd.concat([read_table(o.path)[0] for o in inputs['peaks']], ignore_index=True)
    if 'definition' not in combined:
        combined['definition'] = 'peaks'
    motif = inputs['motifs'][0]
    sites = read_table(motif.path)[0][COORDS].reset_index(drop=True)
    notes = read_table(Path(motif.path).with_name('annotations.parquet'))[0]
    sites['strand'] = notes[column_of(notes.columns, params['strand_column'])].to_numpy()
    sites['score'] = notes[column_of(notes.columns, params['score_column'])].to_numpy(float)
    by_condition = {}

    def peaks_of(condition):
        """The peaks of one condition (or the cross-condition union), with the motif sites in each peak."""
        if condition not in by_condition:
            if condition == 'union':
                peaks = union_peaks(combined)
            else:
                peaks = combined.loc[combined.condition.eq(condition), COORDS + ['definition']]
                peaks = peaks.drop_duplicates().reset_index(drop=True)
            inside = (bioframe.overlap(peaks, sites, how='inner', return_index=True, return_input=False)
                      if len(peaks) and len(sites) else pd.DataFrame(columns=['index', 'index_']))
            sites_of_peak = {}
            for p, m in zip(inside['index'], inside['index_']):
                sites_of_peak.setdefault(p, set()).add(m)
            by_condition[condition] = peaks, sites_of_peak, int(inside['index_'].nunique()) if len(inside) else 0
        return by_condition[condition]

    primary_rule = peak_rules[0]
    per_loop, summary = _evaluate_rule(inputs['loops'], peaks_of, sites, params, primary_rule)
    companion_summary = []
    for extra_rule in peak_rules[1:]:
        _, extra_rows = _evaluate_rule(inputs['loops'], peaks_of, sites, params, extra_rule)
        companion_summary.extend(extra_rows)

    seed = params['depth_seed']
    where = ('result/loop_anchor_motifs/' + (f'depth_seed{seed}/' if seed is not None else '')
             + ('site_pairs/' if any(kind(o) == 'site_pairs' for o in inputs['loops']) else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    ident = identity({'depth_seed': seed})
    facts = dict(motifs=motif.object_id, rule=params['rule'], peak_rule=primary_rule, peak_rules=peak_rules,
                 peaks_from=params['peaks_from'],
                 peaks_condition='union' if params['peaks_from'] == 'union' else params['reference_condition'],
                 flank_bins=params['flank_bins'], random_draws=params['random_draws'],
                 n_motif_sites_in_peaks={c: v[2] for c, v in by_condition.items()},
                 n_peaks={c: len(v[0]) for c, v in by_condition.items()},
                 definitions={c: sorted(set(v[0].definition)) for c, v in by_condition.items()})
    has_by_rule = len(peak_rules) > 1
    by_rule_frame = with_identity(pd.DataFrame(companion_summary), ident) if has_by_rule else pd.DataFrame()
    (ctx.staging / where / 'by_rule').mkdir(parents=True, exist_ok=True)
    files = {'loops': write_table(ctx, where + 'loops.parquet', with_identity(pd.concat(per_loop, ignore_index=True), ident),
                                  facts, tsv=True),
             'summary': write_table(ctx, where + 'summary.parquet', with_identity(pd.DataFrame(summary), ident), facts,
                                    tsv=True),
             # With one rule the beside table is empty and has no TSV: nothing is delivered for it.
             'summary_by_rule': write_table(ctx, where + 'by_rule/summary.parquet', by_rule_frame, facts, tsv=has_by_rule)}
    return outputs(files, facts={name: facts for name in files}, stats={'n_sets': len(per_loop), 'peak_rules': peak_rules})
