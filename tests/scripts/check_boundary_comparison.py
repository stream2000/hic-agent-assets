"""boundary_comparison binds its member measures without changing their numbers, and gives these records (the core
tests the page they make): the consensus counts with the reference on side A (a row with the condition there is an
error), at equal depth when its columns exist, the split of the specific boundaries right after their count with its
same-type floor; each reading's conclusion (which condition has more specific boundaries where the chromosome-block
interval leaves out one half; which class is largest where the block interval of its gap leaves out 0; up or down only
where compare's primary row sets the effect apart, for the count only where that depth's three cutoffs agree); the
TADCompare side from the Strength Change rows of the single map pairs (registered pairs of two or more donors all on
one side, or every pair across beyond the pairs within), and the calibration state (still to run, uncalibrated, or the
gate); the readings of one thing declared as forks, which the page opens only where their conclusions differ; the
lost-or-recovered section; a row for a branch not run; the baseline's maps passed to the per-boundary split only; with X read, the counts (both callers), classes and the count at the shared cutoff per chromosome part with each map's X dosage (empty, with the reason, for a map that lacks X). Every
column the query reads of a step's values is declared in that measure's summary (the core gives no other). The measures
are stubbed with fixed tables: they have their own checks and goldens."""
import csv
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from hicrun import catalog
from hicrun import page as hicpage

from _fixture import query_result

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
os.environ['HICRUN_ASSETS'] = str(here.parents[1])      # the fake results read their records from this asset set
spec = importlib.util.spec_from_file_location('bc', here.parents[1] / 'queries' / 'boundary_comparison.py')
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)

REF, COND, BASE = 'ctrl', 'treat', 'base'
TWO_DONORS = [('c1', REF, 'u1', ''), ('c2', REF, 'u2', ''), ('t1', COND, 'u1', 'c1'), ('t2', COND, 'u2', 'c2'),
              ('b1', BASE, 'u1', '')]
SAMPLES = list(TWO_DONORS)
EQ = bc.EQUAL


class MeasureError(ValueError):
    pass


class Sample:
    def __init__(self, name, condition, unit, pair):
        self.name, self.condition, self.unit, self.pair_with = name, condition, unit, pair or None

    def resolutions(self):
        return [25000, 50000, 100000]

    def has_layer(self, r):
        return r in self.resolutions()


class Dataset:
    name = 'toy'
    conditions = [REF, COND, BASE]

    def samples(self, condition=None):
        conds = condition if isinstance(condition, list) else [condition]
        return [Sample(*s) for s in SAMPLES if condition is None or s[1] in conds]

    def check_conditions(self, who, **given):          # as hicrun.data.Dataset.check_conditions
        bad = [f'{k}={v!r}' for k, vs in given.items() for v in ([] if vs is None else [vs] if isinstance(vs, str) else vs)
               if v not in self.conditions]
        if bad:
            raise MeasureError(f'{who}: {", ".join(bad)} is not a condition of {self.name}')


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    return path


READ = {}          # step -> the columns the query read of its values rows


class Row(dict):
    """A values row that records every column the query reads of it."""
    def __init__(self, step, row):
        super().__init__(row)
        self.step = step

    def _seen(self, k):
        READ.setdefault(self.step, set()).add(k)

    def get(self, k, default=None):
        self._seen(k)
        return super().get(k, default)

    def __getitem__(self, k):
        self._seen(k)
        return super().__getitem__(k)

    def __contains__(self, k):
        self._seen(k)
        return super().__contains__(k)


class Job:
    def __init__(self, label, tables, notes=()):
        self.label, self.tables, self.notes, self.facts = label, tables, list(notes), {}


class Result:
    def __init__(self, name, values, jobs, equal=None, card_lines=()):
        self.name, self._values, self.jobs = name, values, jobs
        self.errors, self.notes, self.params, self.record = [], [], {}, {'title': name}
        self.folder = root / name
        self.equal_depth = [equal] if equal is not None else []
        self.depth_line = self.weights_line = ''          # as MeasureResult: the depth and weights facts of the call
        self.card_lines = list(card_lines)

    def values(self):
        return [Row(self.name, r) for r in self._values]

    def tables(self, name='track'):
        return {k: j.tables[name] for k, j in self.jobs.items() if j.tables.get(name)}


TRACK = write(root / 'track.tsv', [{'chrom': c, 'start': 0} for c in ('chr10', 'chr2', 'chr1', 'chrX')])
# with MODE['parts']: tracks with chromosome ends (100 Mb each) and their parts (the autosomes, chrX), each map's chrX
# dosage, and the consensus and TADCompare counts per part; on the autosomes the condition has more specific
# boundaries, the other way from all chromosomes read (CONS: 20 against 12)
TRACK_END = write(root / 'track_end.tsv', [{'chrom': c, 'start': 0, 'end': 100_000_000}
                                           for c in ('chr10', 'chr2', 'chr1', 'chrX')])
PARTS_TRACK = write(root / 'parts_track.tsv', [{'part': 'autosomes', 'chroms': 'chr1, chr2, chr10', 'n_called': 90},
                                               {'part': 'chrX', 'chroms': 'chrX', 'n_called': 10}])
DOSAGE = {'c': 0.5, 't': 0.9, 'b': 0.5}
NO_X = set()      # with MODE['parts']: the maps whose track (and depth line) hold no chrX
TRACK_NO_X = write(root / 'track_no_x.tsv', [{'chrom': c, 'start': 0, 'end': 100_000_000} for c in ('chr10', 'chr2', 'chr1')])
PARTS_CONS = write(root / 'parts_cons.tsv', [
    dict(caller='insulation', condition_a=REF, condition_b=COND, part='autosomes', chroms='chr1, chr2, chr10', n_A=75,
         n_B=74, matched_A_in_B=65, share_A_in_B=0.867, matched_B_in_A=60, share_B_in_A=0.811, only_A=6, only_B=10,
         only_A_minus_only_B=-4),
    dict(caller='insulation', condition_a=REF, condition_b=COND, part='chrX', chroms='chrX', n_A=10, n_B=6,
         matched_A_in_B=2, share_A_in_B=0.2, matched_B_in_A=2, share_B_in_A=0.333, only_A=8, only_B=4,
         only_A_minus_only_B=4),
    dict(caller='dihmm_domains', condition_a=REF, condition_b=COND, part='autosomes', chroms='chr1, chr2, chr10', n_A=60,
         n_B=58, matched_A_in_B=50, share_A_in_B=0.833, matched_B_in_A=49, share_B_in_A=0.845, only_A=10, only_B=9,
         only_A_minus_only_B=1),
    dict(caller='dihmm_domains', condition_a=REF, condition_b=COND, part='chrX', chroms='chrX', n_A=7, n_B=3,
         matched_A_in_B=2, share_A_in_B=0.286, matched_B_in_A=2, share_B_in_A=0.667, only_A=5, only_B=1,
         only_A_minus_only_B=4)])
# boundary_count_change parts.tsv per map (shared cutoff): the reference's maps 90 + 10, the condition's 85 + 5 at
# equal depth (chrX half of the difference), 100 + 12 against 96 + 8 at full depth
COUNT_PARTS = {(depth, side): write(root / 'count_parts' / f'{depth}-{side}.tsv', [
    {'part': 'autosomes', 'chroms': 'chr1, chr2, chr10', 'n_boundaries_shared_cutoff': a, 'n_minima_evaluable': 400},
    {'part': 'chrX', 'chroms': 'chrX', 'n_boundaries_shared_cutoff': x, 'n_minima_evaluable': 40}])
    for (depth, side), (a, x) in {('equal', 'ref'): (90, 10), ('equal', 'cond'): (85, 5),
                                  ('full', 'ref'): (100, 12), ('full', 'cond'): (96, 8)}.items()}
# domain_strength: fixed reference domains (c1/c2 higher than t1/t2 on inside_over_between and domain_score;
# per-distance bands all negative by default, optional flip in MODE['band_flip'])
DS_IO = {'c1': 1.66, 'c2': 1.68, 't1': 1.63, 't2': 1.63}
DS_SCORE = {'c1': 0.52, 'c2': 0.54, 't1': 0.51, 't2': 0.52}
DS_PARTS = {'ref': (1.67, 1.55), 'cond': (1.63, 1.45)}


def ds_by_distance(sample, cond):
    flip = MODE.get('band_flip')
    vals = {REF: (1.50, 1.70, 1.80), COND: (1.46, 1.65, 1.85 if flip else 1.74)}[cond]
    if MODE.get('missing_band') and sample == 't2':
        vals = (*vals[:2], '')
    weights = MODE.get('band_weights', (0.30, 0.50, 0.20))
    return write(root / 'ds_dist' / f'{"flip-" if flip else ""}{sample}.tsv', [
        {'band': b, 'inside_over_between': v, 'weight_share': w}
        for b, v, w in zip(('0-200kb', '200-500kb', '500kb-1Mb'), vals, weights)] + [
        {'band': 'all', 'inside_over_between': DS_IO[sample], 'weight_share': 1.0}])


def ds_parts(side):
    a, x = DS_PARTS[side]
    return write(root / 'ds_parts' / f'{side}.tsv', [
        {'part': 'autosomes', 'chroms': 'chr1, chr2, chr10', 'inside_over_between': a, 'n_domains': 1800},
        {'part': 'chrX', 'chroms': 'chrX', 'inside_over_between': x, 'n_domains': 200}])


def dihmm_domains_table(sample, cond, depth):
    size = {('full', REF): 800_000, ('full', COND): 820_000, ('equal', REF): 810_000, ('equal', COND): 840_000}[(depth, cond)]
    return write(root / 'dihmm_dom' / depth / f'{sample}.tsv', [
        {'chrom': 'chr1', 'start': 0, 'end': size}, {'chrom': 'chr1', 'start': size, 'end': 2 * size}])


def tad_parts(depth):
    nd = {'full': 0.72, 'equal': 0.71}[depth]
    return write(root / 'tad' / depth / 'parts.tsv', [
        {'part': part, 'chroms': chroms, 'Type': t, 'Count': c, 'share': c / n, 'n_boundaries': n,
         'n_stronger_in_matrix1': 0, 'n_stronger_in_matrix2': 0}
        for part, chroms, n, k in (('autosomes', 'chr1, chr2, chr10', 90, nd), ('chrX', 'chrX', 10, 0.4))
        for t, c in (('Non-Differential', round(k * n)), ('Shifted', n - round(k * n)))])
# the consensus, the reference on side A; numbers at equal depth (the main reading) and at full depth
CONS = [dict(caller='insulation', condition_a=REF, condition_b=COND, n_A=100, n_B=90, matched_A_in_B=70,
             share_A_in_B=0.70, matched_B_in_A=72, share_B_in_A=0.8, only_A=25, only_B=15, only_A_share=0.625,
             only_A_share_block_low=0.55, only_A_share_block_high=0.7, only_A_share_blocks=20,
             n_A_equal_depth=85, n_B_equal_depth=80, matched_A_in_B_equal_depth=60, matched_B_in_A_equal_depth=62,
             not_evaluable_A_in_B_equal_depth=5, only_A_equal_depth=20, only_B_equal_depth=12,
             share_A_in_B_equal_depth=0.706, share_B_in_A_equal_depth=0.775,
             only_A_lost_in_B_equal_depth=10, only_A_weakened_in_B_equal_depth=6, only_A_kept_in_B_equal_depth=3,
             only_A_unreadable_in_B_equal_depth=1, only_B_lost_in_A_equal_depth=3, only_B_weakened_in_A_equal_depth=4,
             only_B_kept_in_A_equal_depth=5, only_B_unreadable_in_A_equal_depth=0,
             same_A_lost_share_equal_depth=0.03, same_A_lost_share_low_equal_depth=0.025,
             same_A_lost_share_high_equal_depth=0.035, same_B_lost_share_equal_depth=0.06,
             same_B_lost_share_low_equal_depth=0.05, same_B_lost_share_high_equal_depth=0.07,
             matched_A_lost_in_B_share_equal_depth=0.08, matched_B_lost_in_A_share_equal_depth=0.05,
             only_A_lost_in_B_held_out_equal_depth=0.4, only_A_lost_share_equal_depth=0.769,
             only_A_lost_share_block_low_equal_depth=0.7, only_A_lost_share_block_high_equal_depth=0.85,
             only_A_lost_share_blocks_equal_depth=20,
             matched_A_minus_only_A_block_low_equal_depth=30, matched_A_minus_only_A_block_high_equal_depth=50,
             evaluable_A_in_B_equal_depth=80, share_A_lacking_consensus_in_B_equal_depth=0.25,
             share_A_lacking_any_call_in_B_equal_depth=0.1, share_A_lacking_in_B_per_replicate_equal_depth=0.12,
             only_A_share_equal_depth=0.625, only_A_share_block_low_equal_depth=0.55,
             only_A_share_block_high_equal_depth=0.7, only_A_share_blocks_equal_depth=20,
             replicate_miss_A_own_equal_depth=0.08, replicate_miss_B_own_equal_depth=0.11,
             replicate_miss_A_in_B_equal_depth=0.2, replicate_miss_B_in_A_equal_depth=0.25),
        # DI-HMM: the condition's specific boundaries lead by 10, a gap whose block interval holds 0
        dict(caller='dihmm_domains', condition_a=REF, condition_b=COND, n_A=70, n_B=60, matched_A_in_B=20,
             share_A_in_B=0.29, share_B_in_A=0.33, only_A=45, only_B=35, n_A_equal_depth=60, n_B_equal_depth=55,
             matched_A_in_B_equal_depth=19, matched_B_in_A_equal_depth=18, only_A_equal_depth=30, only_B_equal_depth=40,
             only_A_share_equal_depth=0.429, only_A_share_block_low_equal_depth=0.38,
             only_A_share_block_high_equal_depth=0.47, only_A_share_blocks_equal_depth=20,
             only_A_minus_only_B_block_low_equal_depth=-18, only_A_minus_only_B_block_high_equal_depth=3,
             replicate_miss_A_own_equal_depth=0.35, replicate_miss_B_own_equal_depth=0.42)]
CLS = ('Non-Differential', 'Shifted', 'Merge', 'Split', 'Complex', 'Strength Change')
# TADCompare classes per call label: the Strength Change row's two counts (stronger in matrix 1, in matrix 2) and the
# non-differential share. Merge and Split lean one side by definition (all matrix 2, all matrix 1) and are not read.
POOLED = f'{COND}-vs-{REF}'
SC = {POOLED: (1, 3), 't1-vs-c1': (3, 1), 't2-vs-c2': (7, 3), 'c2-vs-c1': (11, 9), 't2-vs-t1': (9, 11)}
ND = {POOLED: 0.7, 't1-vs-c1': 0.75, 't2-vs-c2': 0.75, 'c2-vs-c1': 0.7, 't2-vs-t1': 0.72}
SC0 = dict(SC)


def tad_table(label, depth):
    m1, m2 = SC.get(label, (5, 5))
    nd = ND.get(label, 0.7)
    rows = {'Non-Differential': (nd * 100, 0, 0), 'Shifted': (5, 3, 2), 'Merge': (10, 0, 10), 'Split': (2, 2, 0),
            'Complex': (1, 1, 0), 'Strength Change': (m1 + m2, m1, m2)}
    return write(root / 'tad' / depth / f'{label}.tsv', [
        {'Type': t, 'Count': rows[t][0], 'share': rows[t][0] / 100, 'n_boundaries': 100,
         'n_stronger_in_matrix1': rows[t][1], 'n_stronger_in_matrix2': rows[t][2]} for t in CLS])


PB = [dict(condition=COND, reference=REF, design='paired', n_boundaries=500, n_with_p=500, n_q_at_or_below_alpha=40,
           p_floor=0.5, median_effect=-0.05, n_effect_positive=100, n_effect_negative=400)]
FLOOR_ON = {'on': 'held_out'}


def recovery():
    base = dict(condition=COND, against=REF, baseline='', rule='ratio', n_positions=480.4,
                reference_floor_on=FLOOR_ON['on'])
    return write(root / 'recovery.tsv', [
        dict(base, role='main', share_not_recovered=0.35, share_not_recovered_block_low=0.3,
             share_not_recovered_block_high=0.4, share_partly_recovered=0.22, share_recovered=0.43,
             share_not_recovered_reference_replicate=0.05),
        dict(base, role='flank', share_not_recovered=0.15, share_not_recovered_block_low=0.12,
             share_not_recovered_block_high=0.18, share_partly_recovered=0.25, share_recovered=0.6,
             share_not_recovered_reference_replicate=0.02),
        dict(base, role='beside', share_not_recovered=0.5, share_not_recovered_block_low='',
             share_not_recovered_block_high='', share_partly_recovered=0.2, share_recovered=0.3,
             share_not_recovered_reference_replicate='')])


# the count at half, the given and double the shared cutoff, per condition at each depth (a map adds OFF): fewer in
# treat at all three at both depths
BYCUT = {'full': {REF: (700, 500, 300), COND: (650, 450, 280)}, 'equal': {REF: (680, 480, 290), COND: (630, 430, 270)}}
BYCUT0 = {k: dict(v) for k, v in BYCUT.items()}
OFF = {'c1': 0, 'c2': 20, 't1': 0, 't2': 20}
MINIMA = {REF: (900, 850), COND: (880, 830)}
TARGET = 'Equal depth (depth_draws=1; asked by the caller): every map drawn per chromosome (cis) to the lowest cis ' \
         'contacts among the 4 compared maps (12,345,678 cis contacts on 19 chromosomes; trans dropped), rebalanced.'
MODE = {'test': 'primary', 'cons_a': None}
called, kws, partial = [], {}, {}
CUR = {'folder': root / 'q'}


def by_cutoff(sample, cond, depth):
    return write(root / 'by_cutoff' / depth / f'{sample}.tsv', [
        {'shared_cutoff': c, 'n_boundaries_shared_cutoff': n + OFF[sample], 'n_minima_evaluable': 900}
        for c, n in zip((0.1, 0.2, 0.4), BYCUT[depth][cond])])


OWN = {}          # sample -> held_out_n_selected_on_read the depth step gives (0: read at the other maps' calls)


def measure(name, ds, **kw):
    called.append(name)
    kws[name] = kw
    report = CUR['folder'] / 'REPORT.md'
    if name == 'boundary_consensus_retention' and report.exists():
        partial['report'] = report.read_text()          # what a call stopped before the consensus leaves
    per = {s[0]: {'sample': s[0], 'condition': s[1]} for s in SAMPLES if s[1] != BASE}
    if name == 'insulation_track':
        names = [s.name for s in kw['samples']]
        tables = lambda s: ({'track': TRACK_NO_X if s in NO_X else TRACK_END, 'parts': PARTS_TRACK} if MODE.get('parts')
                            else {'track': TRACK})
        res = Result(name, [{'sample': s, 'condition': next(x[1] for x in SAMPLES if x[0] == s), 'window_bp': 500000,
                             'cutoff': 0.2} for s in names], {s: Job(s, tables(s)) for s in names})
        if MODE.get('parts'):           # the depth line: chrX's cis contacts per Mb over that on the autosomes (DOSAGE)
            res.depth = {s: {'chroms_table': write(root / 'chroms' / f'{s}.tsv', [
                {'chrom': c, 'cis_contacts': 1e6 * (DOSAGE[s[0]] if c == 'chrX' else 1)}
                for c in ('chr1', 'chr2', 'chr10') + (() if s in NO_X else ('chrX',))])} for s in names}
        return res
    if name == 'dihmm_domains':
        c = lambda k: per[k]['condition']
        nd = {REF: (1960, 1950), COND: (1840, 1830)}
        rows = [{**per[k], 'n_gap_boundaries': 50, 'n_domains': nd[c(k)][0] + OFF[k],
                 'n_domains_equal_depth': nd[c(k)][1] + OFF[k]} for k in per]
        eq = Result(name, [], {k: Job(k, {'domains': dihmm_domains_table(k, c(k), 'equal')}) for k in per})
        return Result(name, rows, {k: Job(k, {'domains': dihmm_domains_table(k, c(k), 'full')}) for k in per}, equal=eq)
    if name == 'boundary_consensus_retention':
        write(root / 'by_radius.tsv', [{'caller': 'insulation', 'condition_a': REF, 'condition_b': COND,
                                        'tolerance_bins': t, 'only_A_minus_only_B': d} for t, d in ((1, -3), (2, 5))])
        a = MODE['cons_a'] or kw['reference_condition']
        b = COND if a == REF else REF
        rows = [dict(r, condition_a=a, condition_b=b) for r in CONS
                if 'calls' in kw or r['caller'] == 'insulation']          # DI-HMM rows need its calls
        tables = {'by_radius': root / 'by_radius.tsv', **({'parts': PARTS_CONS} if MODE.get('parts') else {})}
        return Result(name, rows, {'group': Job('group', tables)})
    if name == 'reference_boundaries':
        return Result(name, [], {'reference': Job('reference', {})})
    if name == 'boundary_insulation_change':
        v = {'c1': 1.0, 'c2': 1.1, 't1': 0.9, 't2': 0.95}
        own = {k: OWN.get(k, 0) for k in per}           # held-out positions selected on the map read
        return Result(name, [{**per[k], 'median_depth': v[k], 'held_out_median_depth': v[k] - 0.1, 'n_positions': 400,
                              'held_out_n_selected_on_read': own[k]} for k in per],
                      {'group': Job('group', {'recovery': recovery()})})
    if name == 'boundary_per_boundary_change':
        return Result(name, PB, {'group': Job('group', {'boundaries': root / 'pb.tsv'})})
    if name == 'domain_strength':
        c = lambda k: per[k]['condition']
        empty = MODE.get('ds_empty')
        rows = [{**per[k],
                 'inside_over_between': '' if empty else DS_IO[k],
                 'inside_over_between_why_empty': 'no region holds a domain' if empty else '',
                 'domain_score': (0.55 if c(k) == COND else 0.50) if MODE.get('ds_score_flip') else DS_SCORE[k],
                 'n_domains': 2000,
                 'n_selected_on_read': 2000 if c(k) == REF else 0} for k in per]
        def ds_tables(k):
            t = {'by_distance': ds_by_distance(k, c(k))}
            if MODE.get('parts'):
                if k in NO_X:
                    t['by_chrom'] = write(root / 'ds_no_x' / f'{k}-by_chrom.tsv',
                                          [{'chrom': ch, 'inside_over_between': DS_IO[k]} for ch in ('chr1', 'chr2', 'chr10')])
                else:
                    t['parts'] = ds_parts('ref' if c(k) == REF else 'cond')
            return t
        return Result(name, rows, {k: Job(k, ds_tables(k)) for k in per})
    if name == 'insulation_variance':
        return Result(name, [{**per[k], 'residual_iqr': 0.2, 'residual_iqr_equal_depth': 0.18, 'iqr': 0.3,
                              'variance': 0.05} for k in per], {})
    if name == 'boundary_count_change':
        c = lambda k: per[k]['condition']
        rows = [{**per[k], 'n_boundaries': 1000, 'n_boundaries_shared_cutoff': BYCUT['full'][c(k)][1] + OFF[k],
                 'n_boundaries_shared_cutoff_equal_depth': BYCUT['equal'][c(k)][1] + OFF[k],
                 'n_domains': BYCUT['full'][c(k)][1] - 20 + OFF[k],
                 'n_domains_equal_depth': BYCUT['equal'][c(k)][1] - 20 + OFF[k],
                 'median_domain_kb': 900 if c(k) == REF else 950,
                 'median_domain_kb_equal_depth': 920 if c(k) == REF else 980,
                 'mean_domain_kb': 1050 if c(k) == REF else 1100,
                 'mean_domain_kb_equal_depth': 1070 if c(k) == REF else 1120,
                 'n_minima_evaluable': MINIMA[c(k)][0], 'n_minima_evaluable_equal_depth': MINIMA[c(k)][1],
                 'evaluable_mb': 2000, 'window_bp': 500000} for k in per]
        # a map with no chrX (NO_X) has one part: no parts.tsv, its whole count (60) in counts.tsv
        no_x = lambda k: {'counts': write(root / 'count_no_x' / f'{k}-counts.tsv', [{'n_boundaries_shared_cutoff': 60}]),
                          'by_chrom': write(root / 'count_no_x' / f'{k}-by_chrom.tsv',
                                            [{'chrom': ch, 'n_boundaries': 20} for ch in ('chr1', 'chr2', 'chr10')])}
        parts = lambda k, depth: ({} if not MODE.get('parts') else no_x(k) if k in NO_X else
                                  {'parts': COUNT_PARTS[(depth, 'ref' if c(k) == REF else 'cond')]})
        eq = Result(name, [], {k: Job(k, {'by_cutoff': by_cutoff(k, c(k), 'equal'), **parts(k, 'equal')}) for k in per})
        return Result(name, rows, {k: Job(k, {'by_cutoff': by_cutoff(k, c(k), 'full'), **parts(k, 'full')}) for k in per},
                      equal=eq,
                      card_lines=['', '', '', TARGET, '', ''])
    if name == 'tadcompare_boundary_classes':
        label = kw.get('label')
        parts = lambda depth: {'parts': tad_parts(depth)} if MODE.get('parts') else {}
        eq = Result(name, [], {'x': Job('x', {'counts': tad_table(label, 'equal'), **parts('equal')})})
        return Result(name, [], {label: Job(label, {'counts': tad_table(label, 'full'), **parts('full')})}, equal=eq)
    raise AssertionError(name)


class Compared:
    def __init__(self, metric, values):
        self.folder = root / 'compare' / metric
        mean = lambda side: sum(v for k, v in values.items() if k[0] == side) / sum(k[0] == side for k in values)
        e = mean('t') - mean('c')                       # (t1 - c1 + t2 - c2) / 2 with both pairs
        # one metric gets the other sign, so the fixed-position warning must fire
        if metric == 'inside_over_between' and MODE.get('adjusted'):
            e = 0.02  # a supplied compare effect with a different sign from the unadjusted map difference
        if metric == 'median_depth':
            e = -e
        p = 0.03 if metric.startswith('n_boundaries') else 0.5
        if MODE['test'] == 'confounded':
            # four units a side, batch and condition fully apart: compare gives a descriptive row only, its p not a test
            self.rows = [{'contrast': f'{COND} vs {REF}', 'primary': 'False', 'test': 'rank_sum', 'design': 'descriptive',
                          'n_reference': 4, 'n_condition': 4, 'effect': e, 'p': 0.029, 'p_floor': 0.029}]
            return
        self.rows = [{'contrast': f'{COND} vs {REF}', 'primary': 'True', 'test': 'sign_flip_pairs', 'n_reference': 2,
                      'n_condition': 2, 'effect': e, 'p': p, 'p_floor': 0.5}]


def compare(values, ds, value=None, **kw):
    return Compared(value, values)


hic = SimpleNamespace(measure=measure, compare=compare, MeasureError=MeasureError, QueryResult=query_result)
params = {'reference': REF, 'condition': COND, 'others': [], 'samples': 'all', 'resolution': 'auto',
          'window': 500000, 'chroms': 'autosomes', 'callers': 'insulation+dihmm', 'tadcompare': 'pooled',
          'equal_depth': 'auto', 'strata': 'auto', 'split_at': '1/3,2/3', 'baseline': None}
folder = root / 'q'
folder.mkdir()
out = bc.run(hic, Dataset(), params, folder)
R, F, G = out.declared['readings'], out.declared['forks'], out.declared['gates']
by_key = {r['key']: r for r in R}
by_label = {r['label']: r for r in R}
said = {r['key']: r['conclusion'] for r in R if r['conclusion']}
fork_by = {f['by']: f for f in F}
opened = {f['by'] for f in F if hicpage.opens(f, by_key)}
nums = lambda text, *xs: all(x in text for x in xs)

# every column read of a step's values rows is in that measure's summary (or its equal-depth twin, or the registry's)
REGISTRY = {'sample', 'condition', 'unit', 'cohort', 'batch', 'series', 'replicate', 'paired_control', 'study_sample',
            'cis_contacts'}
for step, cols in READ.items():
    declared = (catalog.get(step)[1].get('summary') or {}).get('columns') or []
    extra = cols - set(declared) - {c + EQ for c in declared} - REGISTRY
    assert not extra, (step, sorted(extra))
assert {'boundary_consensus_retention', 'boundary_count_change', 'boundary_insulation_change',
        'domain_strength', 'dihmm_domains'} <= set(READ), READ

# the layer: nearest 40 kb among 25/50/100 kb is 50 kb; the window is the tracks' own (window_bp)
assert '50 kb' in out.declared['subject'] and 'window 500000' in out.declared['subject'], out.declared['subject']
assert [s.split(' (')[0] for s in dict.fromkeys(r['section'] for r in R)] == [
    'sharing', 'change_type', 'insulation_strength', 'lost_or_recovered', 'count', 'domains'], [r['section'] for r in R]
assert len(G) == 1 and 'same-condition range' in G[0]['text'] and 'pooled+units' in G[0]['action'], G
# the per-pair TADCompare steps' 'one unit a condition' is not this query's design where its own tests read two units a
# side or more (the core leaves it on the steps' pages); with one unit a side it stays
two = [{'condition': c, 'unit': f'{c}{i}'} for c in ('ctrl', 'trt') for i in (1, 2)]
assert bc._replaces(two, 'ctrl', 'trt') == [{'kind': 'design', 'object': 'one unit a condition', 'items': ['ctrl', 'trt']}]
assert bc._replaces(two[:3], 'ctrl', 'trt') == []
assert 'replaces' in out.declared
# the chromosomes every track covers, numbered ones in number order: the reference's track order does not set them
assert kws['tadcompare_boundary_classes']['chroms'] == ['chr1', 'chr2', 'chr10', 'chrX'], kws['tadcompare_boundary_classes']

# sharing: the reference on side A; the split of the specific boundaries comes right after their count
sharing = [r['key'] for r in R if r['section'].startswith('sharing')]
assert sharing[:4] == ['sharing:insulation', 'sharing:insulation lost', 'sharing:insulation full',
                       'largest:insulation'], sharing
main = by_key['sharing:insulation']
assert main['value'].startswith('Single-replicate miss') and main['value'].index('8.0%') < main['value'].index('Consensus overlap'), main
assert nums(main['value'], f'{REF} 85', f'{COND} 80', 'shared 60', '70.6%', '77.5%', f'{REF}-only 20',
            f'{COND}-only 12'), main
# the counts per replicate across the conditions in the value's own sentence, each against the same where nothing
# changed (a replicate's miss of the other replicates' consensus of its condition)
assert nums(main['value'], f'{COND} replicates do not call 20.0% of {REF}', f'{REF} among themselves 8.0%',
            f'{REF} replicates do not call 25.0% of {COND}', f'{COND} among themselves 11.0%'), main
assert nums(main['basis'], '62.5%', '55.0%', '70.0%', f'{REF} 5') and 'among themselves' not in main['basis'], main
# DI-HMM's shared count carries the same reading where nothing changed (by its own calls) in its value, and its counts
# over the insulation ones (60/85, 55/80) beside it
dh = by_key['sharing:dihmm_domains']
assert dh['value'].index('35.0%') < dh['value'].index('no consensus floor'), dh
assert nums(dh['value'], f'{REF} among themselves 35.0%', f'{COND} among themselves 42.0%'), dh
assert nums(dh['basis'], f'{REF} 70.6%', f'{COND} 68.8%') and 'over the insulation ones' in dh['basis'], dh
assert bc._recall_floor({'miss_own_ref': None, 'miss_own_cond': None}, REF, COND) == ''      # one replicate a side
assert nums(by_key['sharing:insulation full']['value'], f'{REF} 100', f'{COND} 90', 'shared 70')
lost = by_key['sharing:insulation lost']
assert nums(lost['value'], 'at 10', 'at 6', 'at 3', '(1 not readable)', 'at 4', 'at 5'), lost
# the lost share of the readable against the floor (two maps of one condition) in the value's sentence: 10 of 19
assert nums(lost['value'], f'52.6% of the readable vs {REF} among themselves 3.0%',
            f'vs {COND} among themselves 6.0%'), lost
# beside it the floor's map-pair range, then the matched boundaries, then the held-out reading (a sensitivity)
b = lost['basis']
pos = [b.index(x) for x in ('2.5% to 3.5%', '5.0% to 7.0%', '8.0%', '40.0%')]
assert pos == sorted(pos) and '76.9%' in b, lost
# the largest class only where the block interval of its gap leaves out 0: shared (60 vs 20, blocks 30 to 50); DI-HMM's
# treat-only lead of 10 has blocks -3 to 18
assert nums(by_key['largest:insulation']['value'], 'shared 60', f'{REF}-only 20', f'{COND}-only 12')
assert nums(by_key['largest:dihmm_domains']['value'], f'{COND}-only 40', f'{REF}-only 30', 'shared 19')
assert nums(by_key['largest:dihmm_domains']['basis'], 'gap 10', '-3', '18'), by_key['largest:dihmm_domains']
assert bc._largest({'shared': 5, 'only_ref': 5, 'only_cond': 1, 'matched_A_minus_only_A': (-2, 2)}, REF, COND)[2] == ''
assert bc._largest({'shared': 5, 'only_ref': 3, 'only_cond': 1}, REF, COND)[2] == ''       # no interval: none named
# conclusions: specific more where the block interval leaves out one half; strength p 0.5 sets no direction; the
# count (p 0.03) falls at all three cutoffs at each depth
assert said == {'sharing:insulation': f'{REF}-only more', 'sharing:insulation full': f'{REF}-only more',
                'sharing:dihmm_domains': f'{COND}-only more', 'sharing:insulation lost': f'{REF}-only more',
                'largest:insulation': 'shared largest', 'count:main': 'down', 'count:full': 'down'}, said
# the reading groups the page opens: the callers differ on which condition has more; the largest class has no
# conclusion under DI-HMM, so that group stays shut
assert opened == {'which condition has more specific boundaries, by caller'}, opened
assert {'which condition has more specific boundaries, by depth', 'which condition has more specific boundaries, by what '
        'counts as specific', 'depth at fixed boundaries, by boundary set', 'boundary count, by depth',
        'which class is largest, by caller'} <= set(fork_by), F

# change classes, pooled only: uncalibrated (not run), and the pooled Strength Change share (1 of 4: Merge and Split
# not counted) sets no side
tad_rows = [r for r in R if r['section'].startswith('change_type')]
assert f'matrix 1 = {REF}' in tad_rows[0]['section']
d = by_key['change:direction']
assert nums(d['value'], '25.0%', 'of 4 ') and d['conclusion'] == '', d
assert by_label['non-differential against two maps of one condition']['value'] == 'not run'
description = by_label['non-differential against two maps of one condition']['basis']
assert f'Report the class shares as a comparison of the pooled {COND} and {REF} maps' in description, description
assert 'cannot establish a condition effect' in description

# insulation strength at fixed positions: full depth only (no draws passed); the pooled set says its other sign
held = by_key['strength:held_out_median_depth']
assert held['value'] == '-0.125', held
assert 'opposite sign' in by_key['strength:median_depth']['basis']
# beside it the whole-track spread (equal depth, full depth beside); iqr and variance stay in values.tsv only
assert {'strength:spread', 'strength:spread full'} <= set(by_key), sorted(by_key)


def positions_said(R, F, own):
    """The held-out row and both reading groups say where the positions come from by the one judgement `own`."""
    h = {r['key']: r for r in R}['strength:held_out_median_depth']
    forks = {f['by']: f for f in F}
    assert bc.POSITIONS[own].format(ref=REF) in h['basis'], (own, h)
    assert forks['depth at fixed boundaries, by boundary set']['choose_by'] == bc.HELD_BY[own].format(ref=REF), own
    assert bc.STRENGTH_BY[own].format(ref=REF) in forks[f'insulation strength, by {bc.FLIP_CHOICE}']['choose_by'], own


# two reference units, each map read at the other's calls (the depth step's count is 0): not self-selected
values_rows = list(csv.DictReader(open(folder / 'values.tsv'), delimiter='\t'))
assert bc.read_at_own_calls(values_rows, REF) is False
positions_said(R, F, False)
assert 'depth_draws' not in kws['boundary_insulation_change'] and 'depth_draws' not in kws['boundary_per_boundary_change']
assert kws['boundary_count_change']['depth_draws'] == 1 and kws['boundary_count_change']['shared_cutoff'] == 0.2

# lost or recovered: the split (main) with the reference floor, the higher flank, still called, the test per boundary
lr = [r for r in R if r['section'].startswith('lost_or_recovered')]
assert len(lr) == 4, lr
assert nums(lr[0]['value'], '35.0%', '[30.0%-40.0%]', '22.0%', '43.0%'), lr[0]
assert nums(lr[0]['value'], f'35.0% [30.0%-40.0%] vs {REF} among themselves 5.0%') and '480 positions' in lr[0]['basis'], lr[0]
assert lr[1]['value'].startswith('under 1/3 15.0%') and 'one rising flank' in lr[1]['label']
assert nums(lr[2]['value'], '25.0%', '10.0%', '12.0%', 'of 80'), lr[2]
assert lr[3]['value'] == '40 at q <= 0.05' and 'median effect -0.05' in lr[3]['basis'], lr[3]

# the count, each depth on its own: the effects at the three cutoffs, means per map as whole numbers, the evaluable
# minima, and what the maps were drawn to
cnt, full = by_key['count:main'], by_key['count:full']
assert cnt['value'] == '-50' and nums(cnt['basis'], '-50, -50, -20', 'ctrl 690, treat 640', 'ctrl 850, treat 830'), cnt
assert nums(full['basis'], '-50, -50, -20', 'ctrl 710, treat 660', 'ctrl 900, treat 880'), full
assert '.' not in full['basis'].split('mean per map')[1].split(')')[0], full
assert '12,345,678 cis contacts on 19 chromosomes' in cnt['note'] and 'own Li cutoff' in cnt['note'], cnt

assert set(called) >= {'insulation_track', 'dihmm_domains', 'boundary_consensus_retention', 'reference_boundaries',
                       'boundary_insulation_change', 'boundary_per_boundary_change', 'domain_strength',
                       'insulation_variance', 'boundary_count_change', 'tadcompare_boundary_classes'}, called
assert 'depth_draws' not in kws['domain_strength'] and kws['domain_strength']['resolution'] == 50000
# domains section: fixed-domain strength (inside_over_between, domain_score) beside re-called domain counts and sizes
dom_io = by_key['domains:inside_over_between']
assert 'fixed domains (did contacts within the same domains change)' in dom_io['label'], dom_io
assert dom_io['value'] == '-0.04' and nums(dom_io['basis'], 'p 0.5',
                                           f"2,000 fixed domains from {REF}'s pooled map (selected on {REF})"), dom_io
maps = by_key['domains:per_map']
assert 'descriptive change in per-map means' in maps['label'] and maps['value'] == '-0.04 (-2.4%)', maps
assert nums(maps['basis'], f'{REF} 1.67, {COND} 1.63', 'equal weight per map',
            'same sign in all 3 distance bands (0-200kb to 500kb-1Mb)'), maps
dom_sc = by_key['domains:domain_score']
assert 'fixed domains (did contacts within the same domains change): domain score' in dom_sc['label'], dom_sc
assert dom_sc['value'] == '-0.015' and 'opposite sign' not in dom_sc['basis'], dom_sc
dom_ins = by_key['domains:recalled insulation']
assert 're-called domains (did the calls change): insulation' in dom_ins['label'] and 'equal depth' in dom_ins['label'], dom_ins
assert nums(dom_ins['value'], 'count -50', f'{REF} 470, {COND} 420 per map', 'median size +60 kb',
            f'{REF} 920 kb, {COND} 980 kb'), dom_ins
assert nums(dom_ins['basis'], 'mean size:', 'full depth: count -50, median size +50 kb'), dom_ins
dom_dh = by_key['domains:recalled dihmm']
assert 're-called domains (did the calls change): DI-HMM' in dom_dh['label'] and 'equal depth' in dom_dh['label'], dom_dh
assert nums(dom_dh['value'], 'count -120', f'{REF} 1,960, {COND} 1,840 per map', 'median size +30 kb',
            f'{REF} 810 kb, {COND} 840 kb'), dom_dh
assert nums(dom_dh['basis'], 'full depth: count -120, median size +20 kb'), dom_dh
values = list(csv.DictReader(open(folder / 'values.tsv'), delimiter='\t'))
assert {r['sample']: float(r['held_out_median_depth']) for r in values}['t1'] == 0.9 - 0.1
assert {'residual_iqr', 'iqr', 'variance', 'inside_over_between', 'domain_score', 'fixed_n_domains',
        'n_domains', 'median_domain_kb', 'dihmm_n_domains', 'dihmm_median_domain_kb'} <= set(values[0]), values[0]
assert {r['sample']: float(r['n_boundaries_double_cutoff_equal_depth']) for r in values}['t2'] == 290
assert '## Fixed-domain strength by distance band' in out.declared['detail'], out.declared['detail']
# The partial report is available before the consensus, with the strength and fixed-domain readings and no sharing yet.
early = partial['report']
assert '-0.125' in early and 'sharing (' not in early and 'domains (' in early and 'still to run' in early, early


def run_with(**changed):
    called.clear()
    kws.clear()
    partial.clear()
    f = root / f'q-{len(list(root.glob("q-*")))}'
    f.mkdir()
    CUR['folder'] = f
    o = bc.run(hic, Dataset(), {**params, **changed}, f)
    CUR['detail'] = o.declared['detail']
    return o.declared['readings'], o.declared['forks'], o.declared['gates']


def keyed(R):
    return {r['key']: r for r in R}


# p, a test and a direction come from a primary row only: a descriptive row with p 0.029 gives the effect alone
MODE['test'] = 'confounded'
R2, F2, G2 = run_with(equal_depth='none')
h = keyed(R2)['strength:held_out_median_depth']
assert h['value'] == '-0.125' and '0.029' not in h['basis'] and h['conclusion'] == '', h
assert keyed(R2)['count:main']['conclusion'] == ''
MODE['test'] = 'primary'

# the reference given the other way round: the measure puts it on side A again; a row with the condition on side A
# is an error
R2, _, _ = run_with(reference=COND, condition=REF, tadcompare='none')
assert f'{COND} 85, {REF} 80' in keyed(R2)['sharing:insulation']['value'], keyed(R2)['sharing:insulation']
MODE['cons_a'] = COND
try:
    run_with(tadcompare='none')
except Exception as exc:          # hicrun.MeasureError
    assert 'side A' in str(exc), exc
else:
    raise AssertionError('a consensus row with the condition on side A was read')
MODE['cons_a'] = None

# each depth checks its own three cutoffs: at full depth treat has more at double the cutoff, at equal depth fewer at
# all three
BYCUT['full'][COND] = (650, 450, 320)
R2, F2, _ = run_with(tadcompare='none')
c, cf = keyed(R2)['count:main'], keyed(R2)['count:full']
assert c['conclusion'] == 'down' and cf['conclusion'] == '' and '+20' in cf['basis'], (c, cf)
BYCUT['full'][COND] = BYCUT0['full'][COND]

# with two reference samples the floor of the per-boundary split is the other sample against the calling one
FLOOR_ON['on'] = 'selecting'
R2, _, _ = run_with(tadcompare='none')
main_lr = [r for r in R2 if r['section'].startswith('lost_or_recovered')][0]
assert f'{REF} among themselves 5.0%' in main_lr['value'] and 'leans high' in main_lr['basis'], main_lr
FLOOR_ON['on'] = 'held_out'

# baseline: its maps join the tracks and the per-boundary split only
R2, _, _ = run_with(baseline=BASE, tadcompare='none')
assert kws['boundary_insulation_change']['baseline_condition'] == BASE
assert 'b1' in [s.name for s in kws['boundary_insulation_change']['samples']]
assert 'b1' in [s.name for s in kws['insulation_track']['samples']]
for step in ('boundary_consensus_retention', 'boundary_count_change', 'dihmm_domains', 'boundary_per_boundary_change',
             'domain_strength'):
    assert 'b1' not in [s.name for s in kws[step]['samples']], step
for bad, why in (({'baseline': REF}, 'is the reference'), ({'baseline': BASE, 'samples': ['c1', 'c2', 't1', 't2']},
                                                            'has no map')):
    try:
        run_with(**bad, tadcompare='none')
    except MeasureError as exc:
        assert why in str(exc), exc
    else:
        raise AssertionError(bad)
assert keyed(run_with(tadcompare='none')[0]) and 'baseline_condition' not in kws['boundary_insulation_change']
# others: none unless given by name or as all
run_with(tadcompare='none', others=None)
assert {s.condition for s in kws['boundary_count_change']['samples']} == {REF, COND}

# callers=insulation drops DI-HMM only: a row says what was not run; no caller fork
R2, F2, _ = run_with(callers='insulation')
assert 'dihmm_domains' not in called and 'tadcompare_boundary_classes' in called and 'domain_strength' in called, called
assert any(r['value'] == 'not run' and 'DI-HMM' in r['label'] and r['section'].startswith('sharing') for r in R2)
assert any(r['value'] == 'not run' and 'DI-HMM' in r['label'] and r['section'].startswith('domains') for r in R2)
assert not any(f['by'].endswith('by caller') for f in F2)
# domain_strength edge cases: a distance band flipping sign, domain_score opposite sign, and empty inside_over_between
MODE['band_flip'] = True
MODE['ds_score_flip'] = True
R2, _, _ = run_with(callers='insulation', tadcompare='none')
k2 = keyed(R2)
assert 'same sign in 2 of 3 distance bands (80.0% of weight); opposite in 500kb-1Mb (+0.05, weight 20.0%)' in k2['domains:per_map']['basis'], k2['domains:per_map']
assert 'opposite sign to inside over between' in k2['domains:domain_score']['basis'], k2['domains:domain_score']
MODE['band_weights'] = (0.30, 0.69979114, 0.00020886)
tiny = keyed(run_with(callers='insulation', tadcompare='none')[0])['domains:per_map']
assert '99.979% of weight' in tiny['basis'] and 'weight 0.021%' in tiny['basis'], tiny
assert '500kb-1Mb | 4/4 | 0.021%' in CUR['detail'], CUR['detail']
assert [bc._band_weight(w) for w in (0, 1e-9, 1 - 1e-9, 1)] == ['0.0%', '<0.001%', '>99.999%', '100.0%']
del MODE['band_weights']
MODE['band_flip'] = False
MODE['ds_score_flip'] = False
# A unit- or stratum-adjusted comparison can reverse the sign of the difference in map means.
MODE['adjusted'] = True
adjusted = keyed(run_with(callers='insulation', tadcompare='none')[0])
primary = adjusted['domains:inside_over_between']
assert primary['value'] == '+0.02' and 'p 0.5' in primary['basis'] and '%' not in primary['basis'], primary
descriptive = adjusted['domains:per_map']
assert descriptive['value'] == maps['value'] and 'opposite sign to the design effect' in descriptive['basis'], descriptive
assert 'opposite sign' not in maps['basis'] and 'same sign in all 3 distance bands' in descriptive['basis']
assert 'opposite sign' in adjusted['domains:domain_score']['basis']
MODE['adjusted'] = False
MODE['missing_band'] = True
incomplete = keyed(run_with(callers='insulation', tadcompare='none')[0])['domains:per_map']
assert 'same sign in 2 of 2 distance bands' in incomplete['basis'] and 'fewer maps' in incomplete['basis'], incomplete
MODE['missing_band'] = False
MODE['ds_empty'] = True
R2, _, _ = run_with(callers='insulation', tadcompare='none')
assert keyed(R2)['domains:inside_over_between']['value'] == 'not read' and 'no region holds a domain' in keyed(R2)['domains:inside_over_between']['basis']
assert 'domains:per_map' not in keyed(R2)
MODE['ds_empty'] = False
# tadcompare=none: no change classes are computed, a row says what they would answer
R2, F2, _ = run_with(callers='insulation', tadcompare='none')
assert 'tadcompare_boundary_classes' not in called
assert [r['value'] for r in R2 if r['section'].startswith('change_type')] == ['not run']


def units(samples=TWO_DONORS):
    SAMPLES[:] = samples
    R2, F2, G2 = run_with(tadcompare='pooled+units', callers='insulation')
    k = keyed(R2)
    return k['change:direction'], next(r for r in R2 if r['label'].startswith('non-differential against')), G2


# pooled+units: both registered pairs across and one pair within each condition; the partial report says the pairs are
# still to run; pairs across as alike as pairs within fire the gate. Both registered pairs (two donors) lean to matrix 1
# (75%, 70%), the pooled maps the other way (25%): the side is the pairs', with the chance of all on one side
d, nd, G2 = units()
pairs = bc._unit_pairs([Sample(*s) for s in SAMPLES if s[1] != BASE], REF, COND)
assert [(k, a.name, b.name) for k, a, b in pairs] == [('pair', 'c1', 't1'), ('pair', 'c2', 't2'), ('within', 'c1', 'c2'),
                                                       ('within', 't1', 't2')], pairs
assert called.count('tadcompare_boundary_classes') == 5, called
assert '## Problems' in partial['report'] and 'No same-condition range yet' in partial['report']
assert 'non-differential against two maps of one condition: still to run' in partial['report'], partial['report']
assert len(G2) == 1 and G2[0]['measure'] == 'tadcompare_boundary_classes', G2
assert d['conclusion'] == f'stronger in {REF}' and nums(d['value'], '25.0%') and nums(d['basis'], '75.0%', '70.0%',
                                                                                         '50.0%', '0.5^1'), d
# a registered pair given on the reference side only is the same pair
assert [(k, a.name, b.name) for k, a, b in bc._unit_pairs([Sample('c1', REF, 'u1', 't1'), Sample('t1', COND, 'u1', '')],
                                                          REF, COND)] == [('pair', 'c1', 't1')]
# the registered pairs on both sides: no side, each pair printed
SC['t2-vs-c2'] = (3, 7)
d, _, _ = units()
assert d['conclusion'] == '' and nums(d['basis'], '75.0%', '30.0%'), d
SC.update(SC0)
# one registered pair: one donor sets no side by itself (chance 0.5^0); beyond every pair within it does, not otherwise
one = [('c1', REF, 'u1', ''), ('c2', REF, 'u2', ''), ('t1', COND, 'u1', 'c1'), ('t2', COND, 'u2', '')]
d, _, _ = units(one)
assert d['conclusion'] == f'stronger in {REF}' and '0.5^0' in d['basis'], d          # 75% against within 55%, 45%
SC['c2-vs-c1'] = (1, 9)
d, _, _ = units(one)
assert d['conclusion'] == '' and '0.5^0' in d['basis'], d                             # within 10%: 40 points from 50%
SC.update(SC0)
# two registered pairs of one donor: one donor; no pair within (one unit): no side, and the classes uncalibrated
same = [('c1', REF, 'u1', ''), ('c2', REF, 'u1', ''), ('t1', COND, 'u1', 'c1'), ('t2', COND, 'u1', 'c2')]
d, nd, G2 = units(same)
assert d['conclusion'] == '' and '0.5^0' in d['basis'] and nd['value'] == 'uncalibrated' and len(G2) == 1, (d, nd, G2)
assert 'Incomplete same-condition range' in G2[0]['text'], G2
assert 'Report the class shares' in nd['basis'] and 'cannot establish a condition effect' in nd['basis'], nd
# no registered pair: up to three unregistered pairs across, one per donor; they calibrate, and set a side only beyond
# every pair within
free = [('c1', REF, 'u1', ''), ('c2', REF, 'u2', ''), ('t1', COND, 'u1', ''), ('t2', COND, 'u2', '')]
pairs = bc._unit_pairs([Sample(*s) for s in free], REF, COND)
assert [(k, a.name, b.name) for k, a, b in pairs][:2] == [('unit', 'c1', 't1'), ('unit', 'c2', 't2')], pairs
d, nd, _ = units(free)
assert d['conclusion'] == f'stronger in {REF}' and 'registered pairs (' not in d['basis'], d
# without a unit in common, the pairs across are the same maps whichever condition is the reference
apart = [Sample('c1', REF, 'a', ''), Sample('c2', REF, 'b', ''), Sample('t1', COND, 'c', ''), Sample('t2', COND, 'd', '')]
fwd = {frozenset((a.name, b.name)) for k, a, b in bc._unit_pairs(apart, REF, COND) if k == 'order'}
rev = {frozenset((a.name, b.name)) for k, a, b in bc._unit_pairs(apart, COND, REF) if k == 'order'}
assert fwd == rev and len(fwd) == 3, (fwd, rev)
SAMPLES[:] = TWO_DONORS

# the window the page reports is the one the tracks were made at (their window_bp on the bin grid), not the asked one
f = root / 'q-window'
f.mkdir()
o = bc.run(hic, Dataset(), {**params, 'window': 480000, 'tadcompare': 'none'}, f)
assert o.declared['subject'].endswith('window 500000') and kws['insulation_track']['window'] == 480000, o.declared

# a design with no p for any boundary leaves n_q_at_or_below_alpha empty: the reading says none was tested
saved = dict(PB[0])
PB[0].update(n_with_p=0, n_q_at_or_below_alpha='', p_floor=1)
R2, _, _ = run_with(equal_depth='none', tadcompare='none')
assert [r for r in R2 if r['section'].startswith('lost_or_recovered')][-1]['value'] == 'none tested (0 with a p)'
PB[0].clear(); PB[0].update(saved)

# where the held-out positions come from is the depth step's count, not the number of reference units: one reference
# map, read at its own calls (self-selected), and two reference maps registered as one unit, each read at the other's
# calls (not self-selected); with no count from the depth step the page says it is not given
kept = list(SAMPLES)
SAMPLES[:] = [x for x in kept if x[0] != 'c2']
OWN.update(c1=80)
R2, F2, _ = run_with(tadcompare='none')
positions_said(R2, F2, True)
SAMPLES[:] = [('c2', REF, 'u1', '') if x[0] == 'c2' else x for x in kept]
OWN.clear()
R2, F2, _ = run_with(tadcompare='none')
positions_said(R2, F2, False)
SAMPLES[:] = kept
assert bc.read_at_own_calls([{'condition': REF, 'held_out_n_selected_on_read': ''}], REF) is None

# X with the autosomes: the counts (both callers), the change classes and the count at the shared cutoff per chromosome
# part beside the pooled ones, each map's chrX dosage (raw cis contacts per Mb over that on the autosomes) in their
# basis and in values.tsv; the autosome row's order of the specific counts stated where it differs from all
# chromosomes read
MODE['test'] = 'primary'
MODE['parts'] = True
R2, F2, _ = run_with()
k = keyed(R2)
part = k['sharing:insulation parts']
assert nums(part['value'], f'autosomes: {REF} 75, {COND} 74', '86.7%', f'specific {REF} 6, {COND} 10',
            f'chrX: {REF} 10, {COND} 6'), part
assert nums(part['basis'], 'chrX dosage (raw cis contacts per Mb over that on the autosomes, per map): ctrl 0.5 (2 maps), '
            'treat 0.9 (2 maps)', 'the autosome row orders the specific counts the other way'), part
classes = next(r for r in R2 if r['label'].startswith('change classes per chromosome part'))
assert nums(classes['value'], 'autosomes: 90 boundaries: Non-Differential 71.1%', 'chrX: 10 boundaries: '
            'Non-Differential 40.0%') and 'equal depth' in classes['label'] and 'chrX dosage' in classes['basis'], classes
with (CUR['folder'] / 'values.tsv').open() as handle:
    vals = {r['sample']: r for r in csv.DictReader(handle, delimiter='\t')}
assert abs(float(vals['c1']['dosage_chrX']) - 0.5) < 1e-9 and abs(float(vals['t2']['dosage_chrX']) - 0.9) < 1e-9, vals
dihmm = k['sharing:dihmm_domains parts']
assert nums(dihmm['value'], f'autosomes: {REF} 60, {COND} 58', f'chrX: {REF} 7, {COND} 3', f'specific {REF} 5, {COND} 1') \
    and 'DI-HMM' in dihmm['label'] and 'chrX dosage' in dihmm['basis'], dihmm
count = k['count:parts']
assert nums(count['value'], f'autosomes: {REF} 90, {COND} 85 per map (-5, 50.0% of the difference)',
            f'chrX: {REF} 10, {COND} 5 per map (-5, 50.0% of the difference)') and 'equal depth' in count['label'] \
    and 'first equal-depth draw' in count['basis'], count
ds_p = k['domains:strength parts']
assert nums(ds_p['value'], f'autosomes: {REF} 1.67, {COND} 1.63 per map (-0.04)',
            f'chrX: {REF} 1.55, {COND} 1.45 per map (-0.1)') and 'chrX dosage' in ds_p['basis'], ds_p
# a map with no chrX: its dosage is empty with the reason, not 0
NO_X.add('t2')
R2, F2, _ = run_with()
part = keyed(R2)['sharing:insulation parts']
assert nums(part['basis'], 'treat 0.9 (1 map), treat not given for 1 map: the map has no chrX'), part['basis']
with (CUR['folder'] / 'values.tsv').open() as handle:
    vals = {r['sample']: r for r in csv.DictReader(handle, delimiter='\t')}
assert vals['t2']['dosage_chrX'] == '' and vals['t2']['dosage_chrX_why'].startswith('the map has no chrX'), vals['t2']
assert abs(float(vals['t1']['dosage_chrX']) - 0.9) < 1e-9 and vals['t1']['dosage_chrX_why'] == '', vals['t1']
# the count per part with that map (its 60 boundaries all autosomal): it is in the autosome row and the whole
# difference (75 against 100 per map: -25), not in the chrX row
count = keyed(R2)['count:parts']
assert nums(count['value'], f'autosomes: {REF} 90, {COND} 72 per map (-18, 70.0% of the difference)',
            f'chrX: {REF} 10, {COND} 5 per map (-5, 20.0% of the difference)'), count['value']
assert nums(count['basis'], 'maps per condition by part: autosomes 2 and 2, chrX 2 and 1',
            f'whole difference -25 ({REF} 100, {COND} 75 per map, every map)'), count['basis']
ds_p = keyed(R2)['domains:strength parts']
assert nums(ds_p['basis'], 'maps per condition by part: autosomes 2 and 2, chrX 2 and 1',
            'treat not given for 1 map: the map has no chrX'), ds_p
NO_X.clear()
# without parts (one part read, or no depth line): no row per part
MODE['parts'] = False
assert not [r for r in run_with()[0] if 'per chromosome part' in r['label']]
print('ok')
