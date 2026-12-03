"""The code the A/B compartment queries share (compartment_switching, compartment_segregation and compartment_comparison,
which runs both). Not a query (no definition): each query loads it by path. Host-side Python only: every number comes
from a measure's recipe in its image or from hicrun.compare, and every gate from a measure's declared problems; this
file runs the steps, binds their tables into the per-sample values, and gives the decision page as records (gates,
readings, forks: hicrun.page).

What the measures settle, the page reads and does not redo:
  - the A/B axis is compartment_eigenvector's (the first vector with a positive eigenvalue; whether it is a
    checkerboard is its own problem), and e1_concordance names the regions where two compared maps' axes are different
    structures and leaves them out of every count: the page gives them as one line, no other axis is run;
  - an E1 that shares too little with the reference (e1_concordance r gate) is read on the reference's fixed classes
    and on its own held-out strength, never as switches;
  - one map a side: the split halves of compartment_split_half go to e1_concordance (halves=), which sets the switches
    on both halves against chance within the reference class;
  - libraries of one unit (e1_concordance pairs.tsv same_unit within one condition) are named as the ruler;
  - regions= and min_delta= go to e1_concordance as given (scoped_switching.tsv);
  - maps of very different depth: the own-class strength is redone on maps drawn to equal depth (depth_draws=1, the
    track given as a result so it is redone on the drawn maps).
Other conditions are placed against the reference one by one (E1 r, kappa, switched share): no order is made between
them and no switch between two of them is read."""
import csv
import importlib.util
import math
import statistics
from pathlib import Path

from hicrun import blocks as hicblocks, page as hicpage, result as hicresult

SECTIONS = ('switching', 'segregation', 'parts')   # the page sections readings_by_section names (heading starts with it)
# e1_concordance's validity gates, by their object (the measure's declared problems): the samples are in its items
COLLAPSED = 'samples whose E1 shares little with the reference'
AT_CHANCE = 'samples switching at chance on split halves'
OWN_CORNERS = 'corners chosen on the map they are read on'
# the queries that read each map's saddle strength on its own E1: every compared map is split in halves, so the
# corners chosen on the map read are set against corners chosen on the other half of its reads (corners_records)
OWN_STRENGTH = ('compartment_segregation', 'compartment_comparison')
CORNER_BLOCKS = ('AA', 'BB', 'AB')
# depth_draws=auto redoes the own-class strength at equal depth when the compared maps' cis contacts differ by this
# factor or more (a library convention): a split half, which the library reads as a usable map, is 2x shallower; at
# 107x (probe P1) the own-track strength read +32 % at full depth and -4 % at equal depth
DEPTH_DRAW_RATIO = 4.0


# ------------------------------------------------------------------------------------------------- small readers

def _read(path):
    with open(path) as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _fmt(x, digits=4):
    v = _f(x)
    return ('' if x in (None, '') else str(x)) if v is None else f'{v:.{digits}g}'


def _pct(x):
    v = _f(x)
    return '' if v is None else f'{100 * v:.1f}%'


def _signed(x, digits=3):
    v = _f(x)
    return _fmt(x) if v is None else ('+' if v > 0 else '') + _fmt(v, digits)


def _span(vals, fmt=lambda x: f'{x:.3f}'):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return ''
    return fmt(vals[0]) if fmt(vals[0]) == fmt(vals[-1]) else f'{fmt(vals[0])} to {fmt(vals[-1])}'


def _rng(vals, f=_pct):
    """'9.7% (9.0% to 11.1%, 7)': the median, the range and the number of values; one value as itself."""
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return ''
    return f(vals[0]) if len(vals) == 1 else f'{f(statistics.median(vals))} ({f(vals[0])} to {f(vals[-1])}, {len(vals)})'


def _table(result, name):
    """The path of one table of a group measure's job, or None."""
    job = next(iter((getattr(result, 'jobs', None) or {}).values()), None)
    path = (getattr(job, 'tables', None) or {}).get(name)
    return path if path and Path(path).is_file() else None


def _items(result, obj):
    """The items (samples) of a step's problem with this object, or []."""
    return [x for p in getattr(result, 'problems', None) or [] if p['object'] == obj for x in p.get('items') or []]


def _check(hic, step, result, name='compartments'):
    """Stop at a failed step: a sample left out of E1 or a baseline changes the design of every comparison after it."""
    if getattr(result, 'errors', None):
        raise hic.MeasureError(f'{name}: step {step} failed ({len(result.errors)} job(s)): '
                               + '; '.join(e.splitlines()[0] for e in result.errors[:3]))
    return result


def load(name):
    """A module of this folder (a query's code) loaded by path, as the core loads a query."""
    spec = importlib.util.spec_from_file_location(f'hicrun_query_{name}', Path(__file__).with_name(f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------------------------------------------- the steps

def conditions(hic, ds, params, query):
    """(reference, condition, others, common parameters, samples): the compared conditions checked against the
    registration, the other conditions (all = every other registered one), and the samples of each with a map at the
    resolution (samples= keeps the named ones)."""
    ref, cond = params['reference'], params['condition']
    for name, value in (('reference', ref), ('condition', cond)):
        if value not in ds.conditions:
            raise hic.MeasureError(f'{query}: {name}={value!r} is not a condition of {ds.name}; '
                                   f'conditions: {ds.conditions}')
    others = params.get('others', 'all')
    if others in ('all', None):
        others = [c for c in ds.conditions if c not in (ref, cond)]
    elif isinstance(others, str):
        others = [others]
    common = {'resolution': int(params['resolution']), 'chroms': params['chroms']}
    with_map = lambda cs: [s for s in ds.samples(condition=cs) if s.has_layer(common['resolution'])]
    main, other = with_map([ref, cond]), (with_map(others) if others else [])
    if params.get('samples') not in (None, 'all'):
        keep = set(params['samples'])
        main, other = [s for s in main if s.name in keep], [s for s in other if s.name in keep]
    return ref, cond, list(others), common, main + other


def genes_of(params):
    return {'genes': params['genes']} if params.get('genes') not in (None, '', 'none') else {}


def _split_samples(mode, ok, ref, cond, others, own_strength=False):
    """The samples whose maps are split in halves: auto = every compared sample when the call reads own-E1 strength
    (`own_strength`: its held-out strength checks the corners), else every sample of a compared condition with one
    unit (no replicate gives its reproducibility); all; or none."""
    mode = str(mode or 'auto').lower()
    if mode in ('none', 'off', 'false'):
        return []
    conds = [ref, cond] + list(others)
    if mode == 'all' or (mode == 'auto' and own_strength):
        return [s for s in ok if s.condition in conds]
    if mode != 'auto':
        raise ValueError(f'split_half is auto, all or none, got {mode!r}')
    units = {c: {s.unit for s in ok if s.condition == c} for c in conds}
    return [s for s in ok if s.condition in conds and len(units[s.condition]) == 1]


def setup(hic, ds, params, query):
    """The steps both questions read: E1 of every sample, the reference baseline, the split halves (split_half) and
    the concordance of E1 with the halves, regions and min_delta given. One job each when both queries run them."""
    ref, cond, others, common, samples = conditions(hic, ds, params, query)
    genes = genes_of(params)
    e1 = _check(hic, 'compartment_eigenvector', hic.measure('compartment_eigenvector', ds, samples=samples, **common,
                                                               **genes), query)
    ok = [s for s in samples if s.name in e1.tables()]
    missing = [s.name for s in samples if s.name not in e1.tables()]
    if missing:
        raise hic.MeasureError(f'{query}: no E1 for {", ".join(missing)} (every comparison after this step would change '
                               'design without them); see the compartment_eigenvector card')
    if e1.params.get('balance_scope') == 'cis-only':
        common['balance_scope'] = 'cis-only'          # one balancing for every step
    ref_s, cond_s = [s for s in ok if s.condition == ref], [s for s in ok if s.condition == cond]
    baseline_reference = _check(hic, 'compartment_baseline', hic.measure(
        'compartment_baseline', ds, samples=ref_s, label='reference', **common), query)
    split_s = _split_samples(params.get('split_half', 'auto'), ok, ref, cond, others, query in OWN_STRENGTH)
    split = _check(hic, 'compartment_split_half', hic.measure(
        'compartment_split_half', ds, samples=split_s, resolution=common['resolution'], chroms=common['chroms']),
        query) if split_s else None
    scope = {k: params[k] for k in ('regions', 'min_delta') if params.get(k) not in (None, '')}
    concordance = _check(hic, 'e1_concordance', hic.measure(
        'e1_concordance', ds, samples=ok, tracks=e1, reference=baseline_reference, reference_condition=ref,
        **({'halves': split} if split is not None else {}), **scope), query)
    names = {s.name for s in cond_s}
    return dict(ref=ref, cond=cond, others=others, common=common, ok=ok, ref_s=ref_s, cond_s=cond_s, e1=e1,
                base_ref=baseline_reference, split=split, conc=concordance,
                collapsed=[x for x in _items(concordance, COLLAPSED) if x in names],
                at_chance=[x for x in _items(concordance, AT_CHANCE) if x in names])


def all_collapsed(s):
    """Whether every sample of the compared condition has an E1 that shares too little with the reference (e1_concordance
    r gate)."""
    return bool(s['collapsed']) and len(s['collapsed']) == len(s['cond_s'])


def at_chance(s):
    """Whether every sample of the compared condition switches at chance on split halves (e1_concordance gate)."""
    return bool(s['at_chance']) and len(s['at_chance']) == len(s['cond_s'])


def depth_ratio(e1, samples):
    """The ratio of the largest to the smallest cis contacts among these maps (map_depth of the E1 step), or None."""
    cis = [_f((e1.depth.get(s.name) or {}).get('cis_contacts')) for s in samples]
    cis = [x for x in cis if x]
    return max(cis) / min(cis) if len(cis) >= 2 else None


def draws_of(params, ratio):
    """depth_draws for the own-class strength: auto = 1 when the compared maps differ in depth by DEPTH_DRAW_RATIO or
    more, else 0; 0 or 1 as given."""
    got = params.get('depth_draws', 'auto')
    if str(got) == 'auto':
        return 1 if ratio is not None and ratio >= DEPTH_DRAW_RATIO else 0
    return int(got)


def base_rows(ds, ok, main):
    """{sample: row} of the per-sample values table: sample, condition, unit, stratum, pair."""
    field = ds.stratum_field(main)
    return {s.name: {'sample': s.name, 'condition': s.condition, 'unit': s.unit,
                     'stratum': s.stratum(field or '') if field else '', 'pair_with': s.pair_with} for s in ok}


def write_values(folder, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with (folder / 'values.tsv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=keys, delimiter='\t')
        w.writeheader()
        w.writerows(rows)


def compare_all(hic, ds, rows, metrics, ref, cond, others, ok, strata):
    """{metric: CompareResult or the error text}: each metric over independent units, the condition and the other
    conditions against the reference (class contact ratios: the condition only)."""
    out = {}
    for metric in metrics:
        vals = {r['sample']: _f(r.get(metric)) for r in rows if _f(r.get(metric)) is not None}
        conds = [cond] if metric.startswith('chr_seg') else \
            [cond] + [c for c in others if any(s.condition == c and s.name in vals for s in ok)]
        try:
            out[metric] = hic.compare(vals, ds, value=metric, reference=ref, conditions=conds, strata=strata,
                                      label=metric)
        except hic.MeasureError as exc:
            out[metric] = str(exc)
    return out


def strata_of(params):
    return None if params.get('strata', 'auto') in (None, 'none') else params.get('strata', 'auto')


# -------------------------------------------------------------------------------------------- comparison rows

def _prim(c, cond):
    """The primary row of one comparison for the condition, or {}."""
    if c is None or isinstance(c, str):
        return {}
    rows = [r for r in c.rows if r.get('contrast', '').startswith(cond + ' vs')]
    prim = [r for r in rows if str(r.get('primary', '')).lower() == 'true']
    return (prim or rows or [{}])[0]


def _tested(c, cond):
    return _f(_prim(c, cond).get('p')) is not None


def _diff(c, cond):
    e = _f(_prim(c, cond).get('effect'))
    return 'not compared' if e is None else _signed(e)


def _p(c, cond):
    r = _prim(c, cond)
    if _f(r.get('effect')) is None:
        return ''
    return f'p {_fmt(r.get("p"), 3)}' if _f(r.get('p')) is not None else 'no test'


def _apart(c, cond):
    """Whether this call's spread sets the effect apart from 0 (hicresult.separated over the comparison's rows)."""
    if c is None or isinstance(c, str):
        return None
    return hicresult.separated(_prim(c, cond), 'effect', None, getattr(c, 'rows', ()))


def _change_word(c, cond):
    """The conclusion one comparison gives: 'up' / 'down' where this call's spread sets it apart from 0, 'not apart
    from 0' where it does not, the sign alone ('up, no spread') where the call gives no spread."""
    e = _f(_prim(c, cond).get('effect'))
    if e is None or e == 0:
        return ''
    sep = _apart(c, cond)
    word = 'up' if e > 0 else 'down'
    return word if sep is True else 'not apart from 0' if sep is False else f'{word}, no spread'


def _outside(c, cond, value):
    """Whether `value` lies outside the reading's interval over the units (ci_low to ci_high); None without one."""
    r = _prim(c, cond)
    lo, hi = _f(r.get('ci_low')), _f(r.get('ci_high'))
    return None if lo is None or hi is None or value is None else (value < lo or value > hi)


def subject_text(ds, params, ref, cond):
    res = int(_f(params.get('resolution')) or 0)
    size = f'{res // 1000} kb' if res and res % 1000 == 0 and res < 1_000_000 else f'{res:,} bp'
    chroms = params.get('chroms')
    ch = '' if chroms in (None, 'autosomes', '') else (
        ', ' + (' + '.join(map(str, chroms)) if isinstance(chroms, (list, tuple)) else str(chroms)))
    return f'{cond} vs {ref}, {ds.name}, {size}{ch}'


def design_text(rows, comparisons, ref, cond, keys):
    """The design in one line: units a side and the test with its smallest p, or values only with n <= 2 (one map a
    condition: chromosome draws and split halves are within-map evidence)."""
    units = {c: len({r['unit'] for r in rows if r['condition'] == c}) for c in (ref, cond)}
    r0 = next((x for x in (_prim(comparisons.get(k), cond) for k in keys) if x), {})
    head = f'{ref} {units[ref]} and {cond} {units[cond]} units' + (f' ({r0["p_counts"]})' if r0.get('p_counts') else '')
    if _f(r0.get('p')) is None:
        return head + ': values, no test over units' + (
            '; one map a condition: chromosome draws and split halves are within-map evidence, not replicates'
            if max(units.values()) == 1 else '') + '.'
    return head + f'; {r0.get("test")}, smallest p {_fmt(r0.get("p_floor"), 3)}. Each p is that test.'


# ---------------------------------------------------------------------------------------------- switch counts
# A direction of switch counts stands only where chromosome draws of the switched bins set A->B and B->A apart from
# equal (hicrun.blocks.share_interval); bins of one chromosome are no independent units (recorded runs varied 9.5 to 232
# times more than a binomial allows), so the binomial of the two counts is a description beside it.

def mean_switches(conc, ref, cond, threshold=None):
    """(A->B, B->A, {chromosome: [A->B, B->A]}, A bins, B bins) on the condition means of E1 (consensus_bins.tsv
    mean_E1_*): every bin with a mean in both conditions; a bin starts A (B) on the reference mean. With `threshold`
    only the switches whose |delta E1| is over it count (the large changes). None without it."""
    path = _table(conc, 'consensus_bins')
    rows = _read(path) if path else []
    a, b = f'mean_E1_{ref}', f'mean_E1_{cond}'
    if not rows or a not in rows[0] or b not in rows[0]:
        return None
    ab = ba = na = nb = 0
    blocks = {}
    for r in rows:
        x, y = _f(r[a]), _f(r[b])
        if not x or not y:
            continue
        big = threshold is None or abs(y - x) > threshold
        if x > 0:
            na += 1
            if y < 0 and big:
                ab += 1
                blocks.setdefault(r['chrom'], [0, 0])[0] += 1
        else:
            nb += 1
            if y > 0 and big:
                ba += 1
                blocks.setdefault(r['chrom'], [0, 0])[1] += 1
    return ab, ba, blocks, na, nb


def large_threshold(conc, cond):
    """The large-change cut of e1_concordance for `cond` (consensus_switches threshold_large) with its two sd
    multiples, or None."""
    path = _table(conc, 'consensus_switches')
    row = next((r for r in _read(path) if r.get('condition') == cond), {}) if path else {}
    t = _f(row.get('threshold_large'))
    return (t, _f(row.get('threshold_large_sd_reference')), _f(row.get('threshold_large_sd_delta'))) if t else None


def direction_records(s, section):
    """(readings, forks) of the switch direction: every sign change of the condition means and, beside it, the large
    changes (|delta E1| over e1_concordance's threshold_large); an open fork only when the two go opposite ways (a
    direction lost or gained in one of them shows in the counts)."""
    m = mean_switches(s['conc'], s['ref'], s['cond'])
    if m is None:
        return [], []
    R = [hicpage.reading('switch direction (A->B / B->A)', dir_text(*m[:3]), section=section)]
    cut = large_threshold(s['conc'], s['cond'])
    if cut is None:
        return R, []
    large = mean_switches(s['conc'], s['ref'], s['cond'], threshold=cut[0])
    what = (f'|delta E1| over {_fmt(cut[0], 3)} ({_fmt(cut[1], 2)} sd of the {s["ref"]} mean, {_fmt(cut[2], 2)} sd of '
            'delta)')
    R.append(hicpage.reading('switch direction, large changes', dir_text(*large[:3]), what, section=section,
                             table='consensus_switches.tsv of e1_concordance (large_by_chrom)'))
    every, big = side(*m[:3]), side(*large[:3])
    if 'more' not in every or 'more' not in big or every == big:
        return R, []
    return R, [hicpage.fork('every sign change of the condition means, or the large changes', 'switch direction',
                            [('every sign change', dir_text(*m[:3]), every), (f'large changes ({what})',
                                                                              dir_text(*large[:3]), big)],
                            status='open', section=section, key='switching:large changes',
                            choose_by='small sign changes near E1 0 can lean one way from a drift every replicate '
                                      'shares; a magnitude cut removes it, and its cut is data-relative, no general '
                                      'unit')]


def side(ab, ba, blocks):
    """'A->B more' / 'B->A more' where chromosome draws set the counts apart from equal, else 'no direction'."""
    got = hicblocks.share_interval({c: tuple(v) for c, v in (blocks or {}).items()}) if blocks else None
    if got is None or got[0] <= 0.5 <= got[1]:
        return 'no direction'
    return 'A->B more' if ab > ba else 'B->A more'


def dir_text(ab, ba, blocks):
    """'446 / 454, no direction (A->B share 0.45-0.55 over 22 chromosomes; binomial p 0.82, bins as independent)'."""
    if not (ab or ba):
        return f'{ab:,} / {ba:,} (no switch)'
    got = hicblocks.share_interval({c: tuple(v) for c, v in (blocks or {}).items()}) if blocks else None
    p = hicresult.binomial_p(ab, ba)
    ev = f'A->B share {got[0]:.2f}-{got[1]:.2f} over {got[2]} chromosomes' if got else 'fewer than 3 chromosomes switch'
    return (f'{ab:,} / {ba:,}, {side(ab, ba, blocks)} ({ev}' + (f'; binomial p {p:.2g}, bins as independent'
                                                                if p is not None else '') + ')')


# ------------------------------------------------------------------------------------------------- the A/B axis

def moot(s, obj, text, means):
    """The e1_concordance validity gate (`obj`) of every condition sample, as the query reads it: no switch is read
    for them. It merges with the measure's own gate."""
    items = s['collapsed'] if obj == COLLAPSED else s['at_chance']
    return hicpage.gate('validity', obj, text, f'{means}: no switch is read for them',
                        'read how much of the reference pattern they keep on the reference\'s fixed classes '
                        '(compartment_strength on the reference baseline track)', n=len(items), unit='samples', items=items,
                        measure='e1_concordance')


def no_switch_gate(s):
    """The gate of a condition whose every sample reads no switch: its E1 shares too little with the reference, or every
    one switches at chance on split halves; None otherwise."""
    if all_collapsed(s):
        return moot(s, COLLAPSED, f'E1 of {", ".join(s["collapsed"])} shares under 16 % of its variance with {s["ref"]}',
                    'their bin-by-bin sign differences against it are not read')
    if at_chance(s):
        return moot(s, AT_CHANCE, f'{", ".join(s["at_chance"])} switch at chance on split halves',
                    'no switch reproduces on both halves')
    return None


def structure_reading(s, section):
    """One reading: the regions where a map of the compared condition and a reference map have axes of different
    structures, left out of the condition comparison (e1_concordance consensus_switches regions_left_out; its problem
    names them per sample), with the bins it lost; None without."""
    path = _table(s['conc'], 'consensus_switches')
    cs = next((r for r in _read(path) if r.get('condition') == s['cond']), {}) if path else {}
    left = _f(cs.get('bins_left_out'))
    if not left:
        return None
    return hicpage.reading("regions where the compared maps' axes are different structures (left out of the counts)",
                           cs.get('regions_left_out') or '', f'{left:,.0f} bins left out of {s["cond"]} vs {s["ref"]}',
                           section=section, table='axis_match.tsv of e1_concordance')


# ----------------------------------------------------------------------------------------------- the switching

def _pairs(conc):
    """pairs.tsv of e1_concordance with each pair's conditions."""
    path = _table(conc, 'pairs')
    return _read(path) if path else []


def ruler_rows(conc, ref, cond):
    """[(label, value, against)] of the libraries of one biological unit within one condition (pairs.tsv same_unit):
    each pair named with its r and switched share, and the compared pairs' switched share against them."""
    pairs = _pairs(conc)
    same = [r for r in pairs if str(r.get('same_unit')).lower() == 'true' and r['condition_a'] == r['condition_b']]
    if not same:
        return []
    named = '; '.join(f'{r["sample_a"]} vs {r["sample_b"]}: r {_fmt(r["pearson"], 3)} (median per chromosome '
                      f'{_fmt(r["median_chrom_pearson"], 3)}), {_pct(r["frac_switched"])} switched' for r in same)
    mine = [_f(r['frac_switched']) for r in pairs if {r['condition_a'], r['condition_b']} == {ref, cond}
            and str(r.get('same_stratum', 'True')).lower() != 'false']
    ruler = [_f(r['frac_switched']) for r in same]
    out = [('libraries of one unit (the ruler between units)', named, '')]
    if mine and ruler:
        out.append((f'{cond} vs {ref} pairs, switched share', _rng(mine),
                    f'{sum(v > max(ruler) for v in mine if v is not None)} of {len(mine)} above the libraries of one '
                    f'unit ({_span(ruler, _pct)})'))
    return out


def r_groups(conc, ref, cond):
    """'cond vs ref 0.93 (..); within ref ..; within cond ..' of the median per-chromosome E1 r of the pairs."""
    groups = {}
    for r in _pairs(conc):
        v = _f(r.get('median_chrom_pearson'))
        if v is None or str(r.get('same_unit')).lower() == 'true':
            continue
        ca, cb = r['condition_a'], r['condition_b']
        key = (f'{cond} vs {ref}' if {ca, cb} == {ref, cond} else f'within {ca}' if ca == cb and ca in (ref, cond)
               else None)
        if key:
            groups.setdefault(key, []).append(v)
    order = [k for k in (f'{cond} vs {ref}', f'within {ref}', f'within {cond}') if k in groups]
    return '; '.join(f'{k} {_rng(groups[k], lambda x: f"{x:.3f}")}' for k in order)


def switching_records(s, rows, comparisons, fixed=None):
    """(readings, section) of the switching: retention by starting class and the switched share on the condition means
    (with one sample a condition, its sign), the ruler of libraries of one unit, the criterion against the reference
    samples (compare), the label exchange, where the switches sit, the switches every sample shows, the E1 r, the split
    halves against chance, the scoped switching (regions=, min_delta=). A condition whose E1 shares too little with the
    reference (r gate) reads no switches: its E1 r, what its own E1 holds (own_segregation, the held-out strength), and
    the strength on the reference's fixed classes (`fixed`: the comparison of that strength)."""
    ref, cond, conc = s['ref'], s['cond'], s['conc']
    single = len(s['ref_s']) == 1 and len(s['cond_s']) == 1
    sec = f'switching ({ref} -> {cond}, ' + ('one map each)' if single else 'condition means of E1)')
    R = []

    def add(label, value, against='', note='', table=''):
        if value not in (None, ''):
            R.append(hicpage.reading(label, value, against, section=sec, note=note, table=table))
    by = {r['sample']: r for r in conc.values()}
    if all_collapsed(s):
        mine = [by[x] for x in s['collapsed'] if x in by]
        add('switching not read', f'E1 of {cond} shares under 16 % of its variance with {ref}: E1 r '
            f'{_span([_f(r.get("mean_r_to_reference")) for r in mine])} (Problems): its bin-by-bin sign differences '
            'are not read as switches', table='by_sample.tsv of e1_concordance')
        add(f'{cond} on its own E1', '; '.join(f'{r["sample"]} {r.get("own_segregation") or "not read"}'
                                               + (f' (held-out strength {_fmt(r.get("heldout_strength"), 3)} '
                                                  f'[{_fmt(r.get("heldout_low"), 3)}, {_fmt(r.get("heldout_high"), 3)}])'
                                                  if _f(r.get('heldout_low')) is not None else '') for r in mine),
            table='by_sample.tsv of e1_concordance')
        if fixed is not None:
            add(f'saddle strength on the fixed {ref} classes', f'{cond} minus {ref} {_diff(fixed, cond)}',
                _p(fixed, cond), note=f'every map read on the {ref} baseline classes (compartment_strength on '
                                      'that track): how much of the reference pattern the condition keeps')
        add('E1 r per chromosome (median)', r_groups(conc, ref, cond), table='pairs.tsv of e1_concordance')
        return R, sec
    m = mean_switches(conc, ref, cond)
    if m is not None:
        ab, ba, _, na, nb = m
        add('A stay A / B stay B', f'{_pct(1 - ab / na if na else None)} of {na:,} ({ab:,} A->B) / '
                                   f'{_pct(1 - ba / nb if nb else None)} of {nb:,} ({ba:,} B->A)')
        add('switched, all bins', f'{_pct((ab + ba) / (na + nb) if na + nb else None)} ({ab + ba:,} of {na + nb:,})',
            'at chance on split halves (Problems)' if s['at_chance'] else '')
    for label, value, against in ruler_rows(conc, ref, cond):
        add(label, value, against, table='pairs.tsv of e1_concordance')
    c = comparisons.get('switched_to_ref_samples')
    mine = [_f(r.get('switched_to_ref_samples')) for r in rows if r['condition'] == cond]
    own = [_f(r.get('switched_to_ref_samples')) for r in rows if r['condition'] == ref]
    if any(v is not None for v in mine):
        add(f'switched against each {ref} map (criterion)', f'{cond} {_rng(mine)} vs {ref} among themselves {_rng(own)}',
            f'diff {_diff(c, cond)}, {_p(c, cond)}' if _p(c, cond) else '', table='values.tsv')
        d = [_f(r.get('direction_to_ref_samples')) for r in rows if r['condition'] == cond]
        dc = comparisons.get('direction_to_ref_samples')
        add('direction per sample, (A->B - B->A) / bins', f'{cond} {_rng(d, lambda x: f"{100 * x:+.2f}%")}',
            f'{_p(dc, cond)}' if _p(dc, cond) else '', table='values.tsv')
    path = _table(conc, 'label_exchange')
    x = next((r for r in _read(path) if r.get('condition') == cond), None) if path else None
    if x:
        add(f'condition labels exchanged within {x["units_exchanged"]} units',
            f'{_pct(x.get("switched_share"))} vs null median {_pct(x.get("null_median_share"))}, p '
            f'{_fmt(x.get("p_share"), 3)}; direction {_signed(x.get("direction"))}, p {_fmt(x.get("p_direction"), 3)}',
            table='label_exchange.tsv')
    path = _table(conc, 'switching_by_strength')
    q = [y for y in _read(path) if y.get('condition') == cond] if path else []
    if len(q) >= 2:
        add(f'switched in the weakest / strongest fifth of {ref} abs(E1)',
            f'{_pct(q[0].get("switched_mean_sign"))} / {_pct(q[-1].get("switched_mean_sign"))}',
            table='switching_by_strength.tsv')
    path = _table(conc, 'consensus_switches')
    cs = next((r for r in _read(path) if r.get('condition') == cond), None) if path else None
    if cs and not single:
        add('switches every sample shows', f'{_pct(cs.get("switched_consistent"))} of '
            f'{_fmt(cs.get("consistent_bins"), 9)} bins', 'a subset that tightens with the number of samples')
    add('E1 r per chromosome (median)', r_groups(conc, ref, cond),
        f'mean r with {ref}: diff {_diff(comparisons.get("r_to_ref_samples"), cond)}, '
        f'{_p(comparisons.get("r_to_ref_samples"), cond)}' if _p(comparisons.get('r_to_ref_samples'), cond) else '',
        table='pairs.tsv, by_chrom.tsv of e1_concordance')
    path = _table(conc, 'split_switching')
    for y in (_read(path) if path else []):
        if y.get('condition') != cond:
            continue
        add(f'switched the same way on both read halves, {y["sample_condition"]} vs {y["sample_reference"]}',
            f'{_fmt(y["n_same_way"], 9)} bins (A->B {_fmt(y["n_A_to_B_both"], 9)}, B->A {_fmt(y["n_B_to_A_both"], 9)}) '
            f'against {_fmt(y["expected_same_way"], 6)} by chance ({_fmt(y["same_way_over_chance"], 3)}x, one-sided p '
            f'{_fmt(y["p_over_chance"], 2)})' + ('; at chance' if str(y.get('at_chance')).lower() == 'true' else ''),
            f'own sign noise {y["sample_reference"]} {_pct(y["disagreement_reference"])}, {y["sample_condition"]} '
            f'{_pct(y["disagreement_condition"])}', table='split_switching.tsv of e1_concordance')
    path = _table(conc, 'scoped_switching')
    for y in (_read(path) if path else []):
        if y.get('condition') != cond:
            continue
        cut = f', |delta E1| >= {_fmt(y["min_delta"], 3)}' if y.get('min_delta') not in (None, '') else ''
        lo, hi = _f(y.get('direction_block_low')), _f(y.get('direction_block_high'))
        add(f'{y["scope"].replace("_", " ")}{cut}: A->B / B->A',
            f'{_fmt(y["n_A_to_B"], 9)} / {_fmt(y["n_B_to_A"], 9)} of {_fmt(y["bins"], 9)} bins; direction '
            f'{100 * (_f(y["direction"]) or 0):+.2f}%' + (f' [{100 * lo:+.2f}, {100 * hi:+.2f}]' if lo is not None and hi is not None
                                                           else '') + f'; mean delta E1 {_signed(y.get("mean_delta"))}',
            'the interval: chromosome blocks, 95 %' if lo is not None else '', table='scoped_switching.tsv')
    return R, sec


def others_records(s):
    """(readings, section) of the other conditions, each against the reference on its own (e1_concordance by_sample):
    E1 r, kappa and switched share. No order between them and no switch between two of them."""
    if not s['others']:
        return [], ''
    sec = f'other conditions against {s["ref"]} (each on its own; no order between them)'
    R = []
    rows = list(s['conc'].values())
    gated = set(_items(s['conc'], COLLAPSED))
    for c in s['others']:
        mine = [r for r in rows if r.get('condition') == c]
        if not mine:
            continue
        r3 = lambda x: f'{x:.3f}'
        R.append(hicpage.reading(c, f'E1 r {_rng([_f(r.get("mean_r_to_reference")) for r in mine], r3)}; kappa '
                                    f'{_rng([_f(r.get("kappa_to_reference")) for r in mine], lambda x: f"{x:.2f}")}; '
                                    f'switched {_rng([_f(r.get("mean_switched_to_reference")) for r in mine])}',
                                 'E1 shares little with the reference (Problems)' if gated & {r['sample'] for r in mine}
                                 else '', section=sec, key=f'others:{c}'))
    return R, sec


def switching_rows(ds, s):
    """The per-sample values of the switching: r, switched share and direction against the reference samples."""
    table = base_rows(ds, s['ok'], s['ref_s'] + s['cond_s'])
    for row in s['conc'].values():
        if row['sample'] in table:
            table[row['sample']].update(r_to_ref_samples=row.get('mean_r_to_reference', ''),
                                        switched_to_ref_samples=row.get('mean_switched_to_reference', ''),
                                        direction_to_ref_samples=row.get('direction_to_reference', ''),
                                        kappa_to_ref_samples=row.get('kappa_to_reference', ''))
    return table


# --------------------------------------------------------------------------------------------- the segregation

def segregation_records(s, rows, comparisons, params, draws=0, ratio=None):
    """(readings, forks, section, columns) of the segregation: the strength on own E1 and on the pooled-map classes,
    the A/B contact ratio, the readings on the reference's fixed classes, the corners, the class contacts, by distance,
    the fit of the reference classes; forks: the class set and statistic, own or held-out corners (each branch with its
    conclusion; the two-step rule of corners_records, with its gate). A condition whose E1 shares too little with the reference is read on fixed classes and on its own
    held-out strength (its own E1 is no A/B of the reference's to compare)."""
    ref, cond = s['ref'], s['cond']
    main = comparisons.get('strength_pooled') or comparisons.get('strength_own')
    tested = _tested(main, cond)
    sec = f'segregation ({cond} minus {ref}' + ('' if tested else ', no test') + ')'
    columns = {sec: (f'{cond} minus {ref}', 'p' if tested else 'note')}
    collapsed = all_collapsed(s)
    R, F = [], []

    def add(label, value, against='', note='', table=''):
        if value not in (None, ''):
            R.append(hicpage.reading(label, value, against, section=sec, note=note, table=table))

    def row(key, label, note=''):
        c = comparisons.get(key)
        if c is not None and not isinstance(c, str):
            add(label, _diff(c, cond), _p(c, cond), note=note)
    chosen = str(params.get('class_set') or 'both')
    sets = {'own': [] if collapsed else [('strength_own', 'saddle strength, own E1 classes (each map its layout)')],
            'pooled': [('strength_pooled', 'saddle strength, pooled-map classes (same regions in every map)')],
            'reference': [('strength_baseline', f'saddle strength, fixed {ref} classes (the {ref} layout left)')]}
    order = {'pooled': ('pooled', 'own'), 'reference': ('reference', 'own', 'pooled')}.get(chosen, ('own', 'pooled'))
    for name in order:
        for key, label in sets[name]:
            row(key, label + ('' if chosen in ('both', name) else ' (the other question)'))
    if collapsed:
        row('strength_heldout', 'saddle strength, own E1 held out (classes of one half, contacts of the other)')
    if draws and not collapsed:
        row('strength_own_equal_depth', f'saddle strength, own E1 classes, maps drawn to equal depth (depth ratio '
                                        f'{ratio:.3g}x)' if ratio else 'saddle strength, own E1 classes, equal depth',
            note='depth_draws=1: every compared map drawn to the lowest cis contacts and its own E1 redone on the drawn '
                 'map; the full-depth row minus this one is what depth alone gives')
    row('segregation_pooled', 'A/B contact ratio, pooled-map classes')
    if chosen != 'reference':
        row('strength_baseline', f'saddle strength, fixed {ref} classes')
    row('segregation', f'A/B contact ratio, fixed {ref} classes')
    corner = {b: comparisons.get(f'corner_{b}') for b in CORNER_BLOCKS}
    got = [b for b in CORNER_BLOCKS if not isinstance(corner[b], (str, type(None)))]
    if got:
        add(f'saddle corners on {ref} classes, mean O/E: ' + ' / '.join(got),
            ' / '.join(_diff(corner[b], cond) for b in got), ' / '.join(_p(corner[b], cond) for b in got))
    path = _table(s.get('contact_change'), 'blocks')
    blocks = {}
    for r in (_read(path) if path else []):
        if r.get('scope') == 'genome':
            blocks.setdefault(r['classes_from'], {})[r['block']] = r.get('mean_log2fc')
    for src in (ref, cond):
        if src in blocks:
            add(f'class contacts on {src} classes, log2 O/E', ', '.join(f'{b} {_signed(v)}' for b, v in blocks[src].items()),
                'pooled maps, no test', table='blocks.tsv of class_contact_change')
    if not collapsed:
        bands = {}
        cond_of = {x.name: x.condition for x in s['ok']}
        for label, job in (getattr(s.get('strength_own'), 'jobs', None) or {}).items():
            path = (job.tables or {}).get('strength_by_distance')
            for r in (_read(path) if path and label in cond_of else []):
                if _f(r.get('strength')) is not None and r.get('band'):
                    bands.setdefault(r['band'], {}).setdefault(cond_of[label], []).append(_f(r['strength']))
        change = {b: statistics.median(v[cond]) - statistics.median(v[ref]) for b, v in bands.items()
                  if v.get(ref) and v.get(cond)}
        if 'all' in change:
            turned = [b for b in change if b != 'all' and change[b] * change['all'] < 0]
            add('own-class strength by distance (medians of samples)', ', '.join(f'{b} {v:+.3g}' for b, v in change.items())
                + (f'; other sign than all distances at {", ".join(turned)}' if turned else ''), 'no test',
                table='strength_by_distance.tsv')
    fit = {}
    for c in [ref, cond, *s['others']]:
        v = [_f(r.get('r_with_baseline')) for r in rows if r['condition'] == c]
        if any(x is not None for x in v):
            fit[c] = _span(v)
    if len(fit) >= 2:
        add(f'fit of the {ref} classes: r of E1 with the {ref} baseline', '; '.join(f'{c} {v}' for c, v in fit.items()),
            f'{ref} maps are members of the baseline', table='agreement.tsv of e1_concordance')
    # the class set and statistic: one branch each, with the conclusion this call's spread gives it
    fixed = [('strength_pooled', 'strength, pooled-map classes'), ('segregation_pooled', 'A/B ratio, pooled'),
             ('strength_baseline', f'strength, {ref} classes'), ('segregation', f'A/B ratio, {ref} classes'),
             ('chr_seg_ref_classes', f'(AA+BB)/2AB, {ref} classes'), ('chr_seg_cond_classes', f'(AA+BB)/2AB, {cond} classes')]
    if not collapsed:
        fixed.insert(0, ('strength_own', 'strength, own E1'))
    fixed = [(k, w) for k, w in fixed if not isinstance(comparisons.get(k), (str, type(None)))]
    if len(fixed) > 1:
        words = {k: _change_word(comparisons[k], cond) for k, _ in fixed}
        F.append(hicpage.fork('class set and statistic', 'the change of segregation',
                              [(w, _diff(comparisons[k], cond) + (f', {_p(comparisons[k], cond)}' if tested else ''),
                                words[k]) for k, w in fixed],
                              status='agree' if len(set(words.values())) == 1 else 'open', section=sec,
                              key='segregation:class set',
                              choose_by='the class set the question asks for (class_set: own E1, how each map '
                                        'segregates on its own layout; the reference classes, how much of the '
                                        'reference layout is left, where a low reading is the signal; pooled-map '
                                        'classes, the library\'s sensitivity reading) and the statistic it names'))
    full, equal = comparisons.get('strength_own'), comparisons.get('strength_own_equal_depth')
    if draws and not collapsed and not isinstance(full, (str, type(None))) and not isinstance(equal, (str, type(None))):
        # saddle strength rises with depth: at this depth ratio the data settle the equal-depth branch
        wf, we = _change_word(full, cond), _change_word(equal, cond)
        branches = [('full depth', _diff(full, cond) + (f', {_p(full, cond)}' if tested else ''), wf),
                    ('equal depth', _diff(equal, cond) + (f', {_p(equal, cond)}' if tested else ''), we)]
        kw = dict(section=sec, key='segregation:depth')
        F.append(hicpage.fork('depth of the compared maps (own-class strength)', 'the change of segregation', branches,
                              status='agree', **kw) if wf == we else
                 hicpage.fork('depth of the compared maps (own-class strength)', 'the change of segregation', branches,
                              status='settled', chosen='equal depth',
                              why=f'the compared maps differ {ratio:.3g}x in cis contacts and saddle strength rises with '
                                  'depth; the full-depth change mixes depth into it' if ratio else
                                  'saddle strength rises with depth; the full-depth change mixes depth into it', **kw))
    G = []
    if not collapsed:
        G, F = corners_records(s, comparisons, sec, G, F)
    return R, F, G, sec, columns


def _sign(c, cond):
    e = _f(_prim(c, cond).get('effect'))
    return None if not e else ('up' if e > 0 else 'down')


def _heldout_draws(table, names):
    """The held-out strength of one map in each block draw (hicrun.blocks draws over the chromosomes `names`): per
    direction the ratio of the drawn A-A + B-B corner sums over counts to the A-B ones, both directions averaged."""
    rows = {r['chrom']: r for r in _read(table)}
    each = []
    for d in ('1to2', '2to1'):
        pair = lambda a, b: {c: (_f(r[f'{a}_{d}']) or 0.0, _f(r[f'{b}_{d}']) or 0.0) for c, r in rows.items()}
        intra = hicblocks.draws(pair('intra_sum_genome', 'intra_count_genome'), names)
        ab = hicblocks.draws(pair('ab_sum_genome', 'ab_count_genome'), names)
        each.append([(a / b) / (c / e) if b and c and e else None for (a, b), (c, e) in zip(intra, ab)])
    return [None if None in v else sum(v) / 2 for v in zip(*each)]


def heldout_evidence(s):
    """(direction, why) of the held-out strength change of the condition from the reference, on its own evidence: with
    two or more units a side the replicates (every unit's held-out strength of one condition above every one of the
    other; units as the comparison counts them); else the chromosome-block interval of the difference of the sides' mean
    held-out strength without 0 (the per-chromosome corner sums of compartment_split_half by_chrom.tsv, the chromosomes
    common to every map drawn together, hicrun.blocks). (None, why) when neither sets a direction."""
    split, ref, cond = s.get('split'), s['ref'], s['cond']
    held = {r['sample']: _f(r.get('heldout_strength')) for r in (split.values() if split is not None else ())}
    side = {c: [x for x in s['ok'] if x.condition == c and held.get(x.name) is not None] for c in (ref, cond)}
    if not side[ref] or not side[cond]:
        return None, 'no held-out strength on both sides'
    units = {c: {} for c in side}
    for c, xs in side.items():
        for x in xs:
            units[c].setdefault(x.unit, []).append(held[x.name])
    if all(len(u) >= 2 for u in units.values()):
        h = {c: [sum(v) / len(v) for v in u.values()] for c, u in units.items()}
        n = f'{len(h[cond])} and {len(h[ref])} units'
        if min(h[cond]) > max(h[ref]):
            return 'up', f'every unit\'s held-out strength of {cond} above every one of {ref} ({n})'
        if max(h[cond]) < min(h[ref]):
            return 'down', f'every unit\'s held-out strength of {cond} below every one of {ref} ({n})'
        return None, f'the units\' held-out strengths overlap ({n})'
    tables = {x.name: (split.jobs[x.name].tables or {}).get('by_chrom') for c in side for x in side[c]}
    if not all(tables.values()):
        return None, 'no per-chromosome corner sums'
    common = set.intersection(*[{r['chrom'] for r in _read(p) if _f(r.get('intra_count_genome_1to2'))}
                                for p in tables.values()])
    names = sorted(common)
    if len(names) < hicblocks.FEWEST:
        return None, f'{len(names)} chromosomes common to the maps, too few for blocks'
    per = {x: _heldout_draws(p, names) for x, p in tables.items()}
    mean = lambda c, i: sum(per[x.name][i] for x in side[c]) / len(side[c])
    diff = [mean(cond, i) - mean(ref, i) for i in range(hicblocks.DRAWS)
            if all(per[x][i] is not None for x in per)]
    if len(diff) < hicblocks.DRAWS / 2:
        return None, 'too few block draws with a strength'
    lo, hi = hicblocks.quantile(diff, hicblocks.TAIL), hicblocks.quantile(diff, 1 - hicblocks.TAIL)
    why = f'chromosome-block 95 % interval of the held-out difference [{lo:+.3g}, {hi:+.3g}] over {len(names)} chromosomes'
    return ('up' if lo > 0 else 'down' if hi < 0 else None), why


def corners_records(s, comparisons, sec, G, F):
    """(gates, forks) of the corners chosen on the map read. Corners chosen on the reads they are then read on carry
    those reads' noise (the in-sample reading I runs high); corners chosen on the other half of the reads (held-out, H)
    are diluted by the half's own noise (H runs low): the change lies between them. Own E1 and H changes of one sign
    agree. Of opposite sign the own direction is vetoed (a design gate), and the held-out direction stands only on its
    own evidence (heldout_evidence); without it the change is read as no difference. I, from the same half as H, is
    listed beside: the same-depth check that the sign turns with the selection, not with depth."""
    cond, ref = s['cond'], s['ref']
    own, held, ins = (comparisons.get(k) for k in ('strength_own', 'strength_heldout', 'strength_insample'))
    if isinstance(own, (str, type(None))) or isinstance(held, (str, type(None))):
        return G, F
    so, sh = _sign(own, cond), _sign(held, cond)
    branches = [('own', _diff(own, cond), so or ''),
                ('in-sample half', _diff(ins, cond) if not isinstance(ins, (str, type(None))) else 'not compared'),
                ('held-out', _diff(held, cond), sh or '')]
    kw = dict(section=sec, key='segregation:corners chosen')
    by, changes = 'corners chosen on the map read, or on the other half of its reads', 'sign of the change'
    if so == sh or not so or not sh:
        F.append(hicpage.fork(by, changes, branches, status='agree' if so == sh else 'open', **kw))
        return G, F
    found, evidence = heldout_evidence(s)
    if found == sh:
        F.append(hicpage.fork(by, changes, branches, status='settled', chosen='held-out',
                              why=f'own E1 and held-out corners give opposite signs; {evidence}', **kw))
    else:
        branches.append(('no difference', 'own and held-out of opposite sign, the held-out direction without evidence',
                         'no difference'))
        F.append(hicpage.fork(by, changes, branches, status='settled', chosen='no difference',
                              why=f'own E1 and held-out corners give opposite signs and the held-out direction has no '
                                  f'evidence of its own ({evidence}): the change lies between the held-out (diluted) '
                                  'and the in-sample (selected) reading, which hold 0 between them', **kw))
    G.append(hicpage.gate('design', OWN_CORNERS,
                          f'{cond} minus {ref} saddle strength on own E1 {_diff(own, cond)}, with corners chosen on the '
                          f'other half of the reads {_diff(held, cond)}: opposite signs',
                          'the own-E1 direction is the corners following each map\'s own noise, not read',
                          'read {F:segregation:corners chosen}', measure='compartment_strength'))
    return G, F


def segregation_steps(hic, ds, s, params, query):
    """The segregation's steps on top of setup(): the condition and pooled baselines, the A/B contact ratio and the
    saddle strength on each class set (own E1, pooled, reference), the class contacts; the own-class
    strength redone at equal depth where the maps differ much in depth (draws_of)."""
    common, ref, cond = s['common'], s['ref'], s['cond']
    s['base_cond'] = hic.measure('compartment_baseline', ds, samples=s['cond_s'], label='condition', **common)
    # one map pooled over both compared conditions, each drawn to equal cis contacts (compartment_baseline): the
    # library's sensitivity reading of which condition chose the corners
    s['base_all'] = hic.measure('compartment_baseline', ds, samples=s['ref_s'] + s['cond_s'], label='pooled', **common)
    s['ratio'] = depth_ratio(s['e1'], s['ref_s'] + s['cond_s'])
    s['draws'] = draws_of(params, s['ratio'])
    ok = s['ok']
    out = {'baseline_condition': s['base_cond'], 'baseline_pooled': s['base_all']}
    out['ab_ratio'] = hic.measure('ab_contact_ratio', ds, samples=ok, classes=s['base_ref'], **common)
    out['ab_ratio_pooled'] = hic.measure('ab_contact_ratio', ds, samples=ok, classes=s['base_all'], label='pooled',
                                         **common)
    out['strength_own'] = s['strength_own'] = hic.measure(
        'compartment_strength', ds, samples=ok, track=s['e1'], label='own',
        **({'depth_draws': 1} if s['draws'] else {}), **common)
    out['strength_pooled'] = hic.measure('compartment_strength', ds, samples=ok, track=s['base_all'], label='pooled',
                                         **common)
    out['strength_baseline'] = hic.measure('compartment_strength', ds, samples=ok, track=s['base_ref'],
                                           label='baseline', **common)
    out['contact_change'] = s['contact_change'] = hic.measure(
        'class_contact_change', ds, samples=s['ref_s'] + s['cond_s'], classes={ref: s['base_ref'], cond: s['base_cond']},
        plot_chrom=params.get('contact_chrom', 'first'), reference=ref, condition=cond, **common)
    for step, res in out.items():
        _check(hic, step, res, query)
    return out


def segregation_rows(ds, s, results):
    """The per-sample values of the segregation."""
    table = base_rows(ds, s['ok'], s['ref_s'] + s['cond_s'])
    put = lambda step, col, key: [table[r['sample']].__setitem__(key, r.get(col, '')) for r in results[step].values()
                                  if r['sample'] in table]
    put('ab_ratio', 'segregation', 'segregation')
    put('ab_ratio_pooled', 'segregation', 'segregation_pooled')
    for step in ('strength_own', 'strength_pooled', 'strength_baseline'):
        put(step, 'strength', step)
    put('strength_own', 'strength_equal_depth', 'strength_own_equal_depth')
    for b in CORNER_BLOCKS:
        put('strength_baseline', b, f'corner_{b}')
    path = _table(s['conc'], 'agreement')
    for r in (_read(path) if path else []):
        if r['sample'] in table:
            table[r['sample']]['r_with_baseline'] = r.get('r_with_reference', '')
    for r in results['contact_change'].values():
        if r['sample'] in table:
            table[r['sample']][f'chr_seg_{"ref" if r["classes_from"] == s["ref"] else "cond"}_classes'] = \
                r.get('segregation_ratio', '')
    if s['split'] is not None:
        for r in s['split'].values():
            if r['sample'] in table:
                table[r['sample']]['strength_heldout'] = r.get('heldout_strength', '')
                table[r['sample']]['strength_insample'] = r.get('insample_strength', '')
    return table


SEGREGATION_METRICS = ('strength_own', 'strength_own_equal_depth', 'strength_pooled',
                       'segregation_pooled', 'segregation', 'strength_baseline', 'strength_heldout', 'strength_insample', 'chr_seg_ref_classes',
                       'chr_seg_cond_classes', *[f'corner_{b}' for b in CORNER_BLOCKS])


# ---------------------------------------------------------------------------------------------------------- parts
# a chromosome that is itself an object of the question is no draw of one genome: each homolog contig of a phased map
# (registry contig_base: chrXmat and chrXpat are both chrX) and each sex chromosome beside the autosomes is a part of its
# own, read apart beside the pooled readings

def parts_of(ds, s):
    """([(part, [chromosomes])], {base: [homolog contigs given together]}) of the chromosomes the call read."""
    base = {str(k): str(v) for k, v in ((getattr(ds, 'record', None) or {}).get('contig_base') or {}).items()}
    path = _table(s['conc'], 'consensus_bins')
    chroms = list(dict.fromkeys(r['chrom'] for r in _read(path))) if path else []
    homologs = {}
    for c in chroms:
        if c in base:
            homologs.setdefault(base[c], []).append(c)
    homologs = {b: cs for b, cs in homologs.items() if len(cs) > 1}
    paired = {c for cs in homologs.values() for c in cs}
    auto = [c for c in chroms if c not in paired and hicresult.AUTOSOME.match(base.get(c, c))]
    own = [c for c in chroms if c in paired or hicresult.SEX_CHROMOSOME.match(base.get(c, c))]
    if not homologs and not (own and auto):
        return [], homologs
    return ([('autosomes', auto)] if auto else []) + [(c, [c]) for c in own], homologs


def _part_r(conc, members, ref, cond):
    """Median over the {cond} vs {ref} pairs of the per-chromosome E1 r (by_chrom.tsv) over a part's chromosomes."""
    path = _table(conc, 'by_chrom')
    cond_of = {}
    for r in _pairs(conc):
        cond_of[r['sample_a']], cond_of[r['sample_b']] = r['condition_a'], r['condition_b']
    per = {}
    for r in (_read(path) if path else []):
        v = _f(r.get('pearson'))
        if r['chrom'] in members and v is not None and {cond_of.get(r['sample_a']), cond_of.get(r['sample_b'])} == {ref, cond}:
            per.setdefault((r['sample_a'], r['sample_b']), []).append(v)
    return statistics.median(statistics.median(v) for v in per.values()) if per else None


def parts_records(ds, s):
    """(readings, gates, forks) of the parts: per part its switches and E1 r; homolog contigs given
    together are a design gate; a sex chromosome whose switches lean against the autosomes' is an open fork."""
    parts, homologs = parts_of(ds, s)
    if not parts:
        return [], [], []
    ref, cond = s['ref'], s['cond']
    why = ('; '.join(f'{" and ".join(cs)} are the copies of {b}' for b, cs in homologs.items())
           or 'sex chromosomes beside the autosomes')
    sec = f'parts (read apart: {why})'
    m = mean_switches(s['conc'], ref, cond)
    blocks = (m[2] if m else None) or {}
    R = []
    for name, members in parts:
        bits = []
        if m:
            got = {c: tuple(blocks[c]) for c in members if c in blocks}
            ab, ba = sum(v[0] for v in got.values()), sum(v[1] for v in got.values())
            bits.append(f'switches {dir_text(ab, ba, got)}' if len(members) > 1 else
                        f'switches {ab:,} / {ba:,} (one chromosome, no draws)')
        r1 = _part_r(s['conc'], members, ref, cond)
        if r1 is not None:
            bits.append(f'E1 r {r1:.3f}')
        if bits:
            R.append(hicpage.reading(name + (f' ({len(members)} chromosomes)' if len(members) > 1 else ''),
                                     '; '.join(bits), section=sec))
    gates = [hicpage.gate('design', f'homolog contigs of {b} pooled',
                          f'{", ".join(cs)} are read as two chromosomes of one genome (genome-wide strength, median r, '
                          'chromosome draws)', 'a pooled value mixes the copies and a draw over two copies is no interval',
                          'read the parts rows, or call once per copy (chroms=[<one copy>])', n=len(cs), unit='contigs',
                          items=cs) for b, cs in homologs.items()]
    forks = []
    lean = hicresult.sex_lean({c: tuple(v) for c, v in blocks.items()}) if blocks and not homologs else None
    if lean:
        forks.append(hicpage.fork(
            'sex chromosomes with the autosomes', 'switch direction',
            [('every chromosome given', 'the readings above'), ('read apart', 'the parts rows')],
            facts=['; '.join(f'{c} A->B {x} against B->A {y}' for c, x, y in lean['sex'])
                   + f' (the other way); autosomes {lean["autosomes"][0]} against {lean["autosomes"][1]}'],
            section=sec, key='parts:sex',
            choose_by='whether the question reads the sex chromosomes; chroms=autosomes reads the autosomes alone'))
    return R, gates, forks


# ------------------------------------------------------------------------------------------------------- the page

def page_result(hic, name, folder, ds, params, s, results, rows, comparisons, switching=True, segregation=None,
                more=()):
    """The QueryResult of a compartment query: the switching section (switching=True), the segregation section
    (`segregation`: its comparisons are in `comparisons`), the switch direction, the regions whose compared axes are
    different structures (one line; left out of every count), the other conditions, the parts; the detail of REPORT.md:
    the A/B axis (regions of different structures, axes that are no checkerboard) and the per-sample values."""
    readings, forks, gates, columns = [], [], [], {}
    first = ''
    collapsed = all_collapsed(s)
    fixed = comparisons.get('strength_baseline') if collapsed and not segregation else None   # else a segregation row
    if switching:
        R, first = switching_records(s, rows, comparisons, fixed=fixed if not isinstance(fixed, str) else None)
        readings += R
    if segregation:
        R, F, G, sec, cols = segregation_records(s, rows, comparisons, params, s.get('draws', 0), s.get('ratio'))
        readings += R
        forks += F
        gates += G
        columns.update(cols)
        first = first or sec
    gate = no_switch_gate(s)
    if switching and gate is None:
        R, F = direction_records(s, first)
        readings += R
        forks += F
    if gate is not None:
        gates.insert(0, gate)
    elif (structure := structure_reading(s, first)) is not None:
        readings.append(structure)
    steps = getattr(s.get('e1'), 'jobs', None) or {}
    actions = [(sample, row) for sample, job in steps.items()
               for path in [getattr(job, 'tables', {}).get('axes')] if path and Path(path).is_file()
               for row in _read(path) if row.get('two_block_action')]
    if actions:
        readings.append(hicpage.reading('autosomal two-block axes',
                                       '; '.join(f'{sample} {r["region"]}: {r["two_block_action"]}' for sample, r in actions),
                                       section=first, table='axes.tsv of compartment_eigenvector'))
    R, _ = others_records(s)
    readings += R
    R, pg, pf = parts_records(ds, s)
    readings += R
    gates += pg
    forks += pf
    keys = ('strength_pooled', 'segregation_pooled', 'switched_to_ref_samples') if segregation else \
        ('r_to_ref_samples', 'switched_to_ref_samples', 'direction_to_ref_samples')
    detail = ['## Per-sample values', '', f'{folder / "values.tsv"} (one row per sample; the steps\' result files in '
              'steps.tsv)', '']
    return hic.QueryResult(name, folder, results, gates=gates, readings=readings, forks=forks,
                           design=design_text(rows, comparisons, s['ref'], s['cond'], keys),
                           subject=subject_text(ds, params, s['ref'], s['cond']), columns=columns, more=list(more),
                           detail='\n'.join(detail), compared=(s['ref'], s['cond']))


def steps_of(s):
    """The steps setup() ran, by name (QueryResult.results)."""
    out = {'e1': s['e1'], 'baseline_reference': s['base_ref'], 'concordance': s['conc']}
    if s['split'] is not None:
        out['split'] = s['split']
    return out
