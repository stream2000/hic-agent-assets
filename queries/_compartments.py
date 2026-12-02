"""The code the A/B compartment queries share (compartment_switching, compartment_segregation and compartment_comparison,
which runs both). Not a query (no definition): each query loads it by path. Host-side Python only: every number comes
from a measure's recipe in its image or from hicrun.compare, and every gate from a measure's declared problems; this
file runs the steps, binds their tables into the per-sample values, and gives the decision page as records (gates,
readings, forks: hicrun.page).

What the measures settle, the page reads and does not redo:
  - the other A/B axis is compartment_eigenvector axis=genes (with genes=) or axis=gc, and e1_concordance on those
    tracks says per map whether the two compared maps take different vectors and the r of each axis there;
  - an E1 that no longer follows the reference (e1_concordance kappa gate) is read on the reference's fixed classes,
    never as switches;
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
COLLAPSED = 'samples whose E1 no longer follows the reference'
AT_CHANCE = 'samples switching at chance on split halves'
OFF_GENE_AXIS = ('depends on choice', 'regions', 'compartment_eigenvector')
OTHER_VECTOR = ('depends on choice', 'regions', 'e1_concordance')
OWN_CORNERS = ('design', 'corners chosen on the map they are read on', 'compartment_strength')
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


def _split_samples(mode, ok, ref, cond, others):
    """The samples whose maps are split in halves: auto = every sample of a compared condition with one unit (no
    replicate gives its reproducibility), all, or none."""
    mode = str(mode or 'auto').lower()
    if mode in ('none', 'off', 'false'):
        return []
    conds = [ref, cond] + list(others)
    if mode == 'all':
        return [s for s in ok if s.condition in conds]
    if mode != 'auto':
        raise ValueError(f'split_half is auto, all or none, got {mode!r}')
    units = {c: {s.unit for s in ok if s.condition == c} for c in conds}
    return [s for s in ok if s.condition in conds and len(units[s.condition]) == 1]


def setup(hic, ds, params, query):
    """The steps both questions read: E1 of every sample, the same maps on the other axis (axis=genes with genes=,
    else axis=gc), the reference baseline, the split halves (split_half) and the concordance of E1 with the halves,
    regions and min_delta given; and the concordance on the other axis. One job each when both queries run them."""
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
    axis = 'genes' if genes else 'gc'
    e1_axis = _check(hic, 'compartment_eigenvector (other axis)', hic.measure(
        'compartment_eigenvector', ds, samples=ok, axis=axis, label=f'axis_{axis}', **common, **genes), query)
    ref_s, cond_s = [s for s in ok if s.condition == ref], [s for s in ok if s.condition == cond]
    baseline_reference = _check(hic, 'compartment_baseline', hic.measure(
        'compartment_baseline', ds, samples=ref_s, label='reference', **common), query)
    split_s = _split_samples(params.get('split_half', 'auto'), ok, ref, cond, others)
    split = _check(hic, 'compartment_split_half', hic.measure(
        'compartment_split_half', ds, samples=split_s, resolution=common['resolution'], chroms=common['chroms']),
        query) if split_s else None
    scope = {k: params[k] for k in ('regions', 'min_delta') if params.get(k) not in (None, '')}
    concordance = _check(hic, 'e1_concordance', hic.measure(
        'e1_concordance', ds, samples=ok, tracks=e1, reference=baseline_reference, reference_condition=ref,
        **({'halves': split} if split is not None else {}), **scope), query)
    concordance_axis = _check(hic, 'e1_concordance (other axis)', hic.measure(
        'e1_concordance', ds, samples=ok, tracks=e1_axis, reference=baseline_reference, reference_condition=ref,
        label=f'axis_{axis}'), query)
    names = {s.name for s in cond_s}
    # E1 that no longer follows the reference on either axis has lost the pattern; one that does on the other axis
    # takes another vector in some region (the A/B axis fork reads it), not a loss of the pattern
    lost = set(_items(concordance_axis, COLLAPSED))
    return dict(ref=ref, cond=cond, others=others, common=common, ok=ok, ref_s=ref_s, cond_s=cond_s, e1=e1,
                e1_axis=e1_axis, axis=axis, base_ref=baseline_reference, split=split, conc=concordance,
                conc_axis=concordance_axis,
                collapsed=[x for x in _items(concordance, COLLAPSED) if x in names and x in lost],
                at_chance=[x for x in _items(concordance, AT_CHANCE) if x in names])


def all_collapsed(s):
    """Whether every sample of the compared condition has an E1 that no longer follows the reference on either axis
    (e1_concordance kappa gate on E1 and on the other axis)."""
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

def mean_switches(conc, ref, cond):
    """(A->B, B->A, {chromosome: [A->B, B->A]}, A bins, B bins) on the condition means of E1 (consensus_bins.tsv
    mean_E1_*): every bin with a mean in both conditions; a bin starts A (B) on the reference mean. None without it."""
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
        if x > 0:
            na += 1
            if y < 0:
                ab += 1
                blocks.setdefault(r['chrom'], [0, 0])[0] += 1
        else:
            nb += 1
            if y > 0:
                ba += 1
                blocks.setdefault(r['chrom'], [0, 0])[1] += 1
    return ab, ba, blocks, na, nb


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

def axis_name(s):
    return 'gene axis' if s['axis'] == 'genes' else 'GC axis'


def axis_match(s):
    """The maps of the compared condition whose axis takes another vector than a compared reference map in some
    region (e1_concordance on the other axis, by_sample), with the r of the two maps there on E1 and on the other
    axis, and the verdict: 'other' when the other axis correlates more there in every such map (E1 sets two patterns
    against each other), 'E1' when E1 does in every one, None when they differ or no map takes another vector."""
    rows = [r for r in s['conc_axis'].values() if r.get('condition') == s['cond'] and (_f(r.get('regions_other_vector')) or 0) > 0
            and _f(r.get('r_other_vector')) is not None and _f(r.get('r_other_vector_E1')) is not None]
    higher = [_f(r['r_other_vector']) > _f(r['r_other_vector_E1']) for r in rows]
    verdict = ('other' if rows and all(higher) else 'E1' if rows and not any(higher) else None)
    return rows, verdict


def moot(s, obj, text, means):
    """The e1_concordance validity gate (`obj`) of every condition sample, as the query reads it: no switch is read
    for them, so the choice of A/B axis for their switches is moot (it reads the steps' axis problems, which open no
    fork of their own). It merges with the measure's own gate."""
    items = s['collapsed'] if obj == COLLAPSED else s['at_chance']
    return hicpage.gate('validity', obj, text, f'{means}: no switch and no A/B axis of switches is read for them',
                        'read how much of the reference pattern they keep on the reference\'s fixed classes '
                        '(compartment_strength grouping=baseline)', n=len(items), unit='samples', items=items,
                        measure='e1_concordance', reads=[OFF_GENE_AXIS, OTHER_VECTOR])


def axis_records(s, comparisons, section, strength=None):
    """(fork, gate) of the A/B axis: on E1 and on the other axis, the switching on the condition means (direction from
    chromosome draws, switched share) and the own-class strength (`strength`: (E1 key, other-axis key) of the
    comparisons), with the r of the compared maps where they take different vectors. A branch names its conclusion
    (the direction, the strength's change), so a fork whose branches reach other conclusions is never agree: E1 that
    fails where the maps take different vectors (the other axis correlates more there in every map) is a validity gate
    and an open fork; E1 that compares the more alike vectors in every map settles a fork whose conclusion moves (the
    other axis sets orthogonal vectors against each other there); maps that differ leave it open. None, None when the
    condition's E1 no longer follows the reference on either axis: no fork, and the validity gate reads the steps' axis
    problems (moot). Where every condition sample switches at chance on split halves, the branches carry no switch
    direction (no switch to give one), and with no strength and no map on another vector there is no fork either."""
    ref, cond, name = s['ref'], s['cond'], axis_name(s)
    if all_collapsed(s):
        return None, moot(s, COLLAPSED, f'E1 of {", ".join(s["collapsed"])} no longer follows {ref} on E1 nor on the '
                                        f'{name}', 'their sign changes read the loss of the pattern')
    rows, verdict = axis_match(s)
    has = strength and all(not isinstance(comparisons.get(k), (str, type(None))) for k in strength)
    noise = at_chance(s)
    if noise and not has and not rows:
        return None, moot(s, AT_CHANCE, f'{", ".join(s["at_chance"])} switch at chance on split halves',
                          'no switch reproduces on both halves')
    branches, said = [], []
    for conc, key, r_col, sw_col, label in ((s['conc'], strength[0] if has else None, 'r_other_vector_E1',
                                             'switched_other_vector_E1', 'E1 (axis used)'),
                                            (s['conc_axis'], strength[1] if has else None, 'r_other_vector',
                                             'switched_other_vector', name)):
        bits, words = [], []
        m = None if noise else mean_switches(conc, ref, cond)
        if m is not None:
            ab, ba, blocks, na, nb = m
            bits.append(f'{dir_text(ab, ba, blocks)}; {_pct((ab + ba) / (na + nb) if na + nb else None)} switched')
            words.append(side(ab, ba, blocks))
        if key:
            c = comparisons[key]
            bits.append(f'own-class strength {_diff(c, cond)}' + (f', {_p(c, cond)}' if _tested(c, cond) else ''))
            words.append(f'strength {_change_word(c, cond)}')
        if rows:
            bits.append(f'where the maps take different vectors: r {_span([_f(r[r_col]) for r in rows])}, '
                        f'{_span([_f(r[sw_col]) for r in rows], _pct)} switched')
        branches.append((label, '; '.join(bits), ', '.join(w for w in words if w)))
        said.append(', '.join(w for w in words if w))
    moved = said[0] != said[1]
    if has and not moved and _outside(comparisons[strength[0]], cond, _f(_prim(comparisons[strength[1]], cond).get('effect'))):
        moved, branches[1] = True, (*branches[1][:2], branches[1][2] + ', strength beyond the E1 interval')
    facts = []
    if rows:
        facts.append(f'the maps take different vectors in {_span([_f(r["regions_other_vector"]) for r in rows], lambda x: f"{x:.0f}")}'
                     f' of {_span([_f(r["regions_compared"]) for r in rows], lambda x: f"{x:.0f}")} regions '
                     f'({", ".join(r["sample"] for r in rows[:3])}{", ..." if len(rows) > 3 else ""}); r there higher on '
                     f'the {name} than on E1 in {sum(_f(r["r_other_vector"]) > _f(r["r_other_vector_E1"]) for r in rows)} '
                     f'of {len(rows)}')
    facts.append('anchor: ' + ('genes per bin (genes=)' if s['axis'] == 'genes' else
                               'GC only (no genes=): GC marks A only in genomes with strong GC isochores'))
    kw = dict(facts=facts, section=section, key='axis', reads=[OFF_GENE_AXIS, OTHER_VECTOR],
              choose_by='the question\'s A/B definition; where the maps take different vectors, the axis whose two maps '
                        'correlate there compares one pattern (one map\'s eigenvectors are orthogonal)',
              table='REPORT.md: the other axis')
    changes = ' and '.join((['switch direction'] if not noise else []) + (['own-class strength'] if has else [])) \
        or 'the readings where the maps take different vectors'
    gate = None
    if verdict == 'other':
        fork = hicpage.fork('A/B axis', changes, branches, **kw)
        r3 = lambda x: f'{x:.3f}'
        gate = hicpage.gate(
            'validity', 'A/B axis E1 where the compared maps take different vectors',
            f'E1 of the two maps there has r {_span([_f(r["r_other_vector_E1"]) for r in rows], r3)} '
            f'({_span([_f(r["switched_other_vector_E1"]) for r in rows], _pct)} switched), the {name} r '
            f'{_span([_f(r["r_other_vector"]) for r in rows], r3)} '
            f'({_span([_f(r["switched_other_vector"]) for r in rows], _pct)}); see {{F:axis}}',
            'E1 sets two different vectors against each other there, so its switches and own classes there are no '
            'change of one pattern', 'read {F:axis} (compartment_eigenvector axis=genes or gc gives the other axis)',
            n=len(rows), unit='maps', items=[r['sample'] for r in rows], facts={'verdict': 'other', 'axis': name},
            table='REPORT.md: the other axis')
    elif verdict == 'E1' and moved:
        fork = hicpage.fork('A/B axis', changes, branches, status='settled', chosen='E1 (axis used)',
                            why=f'where the maps take different vectors the {name} compares orthogonal vectors (r '
                                f'{_span([_f(r["r_other_vector"]) for r in rows])}) and E1 one pattern (r '
                                f'{_span([_f(r["r_other_vector_E1"]) for r in rows])}): read on the {name} the '
                                f'conclusion would be {branches[1][2]}', **kw)
    elif moved or (verdict is None and rows):
        fork = hicpage.fork('A/B axis', changes, branches, **kw)
    else:
        fork = hicpage.fork('A/B axis', changes, branches, status='agree', **kw)
    return fork, gate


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


def switching_records(s, rows, comparisons, fixed=None, with_axis=True):
    """(readings, section) of the switching: retention by starting class and the switched share on the condition means
    (with one sample a condition, its sign), the ruler of libraries of one unit, the criterion against the reference
    samples (compare), the label exchange, where the switches sit, the switches every sample shows, the E1 r, the split
    halves against chance, the scoped switching (regions=, min_delta=). A condition whose E1 no longer follows the
    reference (kappa gate) reads no switches: its E1 r and kappa, and the strength on the reference's fixed classes
    (`fixed`: the comparison of that strength)."""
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
        add('switching not read', f'E1 of {cond} no longer follows {ref}: kappa '
            f'{_span([_f(r.get("kappa_to_reference")) for r in mine], lambda x: f"{x:.2f}")}, E1 r '
            f'{_span([_f(r.get("mean_r_to_reference")) for r in mine])} (Problems): its sign changes read the loss of '
            'the pattern, not switches', table='by_sample.tsv of e1_concordance')
        if fixed is not None:
            add(f'saddle strength on the fixed {ref} classes', f'{cond} minus {ref} {_diff(fixed, cond)}',
                _p(fixed, cond), note=f'every map read on the {ref} baseline classes (compartment_strength grouping '
                                      'baseline): how much of the reference pattern the condition keeps')
        add('E1 r per chromosome (median)', r_groups(conc, ref, cond), table='pairs.tsv of e1_concordance')
        return R, sec
    m = mean_switches(conc, ref, cond)
    if m is not None:
        ab, ba, blocks, na, nb = m
        add('A stay A / B stay B', f'{_pct(1 - ab / na if na else None)} of {na:,} ({ab:,} A->B) / '
                                   f'{_pct(1 - ba / nb if nb else None)} of {nb:,} ({ba:,} B->A)')
        add('switched, all bins', f'{_pct((ab + ba) / (na + nb) if na + nb else None)} ({ab + ba:,} of {na + nb:,})',
            'at chance on split halves (Problems)' if s['at_chance'] else '')
        if not with_axis:
            add('switch direction (A->B / B->A)', dir_text(ab, ba, blocks))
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
                                 'E1 no longer follows the reference (Problems)' if gated & {r['sample'] for r in mine}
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
    conclusion). A condition whose E1 no longer follows the reference is read on fixed classes only (its own E1 has no
    A/B to segregate)."""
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
    own = [] if collapsed else [('strength_own', 'saddle strength, own E1 classes (each map its layout)')]
    pooled = [('strength_pooled', 'saddle strength, pooled-map classes (same regions in every map)')]
    for key, label in (pooled + own if chosen == 'pooled' else own + pooled):
        row(key, label + ('' if chosen in ('both', key.split('_')[1]) else ' (the other question)'))
    if draws and not collapsed:
        row('strength_own_equal_depth', f'saddle strength, own E1 classes, maps drawn to equal depth (depth ratio '
                                        f'{ratio:.3g}x)' if ratio else 'saddle strength, own E1 classes, equal depth',
            note='depth_draws=1: every compared map drawn to the lowest cis contacts and its own E1 redone on the drawn '
                 'map; the full-depth row minus this one is what depth alone gives')
    row('segregation_pooled', 'A/B contact ratio, pooled-map classes')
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
                              choose_by='the class set the question asks for (class_set: own E1 and pooled-map classes '
                                        'answer two questions) and the statistic it names; fixed reference classes '
                                        'favour the reference'))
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
    if not collapsed and not isinstance(comparisons.get('strength_heldout'), (str, type(None))) and \
            not isinstance(comparisons.get('strength_own'), (str, type(None))):
        a, b = comparisons['strength_own'], comparisons['strength_heldout']
        wa, wb = _change_word(a, cond), _change_word(b, cond)
        F.append(hicpage.fork('corners chosen on the map read, or on the other half of its reads', 'sign of the change',
                              [('own', _diff(a, cond), wa), ('held-out (half depth, lower by construction)',
                                                             _diff(b, cond), wb)],
                              status='agree' if wa == wb else 'open', section=sec, key='segregation:corners chosen',
                              reads=[OWN_CORNERS]))
    return R, F, sec, columns


def segregation_steps(hic, ds, s, params, query):
    """The segregation's steps on top of setup(): the condition and pooled baselines, the A/B contact ratio and the
    saddle strength on each class set (own E1, the other axis, pooled, reference), the class contacts; the own-class
    strength redone at equal depth where the maps differ much in depth (draws_of)."""
    common, ref, cond = s['common'], s['ref'], s['cond']
    s['base_cond'] = hic.measure('compartment_baseline', ds, samples=s['cond_s'], label='condition', **common)
    # the selection-independent track: one map pooled over both compared conditions, so no condition alone chose the
    # A/B bins every sample is read on
    s['base_all'] = hic.measure('compartment_baseline', ds, samples=s['ref_s'] + s['cond_s'], label='pooled', **common)
    s['ratio'] = depth_ratio(s['e1'], s['ref_s'] + s['cond_s'])
    s['draws'] = draws_of(params, s['ratio'])
    ok = s['ok']
    out = {'baseline_condition': s['base_cond'], 'baseline_pooled': s['base_all']}
    out['ab_ratio'] = hic.measure('ab_contact_ratio', ds, samples=ok, classes=s['base_ref'], **common)
    out['ab_ratio_pooled'] = hic.measure('ab_contact_ratio', ds, samples=ok, classes=s['base_all'], label='pooled',
                                         **common)
    out['strength_own'] = s['strength_own'] = hic.measure(
        'compartment_strength', ds, samples=ok, track=s['e1'], grouping='own', label='own',
        **({'depth_draws': 1} if s['draws'] else {}), **common)
    out['strength_own_axis'] = hic.measure('compartment_strength', ds, samples=ok, track=s['e1_axis'], grouping='own',
                                           label=f'own_{s["axis"]}', **common)
    out['strength_pooled'] = hic.measure('compartment_strength', ds, samples=ok, track=s['base_all'], grouping='pooled',
                                         label='pooled', **common)
    out['strength_baseline'] = hic.measure('compartment_strength', ds, samples=ok, track=s['base_ref'],
                                           grouping='baseline', label='baseline', **common)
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
    for step in ('strength_own', 'strength_own_axis', 'strength_pooled', 'strength_baseline'):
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
    return table


SEGREGATION_METRICS = ('strength_own', 'strength_own_axis', 'strength_own_equal_depth', 'strength_pooled',
                       'segregation_pooled', 'segregation', 'strength_baseline', 'strength_heldout', 'chr_seg_ref_classes',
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
    """(readings, gates, forks) of the parts: per part its switches and E1 r on both axes; homolog contigs given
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
        r1, r2 = _part_r(s['conc'], members, ref, cond), _part_r(s['conc_axis'], members, ref, cond)
        if r1 is not None:
            bits.append(f'E1 r {r1:.3f}' + (f', {axis_name(s)} {r2:.3f}' if r2 is not None else ''))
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

def axis_report(s):
    """REPORT.md lines of the other axis: per map where the compared maps take different vectors, and the regions the
    other axis takes another vector than E1 in (each map's axes.tsv, with the A share of the vector taken)."""
    rows, verdict = axis_match(s)
    out = [f'## The other axis ({axis_name(s)})', '',
           f'Where the compared maps take different vectors (e1_concordance axis={s["axis"]}, by_sample.tsv; '
           f'verdict: {verdict or "none"}):', '', '| sample | regions | of | r on the other axis | r on E1 | switched on '
           'the other axis | switched on E1 |', '|---|---|---|---|---|---|---|']
    out += [f'| {r["sample"]} | {r["regions_other_vector"]} | {r["regions_compared"]} | {_fmt(r["r_other_vector"], 3)} | '
            f'{_fmt(r["r_other_vector_E1"], 3)} | {_pct(r["switched_other_vector"])} | '
            f'{_pct(r["switched_other_vector_E1"])} |' for r in rows] or ['| (none) | | | | | | |']
    taken = []
    for label, job in s['e1_axis'].jobs.items():
        path = (job.tables or {}).get('axes')
        for r in (_read(path) if path and Path(path).is_file() else []):
            if r.get('chosen') not in (None, '', 'E1'):
                taken.append(f'{label} {r["region"]} {r["chosen"]}' + (f' (A share {_pct(r.get("A_share"))})'
                                                                       if _f(r.get('A_share')) is not None else ''))
    out += ['', f'Regions where the {axis_name(s)} takes another vector than E1 ({len(taken)}): '
            + ('; '.join(taken[:40]) + (f'; +{len(taken) - 40} more (axes.tsv)' if len(taken) > 40 else '')
               if taken else 'none'), '']
    return out


def page_result(hic, name, folder, ds, params, s, results, rows, comparisons, switching=True, segregation=None,
                more=()):
    """The QueryResult of a compartment query: the switching section (switching=True), the segregation section
    (`segregation`: its comparisons are in `comparisons`), the A/B axis fork (one for both), the other conditions, the
    parts; the detail of REPORT.md: the other axis and the per-sample values."""
    readings, forks, gates, columns = [], [], [], {}
    first = ''
    collapsed = all_collapsed(s)
    fixed = comparisons.get('strength_baseline') if collapsed and not segregation else None   # else a segregation row
    if switching:
        R, first = switching_records(s, rows, comparisons, fixed=fixed if not isinstance(fixed, str) else None)
        readings += R
    if segregation:
        R, F, sec, cols = segregation_records(s, rows, comparisons, params, s.get('draws', 0), s.get('ratio'))
        readings += R
        forks += F
        columns.update(cols)
        first = first or sec
    strength = ('strength_own', 'strength_own_axis') if segregation else None
    fork, gate = axis_records(s, comparisons, first, strength)
    if fork is None and switching and not collapsed and not at_chance(s):
        m = mean_switches(s['conc'], s['ref'], s['cond'])
        if m is not None:
            readings.append(hicpage.reading('switch direction (A->B / B->A)', dir_text(*m[:3]), section=first))
    if fork is not None:
        forks.insert(0, fork)
    if gate is not None:
        gates.insert(0, gate)
    R, _ = others_records(s)
    readings += R
    R, pg, pf = parts_records(ds, s)
    readings += R
    gates += pg
    forks += pf
    keys = ('strength_pooled', 'segregation_pooled', 'switched_to_ref_samples') if segregation else \
        ('r_to_ref_samples', 'switched_to_ref_samples', 'direction_to_ref_samples')
    detail = axis_report(s) + ['## Per-sample values', '', f'{folder / "values.tsv"} (one row per sample; the '
                                                                 'steps\' result files in steps.tsv)', '']
    return hic.QueryResult(name, folder, results, gates=gates, readings=readings, forks=forks,
                           design=design_text(rows, comparisons, s['ref'], s['cond'], keys),
                           subject=subject_text(ds, params, s['ref'], s['cond']), columns=columns, more=list(more),
                           detail='\n'.join(detail), compared=(s['ref'], s['cond']))


def steps_of(s):
    """The steps setup() ran, by name (QueryResult.results)."""
    out = {'e1': s['e1'], 'e1_axis': s['e1_axis'], 'baseline_reference': s['base_ref'], 'concordance': s['conc'],
           'concordance_axis': s['conc_axis']}
    if s['split'] is not None:
        out['split'] = s['split']
    return out
