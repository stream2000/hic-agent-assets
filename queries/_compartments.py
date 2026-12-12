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
  - an explicit depth_draws=1 redoes own-E1 strength and its split-half check on the compared pair at one shared equal-depth target (printing the all-selected-maps target beside it when other conditions are selected).
Other conditions are placed against the reference one by one (E1 r, kappa, switched share); no switch between two of
them is read. Where the registry orders the conditions (its series time) and three or more are compared, the segregation
gives compare's order reading of the strength: each step on one scale, inside each stratum, and the trend."""
import csv
import importlib.util
import math
import statistics
from functools import partial
from pathlib import Path

from hicrun.schedule import parallel

from hicrun import maps as hicmaps, page as hicpage
from hicrun.result import compared_row as _prim   # p only from a primary row
from hicrun.result import order_texts, stratum_effects, stratum_effects_text

_corner_spec = importlib.util.spec_from_file_location(
    'hicrun_asset_corner', Path(__file__).resolve().parents[1] / 'recipes' / '_corner.py')
_corner = importlib.util.module_from_spec(_corner_spec)
_corner_spec.loader.exec_module(_corner)

SECTIONS = ('switching', 'segregation', 'parts')   # the page sections readings_by_section names (heading starts with it)
# e1_concordance's validity gates, by their object (the measure's declared problems): the samples are in its items
COLLAPSED = 'samples whose E1 shares little with the reference'
AT_CHANCE = 'samples switching at chance on split halves'
# the queries that read each map's saddle strength on its own E1: every compared map is split in halves, so the
# corners chosen on the map read are set against corners chosen on the other half of its reads (corners_records)
OWN_STRENGTH = ('compartment_segregation', 'compartment_comparison')
CORNER_BLOCKS = ('AA', 'BB', 'AB')
# the compartment_strength steps, each compared on its own result (compare_strength), and the two side factors the
# measure declares as forks of its product: compare sets each side's change against the product's
STRENGTH_STEPS = ('strength_own', 'strength_pooled', 'strength_baseline')
SIDES = ('AA_over_AB', 'BB_over_AB')
COARSE_RESOLUTION = 250_000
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
    others = params.get('others', 'all')
    ds.check_conditions(query, reference=ref, condition=cond, others=None if others in ('all', None) else others)
    if others in ('all', None):
        others = [c for c in ds.conditions if c not in (ref, cond)]
    elif isinstance(others, str):
        others = [others]
    common = {'resolution': int(params['resolution']), 'chroms': params['chroms']}
    if params.get('balancing') not in (None, '', 'stored'):
        common['balancing'] = params['balancing']
    with_map = lambda cs: [s for s in ds.samples(condition=cs) if s.has_layer(common['resolution'])]
    main, other = with_map([ref, cond]), (with_map(others) if others else [])
    if params.get('samples') not in (None, 'all'):
        keep = set(params['samples'])
        main, other = [s for s in main if s.name in keep], [s for s in other if s.name in keep]
    return ref, cond, list(others), common, main + other


def genes_of(params):
    return {'genes': params['genes']} if params.get('genes') not in (None, '', 'none') else {}


def orientation_of(params):
    """The orientation track every step that decomposes a map (compartment_eigenvector, compartment_baseline,
    compartment_split_half) signs E1 by: {} for GC (each measure's default), else orientation and the genes it reads."""
    orientation = params.get('orientation') or 'gc'
    if orientation == 'gc':
        return {}
    if not genes_of(params):
        raise ValueError(f'orientation={orientation} signs E1 by gene density: give genes= (a gene annotation)')
    return {'orientation': orientation, **genes_of(params)}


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


def _split_rows(job, table):
    path = (job.tables or {}).get(table) if job is not None else None
    return _read(path) if path else []


def coarse_split(hic, ds, common, samples, fine, orient):
    """Read the registered 250 kb layer when the fine H interval includes 1 or is unavailable."""
    if fine is None or common['resolution'] >= COARSE_RESOLUTION:
        return None
    needed = []
    for sample in samples:
        if COARSE_RESOLUTION not in sample.resolutions():
            continue
        rows = _split_rows(fine.jobs.get(sample.name), 'split')
        if rows:
            lo, hi = (_f(rows[0].get(c)) for c in ('heldout_low', 'heldout_high'))
            if _corner.interval_holds_one(lo, hi) is not False:
                needed.append(sample)
    if needed:
        return hic.measure('compartment_split_half', ds, samples=needed, resolution=COARSE_RESOLUTION,
                           chroms=common['chroms'], **orient)
    return None


def setup(hic, ds, params, query):
    """The steps both questions read: E1 of every sample, the reference baseline, the split halves (split_half) and
    the concordance of E1 with the halves, regions and min_delta given. One job each when both queries run them."""
    ref, cond, others, common, samples = conditions(hic, ds, params, query)
    orient = orientation_of(params)
    # E1 reads genes under either orientation (gene rho per region beside the GC one); the other steps only the sign
    e1 = _check(hic, 'compartment_eigenvector', hic.measure('compartment_eigenvector', ds, samples=samples, **common,
                                                               **{**genes_of(params), **orient}), query)
    ok = [s for s in samples if s.name in e1.tables()]
    missing = [s.name for s in samples if s.name not in e1.tables()]
    if missing:
        raise hic.MeasureError(f'{query}: no E1 for {", ".join(missing)} (every comparison after this step would change '
                               'design without them); see the compartment_eigenvector card')
    # a map no region of which the orientation track could sign has no A side and so no E1 (regions_unoriented): no
    # A/B reading of it exists to compare
    signless = [r['sample'] for r in e1.values() if _f(r.get('regions_unoriented'))
                and _f(r.get('regions_unoriented')) == _f(r.get('regions_with_axis'))]
    if signless:
        raise hic.MeasureError(f'{query}: no region of {", ".join(signless)} has an A/B sign (compartment_eigenvector '
                               'regions_unoriented: the orientation track gave no usable rho with the axis), so there '
                               'is no E1 to read A and B on; give orientation=gene_density with genes=, or GC at this '
                               'resolution (the assembly\'s FASTA), and run again')
    # one balancing for every step: what E1 of every compared map settled (a .hic's stored vector named by its column,
    # cis_ice when the maps mix kinds or one has only cis-only weights) is what the baselines, halves and readings read
    if e1.params.get('balancing') not in (None, common.get('balancing', 'stored')):
        common['balancing'] = e1.params['balancing']
    if str(e1.params.get('weight') or '').startswith('juicer_'):
        common['weight'] = e1.params['weight']
    ref_s, cond_s = [s for s in ok if s.condition == ref], [s for s in ok if s.condition == cond]
    compared = ref_s + cond_s
    compared_names = {s.name for s in compared}
    split_s = _split_samples(params.get('split_half', 'auto'), ok, ref, cond, others, query in OWN_STRENGTH)

    # With depth_draws=1 draw the compared pair (reference and condition) to one shared target for both own-E1 and
    # held-out readings; other conditions keep full-depth split halves when split_s includes them.
    draws = int(query in OWN_STRENGTH and params.get('depth_draws') == 1)

    def halves():
        if not split_s:
            return None, None, None
        compared_split = [s for s in split_s if s.name in compared_names]
        if draws and len(compared_split) == len(split_s):
            fine = _check(hic, 'compartment_split_half', hic.measure(
                'compartment_split_half', ds, samples=split_s, **common, **orient, depth_draws=1), query)
            fine_eq = fine
        else:
            fine = _check(hic, 'compartment_split_half', hic.measure(
                'compartment_split_half', ds, samples=split_s, **common, **orient), query)
            fine_eq = _check(hic, 'compartment_split_half', hic.measure(
                'compartment_split_half', ds, samples=compared_split, label='split-compared', **common, **orient,
                depth_draws=1), query) if draws and compared_split else None
        return fine, fine_eq, coarse_split(hic, ds, common, compared, fine, orient)

    measure = partial(hic.measure, ds=ds)
    build = {'baseline_build': params['baseline_build']} if params.get('baseline_build') not in (None, '',
                                                                                                'mean_balanced') else {}
    steps = [
        partial(measure, 'compartment_baseline', samples=ref_s, label='reference', **common, **orient, **build),
        halves,
    ]
    if query in OWN_STRENGTH:
        steps.extend([
            partial(measure, 'compartment_baseline', samples=cond_s, label='condition', **common, **orient, **build),
            partial(measure, 'compartment_baseline', samples=compared, label='pooled', **common, **orient, **build),
        ])
    baseline_reference, (split, split_eq, coarse), *baselines = parallel(*steps)
    _check(hic, 'compartment_baseline', baseline_reference, query)
    scope = {k: params[k] for k in ('regions', 'min_delta') if params.get(k) not in (None, '')}
    concordance = _check(hic, 'e1_concordance', hic.measure(
        'e1_concordance', ds, samples=ok, tracks=e1, reference=baseline_reference, reference_condition=ref,
        **({'halves': split, 'split_summary': split, 'split_chroms': split} if split is not None else {}), **scope),
        query)
    names = {s.name for s in cond_s}
    return dict(ref=ref, cond=cond, others=others, common=common, orient=orient, build=build, ok=ok, ref_s=ref_s, cond_s=cond_s, e1=e1,
                base_ref=baseline_reference, **dict(zip(('base_cond', 'base_all'), baselines)),
                split=split, split_equal_depth=split_eq, split_coarse=coarse, conc=concordance, draws=draws,
                draw_targets=draw_targets_summary(e1, compared, ok) if draws else {},
                collapsed=[x for x in _items(concordance, COLLAPSED) if x in names],
                at_chance=[x for x in _items(concordance, AT_CHANCE) if x in names])


def all_collapsed(s):
    """Whether every sample of the compared condition has an E1 that shares too little with the reference (e1_concordance
    r gate)."""
    return bool(s['collapsed']) and len(s['collapsed']) == len(s['cond_s'])


def at_chance(s):
    """Whether every sample of the compared condition switches at chance on split halves (e1_concordance gate)."""
    return bool(s['at_chance']) and len(s['at_chance']) == len(s['cond_s'])


def draw_targets_summary(e1, compared, all_samples):
    """Per-chromosome minimum cis contact targets for the compared pair (`pair_cis`, `pair_chroms`) and, when other
    conditions are selected, for all selected maps (`all_cis`, `all_chroms`), matching hicrun.maps.draw_targets.
    Returns {} when per-chromosome depth tables are absent (e.g. stubbed tests)."""
    depth = getattr(e1, 'depth', None) or {}
    pair_names = [x.name for x in compared if x.name in depth and (depth[x.name] or {}).get('chroms_table')]
    all_names = [x.name for x in all_samples if x.name in depth and (depth[x.name] or {}).get('chroms_table')]
    if len(pair_names) < 2:
        return {}
    pair_cis, pair_chroms = hicmaps.target_size(hicmaps.targets(depth, pair_names))
    if not pair_chroms:
        return {}
    out = {'pair_cis': int(pair_cis), 'pair_chroms': int(pair_chroms), 'n_pair': len(pair_names), 'n_all': len(all_names)}
    if len(all_names) > len(pair_names):
        all_cis, all_chroms = hicmaps.target_size(hicmaps.targets(depth, all_names))
        if all_chroms:
            out.update(all_cis=int(all_cis), all_chroms=int(all_chroms))
    return out


def depth_ratio(e1, ref_samples, cond_samples):
    """Larger over smaller of the two conditions' median cis contact depths."""
    def median_depth(samples):
        counts = [_f((e1.depth.get(s.name) or {}).get('cis_contacts')) for s in samples]
        positive = [n for n in counts if n is not None and n > 0]
        return statistics.median(positive) if positive else None

    a, b = median_depth(ref_samples), median_depth(cond_samples)
    return max(a, b) / min(a, b) if a and b else None


def depth_by_stratum(s, field):
    """{stratum: larger over smaller of the two conditions' median cis depths inside it} for the strata (`field`, the
    comparison's) holding maps of both conditions; {} with fewer than two: the depth ratio of each pair a stratified
    comparison reads."""
    if not field:
        return {}
    strata = sorted({x.stratum(field) for x in s['ref_s'] + s['cond_s']} - {''})
    out = {}
    for k in strata:
        r = depth_ratio(s['e1'], [x for x in s['ref_s'] if x.stratum(field) == k],
                        [x for x in s['cond_s'] if x.stratum(field) == k])
        if r:
            out[k] = r
    return out if len(out) >= 2 else {}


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
    conditions against the reference (the class contacts, read on the reference's and the condition's maps only: the
    condition only)."""
    out = {}
    for metric in metrics:
        vals = {r['sample']: _f(r.get(metric)) for r in rows if _f(r.get(metric)) is not None}
        if metric.startswith('strength_'):
            vals = {sample: math.log2(v) for sample, v in vals.items() if v > 0}
        conds = [cond] if metric.startswith('class_') else \
            [cond] + [c for c in others if any(s.condition == c and s.name in vals for s in ok)]
        try:
            out[metric] = hic.compare(vals, ds, value=metric, reference=ref, conditions=conds, strata=strata,
                                      label=metric)
        except hic.MeasureError as exc:
            out[metric] = str(exc)
    return out


def compare_strength(hic, ds, step, s, strata, label):
    """The CompareResult (or the error text) of one compartment_strength step's product on the log2 scale, the
    condition and the other conditions against the reference. compare runs the same design on the two side factors the
    measure declares beside the product; the page writes the sides' changes (side_effects) and, where they move
    opposite ways, says so in the product's row."""
    have = {r['sample'] for r in step.values() if _f(r.get('strength_product')) is not None}
    conds = [s['cond']] + [c for c in s['others'] if any(x.condition == c and x.name in have for x in s['ok'])]
    try:
        return hic.compare(step, ds, value='strength_product', effect_kind='log2_ratio', reference=s['ref'],
                           conditions=conds, strata=strata, label=label)
    except hic.MeasureError as exc:
        return str(exc)


# ------------------------------------------------------------------------- the fixed reference classes, held out
# The reference baseline is pooled from the reference maps and then read on those maps: each was a member of the
# classes it is read on, so its own noise chose part of them and it reads high there. With two reference units or more,
# the classes are also pooled once without each reference unit, as boundaries are called on each reference map in turn
# and read on the others: that unit's maps are read on them, and so is every map of another condition paired with it
# (the same registered unit, or its registered paired control), which is read on that set only; a map of another
# condition paired with no reference unit is read on every set and takes the mean over them (log scale). Both sides
# then read on classes pooled from fewer maps (on shallow maps noisier, which lowers a strength alike on both), no map
# on classes it chose, and a pair's two maps on the same classes: the held-out number beside the fixed-classes reading,
# and its direction where the two disagree.
FIXED_HELD = 'strength_baseline_held_out'


def held_out_folds(s):
    """({reference unit: its maps}, {map of another condition: the reference unit it is paired with, or None}) of the
    maps read: a map pairs with a reference unit by the same registered unit, or by a registered paired control (either
    way round) among that unit's samples."""
    ref = s['ref']
    units = {}
    for x in s['ok']:
        if x.condition == ref:
            units.setdefault(str(x.unit), []).append(x)
    unit_of = {x.name: str(x.unit) for x in [*s['ref_s'], *s['ok']] if x.condition == ref}
    paired_to = {}
    for x in s['ok']:
        if x.condition == ref and x.pair_with:
            paired_to.setdefault(x.pair_with, str(x.unit))
    fold = {}
    for x in s['ok']:
        if x.condition == ref:
            continue
        u = str(x.unit) if str(x.unit) in unit_of.values() else unit_of.get(x.pair_with) or paired_to.get(x.name)
        fold[x.name] = u if u in units else None
    return units, fold


def reference_held_out(hic, ds, s, query):
    """{step: result} of the held-out reference classes: per reference unit (two or more units among the maps read),
    the reference baseline pooled without that unit's maps (or that single sample's already-computed E1 when only one
    reference map remains), and read on it (compartment_strength, two calls) that unit's maps and the maps of another
    condition paired with it or with none. {} with one reference unit. Sets s['held_out'] = {sample: strength_product}:
    a reference map's and a paired map's on the classes without its (paired) unit, an unpaired map's the geometric mean
    over the sets; s['held_out_short'] = {sample: (sets read, sets planned)} where a planned set gave no number."""
    units, fold = held_out_folds(s)
    s['held_out'], s['held_out_short'] = {}, {}
    if len(units) < 2:
        return {}
    e1_tables = getattr(s.get('e1'), 'tables', lambda: {})() or {}

    def read_fold(i, unit, maps):
        without = [x for x in s['ref_s'] if str(x.unit) != unit]
        track = e1_tables.get(without[0].name) if len(without) == 1 else None
        if track:
            out = {}
        else:
            track = _check(hic, 'compartment_baseline', hic.measure(
                'compartment_baseline', ds, samples=without,
                label=f'reference-without-{i}', **s['common'], **s['orient'], **s.get('build', {})), query)
            out = {f'baseline_reference_without_{i}': track}
        others = [x for x in s['ok'] if x.name in fold and fold[x.name] in (None, unit)]
        # the unit's maps apart from the others': a call of one reference unit beside other conditions would raise the
        # registered design's one-unit gate for a reference that has several
        for key, group, tag in ((f'strength_baseline_without_{i}', maps, ''),
                                (f'strength_baseline_without_{i}_others', others, '-others')):
            if not group:
                continue
            out[key] = _check(hic, 'compartment_strength', hic.measure(
                'compartment_strength', ds, samples=group, track=track, label=f'baseline-without-{i}{tag}',
                **s['common']), query)
        return out

    folds = parallel(*(partial(read_fold, i, unit, maps) for i, (unit, maps) in enumerate(sorted(units.items()), 1)))
    out, logs = {}, {}
    for results in folds:
        out.update(results)
        for k, read in results.items():
            if not k.startswith('strength_baseline_without_'):
                continue
            for r in read.values():
                v = _f(r.get('strength_product'))
                if v is not None and v > 0:
                    logs.setdefault(r['sample'], []).append(math.log2(v))
    s['held_out'] = {k: 2 ** (sum(v) / len(v)) for k, v in logs.items()}
    planned = {x.name: 1 for m in units.values() for x in m}
    planned.update({k: 1 if u else len(units) for k, u in fold.items()})
    s['held_out_short'] = {k: (len(logs.get(k, ())), n) for k, n in planned.items() if len(logs.get(k, ())) < n}
    return out


def put_held_out(s, table, results):
    """The held-out column of the per-sample values (reference_held_out)."""
    for sample, v in (s.get('held_out') or {}).items():
        if sample in table:
            table[sample][FIXED_HELD] = v


def compare_held_out(hic, ds, rows, s, strata):
    """The CompareResult (or the error text) of the held-out column on the log2 scale as compare_strength reads the
    fixed classes (effect_kind log2_ratio), the condition and the other conditions against the reference; None
    without it."""
    vals = {r['sample']: _f(r.get(FIXED_HELD)) for r in rows if _f(r.get(FIXED_HELD)) is not None}
    if not s.get('held_out') or not vals:
        return None
    conds = [s['cond']] + [c for c in s['others'] if any(x.condition == c and x.name in vals for x in s['ok'])]
    try:
        return hic.compare(vals, ds, value=FIXED_HELD, effect_kind='log2_ratio', reference=s['ref'], conditions=conds,
                           strata=strata, label=FIXED_HELD)
    except hic.MeasureError as exc:
        return str(exc)


def held_out_text(s, comparisons, c):
    """'held out by DMSO unit +0.25, p 0.333': the change of `c` with every reference unit read on classes pooled
    without it, the second number of the fixed-classes reading; '' without it."""
    h = comparisons.get(FIXED_HELD)
    if h is None or isinstance(h, str) or _f(_prim(h, c).get('effect')) is None:
        return ''
    short = held_out_short(s)
    return (f'held out by {s["ref"]} unit {_diff(h, c)}' + (f', {_p(h, c)}' if _p(h, c) else '')
            + (f' ({short})' if short else ''))


def held_out_short(s):
    """'D7_dTAG on 0 of 1 held-out sets': the maps a planned held-out set gave no number for (reference_held_out), ''
    when every set read."""
    short = s.get('held_out_short') or {}
    return ', '.join(f'{k} on {got} of {n} held-out sets' for k, (got, n) in sorted(short.items()))


def held_out_evidence(hic, ds, s, rows, results, c, folder, strata):
    """(direction, why) of the held-out change of `c` on its own evidence, as for held-out corners: with two units or
    more a side, every unit of `c` beyond every reference unit; else the chromosome-block interval of the change
    (compare paired by chromosome on each map's strength by chromosome, on the sets the held-out column reads: a
    reference map's and a paired map's the set without that unit, an unpaired map's the mean over the sets) without 0. (None, why) when neither
    sets a direction."""
    ref = s['ref']
    units = {k: {} for k in (ref, c)}
    for r in rows:
        v = _f(r.get(FIXED_HELD))
        if r['condition'] in units and v is not None and v > 0:
            units[r['condition']].setdefault(r['unit'], []).append(math.log2(v))
    if all(len(u) >= 2 for u in units.values()):
        h = {k: [sum(v) / len(v) for v in u.values()] for k, u in units.items()}
        n = f'{len(h[c])} and {len(h[ref])} units'
        if min(h[c]) > max(h[ref]):
            return 'up', f'every unit of {c} above every held-out {ref} unit ({n})'
        if max(h[c]) < min(h[ref]):
            return 'down', f'every unit of {c} below every held-out {ref} unit ({n})'
        return None, f'the units overlap ({n})'
    per = {}
    for k, step in results.items():
        if not k.startswith('strength_baseline_without_'):
            continue
        for name, job in (getattr(step, 'jobs', None) or {}).items():
            for r in _split_rows(job, 'by_chrom'):
                v = _f(r.get('strength_product'))
                if v is not None and v > 0:
                    per.setdefault((name, r['chrom']), []).append(math.log2(v))
    keep = {x.name for x in s['ok'] if x.condition in (ref, c)}
    lines = [{'sample': name, 'chrom': chrom, 'strength_product': 2 ** (sum(v) / len(v))}
             for (name, chrom), v in per.items() if name in keep]
    if not lines:
        return None, 'no strength by chromosome'
    path = folder / f'{FIXED_HELD}_by_chrom_{len(list(folder.glob(FIXED_HELD + "_by_chrom_*.tsv"))) + 1}.tsv'
    with path.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=['sample', 'chrom', 'strength_product'], delimiter='\t')
        w.writeheader()
        w.writerows(lines)
    try:
        res = hic.compare(str(path), ds, value='strength_product', reference=ref, conditions=[c], strata=strata,
                          effect_kind='log2_ratio', pair_by='chrom', label=f'{FIXED_HELD}_by_chrom')
    except hic.MeasureError as exc:
        return None, f'no chromosome-block interval ({exc})'
    iv = ((getattr(res, 'paired', None) or {}).get(f'{c} vs {ref}') or {}).get('interval') or (None, None, 0)
    lo, hi, n = iv[0], iv[1], iv[2]
    if lo is None or hi is None:
        return None, f'no chromosome-block interval ({int(n or 0)} chromosomes)'
    why = f'chromosome-block 95 % interval of the held-out change [{lo:+.3g}, {hi:+.3g}] over {int(n)} chromosomes'
    return ('up' if lo > 0 else 'down' if hi < 0 else None), why


def held_out_turned(s, comparisons):
    """The conditions whose change on the fixed reference classes and with every reference unit held out have opposite
    signs (held_out_gates)."""
    fixed, held = comparisons.get('strength_baseline'), comparisons.get(FIXED_HELD)
    if isinstance(fixed, (str, type(None))) or isinstance(held, (str, type(None))):
        return []
    return [c for c in [s['cond'], *s['others']]
            if _sign(fixed, c) and _sign(held, c) and _sign(fixed, c) != _sign(held, c)]


def fixed_class_rows(s, comparisons):
    """The labels of the rows beside the strength read on the same fixed reference classes (the A/B contact ratio, the
    saddle corners, the class contacts on the reference classes) that the page prints for the condition."""
    ref, cond = s['ref'], s['cond']
    has = lambda k: not isinstance(comparisons.get(k), (str, type(None))) and _f(
        _prim(comparisons[k], cond).get('effect')) is not None
    return [label for label, keys in (
        (f'A/B contact ratio, fixed {ref} classes', ['segregation']),
        (f'saddle corners on {ref} classes', [f'corner_{b}' for b in CORNER_BLOCKS]),
        (f'class contacts on {ref} classes', [f'class_{b}_ref' for b in CORNER_BLOCKS])) if any(has(k) for k in keys)]


def held_out_pointer(s, comparisons):
    """The basis phrase of a row read on the fixed reference classes when the held-out direction of the condition is
    the other one (held_out_gates), '' otherwise."""
    return (f'classes chosen on the {s["ref"]} maps read: see the validity problem'
            if s['cond'] in held_out_turned(s, comparisons) else '')


def held_out_gates(hic, ds, s, rows, results, comparisons, folder, strata):
    """The validity gate of the conditions whose change on the fixed reference classes and with every reference unit
    held out have opposite signs: the fixed-classes direction comes from choosing the classes on the reference maps it
    reads. As for held-out corners, the held-out direction is read only on its own evidence (held_out_evidence), else
    no difference. [] where the signs agree or no held-out reading ran."""
    fixed, held = comparisons.get('strength_baseline'), comparisons.get(FIXED_HELD)
    ref, turned, which = s['ref'], [], held_out_turned(s, comparisons)
    for c in which:
        found, why = held_out_evidence(hic, ds, s, rows, results, c, folder, strata)
        turned.append(f'{c}: fixed {_diff(fixed, c)}, held out {_diff(held, c)}; '
                      + (f'held out {found} on its own evidence ({why})' if found == _sign(held, c) else
                         f'no difference: the held-out direction has no evidence of its own ({why})'))
    if not turned:
        return []
    beside = fixed_class_rows(s, comparisons) if s['cond'] in which else []
    return [hicpage.gate(
        'validity', f'fixed {ref} classes chosen on the maps read',
        f'the change on the fixed {ref} classes and with each {ref} unit held out of the classes it is read on have '
        f'opposite signs: ' + '; '.join(turned),
        f'the direction of the fixed-classes reading comes from choosing the classes on the {ref} maps it reads, not '
        'from the maps; the held-out direction is read only on its own evidence (replicates, or chromosome blocks), '
        'else no difference' + (f'. The rows read on the same fixed {ref} classes ({"; ".join(beside)}) carry the '
                                'same choice: their direction does not count either' if beside else ''),
        f'write the direction given here, not the fixed-classes one; more {ref} units or deeper {ref} maps settle it',
        n=len(which), unit='conditions', items=which, measure='compartment_strength')]


def side_effects(c, cond):
    """(A side, B side) change of the condition from a compare_strength result, None where not compared."""
    beside = getattr(c, 'beside', None) or {}
    return tuple(_f(_prim(beside.get(side), cond).get('effect')) for side in SIDES)


def strata_of(params):
    return None if params.get('strata', 'auto') in (None, 'none') else params.get('strata', 'auto')


# -------------------------------------------------------------------------------------------- comparison rows

def _tested(c, cond):
    return _f(_prim(c, cond).get('p')) is not None


def _diff(c, cond):
    e = _f(_prim(c, cond).get('effect'))
    return 'not compared' if e is None else _signed(e)


def _strata(c, cond):
    """'by batch RS1 -0.233, RS2 +0.736; same sign in 1 of 2': the condition's change inside each stratum the test
    pools (compare's stratum rows), '' with fewer than two."""
    return stratum_effects_text(stratum_effects(c, cond), _f(_prim(c, cond).get('effect')),
                                (getattr(c, 'design', None) or {}).get('strata_field'))


def _p(c, cond):
    """The test's p; without a test, the yardstick compare sets beside the change when each stratum holds one unit a
    side (one map a condition in each batch): whether the change is larger than the difference between strata at the
    reference."""
    r = _prim(c, cond)
    if _f(r.get('effect')) is None:
        return ''
    if _f(r.get('p')) is not None:
        return f'p {_fmt(r.get("p"), 3)}'
    y = _yardstick(c, cond)
    return 'no test' + (f'; larger than the {y["field"]} difference at the reference ({_fmt(y["spread"], 3)}): '
                        + ('yes' if y['larger'] == y['of'] else 'no' if not y['larger'] else 'in part')
                        + f', {y["larger"]} of {y["of"]}' if y else '')


def _yardstick(c, cond):
    """compare's yardstick of the condition's contrast (CompareResult.yardstick), or None."""
    ys = getattr(c, 'yardstick', None) or {}
    return next((y for k, y in ys.items() if k.startswith(cond + ' vs')), None)


def subject_text(ds, params, ref, cond):
    res = int(_f(params.get('resolution')) or 0)
    size = f'{res // 1000} kb' if res and res % 1000 == 0 and res < 1_000_000 else f'{res:,} bp'
    chroms = params.get('chroms')
    ch = '' if chroms in (None, 'autosomes', '') else (
        ', ' + (' + '.join(map(str, chroms)) if isinstance(chroms, (list, tuple)) else str(chroms)))
    return f'{cond} vs {ref}, {ds.name}, {size}{ch}'


def design_text(rows, comparisons, ref, cond, keys):
    """The design in one line: units a side and the test with its smallest p, or values only where compare gives no
    test (one unit a side; one map a condition: chromosome draws and split halves are within-map evidence)."""
    units = {c: len({r['unit'] for r in rows if r['condition'] == c}) for c in (ref, cond)}
    r0 = next((x for x in (_prim(comparisons.get(k), cond) for k in keys) if x), {})
    head = f'{ref} {units[ref]} and {cond} {units[cond]} units' + (f' ({r0["p_counts"]})' if r0.get('p_counts') else '')
    if not r0:
        return head + '. Biological-unit label exchange is reported separately where the design permits it.'
    if _f(r0.get('p')) is None:
        floor = _f(r0.get('p_floor'))
        if floor is not None:
            head += f' (minimum two-sided p allowed by the design {floor:.3g})'
        y = next((y for y in (_yardstick(comparisons.get(k), cond) for k in keys) if y), None)
        return head + ': values, no test over units' + (
            '; one map a condition: chromosome draws and split halves are within-map evidence, not replicates'
            if max(units.values()) == 1 else '') + (
            f'; one map a condition in each {y["field"]}: each change is set against the difference between '
            f'{y["field"]} at {ref} (the yardstick, in the note)' if y else '') + '.'
    return head + f'; {r0.get("test")}, smallest p {_fmt(r0.get("p_floor"), 3)}. Each p is that test.'


# ---------------------------------------------------------------------------------------------- switch counts
def consensus_switch(conc, ref, cond):
    path = _table(conc, 'consensus_switches')
    return next((r for r in _read(path) if r['condition'] == cond and r['reference_condition'] == ref), None) if path else None


def direction_text(row, prefix):
    ab, ba = (int(row[f'n_{prefix}_{way}']) for way in ('A_to_B', 'B_to_A'))
    head = f'{ab:,} / {ba:,}'
    if not ab + ba:
        return f'{head} (no switch)', None
    head += f', A->B share {ab / (ab + ba):.1%}'
    n = int(row[f'{prefix}_switch_chroms'])
    lo, hi = (_f(row[f'{prefix}_direction_{end}']) for end in ('low', 'high'))
    if lo is None or hi is None:
        return f'{head}, direction unresolved ({n} chromosomes with switches; no interval)', None
    sign = 'A->B more' if lo > 0 else 'B->A more' if hi < 0 else None
    return (f'{head}, {sign or "direction unresolved"} (net direction 95% interval {lo:+.2%} to {hi:+.2%}, '
            f'{row[f"{prefix}_eligible_chroms"]} eligible chromosomes)', sign)


def direction_records(s, section):
    """Switch directions and their chromosome intervals from e1_concordance."""
    row = consensus_switch(s['conc'], s['ref'], s['cond'])
    if row is None:
        return [], []
    table = 'consensus_switches.tsv of e1_concordance'
    main, main_side = direction_text(row, 'mean')
    R = [hicpage.reading('switch direction (A->B / B->A)', main, section=section, table=table,
                         key='switching:direction', conclusion=main_side or '')]
    cut = _f(row['threshold_large'])
    if cut is None:
        return R, []
    large, large_side = direction_text(row, 'large')
    what = (f'|delta E1| over {cut:.3g} ({_fmt(row["threshold_large_sd_reference"], 2)} sd of the {s["ref"]} mean, '
            f'{_fmt(row["threshold_large_sd_delta"], 2)} sd of delta)')
    R.append(hicpage.reading('switch direction, large changes', large, what, section=section, table=table,
                             key='switching:direction large', conclusion=large_side or ''))
    return R, [hicpage.fork('every sign change of the condition means, or the large changes',
                            ['switching:direction', 'switching:direction large'],
                            choose_by='small sign changes near E1 0 can lean one way from a drift every replicate '
                                      'shares; a magnitude cut removes it, and its cut is data-relative, no general '
                                      'unit')]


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
                           cs.get('regions_left_out') or '', f'{left:,.0f} bins left out of {s["cond"]} vs {s["ref"]} (counted once; '
                           'the problem\'s bins_other_structure counts them once per compared pair of samples)',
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


def correlation_rows(conc, ref, cond, others, add):
    """Use the same pair statistic for each condition and its two comparison ranges. Keep chromosome r separate."""
    groups = {}
    pairs = _pairs(conc)
    compared = set()
    for r in pairs:
        ca, cb = r['condition_a'], r['condition_b']
        if {ca, cb} == {ref, cond}:
            compared.add((r['sample_a'], r['sample_b']))
        v = _f(r.get('median_chrom_pearson'))
        if v is None or str(r.get('same_unit')).lower() == 'true':
            continue
        groups.setdefault(frozenset((ca, cb)), []).append(v)
    def group(a, b):
        values = groups.get(frozenset((a, b)))
        if not values:
            return ''
        name = f'within {a}' if a == b else f'{a} vs {b}'
        return f'{name} {_rng(values, lambda x: f"{x:.3f}")}'
    ranges = '; '.join(filter(None, (group(cond, ref), group(ref, ref))))
    add('E1 r per chromosome (median)', '; '.join(filter(None, (ranges, group(cond, cond)))),
        table='pairs.tsv of e1_concordance')
    for other in others:
        add(f'{other} E1 r, median over chromosomes per pair', group(other, ref), ranges,
            table='pairs.tsv of e1_concordance')
    path = _table(conc, 'by_chrom')
    if not path or not compared:
        return
    chroms = {}
    for r in _read(path):
        pair = (r['sample_a'], r['sample_b'])
        v = _f(r['pearson'])
        if pair in compared and v is not None:
            chroms.setdefault(r['chrom'], []).append((v, pair))
    if chroms:
        ordered = sorted(chroms, key=lambda c: min(chroms[c]))
        low = ordered[0]
        value, (a, b) = min(chroms[low])
        add(f'E1 r by chromosome, {cond} vs {ref} (range across map pairs)',
            ', '.join(f'{c} {_span([v for v, _ in chroms[c]])}' for c in ordered),
            f'lowest {low} {value:.3f} ({a} vs {b})', table='by_chrom.tsv of e1_concordance')


def transition_records(s, conditions, section):
    """Readings of the class transition table (compartment_quartile_classes of each map against the reference's
    pooled-map quartile classes, transitions.tsv): the share of bins in the same class, per condition over its maps
    (the reference's own maps, members of the pooled map they are read against, as the floor), and for each of
    `conditions` where each reference class went (the mean over its maps of share_of_reference_class)."""
    result = s.get('transitions')
    if result is None:
        return []
    ref = s['ref']
    by = {x.name: x.condition for x in s['ok']}
    same, tables = {}, {}
    for r in result.values():
        if _f(r.get('same_class_share')) is not None:
            same.setdefault(by.get(r['sample']), []).append(_f(r['same_class_share']))
    for sample, path in result.tables('transitions').items():
        tables.setdefault(by.get(sample), []).append(_read(path))
    order = [c for c in [ref, *conditions] if c in same]
    if len(order) < 2:
        return []
    table = 'transitions.tsv of step transitions (compartment_quartile_classes); figure compartment_transitions'
    R = [hicpage.reading(f'same quartile class as the {ref} pooled map (class transition table)',
                         '; '.join(f'{c} {_rng(same[c])}' for c in order),
                         f'{ref} maps are members of the pooled map they are read against; the classes are ranks '
                         'within each map, so about as many bins cross the A/B median each way',
                         section=section, table=table)]
    names = {'StrongA': 'Strong A', 'WeakA': 'Weak A', 'WeakB': 'Weak B', 'StrongB': 'Strong B'}
    for c in conditions:
        if c not in tables:
            continue
        mean = {}
        for t in tables[c]:
            for row in t:
                v = _f(row.get('share_of_reference_class'))
                if row.get('level') == 'class' and v is not None:
                    mean.setdefault((row['reference_class'], row['class']), []).append(v)
        parts = []
        for a in names:
            went = [(b, statistics.mean(mean[a, b])) for b in names if mean.get((a, b))]
            if went:
                parts.append(f'{names[a]} -> ' + ', '.join(f'{names[b]} {_pct(v)}' for b, v in went))
        if parts:
            R.append(hicpage.reading(f'where each {ref} class went, {c} maps (mean share of the class)',
                                     '; '.join(parts), section=section, table=table))
    return R


def switching_records(s, rows, comparisons, fixed=None):
    """(readings, section) of the switching: retention by starting class and the switched share on the condition means
    (with one sample a condition, its sign), the ruler of libraries of one unit, the criterion against the reference
    samples, the label exchange, where the switches sit, the switches every sample shows, the E1 r, the split
    halves against chance, the scoped switching (regions=, min_delta=). A condition whose E1 shares too little with the
    reference (r gate) reads no switches: its E1 r, what its own E1 holds (own_segregation, the held-out strength), and
    the strength on the reference's fixed classes (`fixed`: the comparison of that strength)."""
    ref, cond, conc = s['ref'], s['cond'], s['conc']
    single = len(s['ref_s']) == 1 and len(s['cond_s']) == 1
    sec = f'switching ({ref} -> {cond}' + (', one map each)' if single else ')')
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
            held = held_out_text(s, comparisons, cond)
            add(f'saddle strength on the fixed {ref} classes', f'{cond} minus {ref} {_diff(fixed, cond)}'
                + (f' ({held})' if held else ''),
                _p(fixed, cond), note=f'every map read on the {ref} baseline classes (compartment_strength on '
                                      'that track): how much of the reference pattern the condition keeps',
                table=SOURCE['strength_baseline'])
        correlation_rows(conc, ref, cond, s['others'], add)
        return R, sec
    cs = consensus_switch(conc, ref, cond)
    if cs is not None:
        ab, ba, na, nb = (int(cs[k]) for k in ('n_mean_A_to_B', 'n_mean_B_to_A', 'n_mean_A', 'n_mean_B'))
        def retained(rate, n):
            return f'{_pct(rate)} of {n:,}' if n else 'no starting bins'
        add('A stay A / B stay B', f'{retained(1 - ab / na if na else None, na)} ({ab:,} A->B) / '
                                   f'{retained(1 - ba / nb if nb else None, nb)} ({ba:,} B->A)',
            'sign of mean E1 in each condition' if not single else 'sign of E1 in each map',
            table='consensus_switches.tsv of e1_concordance')
        if not single:
            parts = []
            for start in ('A', 'B'):
                n = int(cs[f'n_start_{start}'])
                mixed = f' ({_pct(cs[f"{start}_to_mixed"])} mixed)' if n else ''
                parts.append(retained(cs[f'{start}_retained'], n) + mixed)
            add('A stay A / B stay B, unanimous samples', ' / '.join(parts),
                f'all {len(s["ref_s"])} reference samples agree at the start, all {len(s["cond_s"])} compared '
                'samples must keep that sign. Mixed outcomes count against retention. More samples tighten the rule',
                table='consensus_switches.tsv of e1_concordance')
        add('switched, all bins', f'{_pct((ab + ba) / (na + nb) if na + nb else None)} ({ab + ba:,} of {na + nb:,})',
            'at chance on split halves (Problems)' if s['at_chance'] else '')
    for label, value, against in ruler_rows(conc, ref, cond):
        add(label, value, against, table='pairs.tsv of e1_concordance')
    mine = [_f(r.get('switched_to_ref_samples')) for r in rows if r['condition'] == cond]
    own = [_f(r.get('switched_to_ref_samples')) for r in rows if r['condition'] == ref]
    if any(v is not None for v in mine):
        among = _rng(own)       # empty with one reference map: there is no reference-to-reference switching
        add(f'switched against each {ref} map (criterion)',
            f'{cond} {_rng(mine)} vs {ref} among themselves {among}' if among else
            f'{cond} {_rng(mine)}; no criterion: one {ref} map (two or more give {ref} against {ref})',
            table='values.tsv')
        d = [_f(r.get('direction_to_ref_samples')) for r in rows if r['condition'] == cond]
        add('direction per sample, (A->B - B->A) / bins', f'{cond} {_rng(d, lambda x: f"{100 * x:+.2f}%")}',
            table='values.tsv')
    path = _table(conc, 'label_exchange')
    x = next((r for r in _read(path) if r['condition'] == cond), None) if path else None
    if x:
        labels = int(x['labelings'])
        if x['exact'].lower() == 'true':
            method = f'{labels:,} exact labelings ({int(x["labelings_distinct"]):,} after grouping complements)'
            floor_share = f'exact minimum p {_fmt(x["smallest_p_share"], 3)}'
            floor_direction = f'exact minimum p {_fmt(x["smallest_p_direction"], 3)}'
        else:
            method = f'{labels - 1:,} Monte Carlo draws plus the observed labeling'
            floor_share = floor_direction = f'Monte Carlo resolution {1 / labels:.3g}'
        add(f'condition labels exchanged within {x["units_exchanged"]} biological units',
            f'share {_pct(x["switched_share"])} vs exchanged median {_pct(x["null_median_share"])}, '
            f'one-sided p {_fmt(x["p_share"], 3)} ({floor_share}); net direction {_signed(x["direction"])}, '
            f'two-sided p {_fmt(x["p_direction"], 3)} ({floor_direction})',
            note=f'Library-weighted condition means, {method}. Units: {x["units"]}.',
            table='label_exchange.tsv')
    path = _table(conc, 'switching_by_strength')
    q = [y for y in _read(path) if y.get('condition') == cond] if path else []
    if len(q) >= 2:
        add(f'switched in the weakest / strongest fifth of {ref} abs(E1)',
            f'{_pct(q[0].get("switched_mean_sign"))} / {_pct(q[-1].get("switched_mean_sign"))}',
            table='switching_by_strength.tsv')
    if cs and not single:
        total, switched = int(cs['consistent_bins']), int(cs['n_switched_consistent'])
        value = f'{switched:,} of {total:,} bins ({100 * switched / total:.3g}%)' if total else 'no unanimous bins'
        add('switches every sample shows', value, 'only bins unanimous in both conditions, excluding mixed outcomes',
            table='consensus_switches.tsv of e1_concordance')
    correlation_rows(conc, ref, cond, s['others'], add)
    path = _table(conc, 'split_switching')
    halves = [y for y in (_read(path) if path else []) if y.get('condition') == cond]
    if len(halves) > 1:
        # one row over the pairs (a row a pair repeats one sentence: tens of rows with many samples); each pair is a
        # row of the table
        folds = sorted(v for v in (_f(y.get('same_way_over_chance')) for y in halves) if v is not None)
        bounds = [(_f(y.get('over_chance_low')), _f(y.get('over_chance_high'))) for y in halves]
        bounds = [(lo, hi) for lo, hi in bounds if lo is not None and hi is not None]
        apart = sum(lo > 1 or hi < 1 for lo, hi in bounds)
        if folds:
            add(f'switched the same way on both read halves, {len(halves)} pairs of a {cond} and a {ref} sample',
                f'median {_fmt(statistics.median(folds), 3)}x the chance count (range {_fmt(folds[0], 3)} to '
                f'{_fmt(folds[-1], 3)}x)', f'block interval leaves out 1 in {apart} of {len(bounds)} pairs; per pair '
                                          f'in the table', table='split_switching.tsv of e1_concordance')
        halves = []
    for y in halves:
        lo, hi = (_f(y.get(k)) for k in ('over_chance_low', 'over_chance_high'))
        interval = f', block interval {lo:.3g} to {hi:.3g}' if lo is not None and hi is not None else ''
        add(f'switched the same way on both read halves, {y["sample_condition"]} vs {y["sample_reference"]}',
            f'{_fmt(y["n_same_way"], 9)} bins (A->B {_fmt(y["n_A_to_B_both"], 9)}, B->A {_fmt(y["n_B_to_A_both"], 9)}) '
            f'against {_fmt(y["expected_same_way"], 6)} by chance ({_fmt(y["same_way_over_chance"], 3)}x{interval})'
            + ('; at chance' if str(y.get('at_chance')).lower() == 'true' else ''),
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
    R += transition_records(s, [cond], sec)
    return R, sec


def _others_strength(s, comparisons, c):
    """Own and fixed strength changes against the reference, and the steps read. Only the main pair contributed
    to the pooled classes. Leave out own E1 where every compared map's E1 shares little with the reference."""
    if not comparisons:
        return '', []
    tracks = [('strength_baseline', f'saddle strength, fixed {s["ref"]} classes')]
    if not all_collapsed(s):
        tracks.insert(0, ('strength_own', 'saddle strength, own E1 classes'))
    parts, steps = [], []
    for step, name in [*tracks, ('strength_heldout', 'own E1 held out'),
                       ('strength_heldout_equal_depth', 'own E1 held out at equal depth')]:
        cmp = comparisons.get(step)
        if cmp is None or isinstance(cmp, str) or _f(_prim(cmp, c).get('effect')) is None:
            continue
        p = _p(cmp, c)
        held = held_out_text(s, comparisons, c) if step == 'strength_baseline' else ''
        parts.append(f'{name} {_diff(cmp, c)} log2' + (f', {p}' if p else '') + (f' ({held})' if held else ''))
        steps.append(step)
    return '; '.join(parts), steps


def ordered_strength(c, label):
    """(label, steps, basis, table) on one class set: each step's log2 change over all units and
    inside each stratum, the largest step (in how many strata) and the trend over the order; None without an order
    (fewer than three conditions with values, or no series time registered)."""
    order = getattr(c, 'order', None) if c is not None and not isinstance(c, str) else None
    if not order:
        return None
    trend, steps, largest = order_texts(order)
    return (f'saddle strength, {label}, steps along {order["field"]} ({" → ".join(order["levels"])}; log2 change)',
            steps, '; '.join(x for x in (largest, f'trend {trend}') if x), f'order.tsv in {c.folder}')


def others_records(s, comparisons=None):
    """(readings, section) of the other conditions, each against the reference on its own (e1_concordance by_sample):
    E1 r, kappa, switched share and the share in the same quartile class (the class transition table), and with a
    segregation (`comparisons`) the strength change against the reference
    that compare already tested for every condition (_others_strength): a query run over a series prints each
    condition's strength, not only the compared one's (their order, where the registry gives one, is the segregation's
    steps row: ordered_strength). No switch between two of them."""
    if not s['others']:
        return [], ''
    sec = f'other conditions against {s["ref"]} (each on its own)'
    R = []
    rows = list(s['conc'].values())
    gated = set(_items(s['conc'], COLLAPSED))
    same = {r['sample']: _f(r.get('same_class_share')) for r in (s['transitions'].values() if s.get('transitions')
                                                                  is not None else ())}
    for c in s['others']:
        mine = [r for r in rows if r.get('condition') == c]
        if not mine:
            continue
        r3 = lambda x: f'{x:.3f}'
        strength, steps = _others_strength(s, comparisons, c)
        R.append(hicpage.reading(c, f'E1 r {_rng([_f(r.get("mean_r_to_reference")) for r in mine], r3)}; kappa '
                                    f'{_rng([_f(r.get("kappa_to_reference")) for r in mine], lambda x: f"{x:.2f}")}; '
                                    f'switched {_rng([_f(r.get("mean_switched_to_reference")) for r in mine])}'
                                    + (f'; same quartile class as the {s["ref"]} pooled map '
                                       f'{_rng([same.get(r["sample"]) for r in mine])}'
                                       if any(same.get(r['sample']) is not None for r in mine) else '')
                                    + (f'; {strength}' if strength else ''),
                                 'E1 shares little with the reference (Problems)' if gated & {r['sample'] for r in mine}
                                 else '', section=sec, key=f'others:{c}',
                                 table='by_sample.tsv of e1_concordance' + (f'; strength: values.tsv {", ".join(steps)}'
                                                                            if steps else '')))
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
    for row in (s['transitions'].values() if s.get('transitions') is not None else ()):
        if row['sample'] in table:
            table[row['sample']]['same_class_share'] = row.get('same_class_share', '')
    return table


# --------------------------------------------------------------------------------------------- the segregation

def segregation_records(s, rows, comparisons, params, draws=0, ratio=None):
    """(readings, forks, section, columns) of the segregation: the strength on own E1 and on the pooled-map classes,
    the A/B contact ratio, the reference classes and the class contacts. The two-step rule in corners_records
    handles opposing own and held-out directions. A condition whose E1 shares too little with the reference is
    read on fixed classes and on its own held-out strength."""
    ref, cond = s['ref'], s['cond']
    main = comparisons.get('strength_pooled') or comparisons.get('strength_own')
    tested = _tested(main, cond)
    sec = f'segregation ({cond} minus {ref}' + ('' if tested else ', no test') + ')'
    columns = {sec: (f'{cond} minus {ref}', 'p' if tested else 'note')}
    collapsed = all_collapsed(s)
    R, F = [], []

    def add(label, value, basis='', note='', table='', key=None):
        if value not in (None, ''):
            R.append(hicpage.reading(label, value, basis, section=sec, note=note, table=table,
                                     key=f'segregation:{key}' if key else None))

    def row(step, label, note='', key=None, fact='', strata=False, also=''):
        c = comparisons.get(step)
        if c is not None and not isinstance(c, str):
            each = '; '.join(x for x in (_strata(c, cond) if strata else '', also) if x)
            add(label, _diff(c, cond) + (f' ({each})' if each and _diff(c, cond) != 'not compared' else ''),
                '; '.join(x for x in (_p(c, cond), fact) if x), note=note, key=key, table=SOURCE.get(step, ''))
    chosen = str(params.get('class_set') or 'both')
    labels = {'own': 'own E1 classes', 'pooled': 'pooled-map classes', 'reference': f'fixed {ref} classes'}
    answers = {'own': 'strength_own, how strongly each map segregates on its own layout by AA × BB / AB² at the corners',
               'pooled': 'strength_pooled, whether the same regions segregate more or less',
               'reference': f'strength_baseline, how much of the {ref} layout is left'}
    keys = {'own': 'strength_own', 'pooled': 'strength_pooled', 'reference': 'strength_baseline'}
    # class_set orders the rows and selects the distance bands. Keep every interpretable class set together.
    tracks = ['pooled', 'reference'] if collapsed else ['own', 'reference', 'pooled']
    if chosen in tracks:
        tracks.remove(chosen)
        tracks.insert(0, chosen)
    primary = tracks[0]
    main_key = keys[primary]
    c = comparisons.get(main_key)
    first_sign = _sign(c, cond)
    for track in tracks:
        step = keys[track]
        cmp = comparisons.get(step)
        if cmp is None or isinstance(cmp, str):
            continue
        ea, eb = side_effects(cmp, cond)
        sides, facts = [], []
        if ea is not None and eb is not None:
            sides.append(f'A {_signed(ea)}, B {_signed(eb)}')
            if ea * eb < 0:
                facts.append('A and B sides move opposite ways')
        if track == 'reference':
            sides.append(held_out_text(s, comparisons, cond))
        if first_sign and _sign(cmp, cond) not in (None, first_sign):
            facts.append(f'opposite direction to {labels[primary]}')
        row(step, f'saddle strength, {labels[track]} ({answers[track]}; log2 change)', key=track,
            strata=True, also='; '.join(filter(None, sides)), fact='; '.join(facts))
    band = band_text(c, cond)
    if band:
        add(f'saddle strength by distance band, {labels[primary]} (log2 change)', band[0], band[1],
            note='The cis contacts of each decade band only. The all-distance row uses the same design '
                 '(steps.tsv: the compare of ' + main_key + ').',
            table='strength_by_distance.tsv of step ' + main_key, key='band')
    pair_n = len(s['ref_s']) + len(s['cond_s'])
    pair_scope = f' ({ref} + {cond} pair, {pair_n} maps)' if draws else ''

    def heldout_row(step, label, key):
        values = ''
        if draws and len(s['ref_s']) == len(s['cond_s']) == 1:
            by_sample = {r['sample']: _f(r.get(step)) for r in rows}
            a, b = (by_sample.get(group[0].name) for group in (s['ref_s'], s['cond_s']))
            if a is not None and b is not None:
                values = f'{a:.3g} → {b:.3g}'
        row(step, f'saddle strength, own E1 held out{label} (log2 change)', key=key, strata=True, also=values)

    heldout_row('strength_heldout', ' at full depth' if draws else '', 'heldout')
    if draws:
        heldout_row('strength_heldout_equal_depth', f' at equal depth{pair_scope}', 'heldout_equal_depth')
    for track in (['reference'] if collapsed else ['own', 'reference']):
        order = ordered_strength(comparisons.get(keys[track]), labels[track])
        if order:
            add(*order[:3], table=order[3], key='order' if track == 'own' or collapsed else 'order_reference')
    if ratio and not collapsed:
        depth_note = ('The shallower condition can have inflated in-sample strength on its own E1. '
                      'Compare at equal depth with depth_draws=1, or read fixed classes.' if ratio >= 4 and not draws else '')
        field = (getattr(c, 'design', None) or {}).get('strata_field') if c is not None and not isinstance(c, str) else None
        each = depth_by_stratum(s, field)
        add('ratio of median cis contact depths between conditions', f'{ratio:.3g}×' + (
            f' (by {field} ' + ', '.join(f'{k} {v:.3g}×' for k, v in each.items()) + ')' if each else ''),
            note=depth_note)
    def _has_effect(k):
        x = comparisons.get(k)
        return x is not None and not isinstance(x, str) and _f(_prim(x, cond).get('effect')) is not None

    split_off = (str(params.get('split_half') or 'auto').lower() in ('none', 'off', 'false')
                 or ('split_equal_depth' in s and s['split_equal_depth'] is None))
    own_ok = bool(draws and not collapsed and _has_effect('strength_own_equal_depth'))
    held_ok = bool(draws and not split_off and _has_effect('strength_heldout_equal_depth'))
    held_ran = bool(draws and not split_off and (s.get('split_equal_depth') is not None or held_ok))
    if draws and not collapsed:
        recomputed = ('E1 and split halves are recomputed on the same drawn maps.'
                      if held_ran else 'E1 is recomputed on the drawn maps.')
        row('strength_own_equal_depth', f'saddle strength, own E1 at equal depth{pair_scope} (log2 change)',
            key='own_equal_depth',
            note=f'Each chromosome is drawn to the lowest cis count across the compared pair ({ref} and {cond}, '
                 f'{pair_n} maps); {recomputed}')
    dt = s.get('draw_targets') or {}
    if draws and (dt.get('pair_cis') or own_ok or held_ok):
        other_maps = [x for x in s['ok'] if x.condition not in (ref, cond)]
        if dt.get('pair_cis'):
            val = (f'{ref} + {cond} pair ({dt["n_pair"]} maps): {dt["pair_cis"]:,} cis contacts '
                   f'across {dt["pair_chroms"]} chromosomes')
            if dt.get('all_cis'):
                val += (f'; all {dt["n_all"]} selected maps (including {", ".join(s["others"])}) '
                        f'would target {dt["all_cis"]:,} cis contacts')
        else:
            val = f'{ref} + {cond} pair ({pair_n} maps)' + (
                f'; {len(other_maps)} map(s) of {", ".join(s["others"])} not drawn' if other_maps else '')
        if own_ok and held_ok:
            scope_part = 'one per-chromosome minimum cis target shared by own-E1 and held-out draws'
            cols_used = ['strength_own_equal_depth', 'strength_heldout_equal_depth']
        elif own_ok:
            why_no_held = (' (split halves off)' if split_off
                           else ' (held-out equal-depth effect unavailable)' if held_ran else '')
            scope_part = f'one per-chromosome minimum cis target for the own-E1 draw{why_no_held}'
            cols_used = ['strength_own_equal_depth']
        elif held_ok:
            why_no_own = (' (own-E1 omitted: E1 collapsed)' if collapsed
                          else ' (own-E1 equal-depth effect unavailable)' if 'strength_own_equal_depth' in comparisons
                          else '')
            scope_part = f'one per-chromosome minimum cis target for the held-out draw{why_no_own}'
            cols_used = ['strength_heldout_equal_depth']
        else:
            missing = []
            if split_off:
                missing.append('split halves off')
            if collapsed:
                missing.append('own-E1 omitted: E1 collapsed')
            if not split_off and not collapsed:
                missing.append('equal-depth effects unavailable')
            elif not collapsed:
                missing.append('own-E1 equal-depth effect unavailable')
            elif not split_off:
                missing.append('held-out equal-depth effect unavailable')
            scope_part = f'one per-chromosome minimum cis target ({"; ".join(missing)})'
            cols_used = []
        basis = (scope_part + '; '
                 + ('other conditions stay at full depth' if other_maps else 'both conditions drawn to this target'))
        add('equal-depth draw scope and target', val, basis, key='equal_depth_target',
            table=('values.tsv ' + ', '.join(cols_used)) if cols_used else 'values.tsv')
    row('segregation_pooled', 'A/B contact ratio, pooled-map classes')
    # the rows on the same fixed reference classes point to the held-out problem where it turns the strength
    pointer = held_out_pointer(s, comparisons)
    row('segregation', f'A/B contact ratio, fixed {ref} classes (segregation, mean A minus mean B of '
        'per-bin log2 A/B scores across all classified bins)', fact=pointer, strata=True)
    corner = {b: comparisons.get(f'corner_{b}') for b in CORNER_BLOCKS}
    got = [b for b in CORNER_BLOCKS if not isinstance(corner[b], (str, type(None)))]
    if got:
        add(f'saddle corners on {ref} classes, mean O/E: ' + ' / '.join(got),
            ' / '.join(_diff(corner[b], cond) for b in got),
            '; '.join(x for x in (' / '.join(_p(corner[b], cond) for b in got), pointer) if x.strip(' /')),
            table=SOURCE['corner'])
    for src, side in ((ref, 'ref'), (cond, 'cond')):
        got = [(b, comparisons.get(f'class_{b}_{side}')) for b in CORNER_BLOCKS]
        got = [(b, x) for b, x in got if x is not None and not isinstance(x, str) and _f(_prim(x, cond).get('effect'))
               is not None]
        if got:
            spans = lambda b, c: _span([_f(r.get(f'class_{b}_{side}')) for r in rows if r['condition'] == c])
            add(f'class contacts on {src} classes, mean O/E per map: ' + ' / '.join(f'{b[0]}-{b[1]}' for b, _ in got),
                '; '.join(f'{b[0]}-{b[1]} {spans(b, ref)} → {spans(b, cond)} ({_diff(x, cond)})' for b, x in got),
                '; '.join(x for x in (' / '.join(_p(x, cond) or 'no test' for _, x in got),
                                      pointer if side == 'ref' else '') if x),
                table=f'values.tsv class_<block>_{side}: per_sample.tsv of step contact_change')
    fit = {}
    for c in [ref, cond, *s['others']]:
        v = [_f(r.get('r_with_baseline')) for r in rows if r['condition'] == c]
        if any(x is not None for x in v):
            fit[c] = _span(v)
    if len(fit) >= 2:
        add(f'fit of the {ref} classes: r of E1 with the {ref} baseline', '; '.join(f'{c} {v}' for c, v in fit.items()),
            f'{ref} maps are members of the baseline', table='agreement.tsv of e1_concordance')
    if not collapsed:
        F += corners_records(s, comparisons, sec, R)
    return R, F, sec, columns


def band_text(c, cond):
    """(value, basis) of the main strength's change in each distance band but the main one ('0-1Mb -0.0192, 1Mb-10Mb
    +0.52, 10Mb- +0.71', 'p 1 / p 0.333 / p 0.333'), from the across reading compare already ran on the step's result
    (compartment_strength's strength_by_distance, by band); None when it did not."""
    across = getattr(c, 'across', None) or {}
    for x in across.values():
        subs = x.get('subs') or {}
        shown = [(v, sub) for v, sub in subs.items() if v != x.get('ref') and not isinstance(sub, str)
                 and _f(_prim(sub, cond).get('effect')) is not None]
        if shown:
            ps = [_p(sub, cond) for _, sub in shown]
            return (', '.join(f'{v} {_diff(sub, cond)}' for v, sub in shown),
                    ' / '.join(p or 'no test' for p in ps) if any(ps) else '')
    return None


def _sign(c, cond):
    e = _f(_prim(c, cond).get('effect'))
    return None if not e else ('up' if e > 0 else 'down')


def heldout_evidence(s):
    """(direction, why) of the held-out strength change of the condition from the reference, on its own evidence: with
    two or more units a side the replicates (every unit's held-out strength of one condition above every one of the
    other; units as the comparison counts them); else the chromosome-block interval of the change of the sides' mean
    log2 held-out strength without 0 (e1_concordance heldout_change.tsv, from the per-chromosome corner sums of
    compartment_split_half). (None, why) when neither sets a direction."""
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
    path = _table(s['conc'], 'heldout_change')
    row = next((r for r in (_read(path) if path else []) if r['condition'] == cond), None)
    if row is None:
        return None, 'no per-chromosome corner sums'
    lo, hi, n = (_f(row.get(k)) for k in ('heldout_change_block_low', 'heldout_change_block_high', 'heldout_change_blocks'))
    if lo is None or hi is None:
        return None, (f'no chromosome-block interval of the held-out change ({int(n or 0)} chromosomes common to the '
                      'maps: under three, or under half the draws with a strength on every map)')
    why = f'chromosome-block 95 % interval of the held-out difference [{lo:+.3g}, {hi:+.3g}] over {int(n)} chromosomes'
    return ('up' if lo > 0 else 'down' if hi < 0 else None), why


def corners_records(s, comparisons, sec, R):
    """The settled fork of the corners chosen on the map read (appended to R: the in-sample row it names). Corners
    chosen on the reads they are then read on carry those reads' noise (the in-sample reading I runs high); corners
    chosen on the other half of the reads (held-out, H) are diluted by the half's own noise (H runs low): the change
    lies between them. Own E1 and H changes of one sign agree: no fork. Of opposite sign the own direction is not read,
    and the held-out direction stands only on its own evidence (heldout_evidence); without it the change is read as no
    difference. I, from the same half as H, is listed beside: the same-depth check that the sign turns with the
    selection, not with depth."""
    cond = s['cond']
    own, held, ins = (comparisons.get(k) for k in ('strength_own', 'strength_heldout', 'strength_insample'))
    if isinstance(own, (str, type(None))) or isinstance(held, (str, type(None))):
        return []
    so, sh = _sign(own, cond), _sign(held, cond)
    if so == sh or not so or not sh:
        return []
    keys = ['segregation:own', 'segregation:heldout']
    if not isinstance(ins, (str, type(None))):
        R.append(hicpage.reading('saddle strength, corners chosen and read on one half (log2 change)',
                                 _diff(ins, cond), _p(ins, cond), section=sec, key='segregation:insample'))
        keys.insert(1, 'segregation:insample')
    by = 'corners chosen on the map read, or on the other half of its reads'
    found, evidence = heldout_evidence(s)
    if found == sh:
        return [hicpage.fork(by, keys, status='settled', chosen=f'held-out ({sh})',
                             why=f'own E1 and held-out corners give opposite signs, so the own-E1 direction (the '
                                 f'corners following each map\'s own noise) is not read; {evidence}')]
    return [hicpage.fork(by, keys, status='settled', chosen='no difference',
                         why=f'own E1 and held-out corners give opposite signs, so the own-E1 direction (the corners '
                             f'following each map\'s own noise) is not read, and the held-out direction has no '
                             f'evidence of its own ({evidence}): the change lies between the held-out (diluted) and the '
                             'in-sample (selected) reading, which hold 0 between them')]


def segregation_steps(hic, ds, s, params, query):
    """The segregation's steps on top of setup(): the condition and pooled baselines, the A/B contact ratio and the
    saddle strength on each class set (own E1, pooled, reference), the class contacts; the own-class
    strength redone at equal depth on request."""
    common, ref, cond = s['common'], s['ref'], s['cond']
    s['ratio'] = depth_ratio(s['e1'], s['ref_s'], s['cond_s'])
    measure = partial(hic.measure, ds=ds, samples=s['ok'], **common)
    compared = s['ref_s'] + s['cond_s']
    out = {'baseline_condition': s['base_cond'], 'baseline_pooled': s['base_all']}
    steps = {
        'ab_ratio': partial(measure, 'ab_contact_ratio', classes=s['base_ref']),
        'ab_ratio_pooled': partial(measure, 'ab_contact_ratio', classes=s['base_all'], label='pooled'),
        'strength_own': partial(measure, 'compartment_strength', track=s['e1'], label='own'),
    }
    if s['draws']:
        e1_eq = s['e1']
        if len(compared) < len(s['ok']):
            # Scope the E1 input to the compared pair (reusing full-depth jobs) so _redo_inputs does not draw others.
            e1_eq = _check(hic, 'compartment_eigenvector', hic.measure(
                'compartment_eigenvector', ds, samples=compared, label='e1-compared',
                **common, **{**genes_of(params), **(s.get('orient') or {})}), query)
        steps['strength_own_equal_depth'] = partial(
            measure, 'compartment_strength', samples=compared, track=e1_eq, label='own-compared', depth_draws=1)
    steps.update(
        strength_pooled=partial(measure, 'compartment_strength', track=s['base_all'], label='pooled'),
        strength_baseline=partial(measure, 'compartment_strength', track=s['base_ref'], label='baseline'),
    )
    contact = partial(measure, 'class_contact_change', samples=compared,
                      classes={ref: s['base_ref'], cond: s['base_cond']},
                      plot_chrom=params.get('contact_chrom', 'first'), reference=ref, condition=cond)
    *strengths, held, contact_change = parallel(*steps.values(), partial(reference_held_out, hic, ds, s, query), contact)
    out.update(zip(steps, strengths))
    out.update(held)
    out['contact_change'] = s['contact_change'] = contact_change
    s['strength_own'] = out['strength_own']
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
    for step in STRENGTH_STEPS:
        put(step, 'strength_product', step)
    if 'strength_own_equal_depth' in results:
        put('strength_own_equal_depth', 'strength_product_equal_depth', 'strength_own_equal_depth')
    for b in CORNER_BLOCKS:
        put('strength_baseline', b, f'corner_{b}')
    put_held_out(s, table, results)
    path = _table(s['conc'], 'agreement')
    for r in (_read(path) if path else []):
        if r['sample'] in table:
            table[r['sample']]['r_with_baseline'] = r.get('r_with_reference', '')
    for r in results['contact_change'].values():
        if r['sample'] in table:
            side = 'ref' if r['classes_from'] == s['ref'] else 'cond'
            for b in CORNER_BLOCKS:
                table[r['sample']][f'class_{b}_{side}'] = r.get(f'{b[0]}-{b[1]}_OE', '')
    if s['split'] is not None:
        for r in s['split'].values():
            if r['sample'] in table:
                table[r['sample']]['strength_heldout'] = r.get('heldout_strength', '')
                table[r['sample']]['strength_insample'] = r.get('insample_strength', '')
        split_eq = s.get('split_equal_depth') if s.get('split_equal_depth') is not None else s['split']
        if s['draws'] and split_eq is not None:
            for r in split_eq.values():
                if r['sample'] in table:
                    table[r['sample']]['strength_heldout_equal_depth'] = r.get('heldout_strength_equal_depth', '')
    return table


# where each segregation row's per-sample values come from (the query's values.tsv column and the step that made it,
# steps.tsv): the row's note in REPORT.md names it, so the strength rows say their step as the switching rows do
SOURCE = {
    'strength_own': 'values.tsv strength_own: strength_product of step strength_own (compartment_strength on each map\'s own E1)',
    'strength_pooled': 'values.tsv strength_pooled: strength_product of step strength_pooled (classes of baseline_pooled)',
    'strength_baseline': 'values.tsv strength_baseline: strength_product of step strength_baseline (classes of baseline_reference)',
    'strength_baseline_held_out': 'values.tsv strength_baseline_held_out: strength_product of steps strength_baseline_without_<n> and strength_baseline_without_<n>_others (classes of baseline_reference_without_<n>, or the remaining reference map\'s own E1 when one map is left, reference unit n left out): a reference map\'s and a map paired with a reference unit on the set without that unit, any other map\'s the geometric mean over the sets',
    'strength_own_equal_depth': 'values.tsv strength_own_equal_depth: step strength_own_equal_depth',
    'strength_heldout_equal_depth': 'values.tsv strength_heldout_equal_depth: heldout_strength_equal_depth of step split_equal_depth (or split when no other conditions are selected; compartment_split_half)',
    'strength_heldout': 'values.tsv strength_heldout: heldout_strength of step split (compartment_split_half)',
    'segregation': 'values.tsv segregation: step ab_ratio (classes of baseline_reference)',
    'segregation_pooled': 'values.tsv segregation_pooled: step ab_ratio_pooled (classes of baseline_pooled)',
    'corner': 'values.tsv corner_AA, corner_BB, corner_AB: step strength_baseline',
}


SEGREGATION_METRICS = ('strength_own', 'strength_pooled', 'strength_baseline', 'strength_baseline_held_out',
                       'strength_own_equal_depth', 'segregation_pooled', 'segregation',
                       'strength_heldout', 'strength_heldout_equal_depth', 'strength_insample',
                       *[f'corner_{b}' for b in CORNER_BLOCKS],
                       'class_AA_ref', 'class_BB_ref', 'class_AB_ref', 'class_AA_cond', 'class_BB_cond',
                       'class_AB_cond')   # STRENGTH_STEPS compared on their results


# ---------------------------------------------------------------------------------------------------------- parts
def parts_records(s):
    """Read the recipe's chromosome-part results for the reference and condition: per part the E1 r, the switches
    and, for the condition's samples, the part's own gate and state (by_sample_parts: the whole map's rule on the
    part's bins and held-out strength); a part whose E1 shares too little with the reference reads no switches."""
    path = _table(s['conc'], 'parts')
    switch_path = _table(s['conc'], 'switching_by_part')
    state_path = _table(s['conc'], 'by_sample_parts')
    ref, cond = s['ref'], s['cond']
    pairs = [r for r in (_read(path) if path else []) if {r['condition_a'], r['condition_b']} == {ref, cond}]
    switches = {r['part']: r for r in (_read(switch_path) if switch_path else []) if r['condition'] == cond}
    states = {}
    for r in (_read(state_path) if state_path else []):
        if r['group'] == cond:
            states.setdefault(r['part'], []).append(r)
    parts = list(dict.fromkeys(r['part'] for r in pairs))
    if len(parts) < 2:
        return []
    readings = []
    for name in parts:
        rows = [r for r in pairs if r['part'] == name]
        r_span = _span([_f(r['pearson']) for r in rows])
        n_span = _span([_f(r['n']) for r in rows], lambda n: f'{n:,.0f}')
        bits = [f'E1 r {r_span} ({n_span} valid bins per pair)'] if r_span else []
        mine = states.get(name, [])
        little = bool(mine) and all(str(r.get('shares_little')).lower() == 'true' for r in mine)
        if mine:
            said = {}   # one sentence, the samples it holds for (a part of one chromosome says the same of each)
            for r in mine:
                said.setdefault(r['own_segregation'] + (
                    f" (held-out strength {_fmt(r.get('heldout_strength'), 3)} [{_fmt(r.get('heldout_low'), 3)}, "
                    f"{_fmt(r.get('heldout_high'), 3)}])" if _f(r.get('heldout_low')) is not None else ''),
                    []).append(r['sample'])
            bits.append(f'{cond} on its own E1: ' + '; '.join(f"{', '.join(who)} {text}" for text, who in said.items()))
        row = switches.get(name)
        if little:
            bits.append('E1 shares under 16 % of its variance with the reference here: switches not read')
        elif row:
            ab, ba = row['n_mean_A_to_B'], row['n_mean_B_to_A']
            n = int(row['n_mean_A']) + int(row['n_mean_B'])
            bits.append(f'A→B {ab}, B→A {ba} ({n:,} bins on the condition means)')
        if bits:
            readings.append(hicpage.reading(name, '; '.join(bits),
                                            section='parts (selected chromosomes)', table='parts.tsv of e1_concordance'))
    return readings


# ------------------------------------------------------------------------------------------------------- the page

def resolution_records(s):
    """Per-map held-out H on both layers, with the per-chromosome values in REPORT.md."""
    coarse = s.get('split_coarse')
    if coarse is None:
        return [], []
    fine = s['split']
    fine_kb, coarse_kb = (f'{result.params["resolution"] / 1000:g} kb' for result in (fine, coarse))

    def h(job):
        row = next(iter(_split_rows(job, 'split')), {})
        value, low, high = (_f(row.get(k)) for k in ('heldout_strength', 'heldout_low', 'heldout_high'))
        if value is None:
            return 'unavailable'
        chroms = [c for c in (row.get('chroms') or '').split(', ') if c]
        interval = f' [{low:.3g}, {high:.3g}]' if low is not None and high is not None else \
            f' (no interval: {len(chroms)} chromosome{"s" if len(chroms) != 1 else ""}, a chromosome draw needs three)' \
            if 0 < len(chroms) < 3 else ' (interval unavailable)'
        return f'H {value:.3g}{interval}'

    readings = []
    detail = ['## Held-out strength by chromosome and resolution', '',
              f'| sample | chromosome | H at {fine_kb} | H at {coarse_kb} |', '|---|---|---:|---:|']
    for sample, coarse_job in coarse.jobs.items():
        fine_job = fine.jobs[sample]
        readings.append(hicpage.reading(sample, f'{fine_kb} {h(fine_job)} · {coarse_kb} {h(coarse_job)}',
                                       section='held-out strength by resolution',
                                       table='split.tsv and by_chrom.tsv of steps split and split_coarse'))
        a, b = ({r['chrom']: r['heldout_strength'] for r in _split_rows(job, 'by_chrom')}
                for job in (fine_job, coarse_job))
        for c in dict.fromkeys([*a, *b]):
            detail.append(f'| {sample} | {c} | {_fmt(a.get(c)) or "—"} | {_fmt(b.get(c)) or "—"} |')
    return readings, [*detail, '']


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
        R, F, sec, cols = segregation_records(s, rows, comparisons, params, s.get('draws', 0), s.get('ratio'))
        readings += R
        forks += F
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
    gates += held_out_gates(hic, ds, s, rows, results, comparisons, folder, strata_of(params))
    steps = getattr(s.get('e1'), 'jobs', None) or {}
    # K1: a region whose axis the two-block rule replaced is a fact of the page (this row); one where the rule fired and
    # no replacement was made is compartment_eigenvector's validity gate (regions_two_block_kept), not repeated here
    actions = [(sample, row) for sample, job in steps.items()
               for path in [getattr(job, 'tables', {}).get('axes')] if path and Path(path).is_file()
               for row in _read(path) if str(row.get('two_block_action') or '').startswith('replaced')]
    if actions:
        readings.append(hicpage.reading('autosomal axes replaced by the two-block rule',
                                       '; '.join(f'{sample} {r["region"]}: {r["two_block_action"]}' for sample, r in actions),
                                       section=first, table='axes.tsv of compartment_eigenvector'))
    R, _ = others_records(s, comparisons if segregation else None)
    readings += R
    readings += parts_records(s)
    resolution, by_chrom = resolution_records(s)
    readings += resolution
    keys = ('strength_pooled', 'segregation_pooled') if segregation else ('strength_baseline',)
    detail = ['## Per-sample values', '', f'{folder / "values.tsv"} (one row per sample; the steps\' result files in '
              'steps.tsv)', '', *by_chrom]
    # the depth ratio the own-E1 strength is read at (depth_draws' check: the Choices line says when it reaches the
    # ratio from which that change moves with depth); none where own E1 is not read (every E1 collapsed)
    depth = {'ratio': s['ratio'], 'what': f'median cis contacts of {s["ref"]} and {s["cond"]}'} \
        if segregation and s.get('ratio') and not collapsed else {}
    return hic.QueryResult(name, folder, results, gates=gates, readings=readings, forks=forks,
                           design=design_text(rows, comparisons, s['ref'], s['cond'], keys),
                           subject=subject_text(ds, params, s['ref'], s['cond']), columns=columns, more=list(more),
                           detail='\n'.join(detail), depth=depth)


def steps_of(s):
    """The steps setup() ran, by name (QueryResult.results)."""
    out = {'e1': s['e1'], 'baseline_reference': s['base_ref'], 'concordance': s['conc']}
    for step in ('split', 'split_equal_depth', 'split_coarse'):
        if s.get(step) is not None and (step != 'split_equal_depth' or s.get(step) is not s.get('split')):
            out[step] = s[step]
    return out
