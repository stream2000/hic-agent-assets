"""Hi-C rules of the core set: the resolutions, matrix formats and `.hic` normalization vectors the selected maps give a default,
the loop callers, the registered loop and boundary calls, the per-sample cooler HiCCUPS switch, the lengths that must be whole
bins, and the label, batch and depth checks. A rule here reads plain data the engine hands it (`given`, as rules/genomics.py
describes; `given["objects"]` are the contract records of the samples' maps, one per matrix format a sample registers, a sample's
formats in the order a matrix is taken from) and imports nothing but the standard library."""

import itertools
import json
import math

LABEL_PARAM = 'label_check'
BATCH_PARAM = 'batch_check'
RAW_CIS = 'raw cis contacts'      # what a sample's depth basis says when it is a raw contact count (depth_rule.RAW_CIS)


# The sample pairs a verdict compares beyond the reference ones are declared as data, in the verdict's `compares`
# (carried into the template's depth_rule): an entry is the bare word `replicates`, or a mapping whose `kind` is one of
# KINDS. The engine names no parameter of any reading; the declaration says which parameters hold what.
#   second_baseline: a second condition pair set against its own replicates.
#     baseline: the parameter naming the baseline condition; compared: the parameter naming the condition set against it;
#     when: the switch parameter (the pairs are compared only when its value is on); what: the words the pair is
#     called by, with {baseline} and {compared} standing for the two condition names.
#   ordered_steps: each step of an ordered series of conditions.
#     order: the parameter holding the order.
KINDS = {'second_baseline': ('baseline', 'compared', 'when', 'what'), 'ordered_steps': ('order',)}
REPLICATES = 'replicates'


def compare_problems(entry):
    """Why one `compares` entry is not a declaration the rule can read (None when it is)."""
    if entry == REPLICATES:
        return None
    if not isinstance(entry, dict) or entry.get('kind') not in KINDS:
        return f'{entry!r} is not `{REPLICATES}` or a mapping with kind: {" | ".join(KINDS)}'
    missing = [k for k in KINDS[entry['kind']] if not isinstance(entry.get(k), str) or not entry[k]]
    extra = sorted(set(entry) - set(KINDS[entry['kind']]) - {'kind'})
    return (f"{entry['kind']} needs {', '.join(KINDS[entry['kind']])}; missing or not text: {', '.join(missing)}" if missing else
            f"{entry['kind']} takes only {', '.join(KINDS[entry['kind']])}; also given: {', '.join(extra)}" if extra else None)


def declared(value):
    """{sensitive, basis, compares} of a measure in the template's depth_rule: compares, the sample pairs its verdict
    compares beyond the reference ones (pairs). An entry the rule cannot read is refused: silently ignoring it would
    leave a comparison out of the coverage."""
    compares = list(value.get('compares') or [])
    for entry in compares:
        problem = compare_problems(entry)
        if problem:
            raise ValueError(f'depth_rule compares: {problem}')
    return {'sensitive': bool(value.get('sensitive')), 'basis': value.get('basis'), 'compares': compares,
            'default_draws': bool(value.get('default_draws'))}


def pairs(groups, reference, values, compares=()):
    """[(what, baseline pairs, compared pairs)]: the sample pairs a verdict compares and the replicate pairs it compares
    them against (review 11-15 #8 and flows #4: coverage only on the reference condition missed the rest). `compares`
    is the verdict's declaration (KINDS); `values` the call's parameters it names.
    - always: the reference replicates against the reference with each other condition (without a reference condition,
      as the quality checks compare: every condition's replicate pairs against every pair across conditions);
    - second_baseline (switch on, both conditions present): the baseline condition's replicates against baseline x
      compared condition;
    - ordered_steps (the order parameter given): each step a -> b, the replicates of a and b against a x b; where
      neither has two samples (the usual time series: one sample per time point) that baseline is empty, and an empty
      baseline is not "beaten by everything": the step is set against the reference condition's replicate pairs, the
      ruler trajectory_steps lists beside the step (ruler_condition), the one every dataset has;
    - replicates (the agreement rule: own, other, usual): each condition's replicate pairs against the replicate pairs
      of the other conditions (an outlier is a replicate pair farther apart than the others)."""
    across = lambda a, b: [(x, y) for x in groups.get(a) or [] for y in groups.get(b) or []]
    reps = lambda c: list(itertools.combinations(groups.get(c) or [], 2))
    if reference in groups:
        out = [('reference', reps(reference), [p for c in groups if c != reference for p in across(reference, c)])]
    else:
        out = [('reference', [p for c in groups for p in reps(c)],
                [p for a, b in itertools.combinations(groups, 2) for p in across(a, b)])]
    # in a fixed order whatever the declaration's: the order of the receipt's `compared` list
    for entry in sorted(compares, key=lambda e: list(KINDS).index(e['kind']) if e != REPLICATES else len(KINDS)):
        if entry == REPLICATES:
            out += [(f'the {c} replicates against the replicate pairs of the other conditions',
                     [p for d in groups if d != c for p in reps(d)], reps(c)) for c in groups if len(groups[c]) > 1]
        elif entry['kind'] == 'second_baseline':
            base, other = values.get(entry['baseline']), values.get(entry['compared'])
            if values.get(entry['when']) and base in groups and other in groups:
                out.append((entry['what'].format(baseline=base, compared=other), reps(base), across(base, other)))
        elif entry['kind'] == 'ordered_steps':
            order = [c for c in values.get(entry['order']) or [] if c in groups]
            ruler = reps(reference) if reference in groups else [p for c in groups for p in reps(c)]
            out += [(f'the time-course step {a} -> {b}', reps(a) + reps(b) or ruler, across(a, b),
                     'the reference condition\'s replicate pairs, since neither condition has two samples' if not reps(a) + reps(b) and ruler else '')
                    for a, b in zip(order, order[1:])]
    return out


def coverage(depths, comparisons, bases=None):
    """Compare each verdict's largest depth ratio with its own replicate baseline.

    For a stored symmetric sum S, the raw count lies between S/2 and S. A
    depth gap must hold even at the ends of those intervals. Unread depths and
    ambiguous coverage stay unknown.
    """
    bases = bases or {}

    def bounds(sample):
        total = depths[sample]
        return (total if bases.get(sample, RAW_CIS) == RAW_CIS else total / 2, total)

    def ratio_bounds(pair):
        (a_low, a_high), (b_low, b_high) = map(bounds, pair)
        return (max(1, a_low / max(1, b_high), b_low / max(1, a_high)),
                max(1, a_high / max(1, b_low), b_high / max(1, a_low)))

    def ratio_value(pair):
        """The ratio of the two numbers the maps store, when both are the same kind (two cooler cis counts, or two .hic sums: a
        sum is about twice the contacts for every .hic, so its ratio is the ratio of the contacts). None for a raw count against a
        stored sum: that ratio is known only within a factor 2."""
        if len({bases.get(s, RAW_CIS) == RAW_CIS for s in pair}) > 1:
            return None
        a, b = (max(1, depths[s]) for s in pair)
        return max(a, b) / min(a, b)

    def largest(pairs):
        values = [ratio_value(pair) for pair in pairs]
        return None if None in values else max(values)

    out = []
    for what, base, comp, *source in comparisons:
        if not comp:
            continue
        samples = {s for pair in base + comp for s in pair}
        stored = any(bases.get(s, RAW_CIS) != RAW_CIS for s in samples)
        within = cross = covered = unknown = None
        within_value = cross_value = None
        if any(depths.get(s) is None for s in samples):
            unknown = 'sample depths could not all be read'
        else:
            cross_low, cross_high = map(max, zip(*map(ratio_bounds, comp)))
            cross = cross_low
            # the ratio of the numbers the maps store (the cis counts themselves when the map stores them): what a page prints
            cross_value = largest(comp)
            if base:
                within_low, within_high = map(max, zip(*map(ratio_bounds, base)))
                within = within_high
                within_value = largest(base)
                if cross_low > within_high:
                    covered = False
                elif cross_high <= within_low:
                    cross, within, covered = cross_high, within_low, True
                else:
                    unknown = 'the stored .hic cis matrix sums do not establish whether the compared pairs exceed the replicate baseline'
        out.append({'what': what, 'within': within, 'cross': cross, 'baseline': source[0] if source else '',
                    'stored': stored, 'unknown': unknown, 'covered': covered,
                    'within_value': within_value, 'cross_value': cross_value})
    return out


def _x(v):
    return f'{v:.2f}x'


STORED = 'the ratio of the stored .hic cis matrix sums'


def _ratio(c, which):
    """A depth ratio as a page prints it, with where it comes from. Cooler maps give their cis counts: the ratio is the one of the
    counts. .hic maps store a cis matrix sum S (the contacts lie between S/2 and S): their ratio is the ratio of the sums, said so.
    The bound (the ratio can be no smaller than the cross one, no larger than the within one) is printed, labelled a bound, only
    when no ratio can be read (a count against a sum, or no sum read)."""
    if not c['stored']:
        return f'up to {_x(c[which])}'
    value = c.get(which + '_value')
    if value is not None:
        return f'up to {value:.1f}x, {STORED}'
    word = 'at least' if which == 'cross' else 'at most'
    return f'{word} {_x(c[which])}, a bound from the stored .hic cis matrix sums'


def _cover(c):
    if c['unknown']:
        return f"for {c['what']}, {c['unknown']}"
    if c['covered'] is None:
        return (f"for {c['what']}, no replicate pair to set the depth ratios ({_ratio(c, 'cross')}) against: not judged, "
                'not counted as beyond')
    if c['what'] == 'reference':
        return (f"the depth ratios between the reference replicates ({_ratio(c, 'within')}) cover the cross-condition "
                f"ones ({_ratio(c, 'cross')})")
    return (f"for {c['what']}, the baseline replicates{' (' + c['baseline'] + ')' if c.get('baseline') else ''} "
            f"({_ratio(c, 'within')}) cover the compared pairs ({_ratio(c, 'cross')})")


def _beyond(c):
    compared = _ratio(c, 'cross')
    if c['what'] == 'reference':
        return (f"the cross-condition depth ratios ({compared}) go beyond those between the reference "
                f"replicates ({_ratio(c, 'within')})")
    return (f"for {c['what']}, the depth ratios ({compared}) go beyond the baseline replicates"
            f"{' (' + c['baseline'] + ')' if c.get('baseline') else ''} ({_ratio(c, 'within')})")


def _contacts(samples, depths, bases):
    """'C1 1,200,000, T1 400,000' of the samples, in order: the raw cis contacts, or the stored .hic cis matrix sums (said so);
    a depth that could not be read says unknown."""
    def one(s):
        n = depths.get(s)
        if n is None:
            return f'{s} unknown'
        return f'{s} {n:,}' + ('' if bases.get(s, RAW_CIS) == RAW_CIS else ' (stored .hic cis matrix sum)')
    return ', '.join(one(s) for s in samples)


def differ(c):
    """Whether the compared pairs of one comparison (coverage()) certainly differ in depth: the ratio of the numbers the maps
    store, else its lower bound, above 1. Unread depths do not differ as far as the rule knows."""
    if c['unknown'] and c['cross'] is None:
        return False
    ratio = c['cross_value'] if c.get('cross_value') is not None else c['cross']
    return ratio is not None and ratio > 1


def depth_facts(param, values, compared, depths, bases, checked, drawn=False):
    """The facts a card prints for a depth-sensitive measure (D151): the cis contacts of the samples its verdict compares, the
    largest depth ratio of the compared pairs against the replicate pairs (coverage()), and how the call turns equal depth on,
    or off when the measure reads it by default (drawn). No threshold decides anything here: the agent reads the numbers and
    the measure's basis and chooses."""
    samples = list(dict.fromkeys(s for _, base, comp, *_ in compared for pair in base + comp for s in pair))
    ratios = '; '.join(dict.fromkeys(_beyond(c) if c['covered'] is False else _cover(c) for c in checked))
    head = f"cis contacts of the compared samples: {_contacts(samples, depths, bases)}; {ratios}; "
    if drawn:
        return head + (f"one equal-depth draw (seed 0) down to the shallowest selected sample, full depth beside it; give "
                       f"{param}=[] to read full depth only")
    also = ' or depth_seeds=[0] for every family' if 'depth_seeds' in values and param != 'depth_seeds' else ''
    return head + f"to read it at equal depth give {param}=[0]{also} (one draw; more seeds, e.g. [0, 1, 2], draw more)"


def reason(param, d, requested, off, checked, facts, drawn=False):
    """(branch, reason) of one measure: main (full depth) or depth (same depth), and why in one clause a card prints
    verbatim ("reads same depth (why: <reason>)", "full depth only this time (same depth not computed: <reason>)");
    checked: its coverage (coverage(): one entry per comparison its verdict makes); facts: depth_facts() of the measure;
    drawn: a count of called features read at equal depth by default because the compared depths differ.
    Otherwise same depth is computed only when the call asks for it (D151)."""
    basis = f" (registry basis: {d['basis']})" if d.get('basis') else ''
    if drawn:
        return 'depth', (f'this measure counts called features, read at equal depth by default when the compared depths '
                         f'differ{basis}; {facts}')
    if off:
        return 'main', f'the call turned same depth off ({param}=[])'
    if requested and d['sensitive']:
        return 'depth', f'the call requested a same-depth reading and this measure is declared depth-sensitive{basis}'
    if not checked:
        return 'main', 'there is no cross-condition pair, so no depth difference enters a change'
    if not d['sensitive']:
        return 'main', f'this measure is not declared depth-sensitive{basis}'
    return 'main', f'this measure is declared depth-sensitive{basis}; {facts}'


def _has_layers(entry, required):
    """HiCCUPS conversion reads standard resolution groups in one .mcool: every required resolution is a layer of it, all in one
    file, each at its standard group."""
    layers = {int(size): layer for size, layer in ((entry or {}).get('layers') or {}).items()}
    paths = {layers[size]['path'] for size in required if size in layers}
    return (required <= layers.keys() and len(paths) == 1
            and all(layers[size]['group'] == f'/resolutions/{size}' for size in required))


# ---- the contract records the rules below read ----------------------------------------------------------------------------

FORMAT_WORDS = {'mcool': 'cooler/mcool', 'juicer_dense': 'Juicer dense matrices', 'hic': '.hic'}
SELECTION = ['reference_condition', 'conditions', 'confirmed_groups', 'groups', 'exclude_samples']


def _have(objects):
    """{sample: {format: [resolutions]}} of the records, a sample's formats in the order the engine gave them (the order a matrix
    is taken from: the first format that has a resolution reads it)."""
    out = {}
    for o in objects:
        sizes = out.setdefault(o['sample'], {})
        if o['format'] is not None:
            sizes[o['format']] = o['resolutions']
    return out


def _format_at(have, size):
    """The format a sample's matrix at `size` is read from (the first format that has it), or None."""
    return next((kind for kind, sizes in have.items() if int(size) in sizes), None)


def shared_resolutions(objects, formats=None, samples=None):
    """The bin sizes every sample (those of `samples`, else every one in `objects`) has, ascending. `formats` (a list of names, or
    a comma-separated string) keeps, per sample, the sizes it would be read at in one of those formats; without it a size any
    format of the sample has counts (contract.shared_resolutions, over the records)."""
    if isinstance(formats, str):
        formats = [k.strip() for k in formats.split(',') if k.strip()]
    by_sample = _have(objects)
    sizes = [{r for r in {r for rs in by_sample[name].values() for r in rs}
              if formats is None or _format_at(by_sample[name], r) in formats}
             for name in (by_sample if samples is None else samples)]
    return sorted(set.intersection(*sizes)) if sizes else []


def _distance_label(bp):
    for unit, factor in (('Mb', 1_000_000), ('kb', 1_000)):
        if bp >= factor:
            return f'{bp / factor:g} {unit}'
    return f'{bp:g} bp'


def _refs(value):
    """The names a value reads as `$name` (a dotted `$a.b` reads `a`)."""
    if isinstance(value, str):
        return {value[1:].split('.')[0]} if value.startswith('$') else set()
    if isinstance(value, dict):
        return set().union(set(), *(_refs(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(set(), *(_refs(v) for v in value))
    return set()


def _enabled(value):
    return bool(value) and all(not isinstance(item, list) or bool(item) for item in value)


def _selected_have(given):
    return list(dict.fromkeys(o['sample'] for o in given['objects']))


# the vectors a .hic holds: a record's `vectors` is the footer's table ({bin size as text: [names]}, None when the file cannot be
# read here) and `declared_normalizations` the registry's file-level list (Contract.vector_table, over the record)

def _vector_table(record, resolutions):
    """{held, footer, registry, resolutions} for the resolution(s) a read concerns: `footer` the vectors the file lists there
    ({bin size: [names]}, None when it cannot be read, no resolution is named or none named is one it lists), `registry` the
    registry's list, `held` the vectors the read may use (the vectors held at every listed resolution, in the file's order, else
    the registry's list)."""
    declared = list(record['declared_normalizations'] or [])
    table = record['vectors']
    if table is None or resolutions is None:
        return dict(held=declared, footer=None, registry=declared, resolutions=None)
    asked = [resolutions] if isinstance(resolutions, (int, str)) else list(resolutions)
    footer = {int(r): list(table[str(int(r))]) for r in asked if str(int(r)) in table}
    if not footer:
        return dict(held=declared, footer=None, registry=declared, resolutions=[int(r) for r in asked])
    first = next(iter(footer.values()))
    return dict(held=[v for v in first if all(v in h for h in footer.values())], footer=footer, registry=declared,
                resolutions=[int(r) for r in asked])


def _vector_rows(tables, chosen):
    """[{sample, resolution, footer, registry, chosen}]: for each sample's table and each resolution it was read at, the vectors
    the footer lists there, the registry's list and the vector chosen (the plan record's `inputs.vectors`)."""
    return [dict(sample=sample, resolution=r, footer=None if r is None else (table['footer'] or {}).get(r),
                 registry=table['registry'], chosen=chosen)
            for sample, table in tables.items() for r in table['resolutions'] or [None]]


def _read_at(params):
    """The bin size a vector default is chosen for when the plan already has one (`bin_size`), as the list a vector read takes,
    else None: the registry's file-level list then decides."""
    size = params.get('bin_size')
    return [size] if isinstance(size, int) and not isinstance(size, bool) else None


# ---- resolutions ----------------------------------------------------------------------------------------------------------

def finest_shared_resolution(args, given):
    """dataset.finest_shared_resolution[:<format>[,<format>][:<bp>|selected]]: the finest resolution every sample has in one of
    the listed formats, for a family whose operators read only those (P(s) reads cooler: a 1 kb bin that only the .hic has would
    bind Juicer maps the decay operators refuse). A resolution an earlier format has is read from it, so a listed format later in
    the order counts only where no earlier unlisted one has it. Without any, the finest shared resolution (the compile then says
    which operator does not read the format).
    :<bp>: without a listed format every sample has, the finest shared resolution at or above <bp> (else the one nearest it), not
    the finest bin another format stores: a .hic often holds 1 kb, which the family's convention never reads (loops: Juicer
    HiCCUPS' finest default resolution, the parameter's source); the conversion then makes that layer. `selected`: only the
    layers the call's samples share count, layers held only by samples outside it are ignored."""
    every = given['inputs']['shared_bin_sizes']
    if not args:
        return dict(value=min(every), source='data', facts=['registry.shared_bin_sizes'])
    kinds, floor = args[0], (args[1] if len(args) > 1 else '')
    shared = shared_resolutions(given['objects'], kinds)
    facts = [f'shared_resolutions[{kinds}]', 'registry.shared_bin_sizes']
    if floor == 'selected':
        return dict(value=shared[0] if shared else min(every, default=None), source='data', facts=facts)
    if shared or not floor:
        return dict(value=shared[0] if shared else min(every), source='data', facts=facts)
    above = [r for r in every if r >= int(floor)]
    value = above[0] if above else max(every)
    words = ', '.join(FORMAT_WORDS.get(k, k) for k in kinds.split(','))
    return dict(value=value, source='data', facts=facts,
                why=(f'{given["name"]}={value}: no resolution every selected sample has as {words}, so the finest shared '
                     f'resolution at or above {floor} bp' + ('' if above else f' (none is; the coarsest, {value} bp)')
                     + f' of {", ".join(map(str, every))}'))


def shared_resolution_for_log_bins(args, given):
    """dataset.shared_resolution_for_log_bins:<formats>: the coarsest shared layer whose diagonal spacing fits the tightest nominal
    log bin (the declaration's `logbin_ranges`: for each measure asked and gate on, the range parameter and its bins per
    decade); the nearest to 1 kb when none fits or no distance range is active."""
    params, spec = given['params'], given['spec']
    formats, every = args[0], given['inputs']['shared_bin_sizes']
    limits = []
    asked = params.get('measures')
    for rule in spec.get('logbin_ranges', []):
        if asked and rule['measure'] not in asked:
            continue
        if any(not _enabled(params.get(gate[1:])) for gate in rule['when']):
            continue
        bands = params.get(rule['range'][1:])
        if not isinstance(bands, list) or not bands:
            continue
        if not isinstance(bands[0], list):
            bands = [bands]
        density = rule['bins_per_decade']
        for band in bands:
            if not isinstance(band, list) or len(band) != 2:
                continue
            lo, hi = band
            if all(isinstance(v, (float, int)) and math.isfinite(v) for v in band) and 0 <= lo < hi:
                # Fixed logbin_expected edges are rounded to whole diagonals. Use the spacing before rounding
                # to preserve the nominal density rather than count the wider bins the rounding leaves.
                limits.append((lo * math.expm1(math.log(10) / density), lo, hi, density))
    chosen = min(limits) if limits else None
    facts = [f'shared_resolutions[{formats}]']
    if chosen:
        limit, lo, hi, density = chosen
        samples = given['inputs']['selected_samples'] or None
        eligible = [r for r in shared_resolutions(given['objects'], formats, samples) if r <= limit]
        if eligible:
            size = max(eligible)
            return dict(value=size, source='data', facts=facts,
                        why=(f'Decay layer {_distance_label(size)} is the coarsest shared layer that fits '
                             f'the nominal log bins at {_distance_label(lo)}–{_distance_label(hi)} '
                             f'(cooltools logbin_expected, {density} bins per decade).'))
    shared = shared_resolutions(given['objects'], formats) or every
    size = min(shared, key=lambda r: (abs(r - 1000), r))
    why = 'no shared layer fits the nominal log-bin spacing' if chosen else 'there is no active distance range'
    return dict(value=size, source='data', facts=facts, why=f'Decay layer {_distance_label(size)} uses the nearest-1 kb default because {why}.')


def _near_parts(args):
    """(target, formats, switch, switched target) of `<target>[:<formats>][?<switch>:<target>]`."""
    head, _, cond = ':'.join(args).partition('?')
    target, _, kinds = head.partition(':')
    switch, _, other = cond.partition(':')
    return target, kinds, switch, other


def _near_reads(args, spec):
    return [_near_parts(args)[2]] if '?' in ':'.join(args) else []


def _near_outranks(args, params):
    """With `?<switch>:<target>`, the switch being on takes the target for the switch: not the dataset's convention."""
    switch = _near_parts(args)[2]
    return bool(switch and params.get(switch))


def shared_resolution_near(args, given):
    """dataset.shared_resolution_near:<target>[:<format>[,<format>]][?<switch>:<target>]: a conventional scale (100 kb for
    compartments, 1 kb for P(s)) mapped onto what the data has: the resolution every sample shares nearest <target> (the lower of
    two equally near), among those in the listed formats only when some are given. `?<switch>:<target>`: another target while
    the switch is on (and then the dataset's convention does not apply)."""
    target, kinds, switch, other = _near_parts(args)
    if switch and given['params'].get(switch):
        target, kinds = other, ''
    shared = shared_resolutions(given['objects'], kinds) if kinds else []
    value = min(shared or given['inputs']['shared_bin_sizes'], key=lambda r: (abs(r - int(target)), r))
    return dict(value=value, source='data', facts=[f'shared_resolutions[{kinds}]' if kinds else 'registry.shared_bin_sizes'])


# ---- matrix formats and vectors -------------------------------------------------------------------------------------------

def matrix_format_choice(args, given):
    """dataset.matrix_format_choice:<bin parameter>:<format>=<value>,...: the value the format the selected samples' matrices
    are read from at that bin size (the first format a sample has it in) maps to, when every sample maps to one value: a
    parameter choosing between recipes that each read one format natively (one recipe per format, one id each) follows the
    data. Samples that map to different values take the value of the key `mixed` when the mapping has one (compartment_method:
    mixed=cooltools, the recipe that converts the other format; the plan's how.params row carries this rule and the receipt the
    conversions); without it they are refused at plan time: one comparison is computed by one recipe, so the caller gives the
    parameter (or registers the missing format). A sample with no mapped format at that bin size gives no value (the compile
    says which matrix is missing)."""
    bin_name, mapping = args
    choice = dict(pair.split('=', 1) for pair in mapping.split(',') if '=' in pair)
    size = given['params'].get(bin_name)
    by_value = {}
    for sample, have in _have(given['objects']).items():
        if size is not None:
            kind = _format_at(have, size)
        else:
            kind = next((k for k, sizes in have.items() if sizes), None)
        if kind in choice:
            by_value.setdefault(choice[kind], {}).setdefault(kind, []).append(sample)
    facts = ['matrix.format_at_bin_size']
    if len(by_value) <= 1:
        return dict(value=next(iter(by_value), None), source='data', facts=facts)
    if 'mixed' in choice:
        return dict(value=choice['mixed'], source='data', facts=facts)
    at = f' at {bin_name}={size}' if size is not None else ''
    found = '; '.join(f"{', '.join(samples)} as {FORMAT_WORDS.get(kind, kind)} ({given['name']}={value})"
                      for value, kinds in by_value.items() for kind, samples in kinds.items())
    return dict(refuse=dict(
        what='selected samples need different recipes',
        hint=(f'The selected samples are read from different matrix formats{at}: {found}. One comparison is computed by one '
              f"recipe, so {given['name']} has no default here. Give {given['name']} explicitly: {' or '.join(by_value)} for every "
              f'sample (a recipe whose operator does not read a sample\'s format converts it where a conversion is registered, '
              f'e.g. a .hic to a cooler; the compile names a sample it cannot read); or register the missing format for the '
              f'other samples, or select samples of one format.'),
        got=sorted(by_value)))


def _vector_basis(value, preferred, lacking):
    """The reason for one common native normalization and the options before running (compiler.vector_fallback_basis)."""
    subject = ', '.join(lacking)
    verb = 'holds' if len(lacking) == 1 else 'hold'
    return (f'{value} for every sample because {subject} {verb} no {preferred}. '
            f'Exclude with exclude_samples={json.dumps(lacking, ensure_ascii=False)} '
            f'to reconsider {preferred}, or accept {value} for all.')


def hic_vector(args, given):
    """dataset.hic_vector:<vector>,<vector>...: the first listed Juicer normalization vector every selected sample's .hic holds
    (read at the plan's bin size when it has one, else from the registry's list), so a native read defaults to a vector the
    files have: SCALE is the juicer_tools 1.22.01 default, KR the default of earlier juicer_tools (1.9.9) and the Juicer pipelines
    of that era, whose files often hold no SCALE. Samples without a .hic do not take part (their maps are not read natively).
    With no listed vector in common the first is kept and the step that reads it refuses at compile with what each file holds,
    so a plan that never reads the .hic is not refused. The record names, for each sample and resolution, the vectors the
    footer lists, the registry's list and the vector chosen."""
    order = [v for v in ':'.join(args).split(',') if v]
    read_at = _read_at(given['params'])
    tables = {o['sample']: _vector_table(o, read_at) for o in given['objects'] if o['format'] == 'hic'}
    held = {sample: table['held'] for sample, table in tables.items()}
    common = [v for v in order if held and all(v in vs for vs in held.values())]
    value = common[0] if common else order[0]
    if common:
        why = f"{value}: the first of {', '.join(order)} that every selected .hic holds ({len(held)} files)"
        if value != order[0]:
            why = _vector_basis(value, order[0], [sample for sample, vectors in held.items() if order[0] not in vectors])
    elif not held:
        why = f'{value}: no .hic selected'
    else:
        why = f"{value}: none of {', '.join(order)} is held by every selected .hic; a step reading it refuses"
    return dict(value=value, source='data', why=why, objects=[f'{s}@hic' for s in tables],
                facts=['hic.footer_vectors', 'registry.normalizations'],
                **({'vectors': _vector_rows(tables, value)} if tables else {}))


def hic_files(args, given):
    """dataset.hic_files[:<vector>,...]: on when every selected sample registers a .hic: a step that runs a Juicer tool on the .hic
    (HiCCUPS loop calls) is the default there; a sample without one would need another tool, so one tool for every sample of a
    comparison means on only when all have it. With vectors, the tool also reads a normalization vector (the hic_vector rule over
    the same list), so on only when every selected .hic holds one of them in common; a .hic without vectors (raw counts only)
    leaves it off and the switch's other route runs, said in the basis."""
    samples = _selected_have(given)
    hics = {o['sample']: o for o in given['objects'] if o['format'] == 'hic'}
    on = bool(samples) and all(s in hics for s in samples)
    order = [v for v in ':'.join(args).split(',') if v] if args else []
    out = dict(source='data', objects=[f'{s}@hic' for s in samples if on], facts=['registry.files.hic'])
    if on and order:
        tables = {s: _vector_table(hics[s], _read_at(given['params'])) for s in samples}
        held = [set(table['held']) for table in tables.values()]
        out.update(objects=[f'{s}@hic' for s in tables], facts=['registry.files.hic', 'hic.footer_vectors', 'registry.normalizations'],
                   vectors=_vector_rows(tables, next((v for v in order if all(v in h for h in held)), None)))
        if not any(all(v in h for h in held) for v in order):
            return dict(out, value=[], why=(f"[]: every selected sample registers a .hic, but none of {', '.join(order)} is "
                                            f'held by every one, so the tool reading it is not the default'))
    return dict(out, value=['enabled'] if on else [])


# ---- loop callers and registered calls ------------------------------------------------------------------------------------

def reference_caller(args, given):
    """loops.reference_caller[:<view parameter>]: 'hiccups' when every reference sample has a multiresolution cooler or a .hic at
    the first HiCCUPS resolution and the view (default chrom) is chrom; else cooltools dots."""
    view = args[0] if args else 'view'
    names = _selected_have(given)
    at = given['inputs']['hiccups_resolutions'][0]
    have = _have(given['objects'])
    formats = {name: _format_at(have[name], at) for name in names}
    available = bool(names) and all(kind in {'mcool', 'hic'} for kind in formats.values())
    return dict(value='hiccups' if available and given['params'].get(view, 'chrom') == 'chrom' else 'cooltools', source='data',
                objects=[f"{name}@{kind or 'none'}:{at}" for name, kind in formats.items()])


def reference_hiccups_native(args, given):
    """loops.reference_hiccups_native: on when the one reference sample's .hic holds KR (the vector the native step fixes) at each
    of the resolutions HiCCUPS runs at, read from the file's own table at those resolutions (the registry's list when the file
    cannot be read)."""
    names = _selected_have(given)
    resolutions = given['inputs']['hiccups_resolutions']
    hic = next((o for o in given['objects'] if o['format'] == 'hic'), None) if len(names) == 1 else None
    table = _vector_table(hic, resolutions) if hic is not None else None
    native = hic is not None and set(resolutions) <= set(hic['resolutions']) and 'KR' in table['held']
    out = dict(value=['enabled'] if native else [], source='data', objects=[f'{names[0]}@hic'] if hic is not None else [],
               facts=['registry.files.hic', 'hic.footer_vectors', 'registry.normalizations'] if hic is not None else [])
    if native:
        out['vectors'] = _vector_rows({names[0]: table}, 'KR')
    return out


def anchor_rules(args, given):
    """peaks.anchor_rules:<factor,...>:<factor,...>: the anchor peak rules of a motif orientation. Both listed groups of
    factors (for example CTCF, and a cohesin subunit: SMC3, RAD21, SMC1A) having a registered peak set of the reference
    condition among the peak sets read gives [all, any]: Wutz 2017 Fig. 9F asks "both anchors overlapping SMC3 and CTCF
    ChIP-seq peaks", so all is the primary and any is computed beside it. Otherwise [any] (an anchor with a peak of any
    set read). A peak set that declares no factor counts for no group: its role text is free text, not a factor."""
    groups = [{name.strip().upper() for name in group.split(',') if name.strip()} for group in args[:2]]
    params, sets = given['params'], given['inputs']['registered_peak_factors']
    reference = params.get('reference_condition')
    read = params.get('peak_sets') or []
    factors = {str(sets[name].get('factor') or '').upper() for name in read
               if name in sets and sets[name].get('condition') in (reference, None)}
    both = len(groups) == 2 and all(group and factors & group for group in groups)
    return dict(value=['all', 'any'] if both else ['any'], source='data', facts=['registry.external_sets.declare.factor'])


def sample_calls(args, given):
    """loops.sample_calls: each sample's own loops are taken unless the positions are fixed (anchor_sets) and taking them means
    calling every sample and every same-depth draw (no registered sample loops): with given positions, strength, per-loop change
    and any readout of a later condition are read there, and calling each sample was most of a loop run. anchor_sets is declared
    after this switch: the call's value or what the registry's loop sets give it. A call asking for a measure read from each
    sample's loops (params.measures) is asking for the calls."""
    params, inputs = given['params'], given['inputs']
    anchors = params['anchor_sets'] if 'anchor_sets' in params else inputs['registered_loop_sets']
    asked = set(params.get('measures') or []) & set(inputs['sample_loop_measures'])
    on = not anchors or params.get('registered_sample_loops') or asked
    return dict(value=['enabled'] if on else [], source='data', **({} if 'anchor_sets' in params else {'read': {'anchor_sets': anchors}}))


def registered_loops(args, given):
    """dataset.registered_loops: on when every selected sample has its own registered loop calls (files.features.loop): the
    dataset's loops are used as they are, and calling loops again is the caller's explicit choice ([])."""
    samples, roles = given['inputs']['selected_samples'], given['inputs']['feature_roles']
    return dict(value=['enabled'] if samples and all('loop' in roles.get(s, ()) for s in samples) else [], source='data',
                facts=['registry.files.features.loop'])


def _boundary_scales(args, params):
    """(bin sizes, windows) the boundary calls of a plan are made at: the parameters `[:<bin parameter>:<windows parameter>]`
    name, else the boundary and domain families' own bin sizes when the template has them, else bin_size; windows (or a single
    window)."""
    bin_name, windows_name = (list(args) + ['', ''])[:2]
    names = [bin_name] if bin_name else ([n for n in ('boundary_bin_size', 'domain_bin_size') if n in params] or ['bin_size'])
    windows = params.get(windows_name or 'windows', params.get('window'))
    return [params.get(n) for n in names], (windows if isinstance(windows, list) else [windows])


def _boundary_reads(args, spec):
    # Declared `called`: the rule takes the bin size and window parameters its template has resolved by the time the switch
    # resolves (declaration order) and the caller's own value of those it declares later, so no order moves to satisfy it.
    # Resolving them first would let the switch test the family's own bin size where today it sees the caller's alone (a
    # separate change, not made by the order).
    named = [a for a in args[:2] if a]
    return named or ['boundary_bin_size', 'domain_bin_size', 'bin_size', 'windows', 'window']


def registered_boundaries(args, given):
    """dataset.registered_boundaries[:<bin parameter>:<windows parameter>]: on when every selected sample has the lab pipeline's
    boundary calls registered (files.boundaries) at that bin size for every window asked; they are used as they are, and calling
    boundaries again is the caller's explicit choice ([])."""
    bins, windows = _boundary_scales(args, given['params'])
    samples, calls = given['inputs']['selected_samples'], given['inputs']['boundary_calls']

    def has(sample):
        return all(any(str(b.get('resolution')) == str(size) and str(b.get('window')) == str(w) for b in calls.get(sample) or [])
                   for size in bins for w in windows)
    return dict(value=['enabled'] if samples and bins and windows and None not in bins + windows and all(map(has, samples)) else [],
                source='data', facts=['registry.files.boundaries'])


# ---- lengths that must be whole bins --------------------------------------------------------------------------------------

def _numbers(value):
    items = value if isinstance(value, list) else [value]
    return items if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in items) else None


def _nearest_whole(value, size):
    """The nearest positive whole multiple of size; on a tie the lower one (at least one bin)."""
    low = int(value // size) * size
    high = low + size
    pick = low if value - low <= high - value else high
    return pick if pick > 0 else size


def snap_to_bins(args, given):
    """A length that must be whole bins (a measure entry's `multiple_of`) whose value is a default, not the call's, and not a
    whole number of the resolved bin size: the nearest whole multiple is used instead (a tie takes the lower; a list keeps each
    value once after rounding), so a bare call compiles on any grid. A value the call gives is not touched (the engine refuses it
    with the nearest values). `lengths`: [{param, base, value, bin_size, given}], each place a measure declares one. Returns
    `rows`: [{param, default, value, bin_size, base}] for the lengths it changed, once each."""
    rows, seen = [], set()
    for c in given['inputs']['lengths']:
        name = c['param']
        if name in seen or c['given']:
            continue
        items, sizes = _numbers(c['value']), _numbers(c['bin_size'])
        if items is None or sizes is None or len(sizes) != 1 or sizes[0] <= 0:
            continue
        size = sizes[0]
        if not any(v <= 0 or v % size for v in items):
            continue
        seen.add(name)
        snapped = list(dict.fromkeys(_nearest_whole(v, size) for v in items))
        new = snapped if isinstance(c['value'], list) else snapped[0]
        if isinstance(size, int) or float(size).is_integer():
            new = [int(v) for v in new] if isinstance(new, list) else int(new)
        rows.append({'param': name, 'default': c['value'], 'value': new, 'bin_size': size, 'base': c['base']})
    return dict(rows=rows)


def hiccups_cooler_calls(args, given):
    """loops.hiccups_cooler_calls[:<view parameter>[:<bin size parameter>]]: Juicer HiCCUPS on each sample's raw layers from its
    multiresolution cooler. One caller for every compared sample: the switch is the whole panel's, and it follows the layers the
    files hold and the view, never rebalance_samples. HiCCUPS here reads raw counts and Juicer pre computes KR from them (hictk
    dump without weights), so a sample's registered or rebalanced cooler weights are not an input of its calls; a rebalance
    request changes the steps that read weights and leaves these calls as they were."""
    params, inputs = given['params'], given['inputs']
    view_name = args[0] if args else 'view'
    bin_name = args[1] if len(args) > 1 else 'bin_size'
    samples = inputs['selected_samples']
    bin_size = params.get(bin_name)
    required = {*inputs['hiccups_resolutions'], bin_size}
    requested = any('hiccups_cooler_loops' in inputs['measure_parameters'].get(m, ()) for m in params.get('measures') or [])
    rebalanced = sorted(set(samples).intersection(params.get('rebalance_samples') or []))
    view = params.get(view_name, 'chrom')
    lacking = sorted(s for s in samples if not _has_layers(inputs['mcool_layers'].get(s), required))
    on = requested and view == 'chrom' and bool(samples) and not lacking
    if on:
        why = ("every selected sample has the required raw layers in one .mcool; Juicer pre's Java heap is sized from each "
               "input, and a chromosome and resolution whose pixels do not fit it gets no KR, is skipped by HiCCUPS (no loops "
               "there) and is stated on the cards (so is a KR that does not converge); the plan cannot list them, the coolers' "
               "per-chromosome pixel counts are not read at compile")
        if rebalanced:
            why += (f"; {', '.join(rebalanced)} is in rebalance_samples, which changes the steps that read cooler weights: its "
                    "HiCCUPS calls use Juicer KR from its raw counts like every other sample's, so the panel keeps one caller "
                    "and one normalization")
    else:
        why = 'Per-sample cooler HiCCUPS is off for this measure, selection or view.'
        if requested and samples:
            sizes = ', '.join(f'{r // 1000} kb' for r in sorted(r for r in required if r))
            reason = (f"{', '.join(lacking)} lack{'s' if len(lacking) == 1 else ''} the raw {sizes} layers together in one "
                      f".mcool" if lacking else f'the loop view is {view}, not chrom')
            why += (f' Reason: {reason}. Without registered or native .hic calls, every sample is then called with cooltools '
                    f'dots at {bin_size} bp, one caller across the compared samples. Rao 2014\'s map resolution criterion (at '
                    'least 80% of the bins with 1,000 contacts) is not checked at compile, because the registry holds no '
                    'per-bin coverage; the map_resolution measure reads it for every layer of each sample.')
    return dict(value=['enabled'] if on else [], source='data', why=why, objects=[f'{s}@mcool' for s in samples])


def label_check(args, given):
    """The opt-in label screen (sample_grouping, condition_separation): off unless the call gives label_check, and a given one adds
    its measures to the ones the call names (the engine asks only a template whose generator added the screen's measures).
    `set` is the value the rule gives the switch when the call gave none; `measures` the asked list with the screen's measures
    added, when it adds any; `result` the plan's label record."""
    inputs, params = given['inputs'], given['params']
    asked = params.get('measures')
    value = params.get(LABEL_PARAM) if given['called'] else None
    asks = bool(value) and isinstance(asked, list) and bool(asked)
    added = [m for m in inputs['label_measures'] if m not in asked] if asks else []
    sizes = {c: len(m) for c, m in inputs['groups'].items() if m}
    return dict(set=[] if value is None else None, measures=asked + added if asks else None,
                result={'on': bool(value), 'given': value, 'conditions': sizes, 'added': added})


def batch_check(args, given):
    """The batch check (library_batches under the `batch_check` switch, added by the asset set's generator like the label check) is
    computed beside whatever measures a call names: a call naming some measures computes only those, so while the switch is on
    (its default, or as the caller gave it) the check's measure is added to the asked list. It needs no replicates. Returns the
    measures to add."""
    inputs, params = given['inputs'], given['params']
    on = params[BATCH_PARAM] if BATCH_PARAM in params else inputs['batch_default']
    asked = params.get('measures')
    if not on or not isinstance(asked, list) or not asked or not inputs['measures_declared']:
        return dict(added=[])
    return dict(added=[m for m in inputs['batch_measures'] if m not in asked])


def depth_seeds(args, given):
    """Which depth branch each family computes: {seeds parameter: the family's plan row}, and the seeds each gets (`seeds`).
    The template says, per family seeds parameter, which of its measures have a same-depth reading and whether each is declared
    depth-sensitive (`rule`, the template's depth_rule). `measured`: per seeds parameter, the engine's read of each selected
    sample's cis contacts (`depths`, with the `bases` they are counted on) and the depth ratios of the reference replicate pairs
    (`within`) and of the cross-condition pairs (`cross`), None when some depth is unknown. A measure is checked on the sample
    pairs its own verdict compares (pairs()). The branch runs when the call asks for it (the family's seeds parameter or
    depth_seeds given non-empty: those seeds, one draw [0] or more), and by default (one draw, `seeds`) only for an asked
    count of called features (registry default_draws) whose compared depths differ (D151, 19:4x: the field compares such
    counts at equal depth). Otherwise it is not computed: for each depth-sensitive measure the reason states the depths and
    the ratios as facts (depth_facts), and a depth gap beyond the replicate pairs is a hint, never a trigger. `called`: the
    parameters the call itself sets."""
    inputs = given['inputs']
    values, groups, reference, called = inputs['values'], inputs['groups'], inputs['reference'], set(inputs['called'])
    asked = set(values.get('measures') or [])
    plan, chosen = {}, {}
    for param, listed in inputs['rule'].items():
        if param not in inputs['measured']:
            continue
        measured = inputs['measured'][param]
        family, depths, bases = measured['family'], measured['depths'], measured['bases']
        within, cross = measured['within'], measured['cross']
        every = {m: declared(v) for m, v in listed.items()}
        compared = {m: pairs(groups, reference, values, d['compares']) for m, d in every.items()}
        checked = {m: coverage(depths, compared[m], bases) for m in every}
        named = {m: d for m, d in every.items() if not asked or m in asked}
        supplied = next((key for key in (param, 'depth_seeds') if key in called), None)
        off = supplied is not None and not values.get(supplied)
        requested = bool(named and supplied and not off)
        # a count of called features (registry default_draws, Rao 2014 / Forcato 2017 / Zufferey 2018 on the measure) reads
        # equal depth by default whenever the compared depths differ: one draw, seed 0 (D151, 19:4x); nothing else draws unasked
        counts = sorted(m for m, d in named.items() if d['sensitive'] and d['default_draws'] and any(map(differ, checked[m])))
        seeds = list(values[supplied]) if requested else list(inputs['seeds']) if counts and not off else []
        automatic = bool(seeds and not requested)
        drawn = set(counts) if automatic else set()
        facts = {m: depth_facts(supplied or param, values, compared[m], depths, bases, checked[m], m in drawn)
                 for m, d in every.items() if d['sensitive'] and checked[m]}
        comparisons = [c for m in named for c in checked[m]]
        hit = sorted(m for m, d in named.items() if d['sensitive'] and
                     any(c['covered'] is False for c in checked[m]))
        hint = None
        if hit and supplied is None and not seeds:
            gap = '; '.join(dict.fromkeys(_beyond(c) for m in hit for c in checked[m] if c['covered'] is False))
            hint = gap + ', and ' + ', '.join(hit) + (' is' if len(hit) == 1 else ' are') + ' declared depth-sensitive'
        sensitive = sorted(m for m, d in named.items() if d['sensitive'] and m in facts)
        if requested:
            why = f'the call set {supplied}={seeds}'
        elif off:
            why = f'the call set {supplied}=[]'
        elif automatic:
            why = (', '.join(counts) + (' counts' if len(counts) == 1 else ' count') + ' called features and '
                   + ('reads' if len(counts) == 1 else 'read') + ' equal depth by default, the compared depths differing; '
                   + '; '.join(dict.fromkeys(facts[m] for m in counts)))
        elif not named:
            why = 'no asked measure of this family has a same-depth reading'
        elif not comparisons:
            why = 'no sample of another condition is compared with the reference'
        elif sensitive:
            why = (', '.join(sensitive) + (' is' if len(sensitive) == 1 else ' are') + ' declared depth-sensitive; '
                   + '; '.join(dict.fromkeys(facts[m] for m in sensitive)))
        elif any(c['unknown'] for c in comparisons):
            why = '; '.join(dict.fromkeys(_cover(c) for c in comparisons if c['unknown']))
            unknown = ', '.join(s for s, count in depths.items() if count is None)
            if unknown:
                why += f' ({unknown})'
        else:
            why = 'no asked measure of this family is declared depth-sensitive'
        chosen[param] = seeds
        # every measure the family lists (a composer's added measure is computed though not asked); `asked` marks
        # the ones the seeds decision and the plan page went by
        measures = {}
        for m, d in every.items():
            b, r = reason(supplied or param, d, requested, off, checked[m], facts.get(m), m in drawn)
            measures[m] = {'sensitive': d['sensitive'], 'reads': 'same depth' if b == 'depth' else 'full depth',
                           'branch': b, 'reason': r, 'asked': m in named,
                           'covered': all(c['covered'] is not False for c in checked[m]),
                           'compared': [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()} for c in checked[m]]}
        plan[param] = {'family': family, 'seeds': seeds, 'why': why, 'automatic': automatic,
                       'covered': not any(c['covered'] is False for m in named for c in checked[m]), 'off': off,
                       'within': [round(x, 3) for x in within] if within is not None else None,
                       'cross_max': round(max(cross), 3) if cross else None,
                       'depths': {s: count for s, count in depths.items() if bases.get(s, RAW_CIS) == RAW_CIS},
                       'stored_matrix_sums': {s: count for s, count in depths.items() if bases.get(s, RAW_CIS) != RAW_CIS},
                       'measures': measures, 'hint': hint}
    return dict(plan=plan, seeds=chosen)


RULES = {
    'snap_to_bins': dict(
        kind='override', by='request', says='a default length that is not whole bins takes the nearest whole bins',
        reads=dict(inputs=['lengths'], facts=['measure.multiple_of']), fn=snap_to_bins),
    'dataset.finest_shared_resolution': dict(
        kind='default', by='default_from', says='the finest resolution every sample has, in the listed formats when given',
        reads=dict(params=lambda args, spec: SELECTION if args[1:2] == ['selected'] else [],
                   inputs=['shared_bin_sizes', 'selected_samples'] and ['shared_bin_sizes'],
                   objects=lambda args, spec: ['resolutions'] if args else [],
                   samples=lambda args, spec: 'selected' if args[1:2] == ['selected'] else 'all'),
        fn=finest_shared_resolution),
    'dataset.shared_resolution_for_log_bins': dict(
        kind='default', by='default_from', says='the coarsest shared layer that fits the nominal log bins',
        reads=dict(params=lambda args, spec: [*SELECTION, 'measures', *sorted(_refs(spec.get('logbin_ranges')))],
                   inputs=['shared_bin_sizes', 'selected_samples'], objects=['resolutions'], samples='all', spec=['logbin_ranges']),
        fn=shared_resolution_for_log_bins),
    'dataset.shared_resolution_near': dict(
        kind='default', by='default_from', says='the shared resolution nearest a conventional scale',
        reads=dict(params=_near_reads, inputs=['shared_bin_sizes'], objects=['resolutions'], samples='all'),
        outranks=_near_outranks, fn=shared_resolution_near),
    'dataset.matrix_format_choice': dict(
        kind='default', by='default_from', says='the value the selected samples\' matrix format maps to', split=2,
        reads=dict(params=SELECTION, objects=['resolutions'], samples='selected', facts=['matrix.format_at_bin_size']),
        param_args=(0,), fn=matrix_format_choice),
    'dataset.hic_vector': dict(
        kind='default', by='default_from', says='the first listed normalization vector every selected .hic holds',
        reads=dict(params=[*SELECTION, 'bin_size'], objects=['declared_normalizations', 'vectors'], samples='selected'),
        fn=hic_vector),
    'dataset.hic_files': dict(
        kind='switch', by='default_from', says='on when every selected sample registers a .hic (holding a listed vector)',
        reads=dict(params=lambda args, spec: [*SELECTION, *(['bin_size'] if args else [])],
                   objects=lambda args, spec: ['declared_normalizations', 'vectors'] if args else ['resolutions'], samples='selected'),
        fn=hic_files),
    'loops.reference_caller': dict(
        kind='default', by='default_from', says='hiccups when every reference sample has an mcool or .hic at 5 kb and the view is chrom',
        reads=dict(params=SELECTION, inputs=['hiccups_resolutions'], objects=['resolutions'], samples='reference'),
        param_args=((0, 'view'),), fn=reference_caller),
    'loops.reference_hiccups_native': dict(
        kind='switch', by='default_from', says='on when the one reference .hic holds KR at every HiCCUPS resolution',
        reads=dict(params=SELECTION, inputs=['hiccups_resolutions'], objects=['resolutions', 'declared_normalizations', 'vectors'],
                   samples='reference'),
        fn=reference_hiccups_native),
    'loops.sample_calls': dict(
        kind='switch', by='default_from', says='each sample\'s own loops are called unless the positions are fixed',
        reads=dict(params=['registered_sample_loops', 'measures'], called=['anchor_sets'],
                   inputs=['registered_loop_sets', 'sample_loop_measures']),
        fn=sample_calls),
    'peaks.anchor_rules': dict(
        kind='default', by='default_from', says='all beside any when the reference condition has both a CTCF and a cohesin peak set among the peak sets read, else any',
        reads=dict(params=['peak_sets', 'reference_condition'], inputs=['registered_peak_factors'], facts=['registry.external_sets']),
        split=2, fn=anchor_rules),
    'dataset.registered_loops': dict(
        kind='switch', by='default_from', says='on when every selected sample has registered loop calls',
        reads=dict(params=SELECTION, inputs=['selected_samples', 'feature_roles'], facts=['registry.files.features.loop']),
        fn=registered_loops),
    'dataset.registered_boundaries': dict(
        kind='switch', by='default_from', says='on when every selected sample has registered boundary calls at that bin size and window',
        reads=dict(params=SELECTION, called=_boundary_reads, inputs=['selected_samples', 'boundary_calls']),
        fn=registered_boundaries),
    'depth_seeds': dict(
        kind='switch', by='request',
        says='which depth branch each family computes: the seeds the call gives, one draw for a count of called features whose compared depths differ, else none',
        reads=dict(facts=['cis_contacts']), fn=depth_seeds),
    'loops.hiccups_cooler_calls': dict(
        kind='switch', by='default_from', says="on when every selected sample's raw layers are in one .mcool and the loop view is chrom",
        reads=dict(params=['measures', 'rebalance_samples',
                           'reference_condition', 'conditions', 'confirmed_groups', 'groups', 'exclude_samples'],
                   inputs=['selected_samples', 'mcool_layers', 'hiccups_resolutions', 'measure_parameters'],
                   facts=['registry.files.mcool.resolutions']),
        param_args=((0, 'view'), (1, 'bin_size')), fn=hiccups_cooler_calls),
    'label_check': dict(
        kind='switch', by='request', says='the label screen is off unless the call gives it; a given one adds its measures',
        reads=dict(params=['label_check', 'measures'], inputs=['label_measures', 'groups'],
                   facts=['registry.samples']),
        fn=label_check),
    'batch_check': dict(
        kind='switch', by='request', says='the batch check adds its measure to the ones a call names while its switch is on',
        reads=dict(params=['batch_check', 'measures'],
                   inputs=['batch_measures', 'batch_default', 'measures_declared']),
        fn=batch_check),
}
