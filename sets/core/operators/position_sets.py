"""Standard verb: named sets of fixed positions, each with its rule, its parent and its counts.

The positions are the fixed reference positions of a retention table (set_retention.features, one block of rows per
condition with sample empty and one per sample), and the flags of overlap_intervals on the same positions (one flag per
right set: peaks of a condition, an annotation). A set is written as `name = atom & atom & ...`; every atom is one
yes/no statement about a position and the set is the positions for which all of them hold, taken among the positions
evaluable in every measured sample (the parent, the denominator of every other table of the chain):
  retained_any:<condition or sample>   a call of any replicate of the condition (or of that sample) is within the
                                       match tolerance of the position (retained_any of set_retention)
  retained_all:<condition or sample>   every replicate of the condition calls it
  flag:<right condition>[/<right definition>]
                                       the position has the relation of overlap_intervals (for example overlaps a peak of
                                       that condition after the flank) with that right set
  strength_retained(target=<condition or sample>, against=<condition>, measure=<m>, min_ratio=<x>)
                                       the strength of the target at the position is at least min_ratio times that of
                                       the against condition (measure insulation_depth: minus the log2 insulation score of
                                       measure_boundaries, larger = stronger boundary; the mean of a condition's replicates).
                                       There is NO default: the four arguments must all be given, because how much strength
                                       must remain for a boundary to count as retained is a decision of the caller, not of the
                                       asset; a run without them stops and says what to give.
  all                                  every position of the parent
The target `@treated` stands for the parameter treated_condition (the condition the caller names as treated): `retained_any:@treated & !flag:@treated` is the control boundaries that the treated condition keeps and that
carry no peak of the treated condition, whatever that condition is called; with no treated_condition given the set cannot be
made and the error says so.
An atom may be negated with `!` or `~` (`!retained_any:Auxin` = called in no replicate of Auxin). Nothing in the rule
says which definition is the right one: every set states its own, and the registry keeps the rule next to the counts.

Two tables: `sets` (one row per set: name, the rule as written, the rule in words, parent, n_parent, n, the
count after each atom, so a reader can see which atom removes how many) and `members` (the set of every position,
long format: set, coordinates, member), which group_rates reads as its `sets` input."""
import numpy as np
import pandas as pd

from ._common import COORDS, align_chromosomes, identity, one, outputs, read_table, require_bin_matches, with_identity, write_table

SET_COLUMNS = ['set', 'rule', 'rule_in_words', 'definition', 'companion_of', 'parent', 'n_parent', 'n', 'n_in_both',
               'strength_min_ratio', 'n_after_each_atom']
MEMBER_COLUMNS = ['set'] + COORDS + ['member']
TREATED = '@treated'
KINDS = ('retained_any', 'retained_all', 'flag', 'all', 'strength_retained')
STRENGTH_MEASURES = {'insulation_depth': 'minus the log2 insulation score of measure_boundaries (larger = a stronger boundary)'}
STRENGTH_ARGS = ('target', 'against', 'measure', 'min_ratio')
STRENGTH_NEEDS = ("strength_retained has no default: give strength_retained(target=<condition or sample>, against=<control condition>, "
                  f"measure=<one of {sorted(STRENGTH_MEASURES)}>, min_ratio=<ratio the target's strength must reach, e.g. 0.5>); "
                  "how much strength must remain for a boundary to count as retained is the caller's decision")


def strength_args(name, piece):
    """The arguments of strength_retained(...) as a dict; all four must be there, none has a default."""
    inner = piece[piece.index('(') + 1:piece.rindex(')')] if '(' in piece and piece.endswith(')') else None
    if inner is None:
        raise ValueError(f"position set {name!r}: {piece!r} has no arguments. " + STRENGTH_NEEDS)
    args = {}
    for part in filter(None, (p.strip() for p in inner.split(','))):
        key, eq, value = part.partition('=')
        if not eq or key.strip() not in STRENGTH_ARGS:
            raise ValueError(f"position set {name!r}: cannot read the argument {part!r} of strength_retained. " + STRENGTH_NEEDS)
        args[key.strip()] = value.strip()
    missing = [k for k in STRENGTH_ARGS if not args.get(k)]
    if missing:
        raise ValueError(f"position set {name!r}: strength_retained is missing {missing}. " + STRENGTH_NEEDS)
    if args['measure'] not in STRENGTH_MEASURES:
        raise ValueError(f"position set {name!r}: strength measure {args['measure']!r} is not one this run can read; "
                         f"the strength measures are {STRENGTH_MEASURES}")
    try:
        args['min_ratio'] = float(args['min_ratio'])
    except ValueError:
        raise ValueError(f"position set {name!r}: min_ratio {args['min_ratio']!r} is not a number. " + STRENGTH_NEEDS) from None
    return args


def split_atoms(rule):
    """The rule cut at the & that are outside parentheses."""
    out, depth, current = [], 0, ''
    for ch in rule:
        depth += (ch == '(') - (ch == ')')
        if ch == '&' and depth == 0:
            out.append(current)
            current = ''
        else:
            current += ch
    return out + [current]


def parse(text):
    """`name = atom & atom` -> (name, [(negated, kind, target, args)]); errors say which text could not be read."""
    name, sign, rule = str(text).partition('=')
    name, rule = name.strip(), rule.strip()
    if not sign or not name or not rule:
        raise ValueError(f"position set {text!r}: write it as 'name = atom & atom' (atoms: retained_any:<condition or sample>, "
                         "retained_all:<...>, flag:<right condition>[/<right definition>], strength_retained(target=, against=, "
                         "measure=, min_ratio=), all; negate with ! or ~)")
    atoms = []
    for piece in split_atoms(rule):
        piece = piece.strip()
        negated = piece[:1] in ('!', '~')
        body = piece.lstrip('!~ ')
        if body.startswith('strength_retained'):
            args = strength_args(name, body)
            atoms.append((negated, 'strength_retained', args['target'], args))
            continue
        kind, colon, target = body.partition(':')
        kind, target = kind.strip(), target.strip()
        if kind not in KINDS or kind == 'strength_retained' or (kind == 'all') == bool(colon) or (colon and not target):
            raise ValueError(f"position set {name!r}: cannot read the atom {piece!r}; the atoms are "
                             "retained_any:<condition or sample>, retained_all:<...>, flag:<right condition>[/<right definition>], "
                             "strength_retained(target=, against=, measure=, min_ratio=), all")
        atoms.append((negated, kind, target, {}))
    return name, atoms


def atom_text(negated, kind, target, args):
    if kind == 'strength_retained':
        body = (f"strength_retained(target={args['target']}, against={args['against']}, measure={args['measure']}, "
                f"min_ratio={args['min_ratio']:g})")
    else:
        body = kind + (':' + target if target else '')
    return ('!' if negated else '') + body


def depth_of(values, target, bounds):
    """The strength (insulation depth) at each bound position of a sample, or the mean over a condition's replicates."""
    own = values.loc[values['sample'].astype(str).eq(target)]
    scope = f'sample {target}'
    if own.empty:
        own = values.loc[values['condition'].astype(str).eq(target)]
        scope = f'condition {target}'
    if own.empty:
        raise ValueError(f'position set: {target!r} is neither a condition nor a sample of the strength values '
                         f"(it has {sorted(set(values['condition'].astype(str)))})")
    columns = []
    for _, part in own.groupby('sample', sort=False):
        part = part.drop_duplicates(COORDS)
        depth = -part['is'].where(part['evaluable'].astype(bool))
        aligned = align_chromosomes(bounds, part[COORDS].assign(depth=depth.to_numpy()))
        joined = bounds.astype({'chrom': str}).merge(aligned, on=COORDS, how='left', indicator=True)
        require_bin_matches(bounds, part, joined._merge.eq('both').any(), 'insulation strength track')
        columns.append(joined.depth.to_numpy(float))
    return np.nanmean(np.array(columns), axis=0), scope


def strength_flag(values, args, bounds):
    """True where the target's strength is at least min_ratio times the against condition's, which must itself be above 0
    (a position that is not insulated in the control has no strength to keep)."""
    target, scope = depth_of(values, args['target'], bounds)
    against, against_scope = depth_of(values, args['against'], bounds)
    with np.errstate(invalid='ignore'):
        flag = (against > 0) & (target >= args['min_ratio'] * against)
    return flag, f"{scope} against {against_scope}"


def status_flags(status, kind, target, bounds):
    """One boolean per bound position: the sample's own row when the target names a sample, else the condition's."""
    rows = status.loc[status['sample'].eq(target)]
    scope = f'sample {target}'
    if rows.empty:
        rows = status.loc[status['sample'].eq('') & status['condition'].eq(target)]
        scope = f'condition {target}'
    if rows.empty:
        known = sorted(set(status['condition'].astype(str)) | set(status['sample'].astype(str)) - {''})
        raise ValueError(f'position set: {target!r} is neither a condition nor a sample of the retention table (it has {known})')
    column = kind
    if rows['sample'].iloc[0] != '' and kind == 'retained_all':
        column = 'retained_any'   # one replicate: all and any are the same call
    merged = bounds.merge(rows.drop_duplicates(COORDS)[COORDS + [column]], on=COORDS, how='left')[column]
    return merged.fillna(False).to_numpy(bool), scope


def flag_of(flags, target, bounds):
    condition, _, definition = target.partition('/')
    rows = flags.loc[flags.right_condition.astype(str).eq(condition)]
    if definition:
        rows = rows.loc[rows.right_definition.astype(str).eq(definition)]
    keys = rows[['right_condition', 'right_definition']].drop_duplicates()
    if len(keys) != 1:
        have = [f'{c}/{d}' for c, d in keys.itertuples(index=False)] or sorted(set(flags.right_condition.astype(str)))
        raise ValueError(f'position set: flag:{target} names {len(keys)} right sets of the flags (it must name one); the flags have {have}')
    merged = bounds.merge(rows[COORDS + ['has_relation']].drop_duplicates(COORDS), on=COORDS, how='left').has_relation
    return merged.fillna(False).to_numpy(bool), f'right set {keys.iloc[0, 0]}/{keys.iloc[0, 1]}, flank {int(rows.flank_bp.iloc[0])} bp'


def words(negated, kind, target, scope, args=None):
    if kind == 'strength_retained':
        rule = (f"the strength of {scope.split(' against ')[0]} (measure {args['measure']}: {STRENGTH_MEASURES[args['measure']]}; "
                f"the mean of a condition's replicates) is at least {args['min_ratio']:g} times that of {scope.split(' against ')[1]} "
                "at the position, where the position is insulated in the against condition (strength above 0)")
        return ('NOT: ' if negated else '') + 'retained by strength: ' + rule
    if kind == 'all':
        return 'every evaluable position'
    if kind == 'flag':
        return ('no overlap with ' if negated else 'overlap with ') + scope
    if kind == 'retained_all':
        return ('not called by every replicate of ' if negated else 'called by every replicate of ') + scope
    return ('called by no replicate of ' if negated else 'called by at least one replicate of ') + scope


def run(ctx, inputs, params):
    status = read_table(one(inputs, 'status').path)[0]
    flags = read_table(one(inputs, 'flags').path)[0] if inputs['flags'] else pd.DataFrame(
        columns=COORDS + ['right_condition', 'right_definition', 'flank_bp', 'has_relation'])
    bounds = status[COORDS].drop_duplicates().sort_values(COORDS, kind='stable').reset_index(drop=True)
    by_condition = status.loc[status['sample'].eq('')]
    parent = bounds.merge(by_condition.drop_duplicates(COORDS)[COORDS + ['evaluable']], on=COORDS, how='left') \
        .evaluable.fillna(False).to_numpy(bool)
    values = pd.concat([read_table(o.path)[0] for o in inputs['values']], ignore_index=True) if inputs.get('values') else None   # one table per sample

    def evaluate(atoms):
        mask, steps, spoken = parent.copy(), [f'evaluable {int(parent.sum())}'], []
        for negated, kind, target, args in atoms:
            if target.startswith(TREATED):
                if not params.get('treated_condition'):
                    raise ValueError(f'position set: {kind}:{target} needs the treated condition: give treated_condition')
                target = params['treated_condition'] + target[len(TREATED):]
            if kind == 'all':
                flag, scope = np.ones(len(bounds), bool), 'all'
            elif kind == 'flag':
                flag, scope = flag_of(flags, target, bounds)
            elif kind == 'strength_retained':
                if values is None:
                    raise ValueError('position set: strength_retained reads the strength values of the reference positions '
                                     '(measure_boundaries) and none is connected to this step. ' + STRENGTH_NEEDS)
                flag, scope = strength_flag(values, args, bounds)
            else:
                flag, scope = status_flags(status, kind, target, bounds)
            mask &= ~flag if negated else flag
            steps.append(f'{atom_text(negated, kind, target, args)} {int(mask.sum())}')
            spoken.append(words(negated, kind, target, scope, args))
        return mask, steps, spoken

    sets, members, seen, rows = [], [], set(), []
    for text in params['position_sets']:
        name, atoms = parse(text)
        if name in seen:
            raise ValueError(f'position set {name!r} is defined twice')
        seen.add(name)
        mask, steps, spoken = evaluate(atoms)
        rows.append((name, atoms, mask, steps, spoken, '', ''))
        if any(kind == 'strength_retained' for _, kind, _, _ in atoms):
            # the same rule with the strength atoms read as "called back and matched" (retained_any of the target): the two
            # definitions of retained side by side in one registry, so a reader sees which numbers rest on which
            twin = [(n, 'retained_any', t, {}) if k == 'strength_retained' else (n, k, t, a) for n, k, t, a in atoms]
            twin_mask, twin_steps, twin_spoken = evaluate(twin)
            rows[-1] = rows[-1][:5] + ('strength ratio', f'{name} [call-matched]')
            rows.append((f'{name} [call-matched]', twin, twin_mask, twin_steps, twin_spoken, 'call match', name))
    by_name = {r[0]: r[2] for r in rows}
    for name, atoms, mask, steps, spoken, definition, companion in rows:
        twin_name = companion if definition == 'call match' else next((r[0] for r in rows if r[6] == name), '')
        both = int((mask & by_name[twin_name]).sum()) if twin_name else None
        sets.append(dict(set=name, rule=' & '.join(atom_text(*a) for a in atoms), rule_in_words=' and '.join(spoken),
                         definition=definition, companion_of=companion if definition == 'call match' else '',
                         parent='positions evaluable in every measured sample', n_parent=int(parent.sum()), n=int(mask.sum()),
                         n_in_both=both, strength_min_ratio=next((a['min_ratio'] for _, k, _, a in atoms if k == 'strength_retained'), np.nan),
                         n_after_each_atom=' -> '.join(steps)))
        frame = bounds.copy()
        frame.insert(0, 'set', name)
        frame['member'] = mask
        members.append(frame)
    window = flags['window_bp'].iloc[0] if 'window_bp' in flags and len(flags) else None
    ident = identity(params, window_bp=int(window) if window is not None else None)
    facts = {'status': inputs['status'][0].object_id, 'flags': [o.object_id for o in inputs['flags']],
             'sets': list(params['position_sets'])}
    where = 'result/position_sets/' + (f'w{window}/' if window is not None else '')
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    registry = write_table(ctx, where + 'sets.parquet', with_identity(pd.DataFrame(sets, columns=SET_COLUMNS), ident), facts, tsv=True)
    member_facts = dict(facts)
    if 'reference' in inputs['status'][0].facts:
        member_facts['reference'] = inputs['status'][0].facts['reference']
    membership = write_table(ctx, where + 'members.parquet', with_identity(
        pd.concat(members, ignore_index=True) if members else pd.DataFrame(columns=MEMBER_COLUMNS), ident), member_facts, tsv=True)
    return outputs({'sets': registry, 'members': membership}, facts={'sets': facts, 'members': member_facts}, stats={})
