"""Interpret map_depth tables for a call, using the same parameters as its automatic depth jobs."""
from hicrun import problems, result_values as rv
from hicrun.definitions import num


def _criterion(params):
    return (f">= {100 * params['min_fraction']:g} % of bins holding >= {params['min_contacts']:,} contacts, "
            "Rao et al. 2014")


def depth_line(depth, resolution, names, scope, ends, finer, params):
    """The depth card for the maps in call order, with the cis contact range and the scope of the criterion."""
    parts = []
    for n in names[:12]:
        d = depth[n]
        res = d.get('map_resolution_bp', '')
        at_finest = rv.is_number(res) and str(res) == str(d.get('finest_examined_bp'))
        res_text = (f'map resolution {"<= " if at_finest else ""}{rv.size(res)}' if rv.is_number(res) and float(res) == float(res) else
                    f'no examined size passes ({rv.size(d.get("finest_examined_bp"))}: '
                    f'{float(d.get("fraction_enough_at_finest_examined") or "nan"):.0%} of bins)')
        share = float(d['cis_share']) if rv.is_number(d.get('cis_share')) else float('nan')
        parts.append(f'{n} total {rv.g(d["total_contacts"])}, cis {rv.g(d["cis_contacts"])} ({share:.0%}), {res_text}')
    more = f'; ... {len(names) - 12} more in depth.tsv' if len(names) > 12 else ''
    ratio = ''
    if ends:
        (lo, low), (hi, high) = ends
        ratio = f' Cis contacts from {rv.g(low)} ({lo}) to {rv.g(high)} ({hi}): depth ratio {high / low:.3g}.'
    if finer:
        if scope == 'aggregate':
            finer_text = (f' The read layer {rv.size(resolution)} is finer than the per-bin map resolution of '
                          f'{", ".join(finer[:12])} (aggregate reading: pools across bins; the Rao et al. 2014 '
                          'criterion is for per-bin local features).')
        else:
            finer_text = (f' The read layer {rv.size(resolution)} is finer than the per-bin map resolution of '
                          f'{", ".join(finer[:12])}.')
    else:
        finer_text = ''
    return (f'Depth (raw contacts; per-bin map resolution = smallest stored bin size with {_criterion(params)}, '
            'for local features, searched down to the read layer; <= when the finest examined size passes): '
            + '; '.join(parts) + more + '.' + ratio + finer_text)


def _below_rule(row, resolution, min_fraction):
    """The coarsest examined size failed. A layer at least as fine also fails, but a coarser one may pass."""
    size = num(row.get('finest_examined_bp'))
    share = num(row.get('fraction_enough_at_finest_examined'))
    layer = num(resolution)
    if size is not None and share is not None and layer is not None and share < min_fraction and layer <= size:
        return size, share
    return None


def resolution_problem(depth, finer, resolution, ds_name, equal, params):
    """The resolution problem of a call whose read layer is finer than some maps' map resolution (`depth_status`):
    how many maps, their map resolutions from finest to coarsest; a map with no stored size that passes the rule,
    examined at a size at least the read layer, is finer too, said with the share of its bins at that size
    (`_below_rule`); a map whose resolution is otherwise not known said so apart, not counted as finer. The maps are
    the problem's objects; each map's numbers are in depth.tsv. The action names the coarsest resolution that reads
    every map within it. `equal`: (depth, finer) of the maps drawn to equal depth, when the call
    was redone on them: one problem says both, full depth and equal depth apart (drawn maps are sparser, so more of
    them are finer), not one problem a branch with other counts; the head counts the maps the text names finer."""
    rule = f'the smallest bin size with {_criterion(params)}, a per-bin criterion for local features'
    need, share = params['min_contacts'], params['min_fraction']

    def part(depth, finer):
        res = {n: depth[n].get('map_resolution_bp') for n in finer}
        known = {n: float(v) for n, v in res.items() if rv.is_number(v) and float(v) == float(v)}
        below = {n: b for n in finer if n not in known for b in [_below_rule(depth[n], resolution, share)] if b}
        unknown = [n for n in finer if n not in known and n not in below]
        listed = sorted(known, key=lambda n: -known[n])
        shown = []
        if known:
            sizes = sorted(set(known.values()))
            shown.append(f'map resolution {rv.size(int(sizes[0]))}'
                         + (f' to {rv.size(int(sizes[-1]))}' if len(sizes) > 1 else ''))
        if below:
            sizes = ', '.join(rv.size(int(x)) for x in sorted({b[0] for b in below.values()}))
            shown.append(f'{len(below)} with no stored size passing the rule, coarser than {sizes}: '
                         f'{rv.span(100 * b[1] for b in below.values())} % of their {sizes} bins hold >= {need:,} contacts')
        hit = len(known) + len(below)
        text = (f'finer than the map resolution of {hit} of {len(depth)} maps ({"; ".join(shown)}; each map: '
                'depth.tsv)' if hit else '')
        if unknown:
            text += (('; ' if text else '') + f'set against no map resolution for {", ".join(unknown)} (not known, '
                     'so not counted as finer or coarser)')
        return (text or f'not finer than the map resolution of any of the {len(depth)} maps', known, below,
                (listed + sorted(below)) if hit else unknown, hit)
    full_text, known, below, items, n = part(depth, finer)
    if equal:
        eq_text, eq_known, eq_below, eq_items, eq_n = part(*equal)
        text = (f'The read layer {rv.size(resolution)} at full depth is {full_text}; at equal depth (the maps drawn to '
                f'the lowest cis contacts, sparser) it is {eq_text} ({rule})')
        known = {k: max(v, eq_known.get(k, 0)) for k, v in {**eq_known, **known}.items()}
        below = {**eq_below, **below}
        items = list(dict.fromkeys(items + eq_items))
        n = max(n, eq_n)
    elif known or below:
        text = f'The read layer {rv.size(resolution)} is {full_text} ({rule})'
    else:
        text = (f'The read layer {rv.size(resolution)} is set against the map resolution of these maps ({rule})'
                + (f'; {full_text}' if finer else ''))
    if not n:            # no map counted finer: the maps named are those whose resolution is not known
        n = len(items)
    coarsest = max(known.values()) if known else None
    means = ('individual bins at this layer hold fewer contacts than the per-bin rule asks; local per-bin features and '
             'single-bin values carry more sampling noise, most in the sparsest maps (aggregate readings that pool '
             'across chromosomes, classes or many windows are not governed by this per-bin cutoff)' if known or below
             else 'whether bins at this layer hold the contacts the per-bin rule asks is not known for these maps')
    action = ((f'a coarser resolution= at or above {rv.size(int(coarsest))} reads every map within the per-bin rule; ' if known else '')
              + (f'no stored size of {len(below)} of these maps passes the rule; ' if below else '')
              + f'hic samples {ds_name} --depth gives each map\'s resolution')
    return problems.problem('resolution', 'map resolution', text + '.', means, action, n=n, of=len(depth),
                            unit='maps', items=items)


def page_rows(depths, registration):
    """Additional (section, sample, value) rows for direct calls and measures sharing these depth tables."""
    for label, depth in depths.items():
        if not depth or not depth.get('homolog_contigs'):
            continue
        count = depth['homolog_contacts']
        text = f"{count} stored contacts between {depth['homolog_contigs']} at {depth['layer_bp']} bp."
        if num(count) == 0 and registration is not None:
            text += f' See the registration notes ({registration}) for map construction.'
        yield 'Between homologs', label, text
