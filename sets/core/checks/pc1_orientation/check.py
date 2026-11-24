"""Check the selected axis or the sign of a single compartment vector."""
import math
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from hicagent.asset_api import Verdict

# The weakest |Spearman ρ| that still orients E1: declared with its source in check.yaml (thresholds.min_abs_rho).
MIN_ABS_RHO = yaml.safe_load(Path(__file__).with_name('check.yaml').read_text())['thresholds']['min_abs_rho']['value']


def judge(facts, params):
    out = []
    for track in facts.objects():
        fields = {}
        for key in ('gene_density_correlation', 'gc_correlation', 'sample', 'eigvec_index', 'axis_candidates',
                    'axis', 'axis_choice', 'e1_withheld', 'e1_not_computed', 'correlation_metric'):
            fact = facts.get(key, track)
            if fact is not None:
                fields[key] = fact.value
        basis = 'gene density' if 'gene_density_correlation' in fields else 'GC'
        correlations = fields.get('gene_density_correlation', fields.get('gc_correlation')) or {}
        metric = fields.get('correlation_metric')
        required = f'Positive Spearman ρ with {basis}, at least {MIN_ABS_RHO:g} in size'
        if not correlations:
            out.append(Verdict(track, 'unchecked', None, required, 'Orientation correlations are unavailable'))
            continue
        candidates = fields.get('axis_candidates', 1)
        for region, values in correlations.items():
            rho = values.get('E1')
            unit = f'{track} × {region}'
            measured = dict(values, sample=fields.get('sample'), region=region, basis=basis,
                            axis_index=(fields.get('eigvec_index') or {}).get(region, 1),
                            candidates=candidates, correlation_metric=metric,
                            axis_note=((fields.get('axis_choice') or {}).get(region) or {}).get('note'))
            withheld = (fields.get('e1_withheld') or {}).get(region)
            not_computed = (fields.get('e1_not_computed') or {}).get(region)
            if withheld and fields.get('axis') == 'external':
                result = 'withheld'
                reason = f'{withheld["reason"]}. Use accept=["pc1_orientation"] to retain the supplied vector.'
            elif not_computed:
                result, reason = 'unchecked', not_computed['reason']
            elif metric != 'spearman':
                result, reason = 'unchecked', 'This track has no recorded Spearman correlations'
            elif rho is None or not math.isfinite(rho):
                result, reason = 'unchecked', 'E1 correlation is undefined'
            elif abs(rho) < MIN_ABS_RHO:
                # A correlation this weak does not orient an axis: the sign of E1 here is the sign of noise. Reported as
                # unchecked (never pass, never a stop): the result and its ρ stay in the table, nothing is withheld.
                what = ('The supplied E1 has' if fields.get('axis') == 'external' else 'E1 was signed by')
                result, reason = 'unchecked', (f'{what} Spearman ρ {rho:.3g} with {basis}, weaker than the minimum |ρ| '
                                               f'{MIN_ABS_RHO:g}: its orientation is not established')
            elif rho <= 0 and fields.get('axis') == 'external':
                result, reason = 'mismatch', f'Supplied E1 has nonpositive Spearman ρ with {basis}'
            elif rho <= 0:
                result, reason = 'unchecked', f'E1 has no positive Spearman ρ with {basis}'
            else:
                result, reason = 'pass', ''
            out.append(Verdict(unit, result, measured, required, reason))
    return out


def summary(verdicts):
    """Describe the regions checked, their chosen ranks and the lowest absolute measured correlation."""
    parts = []
    by_basis = defaultdict(list)
    for verdict in verdicts:
        row = verdict.measured
        if row and row.get('correlation_metric') == 'spearman' and row.get('E1') is not None:
            by_basis[row['basis']].append(row)
    for basis, rows in by_basis.items():
        choices = Counter(row['candidates'] for row in rows if row['candidates'] > 1)
        sign_only = sum(row['candidates'] == 1 for row in rows)
        switched = defaultdict(list)
        for row in rows:
            if row['axis_index'] > 1:
                switched[row['axis_index']].append(row['region'])
        chosen = ', '.join(f'axis chosen among {n} in {count} regions' for n, count in sorted(choices.items()))
        if switched:
            chosen += ' (' + '; '.join(f'E{i} in {", ".join(regions)}' for i, regions in sorted(switched.items())) + ')'
        notes = [row for row in rows if row.get('axis_note')]
        weakest = min(rows, key=lambda row: abs(row['E1']))
        lo, hi = min(row['E1'] for row in rows), max(row['E1'] for row in rows)
        where = weakest['region']
        if len({row['sample'] for row in rows}) > 1:
            where += f' ({weakest["sample"]})'
        said = '; '.join(f'{row["region"]}' + (f' ({row["sample"]})' if len({r["sample"] for r in rows}) > 1 else '') + f': {row["axis_note"]}'
                         for row in notes[:6]) + (f'; and {len(notes) - 6} more' if len(notes) > 6 else '')
        parts.append(f'{chosen or "axis choice in 0 regions"}, sign only in {sign_only}; '
                     f'Spearman ρ with {basis} {lo:.3g}–{hi:.3g}, weakest |ρ| {abs(weakest["E1"]):.3g} in {where}'
                     + (f'. Axis not E1 or not plain: {said}' if notes else ''))
    return '; '.join(parts)
