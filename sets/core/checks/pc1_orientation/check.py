"""Check the selected axis or the sign of a single compartment vector."""
import math
from collections import Counter, defaultdict
from hicagent.asset_api import Verdict, orientation_reading



def judge(facts, params):
    out = []
    for track in facts.objects():
        fields = {}
        for key in ('registered_signal_correlation', 'orientation_basis', 'gene_density_correlation', 'gc_correlation', 'sample', 'eigvec_index', 'axis_candidates',
                    'axis', 'axis_choice', 'e1_withheld', 'e1_not_computed', 'correlation_metric'):
            fact = facts.get(key, track)
            if fact is not None:
                fields[key] = fact.value
        basis = 'gene density' if 'gene_density_correlation' in fields else 'GC'
        correlations = fields.get('gene_density_correlation', fields.get('gc_correlation')) or {}
        if 'registered_signal_correlation' in fields:
            basis = fields['orientation_basis']
            correlations = fields['registered_signal_correlation']
        metric = fields.get('correlation_metric')
        required = f'Positive Spearman ρ with {basis}'
        if not correlations:
            out.append(Verdict(track, 'unchecked', None, required, 'Orientation correlations are unavailable'))
            continue
        candidates = fields.get('axis_candidates', 1)
        for region, values in correlations.items():
            rho = values.get('E1')
            unit = f'{track} × {region}'
            measured = dict(values, sample=fields.get('sample'), region=region, basis=basis,
                            abs_rho_e2=((fields.get('axis_choice') or {}).get(region) or {}).get('abs_rho', {}).get('E2'),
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
            elif rho <= 0 and fields.get('axis') == 'external':
                result, reason = 'mismatch', f'Supplied E1 has nonpositive Spearman ρ with {basis}'
            elif fields.get('axis') == 'external':
                result, reason = 'pass', ''
            else:
                result, reason = 'described', ''
            out.append(Verdict(unit, result, measured, required if result != 'described' else '', reason))
    return out


def summary(verdicts):
    """Describe the orientation and any departures from eigenvalue order."""
    measured = [dict(v.measured, rho=v.measured.get('E1')) for v in verdicts
                if v.measured and v.measured['correlation_metric'] == 'spearman']
    reading = orientation_reading(measured)
    parts = [reading] if reading else []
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
        said = '; '.join(f'{row["region"]}' + (f' ({row["sample"]})' if len({r["sample"] for r in rows}) > 1 else '') + f': {row["axis_note"]}'
                         for row in notes[:6]) + (f'; and {len(notes) - 6} more' if len(notes) > 6 else '')
        if chosen or notes:
            parts.append(f'{chosen or "axis choice in 0 regions"}, sign only in {sign_only} with {basis}'
                         + (f'. Axis not E1 or not plain: {said}' if notes else ''))
    return '. '.join(parts)
