"""Every region's E1 is the GC axis: positively correlated with GC, and not less GC-correlated than E2.

User 2026-11-16: E1 stays the default axis, but where |r(E2, GC)| > |r(E1, GC)| the E1 of that region may not be
A/B (in the CustardPy pilot's ICE-balanced pooled map r(E1, GC) = 0.02, r(E2, GC) = 0.96, and the A/B tiers came out
half wrong while the stronger E2 was only reported). Only the magnitudes are compared, no threshold (docs/engine/checks.md:
a threshold without a basis is not written into a check). Reads the tracks of whichever slot the placement names
(compartment_call's output `track`, a consumer's input `tracks`)."""
import math

from hicagent.asset_api import Verdict

REQUIRED = 'r(E1, GC) > 0 and |r(E2, GC)| <= |r(E1, GC)|'


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def judge(facts, params):
    out = []
    for track in facts.objects():
        correlations = facts.get('gc_correlation', track)
        if correlations is None or not correlations.value:
            out.append(Verdict(track, 'unchecked', None, REQUIRED, 'gc_correlation is unknown'))
            continue
        sample = facts.get('sample', track)
        for region, values in correlations.value.items():
            e1, e2 = values.get('E1'), values.get('E2')
            unit = f'{track} × {region}'
            # the sample beside the correlations: the unit names an object id, the answer's warning names the sample
            values = ({'sample': sample.value} if sample is not None else {}) | dict(values)
            if e1 is None or (isinstance(e1, float) and not math.isfinite(e1)):
                out.append(Verdict(unit, 'unchecked', values, REQUIRED, 'E1 correlation is unknown'))
            elif e1 <= 0:
                out.append(Verdict(unit, 'mismatch', values, REQUIRED, 'E1 is not positively correlated with GC'))
            elif _finite(e2) and abs(e2) > abs(e1):
                out.append(Verdict(unit, 'mismatch', values, REQUIRED,
                                   'E2 is more GC-correlated than E1: E1 may not be the A/B axis here'))
            else:
                out.append(Verdict(unit, 'pass', values, REQUIRED,
                                   '' if _finite(e2) else 'E2 correlation is unknown; only the sign of E1 was checked'))
    return out
