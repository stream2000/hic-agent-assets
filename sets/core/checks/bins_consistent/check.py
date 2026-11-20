"""Compare measured resolutions, without requiring identical interval extents."""
from itertools import combinations

from hicagent.asset_api import Verdict


def judge(facts, params):
    sizes, verdicts = {}, []
    for oid, fact in facts.of("binning").items():
        size = fact.value.get("bin_size") if fact else None
        if size is None:
            verdicts.append(Verdict(oid, "unchecked", None, "known resolution", "bin_size is unknown"))
        else:
            sizes[oid] = size
    for a, b in combinations(sizes, 2):
        verdicts.append(Verdict(f"{a} × {b}", "pass" if sizes[a] == sizes[b] else "mismatch",
                                [sizes[a], sizes[b]], "all inputs use the same bin_size"))
    return verdicts
