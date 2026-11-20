"""Compare shared chromosome lengths; interval endpoints are lower bounds.

Chromosomes are compared by key: chr9 and 9, chrM and MT are one chromosome (the set's rule in
operators/_chromnames.py, inlined because a check is loaded on its own; tests/test_chromnames.py holds it to the
same answers), so their lengths are really compared (hg19 chrM 16571 against MT 16569 is a mismatch). Two inputs
with known chromosomes that share no name at all are a mismatch, not an empty pass.
"""
import re
from itertools import combinations

from hicagent.asset_api import Verdict

_PRIMARY = re.compile(r'[A-Za-z0-9]+')


def key(name):
    """chr9 and 9 -> 9, chrM / M / MT -> M; a contig name with _ . or - is its own key (as operators/_chromnames)."""
    name = str(name)
    bare = name[3:] if name[:3].lower() == 'chr' else name
    if not _PRIMARY.fullmatch(bare):
        return name
    return 'M' if bare.upper() in ('M', 'MT') else bare


def _show(names, n=3):
    names = sorted(names)
    return ', '.join(repr(c) for c in names[:n]) + (', …' if len(names) > n else '')


def judge(facts, params):
    records, verdicts = {}, []
    for oid, fact in facts.of("reference").items():
        if fact is None:
            verdicts.append(Verdict(oid, "unchecked", None, "known chromosome lengths", "reference is unknown"))
            continue
        value = fact.value
        chroms = value.get("chroms")
        if chroms is None:
            verdicts.append(Verdict(oid, "unchecked", None, "known chromosome lengths", "chromosome lengths are unknown"))
            continue
        records[oid] = ({key(c): (c, length) for c, length in chroms}, value.get("lengths"))
    for a, b in combinations(records, 2):
        ca, ka = records[a]
        cb, kb = records[b]
        if ca and cb and not ca.keys() & cb.keys():
            verdicts.append(Verdict(f"{a} × {b}", "mismatch", [_show(n for n, _ in ca.values()), _show(n for n, _ in cb.values())],
                                    "shared chromosomes have compatible lengths",
                                    "no common chromosome name (spelled differently beyond chr / M-MT?)"))
            continue
        for chrom in sorted(ca.keys() & cb.keys()):
            (na, x), (nb, y) = ca[chrom], cb[chrom]
            unit = f"{a} × {b} × {na}" + (f" / {nb}" if nb != na else "")
            if x is None or y is None or ka is None or kb is None or ka == kb == "lower_bound":
                verdicts.append(Verdict(unit, "unchecked", [x, y], "compatible chromosome lengths", "exact length unavailable"))
                continue
            matches = x == y if ka == kb == "exact" else x <= y if ka == "lower_bound" else y <= x
            verdicts.append(Verdict(unit, "pass" if matches else "mismatch", [x, y], "shared chromosomes have compatible lengths"))
    return verdicts
