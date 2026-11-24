"""Compare shared chromosome lengths. Imported interval starts establish lower bounds.

Chromosomes are compared by key: chr9 and 9, chrM and MT are one chromosome (the set's rule,
operators/_chromnames.py, loaded by path because a check is loaded on its own), so their lengths are really compared (hg19 chrM 16571 against MT 16569 is a mismatch between maps).
Disjoint axes are a mismatch. An imported interval set and a map of the same assembly can cover disjoint
chromosomes, so their lengths are unchecked when there are no shared chromosomes.

An imported bigWig without a declared reference has its exact header lengths in the chrom_lengths fact.
An imported track's lengths (a bigWig header, or interval starts as lower bounds) are
compared the same way, except the mitochondrial genome: a track's chrM that differs from the other input's is said
(unchecked, with the reason), not stopped, since hg19's chrM (NC_001807) and the rCRS MT (NC_012920) are two
mitochondrial sequences that come with one nuclear assembly, and a track is read on the nuclear bins.
"""
import importlib.util
from itertools import combinations
from pathlib import Path

from hicagent.asset_api import Verdict

# A check is loaded on its own, so the set's one spelling rule is loaded by path.
_spec = importlib.util.spec_from_file_location(
    'reference_consistent_chromnames', Path(__file__).resolve().parents[2] / 'operators' / '_chromnames.py')
_chromnames = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_chromnames)
key = _chromnames.key


def _show(names, n=3):
    names = sorted(names)
    return ', '.join(repr(c) for c in names[:n]) + (', …' if len(names) > n else '')


def judge(facts, params):
    records, verdicts = {}, []
    for oid, fact in facts.of("reference").items():
        if fact is None:
            header = facts.get("chrom_lengths", oid)
            if header is None:
                verdicts.append(Verdict(oid, "unchecked", None, "known chromosome lengths", "reference is unknown"))
                continue
            value = {"chroms": header.value.items(), "lengths": "exact", "lengths_source": "bigWig header"}
        else:
            value = fact.value
        chroms = value.get("chroms")
        if chroms is None:
            verdicts.append(Verdict(oid, "unchecked", None, "known chromosome lengths", "chromosome lengths are unknown"))
            continue
        records[oid] = ({key(c): (c, length) for c, length in chroms}, value.get("lengths"),
                        value.get("lengths_source"), value.get("assembly"))
    for a, b in combinations(records, 2):
        ca, ka, ta, assembly_a = records[a]
        cb, kb, tb, assembly_b = records[b]
        if ca and cb and not ca.keys() & cb.keys():
            interval_and_map = {(ka, ta), (kb, tb)} == {("lower_bound", "interval starts"), ("exact", None)}
            partial_coverage = bool(assembly_a and assembly_a == assembly_b and interval_and_map)
            reason = ("the imported intervals and map cover disjoint chromosomes on the same assembly"
                      if partial_coverage else "no common chromosome name (spelled differently beyond chr / M-MT?)")
            verdicts.append(Verdict(f"{a} × {b}", "unchecked" if partial_coverage else "mismatch",
                                    [_show(n for n, _ in ca.values()), _show(n for n, _ in cb.values())],
                                    "shared chromosomes have compatible lengths", reason))
            continue
        for chrom in sorted(ca.keys() & cb.keys()):
            (na, x), (nb, y) = ca[chrom], cb[chrom]
            unit = f"{a} × {b} × {na}" + (f" / {nb}" if nb != na else "")
            if x is None or y is None or ka is None or kb is None or ka == kb == "lower_bound":
                verdicts.append(Verdict(unit, "unchecked", [x, y], "compatible chromosome lengths", "exact length unavailable"))
                continue
            matches = x == y if ka == kb == "exact" else x <= y if ka == "lower_bound" else y <= x
            if not matches and chrom == "M" and (ta or tb):
                verdicts.append(Verdict(unit, "unchecked", [x, y], "compatible chromosome lengths",
                                        "a track's mitochondrial sequence differs from the other input's "
                                        "(e.g. hg19 chrM 16,571 bp vs rCRS MT 16,569 bp); nuclear chromosomes compared"))
                continue
            verdicts.append(Verdict(unit, "pass" if matches else "mismatch", [x, y], "shared chromosomes have compatible lengths"))
    return verdicts
