"""Domain functions: compute the allowed values of a parameter from the identities of the inputs
(ENGINE.md §4.2). Signature: f(identities_by_slot, of=<slot>, **kw) -> list.

``identities_by_slot`` maps slot -> list of objects that expose ``.facts`` (dict name -> {"value", "source"})
and ``.unknown``; schema.Identity satisfies this. Only depends on schema data structures (ENGINE §12).
Lead-owned file; query packages request additions through the lead.
"""
from __future__ import annotations

from typing import Any


def _value(ident, fact: str):
    d = ident.facts.get(fact)
    return None if d is None else d["value"]


def _objs(identities_by_slot, of: str | None):
    if of is None:
        return [i for objs in identities_by_slot.values() for i in objs]
    return list(identities_by_slot.get(of, []))


def conditions_of(identities_by_slot, of: str | None = None, **_) -> list[str]:
    """Distinct declared conditions among the objects of a slot (sorted)."""
    vals = {_value(i, "condition") for i in _objs(identities_by_slot, of)}
    return sorted(v for v in vals if v is not None)


def samples_of(identities_by_slot, of: str | None = None, **_) -> list[str]:
    vals = {_value(i, "sample") for i in _objs(identities_by_slot, of)}
    return sorted(v for v in vals if v is not None)


def shared_bin_sizes(identities_by_slot, of: str | None = None, **_) -> list[int]:
    """Bin sizes present in every object of the slot (a matrix/track has exactly one)."""
    sizes = None
    for i in _objs(identities_by_slot, of):
        b = _value(i, "binning")
        s = {b["bin_size"]} if b else set()
        sizes = s if sizes is None else sizes & s
    return sorted(sizes or [])


def shared_windows(identities_by_slot, of: str | None = None, **_) -> list[int]:
    wins = None
    for i in _objs(identities_by_slot, of):
        w = _value(i, "window")
        s = set(w) if isinstance(w, list) else ({w} if w is not None else set())
        wins = s if wins is None else wins & s
    return sorted(wins or [])


def usable_bin_sizes(identities_by_slot, of: str | None = None, use: str | None = None, **_) -> list[int]:
    """Bin sizes usable by every qc_report in ``of`` (optionally for one analysis kind), intersected with the
    bin size of the matrices actually given. Without qc reports: the matrices' shared bin sizes."""
    reports = _objs(identities_by_slot, of)
    matrices = _objs(identities_by_slot, "matrices")
    selected = set(shared_bin_sizes(identities_by_slot, of="matrices"))
    if not reports:
        return sorted(selected)
    allowed = None
    for report in reports:
        usable = _value(report, "usable_resolutions") or {}
        sizes = {int(k) for k, v in usable.items()
                 if v.get("has_weight") and (use is None or use in v.get("usable_for", []))}
        allowed = sizes if allowed is None else allowed & sizes
    if matrices:
        allowed = (allowed or set()) & selected
    return sorted(allowed or [])


def window_multiples(identities_by_slot, of: str | None = None, windows=(500_000,), **_) -> list[int]:
    """Windows that are integer multiples of the (single shared) bin size (QUERIES boundary-call)."""
    sizes = shared_bin_sizes(identities_by_slot, of)
    if len(sizes) != 1:
        return []
    return [w for w in windows if w % sizes[0] == 0]


def only_or_ask(domain: list[Any], name: str = "", **_) -> Any:
    """Default function: the single allowed value, else ask (structured bad_param)."""
    if len(domain) == 1:
        return domain[0]
    raise ValueError(f"parameter '{name}' must be given; allowed: {domain}")


# --- lc-loop-call ---
def lc_loop_bin_sizes(identities_by_slot, of="matrices", **_) -> list[int]:
    """One selected fixed cooler layer within cooltools' recommended kernel range."""
    return [size for size in shared_bin_sizes(identities_by_slot, of) if 4_000 <= size <= 28_000]


# --- lc-loop-pileup-diff ---
def lc_apa_flanks(identities_by_slot, of="tracks", **_) -> list[int]:
    """Exact bin multiples, bounded by the longest input chromosome.

    Larger windows cannot have any valid complete window on these inputs.
    The finite domain enforces divisibility during plan analysis, before fills.
    """
    sizes = shared_bin_sizes(identities_by_slot, of)
    if len(sizes) != 1:
        return []
    lengths = [length for obj in _objs(identities_by_slot, of)
               for _, length in (_value(obj, "reference") or {}).get("chroms", [])]
    return list(range(0, max(lengths, default=0) + 1, sizes[0]))


# --- lc-mm9 ---
def compartment_views(identities_by_slot, of="matrices", references=None, **_) -> list[str]:
    """Offer arms only when every input assembly has a registered arm table."""
    from pathlib import Path
    import yaml

    assemblies = references if references is not None else {
        p.stem: yaml.safe_load(p.read_text()) for p in sorted((Path(__file__).parent / "references/assemblies").glob("*.yaml"))}
    refs = [_value(identity, "reference") for identity in _objs(identities_by_slot, of)]
    if refs and all(assemblies.get((ref or {}).get("assembly"), {}).get("arms") for ref in refs):
        return ["arms", "chrom"]
    return ["chrom"]


def preferred_compartment_view(domain, name="view", **_):
    """Keep the historical arms default where available; otherwise use chrom."""
    if domain:
        return domain[0]
    return only_or_ask(domain, name=name)
