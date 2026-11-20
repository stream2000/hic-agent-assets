"""Chromosome name aliases for this asset set: chr9 / 9, chrX / X, chrM / MT are one chromosome when the lengths agree.

The rule is the engine's (hicagent/chromnames.py, which says why and gives the references: UCSC chromInfo /
chromAlias, Ensembl and NCBI assembly reports). It is copied here because an asset set imports only
hicagent.asset_api and will be installable on its own; tests/test_chromnames.py holds the copies to the same
answers. Primary chromosomes (letters and digits only: 9, X, 2L, M/MT) match with or without chr; hg19 chrM (16571 bp) and MT
(16569 bp) are different sequences and do not match; unplaced contigs match only by exact name.
"""
import re

_PRIMARY = re.compile(r'[A-Za-z0-9]+')


def key(name):
    """The chromosome a name spells without chr (chr9 and 9 -> 9, chr2L and 2L -> 2L; chrM, M, MT -> M). A name
    with an underscore, dot or dash after the prefix (an unplaced or alternative contig) is its own key."""
    name = str(name)
    bare = name[3:] if name[:3].lower() == 'chr' else name
    if not _PRIMARY.fullmatch(bare):
        return name
    return 'M' if bare.upper() in ('M', 'MT') else bare


def rename(names, target, lengths=None):
    """{name: the spelling of the same chromosome in target} for each of names that target has under another spelling.

    target is a list of names or a {name: length} mapping; lengths, when given, maps names to their lengths. A name
    target already spells the same way is left out (nothing to rename); so is one whose length disagrees with the
    target's, one whose key two target names share, and chrM / MT unless both lengths are known."""
    target_lengths = dict(target) if isinstance(target, dict) else {}
    target = list(target)
    present = set(target)
    by_key = {}
    for t in target:
        by_key.setdefault(key(t), []).append(t)
    out = {}
    for name in names:
        if name in present:
            continue
        found = by_key.get(key(name), [])
        if len(found) != 1:
            continue
        a, b = (lengths or {}).get(name), target_lengths.get(found[0])
        if a is not None and b is not None and int(a) != int(b):
            continue
        if key(name) == 'M' and (a is None or b is None):
            continue   # chrM / MT differ in hg19 (16571 / 16569 bp): one only when both lengths are known and agree
        out[name] = found[0]
    return out


def spell(names, target, lengths=None):
    """names in target's spelling (unchanged where target has no matching name)."""
    mapping = rename(names, target, lengths)
    return [mapping.get(n, n) for n in names]


def show(names, n=3):
    """A few names for a message: 'chr9', 'chr22', … (n names, sorted as given)."""
    names = list(dict.fromkeys(str(c) for c in names))
    return ', '.join(repr(c) for c in names[:n]) + (', …' if len(names) > n else '')


def require_shared(names, other, what, other_what, twins=True):
    """Raise when two sides that should name the same chromosomes share no name, or (twins) when a name of names
    has its chromosome in other only under another spelling that was not matched (lengths disagree, or two
    candidates): a lookup of that name would silently find nothing.

    Called after the rename above, so it also catches spellings the rule does not know: then nothing meets and
    the message names both spellings."""
    names = list(dict.fromkeys(str(c) for c in names))
    other = list(dict.fromkeys(str(c) for c in other))
    if not names or not other:
        return
    present = set(other)
    if not present & set(names):
        raise ValueError(f"{what} names chromosomes {show(names)}, {other_what} {show(other)}: no common name "
                         "(chromosome names must be spelled alike, e.g. chr9 / 9)")
    if not twins:
        return
    by_key = {}
    for t in other:
        by_key.setdefault(key(t), []).append(t)
    twins = [(c, by_key[key(c)]) for c in names if c not in present and key(c) in by_key]
    if twins:
        c, found = twins[0]
        raise ValueError(f"{what} names chromosome {c!r}, {other_what} {show(found)}: the same chromosome name in "
                         "another spelling, not matched (lengths differ, e.g. hg19 chrM 16571 bp is not MT 16569 bp)")
