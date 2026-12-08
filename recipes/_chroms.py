"""Chromosome names and scopes: which names are autosomes, sex chromosomes or phased copies, and which a chroms scope
(all, autosomes, autosomes+X, all_nuclear, a list) selects. Plain Python with no third-party import, so a recipe whose
image has a bare Python (the TADCompare image) resolves a scope by the same rule as _hic.select_chroms, which uses it."""
import re

PHASE_SUFFIX = re.compile(r'[_\-.](?:maternal|paternal|mat|pat|hap(?:lotype)?[_\-.]?[12])$', re.IGNORECASE)
COMPACT_PHASE_NAME = re.compile(r'(\d+|[XYZW])(?:mat|pat)$', re.IGNORECASE)
AUTOSOME_LIMIT = 200   # chromosome numbers above this are not treated as autosomes (contigs)
_CONTIG_BASE = {}


def _bare(name):
    name = str(name)
    low = name.lower()
    if low.startswith('chr'):
        name = name[3:]
    return {'m': 'MT', 'mt': 'MT'}.get(name.lower(), name)


def set_contig_base(mapping):
    """Set the registration's contig mapping for the recipe's job."""
    _CONTIG_BASE.clear()
    _CONTIG_BASE.update({_bare(c): _bare(b) for c, b in (mapping or {}).items()})


def _unphased(name):
    bare = _bare(name)
    if bare in _CONTIG_BASE:
        return _CONTIG_BASE[bare]
    compact = COMPACT_PHASE_NAME.fullmatch(bare)
    return compact[1] if compact else PHASE_SUFFIX.sub('', bare)


def homolog_groups(names):
    """Registered phased contigs present in names, grouped by their assembly chromosome."""
    groups = {}
    for name in names:
        bare = _bare(name)
        base = _CONTIG_BASE.get(bare)
        if base is not None and base != bare:
            groups.setdefault(base, []).append(name)
    return groups


def is_autosome(name):
    bare = _unphased(name)
    return bare.isdigit() and int(bare) <= AUTOSOME_LIMIT


def _roman(n):
    out = ''
    for value, letters in ((10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')):
        while n >= value:
            out, n = out + letters, n - value
    return out


ROMAN_NUMERALS = {_roman(i): i for i in range(1, 31)}
ARM_NAME = re.compile(r'\d+[LR]')   # a numbered chromosome arm named as a chromosome (Drosophila 2L, 3R)


def autosome_names(names):
    """The autosomes among a map's chromosome names: numbers up to AUTOSOME_LIMIT, numbered arms (2L, 3R), and, on a
    map that names its chromosomes in roman numerals (I and II among them), each numeral; X is the tenth autosome
    there only when IX or XI is also a name (I..XVI), and the X chromosome otherwise (I..V with X)."""
    bare = {n: _unphased(n).upper() for n in names}
    numerals = {ROMAN_NUMERALS[b] for b in bare.values() if b in ROMAN_NUMERALS}
    roman = {1, 2} <= numerals
    tenth = roman and bool({9, 11} & numerals)
    return {n for n, b in bare.items()
            if is_autosome(n) or ARM_NAME.fullmatch(b) or (roman and b in ROMAN_NUMERALS and (b != 'X' or tenth))}


def chromosome_parts(chroms, *, map_names=None):
    """Selected autosomes, each sex chromosome (including each phased copy), and other selected contigs."""
    autosomes = autosome_names(chroms if map_names is None else map_names)
    parts = {}
    for chrom in chroms:
        part = ('autosomes' if chrom in autosomes else
                chrom if _unphased(chrom).upper() in ('X', 'Y', 'Z', 'W') else 'other contigs')
        parts.setdefault(part, []).append(chrom)
    return {part: parts[part] for part in sorted(parts, key=lambda part: part != 'autosomes')}



def split_parts(chroms, *, map_names=None):
    """{part: its chromosomes} (chromosome_parts) when the chromosomes fall in more than one part (the autosomes and X,
    each phased copy apart), else {}: a reading that pools chromosomes into one number is then also given per part
    (parts.tsv), so the autosome row reads it without the sex chromosomes."""
    first = {}
    for c in map(str, chroms):            # one chromosome under two spellings ('chrX', 'X') is one member
        first.setdefault(_bare(c), c)
    parts = chromosome_parts(list(first.values()), map_names=map_names)
    return parts if len(parts) > 1 else {}


def part_of(chroms, parts):
    """The part of each chromosome in `chroms` (a sequence), or '' for one in no part; matched by bare name, so a table
    that spells a chromosome 'X' falls in the part of a track's 'chrX'."""
    where = {_bare(c): name for name, members in parts.items() for c in members}
    return [where.get(_bare(c), '') for c in chroms]


def scope_names(names, spec, nuclear=None, notes=None):
    """The chromosomes of `spec` among a map's names: 'all' (every chromosome of the map), 'autosomes', 'autosomes+X',
    'all_nuclear' (no Y, W, M or contigs), or a list. A named scope that selects nothing on a map whose chromosomes are
    not numbered (LGI..LGVII) takes `nuclear`, the registration's nuclear chromosomes, and says so in `notes`."""
    names = [str(n) for n in names]
    if spec in (None, 'all'):
        return names
    if isinstance(spec, (list, tuple)):
        wanted = {_bare(x) for x in spec}
        chosen = [n for n in names if _bare(n) in wanted]
        missing = sorted(wanted - {_bare(n) for n in chosen})
        if missing:
            raise ValueError(f'chromosomes {missing} are not in the map (it has {names[:30]})')
        return chosen
    autosomes = autosome_names(names)
    if spec == 'autosomes':
        chosen = [n for n in names if n in autosomes]
    elif spec == 'autosomes+X':
        chosen = [n for n in names if n in autosomes or _unphased(n) == 'X']
    elif spec == 'all_nuclear':
        chosen = [n for n in names if _bare(n) not in ('Y', 'MT', 'W') and (n in autosomes or _unphased(n) in ('X', 'Z'))]
    else:
        raise ValueError(f"chroms is 'all', 'autosomes', 'autosomes+X', 'all_nuclear' or a list, got {spec!r}")
    if not chosen and nuclear:
        wanted = {_bare(x) for x in nuclear}
        chosen = [n for n in names if _bare(n) in wanted or _CONTIG_BASE.get(_bare(n)) in wanted]
        note = (f"chroms {spec!r} selects no chromosome of this map (its chromosomes are not numbered); the "
                f"registration's nuclear chromosomes are used: {', '.join(chosen)}")
        if chosen and notes is not None and note not in notes:
            notes.append(note)
    return chosen
