"""Shared helpers of the recipes. Runs inside the registered compute image (custardpy 3.6.1: cooler 0.9.3,
cooltools 0.7.0, pandas 2.2.1, scipy 1.11.4). Plain functions.

Chromosome names: reference tables (GC, arms) of an assembly may name chromosomes '1' while a map names them 'chr1'
(or the reverse; 'MT' vs 'chrM'). `name_map` matches them once, and every recipe reads reference tables through it, so
a name mismatch is resolved in one place and written into the recipe's facts. The maps of one job are read under the
first map's names: read_job gives a map that spells them otherwise a linked copy under those names (respell_maps), so a
recipe fetches every map by the same name."""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from _chroms import (AUTOSOME_LIMIT, COMPACT_PHASE_NAME, PHASE_SUFFIX, ROMAN_NUMERALS, _bare, _roman,  # noqa: F401
                     homolog_groups, set_contig_base,
                     _unphased, autosome_names, chromosome_parts, is_autosome, part_of, scope_names, split_parts)

HICTK = '/opt/micromamba/envs/hictk/bin/hictk'
# the registration's nuclear chromosomes (job field nuclear_chromosomes, when hicrun passes one): the fallback of a
# chromosome scope that selects nothing on a map whose chromosomes are not numbered (LGI..LGVII); said in the notes
_NUCLEAR = None
_SCOPE_NOTES = []
_RESPELLED = {}         # {map label: how read_job respelled it} (facts maps_respelled, one note)


def read_job():
    path = Path(sys.argv[1])
    job = json.loads(path.read_text())
    out = Path(job['out_dir'])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(Path(job.get('tmp', out)) / 'mpl'))
    global _NUCLEAR
    _NUCLEAR = job.get('nuclear_chromosomes')
    set_contig_base(job.get('contig_base'))
    _SCOPE_NOTES.clear()
    _RESPELLED.clear()
    respell_maps(job)
    return job, out


def _spelling(names):
    """How a map names its chromosomes, for a message: its first names and whether they carry chr."""
    names = [str(n) for n in names]
    with_chr = sum(n.lower().startswith('chr') for n in names)
    how = 'with chr' if with_chr == len(names) else 'without chr' if not with_chr else f'{with_chr} of {len(names)} with chr'
    return f"{', '.join(names[:4])}{', ...' if len(names) > 4 else ''} ({how})"


def respell_maps(job):
    """The maps of a job (inputs.maps, two or more single coolers) read under the first map's chromosome names: a map
    whose names differ only in spelling ('1' ~ 'chr1', 'MT' ~ 'chrM'; name_map) is replaced in the job by a linked
    copy under the first map's names (linked_respelled: its chroms and bins written again, its pixels and indexes
    read from the map's own file); a map that shares no chromosome name with the first is refused, saying how each
    names its chromosomes. The map's own path is kept as read_from and in the facts (maps_respelled)."""
    maps = (job.get('inputs') or {}).get('maps')
    if not isinstance(maps, list) or len(maps) < 2 or not all(isinstance(m, dict) and m.get('path') for m in maps):
        return
    import cooler
    if not all(cooler.fileops.is_cooler(str(m['path'])) for m in maps):
        return
    first = list(cooler.Cooler(str(maps[0]['path'])).chromnames)
    for k, m in enumerate(maps[1:], 1):
        names = list(cooler.Cooler(str(m['path'])).chromnames)
        if names == first:
            continue
        mapping = name_map(names, first)
        label, first_label = m.get('label', f'map {k + 1}'), maps[0].get('label', 'the first map')
        if not mapping:
            raise ValueError(f'map {label} names its chromosomes {_spelling(names)} and map {first_label} names them '
                             f"{_spelling(first)}: no chromosome of the one is one of the other ('1' is read as 'chr1' and "
                             "'MT' as 'chrM'); give maps of one assembly")
        renamed = {a: b for a, b in mapping.items() if a != b}
        if not renamed:
            continue
        clash = sorted(set(renamed.values()) & (set(names) - set(renamed)))
        if clash:
            raise ValueError(f'map {label} has both {", ".join(clash)} and another spelling of them; it cannot be read '
                             f'under the names of map {first_label}')
        tmp = Path(job.get('tmp') or job['out_dir']) / 'respelled'
        tmp.mkdir(parents=True, exist_ok=True)
        own = str(m['path'])
        m['read_from'], m['path'] = own, linked_respelled(own, renamed, tmp / f'{k}.cool')
        _RESPELLED[str(label)] = {'read_from': own, 'names': _spelling(names), 'read_as': _spelling(first),
                                  'renamed': len(renamed), 'as_map': str(first_label)}


def linked_respelled(uri, renamed, path):
    """A cooler at `path` that reads the cooler at `uri` (file or file::group) under other chromosome names ({old: new}):
    its attributes, chroms and bins (weights and their attributes) written with the names changed, its pixels and
    indexes HDF5 external links to the map's own; the map itself is only read."""
    import h5py
    file, _, group = str(uri).partition('::')
    group = group or '/'
    file = os.path.abspath(file)
    with h5py.File(file, 'r') as src, h5py.File(path, 'w') as dst:
        g = src[group]
        dst.attrs.update(dict(g.attrs))
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in g['chroms/name'][:]]
        new = [renamed.get(n, n) for n in names]
        chroms = dst.create_group('chroms')
        chroms.create_dataset('name', data=np.array(new, dtype=f'S{max(map(len, new))}'))
        for key in g['chroms']:
            if key != 'name':
                chroms.create_dataset(key, data=g['chroms'][key][:])
        bins = dst.create_group('bins')
        for key in g['bins']:
            ds = g['bins'][key]
            enum = h5py.check_enum_dtype(ds.dtype)
            base = np.dtype(ds.dtype.str)       # the base type without the old names (a dtype's metadata)
            dtype = h5py.enum_dtype({renamed.get(n, n): v for n, v in enum.items()}, basetype=base) if enum else ds.dtype
            out = bins.create_dataset(key, shape=ds.shape, dtype=dtype, compression='gzip', compression_opts=6)
            out[...] = ds[:]                    # an enum's values written under the new names' dtype
            out.attrs.update(dict(ds.attrs))
        for key in ('pixels', 'indexes'):
            dst[key] = h5py.ExternalLink(file, f"{group.rstrip('/')}/{key}")
    return str(path)


def write_result(job, tables=None, facts=None, notes=None, files=None):
    notes = list(notes or [])
    notes += [n for n in _SCOPE_NOTES if n not in notes]
    facts = dict(facts or {}, **({'chroms_scope_fallback': list(_SCOPE_NOTES)} if _SCOPE_NOTES else {}))
    if _RESPELLED:
        facts['maps_respelled'] = dict(_RESPELLED)
        notes.append('read under the chromosome names of the first map: ' + '; '.join(
            f"{label} (it names them {r['names']}; read as {r['read_as']}, from its own file {r['read_from']})"
            for label, r in _RESPELLED.items()))
    result = {'tables': {k: str(v) for k, v in (tables or {}).items()},
              'files': {k: str(v) for k, v in (files or {}).items()},
              'facts': facts, 'notes': notes}
    Path(job['result']).write_text(json.dumps(result, indent=1, default=_json_default))


def _json_default(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def name_map(reference_names, map_names, *, join=None, require_all=False):
    """Match exact names first, then unique chr/MT aliases. Never collapse phased copies.

    For an interval join, name the two sources in `join` to reject disjoint nonempty chromosome
    sets. Sparse annotations need not cover every chromosome. Use require_all when every input
    interval must be interpretable against the second source.
    """
    refs, names = dict.fromkeys(reference_names), dict.fromkeys(map_names)
    aliases = {}
    for name in names:
        aliases.setdefault(_bare(name), []).append(name)
    matched = {}
    for ref in refs:
        if ref in names:
            matched[ref] = ref
        elif candidates := aliases.get(_bare(ref)):
            if len(candidates) > 1:
                raise ValueError(f'ambiguous chromosome {ref!r}: matches {", ".join(map(str, candidates))}')
            matched[ref] = candidates[0]
    if join and refs and ((names and not matched) or (require_all and len(matched) != len(refs))):
        missing = [c for c in refs if c not in matched]
        raise ValueError(f'{join[0]} chromosome names {_spelling(missing)} do not match {join[1]} '
                         f'{_spelling(names)}; check the assembly and chromosome names')
    return matched


def align_chroms(frame, names, join, *, columns=('chrom',), require_all=False):
    """Spell BED or BEDPE columns as in the other input, keeping unmatched rows for scope accounting."""
    source = {c: frame[c].astype(str) for c in columns}
    mapping = name_map((n for col in source.values() for n in col.unique()), names,
                       join=join, require_all=require_all)
    return frame.assign(**{c: col.map(mapping).fillna(col) for c, col in source.items()})


def align_track(frame, names, label):
    """Use the first spelling seen for each chromosome across a series of input tracks."""
    frame = align_chroms(frame, names, (label, 'earlier tracks'))
    names.update(dict.fromkeys(frame.chrom.unique()))
    return frame


def reference_contig(chrom, length, reference_sizes, *, phased=True):
    """Resolve exact names, chr/MT spelling, then a recognized haplotype suffix at equal contig length.
    Never infer a coordinate mapping from an ambiguous name or a length mismatch.
    """
    if reference_sizes.get(chrom) == length:
        return chrom
    candidates = [name for name, size in reference_sizes.items() if size == length]
    aliases = [name for name in candidates if _bare(name) == _bare(chrom)]
    if not aliases and phased and _unphased(chrom) != _bare(chrom):
        aliases = [name for name in candidates if _bare(name) == _unphased(chrom)]
    return aliases[0] if len(aliases) == 1 else None


def select_chroms(clr, spec):
    """The chromosomes of `spec` the map has (_chroms.scope_names, with the registration's nuclear chromosomes as the
    fallback of a scope that selects nothing, said in the notes)."""
    return scope_names(clr.chromnames, spec, _NUCLEAR, _SCOPE_NOTES)


def part_counts(parts, **counts):
    """parts.tsv of count readings (_chroms.split_parts: the autosomes and X apart): one row per part, each count the
    objects on the part's chromosomes. counts: {column: the chromosome of each counted object}. None without parts."""
    if not parts:
        return None
    of = {col: np.asarray(part_of([str(x) for x in c], parts), dtype=object) for col, c in counts.items()}
    return pd.DataFrame([{'part': name, 'chroms': ', '.join(members), **{col: int((o == name).sum()) for col, o in of.items()}}
                         for name, members in parts.items()])


def joined_scope(job):
    """(the chromosomes every input the measure joins covers, as _bare names, or None when no input says; [(input,
    {chroms, read})]): a table a call made covers the chromosomes that call read (job input_chroms, set by hicrun for
    the measure's joined_inputs: the call's chroms and the list its job read, per job), a given file every chromosome.
    Names are compared as the overlaps compare them (_bare: chr1 and 1 are one chromosome)."""
    scopes = [(key + (f' {entry}' if entry else ''), scope) for key, entries in (job.get('input_chroms') or {}).items()
              for entry, scope in entries.items()]
    return (set.intersection(*({_bare(c) for c in s['read']} for _, s in scopes)) if scopes else None), scopes


def _short_of(left_out, scopes):
    """The inputs whose call did not read the chromosomes `left_out` (bare names), each with its chroms (or the
    chromosomes it read when its call has no chroms)."""
    return '; '.join(name + (f"'s chroms is {scope['chroms']}" if scope.get('chroms') is not None
                             else f" read {', '.join(scope['read'])}")
                     for name, scope in scopes if not set(left_out) <= {_bare(c) for c in scope['read']})


def joined_said(left_out, scopes):
    """facts joined_chroms: the chromosomes left out (as spelled) and the chroms of each input that did not read them."""
    return (f'read on the chromosomes every joined input covers: {", ".join(left_out)} left out ('
            + _short_of([_bare(c) for c in left_out], scopes) + ')')


def joined_chroms(job, objects):
    """The objects of the inputs a measure joins (joined_inputs), read on the chromosomes every one of them covers
    (joined_scope): an object on a chromosome one input did not read would find nothing of that input there; it is
    left out, not counted as apart. objects: {name: chromosome of each object, or a tuple of such arrays (both anchors
    of a pair)}. Returns ({name: mask of the objects kept}, facts): joined_chroms (joined_said: the chromosomes one
    input read and another did not, said even when no object sits on them) and objects_left_out ({name: n}) when any
    object is left out; else {}."""
    common, scopes = joined_scope(job)
    columns = {n: [np.asarray(x, dtype=str) for x in (c if isinstance(c, tuple) else (c,))] for n, c in objects.items()}
    if common is None:
        return {n: np.ones(len(c[0]), bool) for n, c in columns.items()}, {}
    bare = {n: [np.array([_bare(x) for x in col], dtype=str) for col in c] for n, c in columns.items()}
    masks = {n: np.logical_and.reduce([np.isin(b, list(common)) for b in c]) for n, c in bare.items()}
    left = {n: int((~m).sum()) for n, m in masks.items() if (~m).any()}
    names = [x for _, scope in scopes for x in scope['read']] + [x for c in columns.values() for col in c for x in col]
    out = list(dict.fromkeys(x for x in names if _bare(x) not in common))
    out = [x for k, x in enumerate(out) if _bare(x) not in {_bare(y) for y in out[:k]}]
    facts = ({'joined_chroms': joined_said(out, scopes)} if out else {}) | ({'objects_left_out': left} if left else {})
    return masks, facts


def joined_left_out(chroms, kept, unit, job):
    """A row's chroms_left_out: the objects of one set left out by joined_chroms (`chroms` of each, `kept` its mask),
    per chromosome, with the input whose call did not read them; '' when none is."""
    gone = pd.Series(np.asarray(chroms, dtype=str)[~np.asarray(kept, bool)])
    if gone.empty:
        return ''
    counts = gone.value_counts(sort=False)
    return (', '.join(f'{c} {n:,}' for c, n in counts.items()) + f' {unit} left out ('
            + _short_of([_bare(c) for c in counts.index], joined_scope(job)[1]) + ')')


def joined_chroms_of(job, chroms):
    """(the measure's chromosomes `chroms` that every joined input covers, facts joined_chroms when any is left out):
    for a measure that reads every input on its own chromosome list."""
    common, scopes = joined_scope(job)
    if common is None:
        return list(chroms), {}
    out = [c for c in chroms if _bare(c) not in common]
    return [c for c in chroms if _bare(c) in common], ({'joined_chroms': joined_said(out, scopes)} if out else {})


def arms_view(clr, arms_path, chroms, view='arms', *, notes=None):
    """Use the arms that exist, and whole chromosomes for those with no matching arms."""
    sizes = clr.chromsizes
    whole = pd.DataFrame({'chrom': chroms, 'start': 0, 'end': [int(sizes[c]) for c in chroms], 'name': chroms})
    if view == 'chrom':
        return whole
    arms = whole.iloc[:0]
    if arms_path and Path(arms_path).is_file():
        arms = pd.read_csv(arms_path, sep='\t')
        mapping = name_map(arms.chrom.astype(str).unique(), chroms)
        arms['chrom'] = arms.chrom.astype(str).map(mapping)
        arms = arms[arms.chrom.isin(chroms)].copy()
        arms['end'] = [min(int(e), int(sizes[c])) for c, e in zip(arms.chrom, arms.end)]
        arms = arms[arms.end > arms.start]
        arms['name'] = [f'{c}_{n.split("_")[-1]}' for c, n in zip(arms.chrom, arms.name.astype(str))]
    missing = whole[~whole.chrom.isin(arms.chrom)]
    if notes is not None and len(missing):
        notes.append('No matching arm table entries. Whole chromosomes used for ' + ', '.join(missing.chrom) + '.')
    regions = pd.concat([arms[whole.columns], missing], ignore_index=True)
    regions = regions.astype({'start': 'int64', 'end': 'int64'})
    order = {c: i for i, c in enumerate(clr.chromnames)}
    return regions.sort_values(['chrom', 'start'], key=lambda s: s.map(order) if s.name == 'chrom' else s).reset_index(drop=True)


def regions_with_values(view, track, column, min_bins=10):
    """(kept view, dropped region names): regions where `track` has fewer than min_bins finite values of `column`
    are dropped (cooltools refuses a region with no track values, e.g. acrocentric short arms without sequence)."""
    keep, dropped = [], []
    for i, region in view.iterrows():
        inside = (track.chrom == region.chrom) & (track.start >= region.start) & (track.start < region.end)
        if int(np.isfinite(track.loc[inside, column].to_numpy(float)).sum()) >= min_bins:
            keep.append(i)
        else:
            dropped.append(str(region['name']))
    return view.loc[keep].reset_index(drop=True), dropped


def gc_track(clr, gc_path, chroms, fasta_path=None):
    """GC aligned by bin coordinates, with source details per contig."""
    bins = clr.bins()[:][['chrom', 'start', 'end']]
    bins['chrom'] = bins.chrom.astype(str)
    bins = bins[bins.chrom.isin(chroms)].reset_index(drop=True)
    bins['GC'] = np.nan
    sources = {}
    gc_groups, gc_sizes = {}, {}
    if gc_path and Path(gc_path).is_file():
        gc = pd.read_parquet(gc_path, columns=['chrom', 'start', 'end', 'GC'])
        gc_groups = {str(chrom): part.set_index(['start', 'end']).GC
                     for chrom, part in gc.groupby('chrom', observed=True)}
        gc_sizes = {str(chrom): int(part.end.max()) for chrom, part in gc.groupby('chrom', observed=True)}
    sizes = clr.chromsizes
    missing = {}
    for chrom, part in bins.groupby('chrom', sort=False):
        length = int(sizes[chrom])
        ref = reference_contig(chrom, length, gc_sizes, phased=False)
        if ref is not None:
            values = gc_groups[ref]
            coords = pd.MultiIndex.from_frame(part[['start', 'end']])
            if coords.isin(values.index).all():
                bins.loc[part.index, 'GC'] = values.reindex(coords).to_numpy()
                sources[chrom] = {'source': 'table', 'contig': ref}
                continue
        missing[chrom] = part

    if missing and fasta_path and Path(f'{fasta_path}.fai').is_file() and Path(fasta_path).is_file():
        from bioframe import seq_gc
        from pyfaidx import Fasta

        with Fasta(str(fasta_path), as_raw=True, build_index=False, rebuild=False) as fasta:
            fasta_sizes = {name: len(fasta[name]) for name in fasta.keys()}
            fractions = {}
            for chrom, part in missing.items():
                ref = reference_contig(chrom, int(sizes[chrom]), fasta_sizes)
                if ref is None:
                    continue
                intervals = tuple(zip(part.start, part.end))
                key = (ref, intervals)
                if key not in fractions:
                    fractions[key] = [seq_gc(fasta[ref][begin:end], mapped_only=True) for begin, end in intervals]
                bins.loc[part.index, 'GC'] = fractions[key]
                sources[chrom] = {'source': 'fasta', 'contig': ref}

    # A same-length unphased table remains usable when no indexed sequence is available.
    for chrom, part in missing.items():
        if chrom in sources:
            continue
        ref = reference_contig(chrom, int(sizes[chrom]), gc_sizes)
        if ref is None:
            continue
        values = gc_groups[ref]
        coords = pd.MultiIndex.from_frame(part[['start', 'end']])
        if coords.isin(values.index).all():
            bins.loc[part.index, 'GC'] = values.reindex(coords).to_numpy()
            sources[chrom] = {'source': 'table', 'contig': ref}
    return bins, sources


def weight_attrs(clr, weight='weight'):
    """The attributes cooler balance stored on the weight column (ignore_diags, mad_max, min_nnz, ...)."""
    grp = clr.open('r')['bins']
    return {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in grp[weight].attrs.items()} if weight in grp else {}


def pool_balance_scope(members, weight='weight'):
    """(cis_only or None, note): a pool of members balanced in different scopes (one cis-only, another genome-wide) is
    balanced cis-only as a whole, since a cis-only member's trans contacts were never balanced (mainline numbers review
    finding 2); None when the members agree (their own setting is used)."""
    import cooler
    scopes = {m['label']: bool(weight_attrs(cooler.Cooler(m['path']), weight).get('cis_only', False)) for m in members}
    return _pool_scope(scopes)


def _pool_scope(scopes):
    if len(set(scopes.values())) < 2:
        return None, ''
    cis = sorted(k for k, v in scopes.items() if v)
    return True, (f'the members were balanced in different scopes ({", ".join(cis)} cis-only, the others genome-wide); '
                  'the pooled map is balanced cis-only (cooler balance --cis-only)')


def require_genome_balance(clr, weight, what):
    """Raise when `weight` was balanced per chromosome (cis_only): its trans values are not balanced, so `what` (a
    reading of balanced trans contacts) would compare chromosomes scaled independently."""
    if weight_attrs(clr, weight).get('cis_only'):
        raise ValueError(f'{what} reads balanced trans contacts, but {weight!r} of this map was balanced per chromosome '
                         '(cis-only: trans contacts are not balanced). Give a genome-wide weight (a .hic map carries '
                         'juicer_gw_kr_mult) or balance the map genome-wide.')


def weight_scope(clr, weight):
    """'cis-only' when `weight` was balanced per chromosome, else 'genome-wide' (also for a missing column)."""
    return 'cis-only' if weight_attrs(clr, weight).get('cis_only') else 'genome-wide'


TOTAL_ROWS = 20_000_000     # pixels read per step for a map total (memory only)


def read_mask(path, clr):
    """Read common_mask's masked_bins.tsv as a boolean array on this map's bin grid."""
    table = pd.read_csv(path, sep='\t', dtype={'chrom': str})
    bad = np.zeros(int(clr.info['nbins']), bool)
    res = int(clr.binsize)
    if ((table.start < 0) | (table.start % res != 0) | (table.end <= table.start) |
            (table.end - table.start > res)).any():
        raise ValueError(f'mask: its bins are not this map\'s {res} bp bins; call common_mask at resolution={res}')
    aliases = name_map(table.chrom.unique(), clr.chromnames, join=('mask', 'map'))
    for chrom, rows in table.groupby('chrom', sort=False):
        name = chrom if chrom in clr.chromnames else aliases.get(chrom)
        if name is not None:
            lo, hi = clr.extent(name)
            ids = lo + rows.start.to_numpy(dtype=np.int64) // res
            if (ids >= hi).any() or (rows.end > clr.chromsizes[name]).any():
                raise ValueError(f'mask: bins lie outside {name} in this map')
            bad[ids] = True
    return bad


def scope_of(clr, weight):
    """The contacts a balanced total of this map can hold: 'cis' when the weight balances cis only (cooler balance
    --cis-only: the cis_only attribute; a Juicer per-chromosome vector carried from a .hic: KR, VC, SCALE), else
    'cis_trans' (a genome-wide weight, or none: the stored values). A cis-only fit still gives finite products on trans
    pixels, so the attribute decides, not whether trans has values."""
    if not weight:
        return 'cis_trans'
    attrs = weight_attrs(clr, weight)
    source = str(attrs.get('derived_from', ''))
    juicer_per_chrom = source.startswith('Juicer') and not source.startswith('Juicer GW_')
    return 'cis' if attrs.get('cis_only') or juicer_per_chrom else 'cis_trans'


def weight_factors(clr, weight):
    """The weight column as the factors a balanced pixel is count x f1 x f2 of, by cooler's own rule for
    matrix(balance=weight): the columns it reads as divisive (KR, VC, VC_SQRT: the 4DN and hic2cool form) inverted,
    any other column (ICE) as it is."""
    import cooler.api
    w = clr.bins()[weight][:].to_numpy(dtype=float)
    divisive = getattr(cooler.api, '_4DN_DIVISIVE_WEIGHTS', ('KR', 'VC', 'VC_SQRT'))
    return 1.0 / w if weight in divisive else w


def masked_cooler(clr, weight, bad, path):
    """A read-only view of the input pixels with multiplicative weights carrying the desired bin mask."""
    import cooler
    import h5py

    linked_respelled(clr.uri, {}, path)
    factors = weight_factors(clr, weight) if weight else np.ones(len(bad))
    factors[bad | ~np.isfinite(factors)] = np.nan
    with h5py.File(path, 'r+') as handle:
        handle['bins'].create_dataset('masked_bin_weight', data=factors)
    return cooler.Cooler(str(path)), 'masked_bin_weight'


def balanced_total(clr, chroms, weight, scope, *, ignore_diags=None, bad=None):
    """Sum finite stored pixels in scope with cooler's weights and without either masked bin.

    Cis pixels below ignore_diags are excluded. The default is the weight's balance setting, or no diagonal
    exclusion for a raw total. A raw reading that excludes diagonals supplies its cutoff explicitly.
    """
    if ignore_diags is None:
        ignore_diags = weight_ignore_diags(clr, weight) if weight else 0
    w = weight_factors(clr, weight) if weight else None

    def summed(px, b1, b2, on):
        if bad is not None:
            on &= ~bad[b1] & ~bad[b2]
        if w is None:
            return float(px['count'].to_numpy()[on].sum())
        value = px['count'].to_numpy(dtype=float)[on] * w[b1[on]] * w[b2[on]]
        return float(value[np.isfinite(value)].sum())
    total = 0.0
    if scope == 'cis':
        with clr.open('r') as handle:
            offsets = handle['indexes/bin1_offset'][:]
        for chrom in chroms:
            lo, hi = clr.extent(chrom)
            start, stop = int(offsets[lo]), int(offsets[hi])
            for a in range(start, stop, TOTAL_ROWS):
                px = clr.pixels()[a:min(stop, a + TOTAL_ROWS)]
                b1, b2 = px.bin1_id.to_numpy(), px.bin2_id.to_numpy()
                total += summed(px, b1, b2, (b2 < hi) & (np.abs(b2 - b1) >= ignore_diags))
        return total
    if scope != 'cis_trans':
        raise ValueError(f"scope is 'cis' or 'cis_trans', got {scope!r}")
    bins = clr.bins()['chrom'][:]
    ok = bins.isin(chroms).to_numpy()
    chrom_id = bins.cat.codes.to_numpy()
    n = int(clr.info['nnz'])
    for lo in range(0, n, TOTAL_ROWS):
        px = clr.pixels()[lo:min(n, lo + TOTAL_ROWS)]
        b1, b2 = px.bin1_id.to_numpy(), px.bin2_id.to_numpy()
        on = ok[b1] & ok[b2] & ((chrom_id[b1] != chrom_id[b2]) | (np.abs(b2 - b1) >= ignore_diags))
        total += summed(px, b1, b2, on)
    return total


def raw_cis_trans(clr, chroms, *, by_bin=False, separate_homologs=False):
    """Stored cis and trans contacts in scope, each upper-triangle pixel counted once.

    With by_bin, return cis, trans and long cis endpoint counts per bin instead. Each pixel supplies two
    endpoints, including two on the same bin for the diagonal. Square storage uses the upper triangle.
    With separate_homologs, append the between-homolog counts and exclude them from trans.
    """
    if clr.storage_mode != 'symmetric-upper' and not by_bin:
        raise ValueError('raw cis and trans totals need a symmetric-upper contact matrix')
    if by_bin:
        from _qc import LONG_RANGE_BP
        starts = clr.bins()['start'][:].to_numpy(np.int64)
    bins = clr.bins()['chrom'][:].cat.codes.to_numpy()
    keep = np.isin(clr.chromnames, chroms)
    cis = trans = homolog = 0
    if separate_homologs:
        base = np.arange(len(clr.chromnames))
        index = {name: i for i, name in enumerate(clr.chromnames)}
        for members in homolog_groups(clr.chromnames).values():
            base[[index[c] for c in members]] = index[members[0]]
    with clr.open('r') as handle:
        pixels = handle['pixels']
        dtype = pixels['count'].dtype
        sum_dtype = np.float64 if np.issubdtype(dtype, np.floating) else np.int64
        if by_bin:
            cis, trans, long_cis = np.zeros((3, len(bins)), dtype=sum_dtype)
            if separate_homologs:
                homolog = np.zeros_like(cis)
        for start in range(0, len(pixels['count']), TOTAL_ROWS):
            rows = slice(start, start + TOTAL_ROWS)
            first, second = pixels['bin1_id'][rows], pixels['bin2_id'][rows]
            left, right = bins[first], bins[second]
            in_scope = keep[left] & keep[right]
            same = left == right
            between = (~same) & (base[left] == base[right]) if separate_homologs else False
            other = ~(same | between)
            count = pixels['count'][rows]
            if by_bin:
                if clr.storage_mode == 'square':
                    in_scope &= first <= second
                long = same & (starts[second] - starts[first] >= LONG_RANGE_BP)
                counts = [(cis, same), (trans, other), (long_cis, long)]
                if separate_homologs:
                    counts.append((homolog, between))
                for total, selected in counts:
                    use = in_scope & selected
                    values = count[use]
                    np.add.at(total, first[use], values)
                    np.add.at(total, second[use], values)
            else:
                cis += count[in_scope & same].sum(dtype=sum_dtype)
                trans += count[in_scope & other].sum(dtype=sum_dtype)
                if separate_homologs:
                    homolog += count[in_scope & between].sum(dtype=sum_dtype)
    if by_bin:
        return (cis, trans, long_cis, homolog) if separate_homologs else (cis, trans, long_cis)
    kind = float if sum_dtype is np.float64 else int
    return (kind(cis), kind(trans), kind(homolog)) if separate_homologs else (kind(cis), kind(trans))


def weight_ignore_diags(clr, weight='weight', fallback=2):
    """The ignore_diags the map was balanced with (cooler balance default 2 when it is not recorded)."""
    value = weight_attrs(clr, weight).get('ignore_diags')
    return int(value) if value is not None else fallback


def weight_facts(clr, weight, chroms):
    """Usable-weight facts per chromosome: fraction of bins with a finite weight, and the stored convergence flag."""
    if weight not in clr.bins().columns:
        raise ValueError(f"the map has no weight column {weight!r} (columns: {list(clr.bins().columns)}); balance it "
                         "first (cooler balance) or name another column")
    bins = clr.bins()[:]
    out = {}
    for chrom in chroms:
        w = bins.loc[bins.chrom == chrom, weight].to_numpy(float)
        out[chrom] = round(float(np.isfinite(w).mean()) if w.size else 0.0, 4)
    attrs = dict(clr.open('r')['bins'][weight].attrs) if weight in clr.open('r')['bins'] else {}
    converged = attrs.get('converged')
    if converged is not None:
        converged = np.asarray(converged).tolist()
    return {'finite_fraction_by_chrom': out, 'converged': converged, 'cis_only': attrs.get('cis_only')}


class Timer:
    def __init__(self):
        self.start = time.time()

    def seconds(self):
        return round(time.time() - self.start, 2)


BALANCE_KEYS = ('mad_max', 'min_nnz', 'min_count', 'ignore_diags', 'cis_only', 'trans_only', 'tol',
                'rescale_marginals', 'max_iters', 'chunksize')


def nonconverged_chroms(clr, attrs):
    """Map ICE convergence flags to contigs. A failed genome-wide fit flags all contigs."""
    flag = attrs.get('converged')
    if flag is None or np.all(flag):
        return []
    chroms = list(clr.chromnames)
    flags = np.asarray(flag)
    if flags.shape == (len(chroms),):
        return [chrom for chrom, ok in zip(chroms, flags) if not ok]
    return chroms


RETRY_MAX_ITERS = 1000


def _outside_nuclear(clr):
    """Contigs outside the nuclear chromosomes (select_chroms 'all_nuclear': chrY, chrW, chrM, unplaced contigs)."""
    nuclear = set(select_chroms(clr, 'all_nuclear'))
    return [c for c in clr.chromnames if c not in nuclear]


def _stored_start(clr, weight, attrs):
    """The stored weights on the unrescaled ICE scale, as cooler balance x0 (bins without a weight start at one), or
    None when the column records no scale to undo."""
    if 'scale' not in attrs:
        return None
    bins = clr.bins()[:][['chrom', weight]]
    values = bins[weight].to_numpy(float)
    scale = np.asarray(attrs['scale'], dtype=float)
    if scale.shape == (len(clr.chromnames),):
        scale = scale[bins.chrom.cat.codes.to_numpy()]
    elif scale.ndim != 0:
        return None
    if attrs.get('rescale_marginals', True):
        values = values * np.sqrt(scale)
    good = np.isfinite(values) & (values > 0)
    return np.where(good, values, 1.0)


def fit_weights(path, weight, chroms, nproc=1, *, attrs=None, reason, force_cis=False, start=None,
                stored_attrs=None):
    """ICE into column `weight` of the writable cooler at `path`, by the one retry plan of the set (map_weights recovers
    a map's weights with it, hic_to_cool balances a converted map with it). The attempts, in order, until one converges
    with usable weights in `chroms`:
    1. the scope and settings in `attrs` (those recorded on the weight column; cooler balance's defaults for the others,
       200 iterations). A recorded cis-only (or trans-only) scope is fitted once with up to RETRY_MAX_ITERS iterations
       instead (the same weights when the recorded cap would have converged);
    2. genome-wide with the contigs outside the nuclear chromosomes masked (chrY, chrM, unplaced contigs: cooler
       balance --blacklist; their bins get no weight) and up to RETRY_MAX_ITERS iterations (ICE stops at its
       tolerance, so the cap only bounds the time of a fit that has not converged). A sparse chrY slows the whole fit:
       one 25 kb map converged in 72 s with it masked and stood at 50 times the tolerance after 1000 iterations
       without the mask;
    3. per chromosome (cooler balance --cis-only), up to RETRY_MAX_ITERS iterations. The weight it stores is marked
       cis_only, so trans readings refuse it.
    `force_cis` fits per chromosome only (every compared map read with one balancing). `start` (the stored weights on
    the unrescaled scale) starts the attempts in the stored scope and settings (cooler balance x0): ICE has one fixed
    point for a given bin filter, so it ends at the same weights within its tolerance. Every fit holds the pixels in
    memory (_split.in_memory_fits: cooler 0.9.3's genome-wide and cis-only passes repeated, the same weights bit for
    bit). With none converged the last usable attempt is kept. Returns (usable, facts, notes): facts name the scope
    used, the settings and every attempt; notes say what was tried."""
    import cooler
    from _split import in_memory_fits

    kw = {key: attrs[key] for key in BALANCE_KEYS if attrs and key in attrs and attrs[key] is not None}
    params = {'max_iters': 200, **kw}
    stored_scope = 'cis-only' if params.get('cis_only') else 'trans-only' if params.get('trans_only') else 'genome-wide'
    raised = max(int(params['max_iters']), RETRY_MAX_ITERS)
    cis_params = {k: v for k, v in params.items() if k != 'trans_only'}
    cis_params.update(cis_only=True, max_iters=raised)
    fixed = cooler.Cooler(str(path))
    plan = []           # (scope, settings, masked contigs)
    if force_cis:
        plan.append(('cis-only', cis_params, []))
    elif stored_scope == 'genome-wide':
        plan += [(stored_scope, params, []), ('genome-wide', dict(params, max_iters=raised), _outside_nuclear(fixed)),
                 ('cis-only', cis_params, [])]
    else:
        # the same settings with more iterations replace the first attempt: ICE stops at its tolerance, so a fit that
        # converges within the recorded cap gives the same weights with the raised cap
        plan.append((stored_scope, dict(params, max_iters=raised), []))
    bins = fixed.bins()[['chrom']][:]
    attempts, chosen = [], None
    for i, (attempt_scope, settings, masked) in enumerate(plan):
        column = f'{weight}__attempt{i}'
        options = dict(settings)
        if masked:
            options['blacklist'] = np.flatnonzero(bins.chrom.isin(masked).to_numpy())
        warm = start is not None and attempt_scope == stored_scope and not masked
        print(f'Balancing {weight!r} ({reason}): {attempt_scope} ICE, up to {settings["max_iters"]} iterations'
              + (f', {", ".join(masked)} masked' if masked else '')
              + (', starting from the stored weights' if warm else '') + '.', flush=True)
        with in_memory_fits(nproc):
            stats = balance_copy(fixed, nproc, column, x0=start if warm else None, **options)
        fixed = cooler.Cooler(str(path))
        values = fixed.bins()[:][['chrom', column]]
        within = values.loc[values.chrom.isin(chroms), column].to_numpy(float)
        ok = bool(np.any(np.isfinite(within) & (within > 0)))
        converged = bool(np.all(stats['converged']))
        attempts.append({'scope': attempt_scope, 'max_iters': int(settings['max_iters']), 'masked': masked,
                         'converged': converged, 'usable': ok, 'column': column, 'settings': settings,
                         'start': 'stored weights' if warm else 'ones'})
        if ok and converged:
            chosen = attempts[-1]
            break
    if chosen is None:
        chosen = next((a for a in reversed(attempts) if a['usable']), attempts[0])
    with fixed.open('r+') as handle:
        for a in attempts:
            if a is not chosen:
                del handle['bins'][a['column']]
        if weight in handle['bins']:
            del handle['bins'][weight]
        handle['bins'].move(chosen['column'], weight)
        handle['bins'][weight].attrs['max_iters'] = chosen['max_iters']
        if chosen['masked']:
            handle['bins'][weight].attrs['hicrun_masked_chromosomes'] = list(chosen['masked'])
    facts = {'reason': reason, 'settings': chosen['settings'], 'scope': chosen['scope'],
             'attempts': [{k: a[k] for k in ('scope', 'max_iters', 'masked', 'converged', 'usable', 'start')}
                          for a in attempts]}
    if chosen['masked']:
        facts['masked_chromosomes'] = list(chosen['masked'])
    failed = [a for a in attempts if a is not chosen]
    if chosen['scope'] == 'cis-only' and not force_cis and failed:
        facts['cis_fallback'] = 'genome-wide retries ' + ('gave no usable weight' if not any(a['usable'] for a in failed)
                                                          else 'did not converge')
    elif not chosen['usable'] and len(attempts) > 1:
        facts['cis_fallback'] = 'no retry gave usable weights'
    notes = []
    tried = '; '.join(f"{a['scope'].capitalize()} ICE up to {a['max_iters']} iterations"
                      + (f" with {', '.join(a['masked'])} masked" if a['masked'] else '')
                      + (' did not converge' if a['usable'] else ' gave no usable weight') for a in failed)
    if chosen['usable'] and chosen['masked'] and chosen['converged']:
        notes.append(f'{tried}. Genome-wide ICE converged with {", ".join(chosen["masked"])} masked (outside the '
                     f'nuclear chromosomes; cooler balance --blacklist, no weight there) in up to '
                     f'{chosen["max_iters"]} iterations.')
    elif chosen['usable'] and chosen['scope'] == 'cis-only' and force_cis:
        notes.append('The weights come from per-chromosome (cis-only) ICE, as cooler balance --cis-only, '
                     + ('since the map had no weight column' if reason == 'missing column' else
                        'as balancing cis_ice asks' if reason.startswith('balancing') else
                        'so that every compared map has one balancing') + '; they balance cis contacts only.')
    elif chosen['usable'] and chosen['scope'] == 'cis-only' and failed:
        notes.append(f'{tried}. The weights come from a per-chromosome (cis-only) ICE retry, as cooler balance '
                     '--cis-only; they balance cis contacts only.')
    return chosen['usable'], facts, notes


def prepare_weights(clr, weight, chroms, work, nproc=1, *, scope=None, fit=False):
    """(clr, weight read, nonconverged chromosomes, recovery facts or None, notes): the map's weights checked and, when
    they cannot be read, recovered on a copy of this exact cooler layer in `work` (fit_weights' retry plan). Used by
    map_weights alone, which hicrun runs before every measure that reads an ICE weight, so every measure reads the
    same recovered weights.

    Stored weights with a positive finite value in `chroms` and every convergence flag true are used as they are.
    `scope='cis-only'` rebalances per chromosome whatever the stored weights are (used to give every compared map one
    balancing); `scope='genome-wide'` rebalances genome-wide a weight fitted per chromosome (a reading of balanced trans
    contacts, or balancing genome_ice). A map with no such column is fitted per chromosome under the stored scope (the
    cis readings that read it need no more; the cheaper fit) and genome-wide under genome-wide. `fit` (balancing
    cis_ice or genome_ice asked) fits ICE in that scope whatever the stored weights are, the stored ones already in that
    scope included (with the recorded filter settings, starting from them when they share the scope)."""
    import cooler

    attrs = weight_attrs(clr, weight)
    applied = weight
    available = weight in clr.bins().columns
    values = clr.bins()[:][['chrom', weight]].loc[lambda b: b.chrom.isin(chroms), weight].to_numpy(float) \
        if available else np.array([])
    valid = bool(np.any(np.isfinite(values) & (values > 0)))
    bad = [chrom for chrom in nonconverged_chroms(clr, attrs) if chrom in chroms]
    facts, notes = None, []
    original_bad = bad
    was_cis = bool(attrs.get('cis_only'))
    force_cis = (scope == 'cis-only' and (fit or not was_cis)) or (scope in (None, 'stored') and not available)
    force_genome = scope == 'genome-wide' and (fit or was_cis)
    if force_genome:
        attrs = {k: v for k, v in attrs.items() if k != 'cis_only'}
    if chroms and (not valid or bad or force_cis or force_genome):
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        copy = Path(tempfile.mkdtemp(prefix='ice-', dir=work)) / 'rebalanced.cool'
        cooler.fileops.cp(clr.uri, str(copy), overwrite=True)
        # Cooler treats these Juicer column names as divisive. ICE weights are multiplicative.
        store_name = 'hicrun_rebalanced_weight' if weight in ('KR', 'VC', 'SQRT_VC', 'VC_SQRT') else weight
        reason = ('missing column' if not available else
                  'no positive finite weight in the selected chromosomes' if not valid else
                  'stored ICE did not converge' if bad else
                  f'balancing {"cis_ice" if force_cis else "genome_ice"} asked' if fit else
                  'genome-wide weights asked; the stored ones were fitted per chromosome' if force_genome else
                  'every compared map read with cis-only weights')
        start = _stored_start(clr, weight, attrs) if available and valid and not (force_genome and was_cis) else None
        usable, facts, fit_notes = fit_weights(copy, store_name, chroms, nproc, attrs=attrs, reason=reason,
                                               force_cis=force_cis, start=start)
        facts.update(path=str(copy), used=usable or not valid, stored_nonconverged_chromosomes=original_bad)
        if facts['used']:
            clr = cooler.Cooler(str(copy))
            applied = store_name
            notes.append(f'Rebalanced {weight!r} in the work folder ({reason}) using recorded ICE settings '
                         'and cooler defaults for fields without settings.')
            notes += fit_notes
        else:
            notes.append(f'Rebalanced {weight!r} in the work folder ({reason}). The retry produced no usable weights. '
                         'Readings use the finite stored weights.')
        if facts['used'] and not usable:
            notes.append('The rebalance produced no positive finite weights in the selected chromosomes. '
                         'Balanced readings are missing.')
    bad = [chrom for chrom in nonconverged_chroms(clr, weight_attrs(clr, applied)) if chrom in chroms]
    if bad:
        notes.append(f'ICE convergence failed ({"per chromosome" if weight_attrs(clr, applied).get("cis_only") else "genome-wide"}) '
                     'for ' + ', '.join(bad) + '.')
    repaired = [chrom for chrom in original_bad if chrom not in bad]
    if repaired:
        notes.append('The stored ICE flags were false and the retry converged for ' + ', '.join(repaired) + '.')
    return clr, applied, bad, facts, notes


def read_weights(clr, weight, chroms, scope=None):
    """(nonconverged chromosomes, notes): the ICE weight a measure reads, as map_weights left it. hicrun runs map_weights
    before every measure that reads an ICE weight and hands the measure the recovered copy, so a measure never
    rebalances. A missing column, or cis-only (`scope` 'cis-only' or balancing 'cis_ice') on weights fitted genome-wide,
    is refused with the step that gives them; no positive finite weight in `chroms` leaves the balanced readings empty,
    with a note."""
    attrs = weight_attrs(clr, weight)
    if weight not in clr.bins().columns:
        raise ValueError(f'the map has no {weight!r} column: map_weights balances it (hicrun runs map_weights before '
                         'this measure), or give weight=NONE to read the stored values')
    if scope in ('cis-only', 'cis_ice') and not attrs.get('cis_only'):
        asked = 'balancing=cis_ice' if scope == 'cis_ice' else 'balance_scope=cis-only'
        raise ValueError(f'{asked} reads per-chromosome weights, but {weight!r} was fitted genome-wide: '
                         f'map_weights scope=cis-only gives them (hicrun runs it for {asked})')
    notes = []
    values = clr.bins()[:][['chrom', weight]]
    within = values.loc[values.chrom.isin(chroms), weight].to_numpy(float)
    if chroms and not np.any(np.isfinite(within) & (within > 0)):
        notes.append(f'{weight!r} has no positive finite weight in the selected chromosomes: balanced readings are '
                     'missing.')
    bad = [chrom for chrom in nonconverged_chroms(clr, attrs) if chrom in chroms]
    if bad:
        notes.append(f'ICE convergence failed ({"per chromosome" if attrs.get("cis_only") else "genome-wide"}) for '
                     + ', '.join(bad) + '.')
    return bad, notes


def excluding_nonconverged(table, bad, summarize):
    """{<key>_excluding_nonconverged: value}: the summary again without the chromosomes whose ICE did not converge
    (`bad`), beside the summary over every chromosome; {} when every one converged. The table's `ice_nonconverged`
    column marks the same rows."""
    if not len(bad):
        return {}
    return {f'{k}_excluding_nonconverged': v for k, v in summarize(table[~table.chrom.isin(bad)]).items()}


def _pool_initial_weights(inputs, weight, settings):
    """Cooler x0 from converged member weights in the same scope, on the unrescaled ICE scale."""
    if weight in ('KR', 'VC', 'SQRT_VC', 'VC_SQRT'):
        return None, []
    log_sum = np.zeros(inputs[0][1].info['nbins'], dtype=float)
    n = np.zeros(len(log_sum), dtype=int)
    used = []
    for member, clr, attrs in inputs:
        if attrs.get('converged') is None or 'scale' not in attrs:
            continue
        if any(bool(attrs.get(key)) != bool(settings.get(key)) for key in ('cis_only', 'trans_only')):
            continue
        bins = clr.bins()[:][['chrom', weight]]
        scale = np.asarray(attrs['scale'], dtype=float)
        if scale.shape == (len(clr.chromnames),):
            scale = scale[bins.chrom.cat.codes.to_numpy()]
        elif scale.ndim != 0:
            continue
        values = bins[weight].to_numpy(float)
        if attrs.get('rescale_marginals', True):
            values = values * np.sqrt(scale)
        valid = np.isfinite(values) & (values > 0) & ~bins.chrom.isin(nonconverged_chroms(clr, attrs))
        if valid.any():
            log_sum[valid] += np.log(values[valid])
            n[valid] += 1
            used.append(member['label'])
    if not used:
        return None, []
    return np.exp(np.divide(log_sum, n, out=np.zeros_like(log_sum), where=n > 0)), used


MERGE_BLOCK_PIXELS = 10_000_000   # input pixels per merge block (about 0.4 GB of working memory per worker)
# gzip level 1: 77 s against 113 s at level 6 for 12 maps at 100 kb (8 processes), the file 12% larger
MERGE_H5OPTS = {'compression': 'gzip', 'compression_opts': 1, 'shuffle': True}


def _merge_rows(task):
    """(bin1, bin2, count) of rows [lo, hi): every member's pixels of these rows summed per bin pair."""
    import h5py

    uris, lo, hi, nbins, cis_end = task
    bin1, bin2, count = [], [], []
    for uri in uris:
        path, _, group = uri.partition('::')
        with h5py.File(path, 'r') as handle:
            grp = handle[group or '/']
            offsets = grp['indexes/bin1_offset']
            start, stop = int(offsets[lo]), int(offsets[hi])
            if stop > start:
                b1, b2, c = (grp[f'pixels/{k}'][start:stop] for k in ('bin1_id', 'bin2_id', 'count'))
                if cis_end is not None:
                    # cis pixels only: bin2 on bin1's chromosome (upper triangle, so bin1 <= bin2 < its chromosome end)
                    keep = b2 < cis_end[b1]
                    b1, b2, c = b1[keep], b2[keep], c[keep]
                bin1.append(b1)
                bin2.append(b2)
                count.append(c)
    if not bin1:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, 0
    key = np.concatenate(bin1).astype(np.int64) * nbins + np.concatenate(bin2).astype(np.int64)
    values = np.concatenate(count).astype(np.int64)
    read = int(values.sum())
    order = np.argsort(key, kind='stable')   # each member's rows are already sorted: a merge of sorted runs
    key = key[order]
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    sums = np.add.reduceat(values[order], first) if len(first) else values[:0]
    key = key[first]
    return key // nbins, key % nbins, sums, read


def _merge_blocks(uris, nbins):
    """Row ranges holding about MERGE_BLOCK_PIXELS input pixels each (a row is never split)."""
    import h5py

    per_row = np.zeros(nbins, dtype=np.int64)
    for uri in uris:
        path, _, group = uri.partition('::')
        with h5py.File(path, 'r') as handle:
            per_row += np.diff(handle[group or '/']['indexes/bin1_offset'][:])
    total = np.cumsum(per_row)
    edges = [0]
    while edges[-1] < nbins:
        lo = edges[-1]
        before = int(total[lo - 1]) if lo else 0
        hi = int(np.searchsorted(total, before + MERGE_BLOCK_PIXELS, side='right'))
        edges.append(min(nbins, max(hi, lo + 1)))
    return list(zip(edges[:-1], edges[1:])), int(total[-1]) if nbins else 0


def _cis_ends(clr):
    """For every bin, the first bin id after its chromosome (cis pixels of row i have bin2 < this)."""
    offsets = clr.open('r')['indexes/chrom_offset'][:].astype(np.int64)
    return np.repeat(offsets[1:], np.diff(offsets))


def _merge_parallel(inputs, out_path, nproc, cis_only=False):
    """Sum the members' integer pixels over one bin table: blocks of rows are summed in `nproc` spawned workers and
    written in row order, so the pixels are those of `hictk merge --count-type int` (int32 counts) at any nproc.
    cis_only: only the cis pixels are summed and written (the pool of a cis-only balancing: its fit and every reading
    of it use cis pixels only)."""
    import cooler

    uris = [clr.filename if clr.root == '/' else clr.uri for _, clr in inputs]
    first = inputs[0][1]
    nbins = int(first.info['nbins'])
    bins = first.bins()[:][['chrom', 'start', 'end']]
    blocks, n_input = _merge_blocks(uris, nbins)
    cis_end = _cis_ends(first) if cis_only else None
    tasks = [(uris, lo, hi, nbins, cis_end) for lo, hi in blocks]
    print(f'Merging {n_input:,} input pixels in {len(tasks)} row blocks over {nproc} processes'
          + (' (cis pixels only)' if cis_only else '') + '.', flush=True)
    limit = np.iinfo(np.int32).max
    state = {'done': 0, 'last': time.time(), 'read': 0}

    def frames(results):
        for bin1, bin2, sums, read in results:
            state['read'] += read
            if len(sums) and int(sums.max()) > limit:
                raise OverflowError('a pooled pixel count exceeds int32')
            state['done'] += 1
            if time.time() - state['last'] > 30:
                print(f'Merged {state["done"]} of {len(tasks)} row blocks.', flush=True)
                state['last'] = time.time()
            yield pd.DataFrame({'bin1_id': bin1, 'bin2_id': bin2, 'count': sums.astype(np.int32)})

    def ordered(pool):
        # at most 2 x nproc blocks in flight, so finished blocks do not pile up in memory ahead of the writer
        pending = []
        for task in tasks:
            pending.append(pool.apply_async(_merge_rows, (task,)))
            if len(pending) > 2 * nproc:
                yield pending.pop(0).get()
        for item in pending:
            yield item.get()

    kwargs = dict(ordered=True, symmetric_upper=True, dtypes={'count': np.int32},
                  h5opts=dict(MERGE_H5OPTS))
    if nproc > 1:
        import multiprocess
        with multiprocess.get_context('spawn').Pool(int(nproc)) as pool:
            cooler.create_cooler(str(out_path), bins, frames(ordered(pool)), **kwargs)
    else:
        cooler.create_cooler(str(out_path), bins, frames(map(_merge_rows, tasks)), **kwargs)
    return state['read']


def _stored_total(clr):
    """A member's total stored count: its info 'sum', or the count column summed where the file records none (coolers
    written by hic2cool have no 'sum')."""
    if clr.info.get('sum') is not None:
        return clr.info['sum']
    n = int(clr.info['nnz'])
    return sum(clr.pixels()[lo:min(n, lo + 50_000_000)]['count'].sum() for lo in range(0, n, 50_000_000))


def _merge_pool(inputs, out_path, fast_merge, nproc=1, cis_only=False):
    """Sum the members' raw pixels (one bin table). Integer symmetric coolers: a row-block merge over `nproc` processes
    (nproc > 1) or hictk's streaming merger (nproc 1), checked against the members' bin count and total contacts; cooler
    otherwise and as the fallback."""
    import cooler
    from pandas.api.types import is_float_dtype, is_integer_dtype

    uris = [clr.filename if clr.root == '/' else clr.uri for _, clr in inputs]
    dtypes = [clr.pixels()[:0]['count'].dtype for _, clr in inputs]
    nbins = inputs[0][1].info['nbins']
    expected = sum(_stored_total(clr) for _, clr in inputs)
    integer = all(is_integer_dtype(dtype) and dtype.itemsize <= 4 and clr.binsize and clr.storage_mode == 'symmetric-upper'
                  for (_, clr), dtype in zip(inputs, dtypes))
    if fast_merge and integer and int(nproc) > 1 and cis_only:
        with tempfile.TemporaryDirectory(prefix='merge-', dir=Path(out_path).parent) as stage:
            candidate = Path(stage) / 'merged.cool'
            try:
                read = _merge_parallel(inputs, candidate, int(nproc), cis_only=True)
                merged = cooler.Cooler(str(candidate))
                # every row of every member is in one block, so `read` is the members' cis contacts
                if merged.info['nbins'] == nbins and merged.info['sum'] == read:
                    candidate.replace(out_path)
                    return 'row blocks, cis pixels only'
                print('The cis row-block merge did not reproduce the members\' bins and cis contacts.', flush=True)
            except (OSError, KeyError, ValueError, OverflowError) as exc:
                print(f'The cis row-block merge failed: {exc}', flush=True)

    def checked(path):
        merged = cooler.Cooler(str(path))
        return merged.info['nbins'] == nbins and merged.info['sum'] == expected

    if fast_merge and integer and int(nproc) > 1:
        with tempfile.TemporaryDirectory(prefix='merge-', dir=Path(out_path).parent) as stage:
            candidate = Path(stage) / 'merged.cool'
            try:
                _merge_parallel(inputs, candidate, int(nproc))
                if checked(candidate):
                    candidate.replace(out_path)
                    return 'row blocks'
                print('The row-block merge did not reproduce the members\' bins and total contacts.', flush=True)
            except (OSError, KeyError, ValueError, OverflowError) as exc:
                print(f'The row-block merge failed: {exc}', flush=True)
    if fast_merge and integer and Path(HICTK).is_file():
        with tempfile.TemporaryDirectory(prefix='merge-', dir=Path(out_path).parent) as stage:
            candidate = Path(stage) / 'merged.cool'
            command = [HICTK, 'merge', '--count-type', 'int', '-o', str(candidate), *uris]
            try:
                completed = subprocess.run(command, check=False)
                if completed.returncode == 0 and checked(candidate):
                    candidate.replace(out_path)
                    return 'hictk'
            except (OSError, KeyError, ValueError) as exc:
                print(f'hictk merge could not produce a readable cooler: {exc}', flush=True)
        print('Retrying the merge with cooler.', flush=True)

    dtype = 'float64' if any(is_float_dtype(dtype) for dtype in dtypes) else 'int64'
    cooler.merge_coolers(str(out_path), uris, mergebuf=int(2e7), dtypes={'count': dtype})
    return 'cooler'


COPY_ROWS = 50_000_000   # rows per slice when copying a pixel column into the plain ICE copy


def _plain_copy(clr, path):
    """An uncompressed copy of `clr`'s chroms, bins (chrom, start, end), pixels and indexes at `path`: the same pixels in
    the same order, so cooler balance gives the same weights bit for bit, without decompressing every pixel on every
    pass (GM12878 100 kb genome-wide ICE: 432 s on the gzip cooler, 158 s on the copy plus 28 s to write it)."""
    import h5py

    with clr.open('r') as source, h5py.File(path, 'w') as target:
        for key, value in source.attrs.items():
            target.attrs[key] = value
        for group in ('chroms', 'bins', 'pixels', 'indexes'):
            out = target.create_group(group)
            for name, data in source[group].items():
                if group == 'bins' and name not in ('chrom', 'start', 'end'):
                    continue
                copy = out.create_dataset(name, shape=data.shape, dtype=data.dtype)
                for key, value in data.attrs.items():
                    copy.attrs[key] = value
                for lo in range(0, data.shape[0], COPY_ROWS):
                    copy[lo:lo + COPY_ROWS] = data[lo:lo + COPY_ROWS]
    return path


def _cis_copy(clr, path):
    """An uncompressed copy of `clr` with the same bins and only its cis pixels (cooler's cis-only ICE would read every
    trans pixel of a chromosome's rows on every pass and then mask it)."""
    import cooler

    slices = clr.pixels()
    bins = clr.bins()[:][['chrom', 'start', 'end']]
    codes = bins.chrom.cat.codes.to_numpy()

    def cis_pixels():
        for offset in range(0, clr.info['nnz'], 10_000_000):
            pixels = slices[offset:offset + 10_000_000]
            yield pixels[codes[pixels.bin1_id] == codes[pixels.bin2_id]]

    cooler.create_cooler(str(path), bins, cis_pixels(), dtypes={'count': slices[:0]['count'].dtype}, ordered=True,
                         h5opts={})
    return path


def balance_copy(clr, nproc, store_name='weight', x0=None, **settings):
    """cooler balance (balance_with, store=True) fitted on an uncompressed working copy of `clr` beside it, and the
    weight column copied into `clr` as `store_name`. A cis-only fit of a symmetric map reads a copy holding only the
    cis pixels. Returns cooler's stats."""
    import cooler

    cis = bool(settings.get('cis_only')) and clr.storage_mode == 'symmetric-upper'
    with tempfile.TemporaryDirectory(prefix='ice-', dir=Path(clr.filename).parent) as stage:
        timer = Timer()
        path = Path(stage) / 'ice.cool'
        (_cis_copy if cis else _plain_copy)(clr, path)
        work = cooler.Cooler(str(path))
        print(f'ICE reads an uncompressed copy with {work.info["nnz"]:,} '
              + (f'cis pixels of {clr.info["nnz"]:,}' if cis else 'pixels') + f' (written in {timer.seconds()} s).',
              flush=True)
        options = dict(settings)
        if cis and nproc > 1 and 'chunksize' not in options:
            # Give a typical chromosome several chunks so its fit uses more than one worker.
            options['chunksize'] = max(1, 1 + work.info['nnz'] // (len(clr.chromnames) * nproc))
        _, stats = balance_with(work, nproc, store=True, store_name=store_name, x0=x0, **options)
        with work.open('r') as source, clr.open('r+') as dest:
            if store_name in dest['bins']:
                del dest['bins'][store_name]
            source['bins'].copy(store_name, dest['bins'])
    return stats


def pool_maps(members, out_path, weight='weight', max_iters=2000, nproc=1, *, initialize_from_members=False, chroms=None,
              equal_groups=False, draw_to=None, balance=True):
    """(cooler URI, facts, notes): the members' raw counts summed (cooler.merge_coolers, one bin table) and balanced again
    into `weight` with the balancing parameters stored on the first member's `weight` column (mad_max, min_nnz, ignore_diags,
    cis_only, tol ...), so the pool is balanced the way its members were. One member: its own map and weights.
    nproc > 1 sends the balancing passes to a process pool (cooler.balance_cooler map=); the chunk sums are reduced in
    the same order, so the weights do not depend on nproc. Used by compartment_baseline, reference_boundaries and
    loop_calls pool full_depth / equal_depth.
    Members whose bin tables differ only in chromosomes (one lacks chrM, another has extra contigs) are pooled over the
    chromosomes all of them have at the same length and bin size, limited to `chroms` (a select_chroms spec) when
    given; the notes name the chromosomes left out.
    equal_groups: when the members belong to two or more groups (their `group`), each group's maps are binomially
    thinned (_equal_groups) so every group holds the cis contacts of the group with the fewest: summed raw counts lean
    to the deeper group. draw_to: every member thinned so the members together hold that many cis contacts (in
    expectation; loop_calls pool equal_depth: the shallowest condition's), none when they hold no more. The balancing
    settings are read on the members as given; facts equal_groups. balance=False: the raw counts summed, no ICE (loop_calls
    caller hiccups only: Juicer pre reads the raw counts and HiCCUPS its own SCALE, so the weights would go unread)."""
    import cooler
    import shutil
    notes = []
    if len(members) == 1 and draw_to is None:
        return members[0]['path'], {'pooled': False, 'members': [members[0]['label']],
                                    'note': 'one member: its own map and weights'}, notes
    settings, thinned, stages = None, None, []
    try:
        inputs = [(m, cooler.Cooler(m['path'])) for m in members]
        inputs, stage = _shared_chromosomes(inputs, chroms, out_path, notes)
        stages.append(stage)
        if draw_to is not None or (equal_groups and len({m.get('group') for m in members}) > 1):
            stages.append(Path(tempfile.mkdtemp(prefix='equal-', dir=Path(out_path).parent)))
            settings = {m['label']: weight_attrs(clr, weight) for m, clr in inputs}
            if draw_to is not None:
                inputs = [(dict(m, group='members'), clr) for m, clr in inputs]
            inputs, thinned = _equal_groups(inputs, chroms, stages[-1], draw_to, nproc)
        uri, facts, notes = _pool(members, inputs, out_path, weight, max_iters, nproc, initialize_from_members, notes,
                                  settings, balance)
        if thinned:
            facts['equal_groups'] = thinned
        return uri, facts, notes
    finally:
        for stage in stages:
            if stage:
                shutil.rmtree(stage, ignore_errors=True)


EQUAL_SEED = 0


def _draw_member(task):
    """(uri, target, seed, path): one member drawn whole (_maps.draw_genome), in a worker of _equal_groups."""
    import cooler
    from _maps import draw_genome
    uri, target, seed, path = task
    draw_genome(cooler.Cooler(uri), target, seed, path)


def _equal_groups(inputs, chroms, stage, low=None, nproc=1):
    """(inputs, facts): every map of a group with more cis contacts on the chosen shared chromosomes than `low` (default:
    the fewest of any group) binomially thinned by low / its group's cis contacts (_maps.draw_genome: cooltools sample, exact=False, the whole
    map; seed EQUAL_SEED + the member's index), so each group holds the same cis contacts in expectation. Thinning keeps
    integer counts, which the row-block merge and its total check need (counts scaled by a factor would not). facts:
    each group's cis contacts and share before thinning and its thinning ratio, each member's contacts after. The
    members are drawn side by side on `nproc` spawned workers, each with its own seed: the maps of a serial draw."""
    import cooler
    cis = {}
    for m, clr in inputs:
        fetch = clr.matrix(balance=False, as_pixels=True, join=False).fetch
        cis[m['label']] = sum(int(fetch(c)['count'].sum()) for c in select_chroms(clr, chroms))
    groups = {}
    for m, _ in inputs:
        groups.setdefault(str(m.get('group')), []).append(m['label'])
    total = {g: sum(cis[x] for x in labels) for g, labels in groups.items()}
    low = min(total.values()) if low is None else low
    ratio = {g: min(1.0, low / v) if v else 1.0 for g, v in total.items()}
    out, after = [], {}
    tasks = [(clr.uri, ratio[str(m.get('group'))] * int(clr.info['sum']), EQUAL_SEED + i, str(Path(stage) / f'{i}.cool'))
             for i, (m, clr) in enumerate(inputs) if ratio[str(m.get('group'))] < 1]
    workers = max(1, min(int(nproc), len(tasks)))
    if workers > 1:
        import multiprocess
        with multiprocess.get_context('spawn').Pool(workers) as pool:
            pool.map(_draw_member, tasks, chunksize=1)
    else:
        for task in tasks:
            _draw_member(task)
    for i, (m, clr) in enumerate(inputs):
        r = ratio[str(m.get('group'))]
        if r < 1:
            path = Path(stage) / f'{i}.cool'
            m, clr = dict(m, path=str(path)), cooler.Cooler(str(path))
            fetch = clr.matrix(balance=False, as_pixels=True, join=False).fetch
            after[m['label']] = sum(int(fetch(c)['count'].sum()) for c in select_chroms(clr, chroms))
        else:
            after[m['label']] = cis[m['label']]
        out.append((m, clr))
    every = sum(total.values())
    return out, {'groups': {g: {'cis_contacts': total[g], 'share': total[g] / every if every else None,
                                'thinning': ratio[g]} for g in groups},
                 'cis_contacts_after': after, 'seed': EQUAL_SEED}


def _shared_chromosomes(inputs, chroms, out_path, notes):
    """(inputs, staging folder or None): the members as given when they have one bin table; otherwise copies of them
    restricted to the chromosomes every member has at the same length, in the first member's order (and to `chroms`).
    The members come from inputs.maps, which read_job has read under the first map's chromosome names."""
    first = inputs[0][1]
    for m, other in inputs[1:]:
        if other.binsize != first.binsize:
            raise ValueError(f'{m["label"]} has bins of {other.binsize} bp and {inputs[0][0]["label"]} of '
                             f'{first.binsize} bp; the members of a pooled map need one bin size')
    if all(list(c.chromnames) == list(first.chromnames) and c.chromsizes.equals(first.chromsizes) for _, c in inputs[1:]):
        return inputs, None
    sizes = [c.chromsizes for _, c in inputs]
    shared = [n for n in first.chromnames if all(n in s.index and int(s[n]) == int(sizes[0][n]) for s in sizes[1:])]
    wanted = select_chroms(first, chroms) if chroms not in (None, 'all') else list(first.chromnames)
    missing = [n for n in wanted if n not in shared]
    if chroms not in (None, 'all') and missing:
        raise ValueError('the members of a pooled map do not all have ' + ', '.join(missing) + ' at the same length; '
                         'choose chromosomes every member has (chroms=...)')
    kept = [n for n in wanted if n in shared]
    if not kept:
        raise ValueError('the members of a pooled map share no chromosome at the same length')
    for m, c in inputs:
        if [n for n in c.chromnames if n in kept] != kept:
            raise ValueError(f'{m["label"]} lists the shared chromosomes in another order than {inputs[0][0]["label"]}')
    differ = sorted({n for _, c in inputs for n in c.chromnames} - set(shared))
    shown = ', '.join(differ[:12]) + (f' and {len(differ) - 12} more' if len(differ) > 12 else '')
    said = []
    if differ:
        said.append(f'The members have different chromosome lists ({shown} not in every member at the same length); '
                    f'the pooled map holds only the {len(kept)} ' + ('chosen ' if chroms not in (None, 'all') else '')
                    + ('chromosome' if len(kept) == 1 else 'chromosomes')
                    + ('' if chroms not in (None, 'all') else ' every member has') + '.')
    notes += said
    print(*said, sep='\n', flush=True)
    stage = Path(tempfile.mkdtemp(prefix='pool-', dir=Path(out_path).parent))
    import cooler
    subset = [(m, cooler.Cooler(str(_chrom_subset(c, kept, stage / f'{i}.cool')))) for i, (m, c) in enumerate(inputs)]
    return subset, stage


def _chrom_subset(clr, kept, path):
    """A copy of `clr` with only the chromosomes `kept` (the map's own order): bins with every column and its attrs
    (per-chromosome attrs such as converged and scale cut to the kept chromosomes), and the pixels among them."""
    import cooler
    import h5py
    names = list(clr.chromnames)
    index = [names.index(n) for n in kept]
    bins = clr.bins()[:]
    keep_bin = bins.chrom.isin(kept).to_numpy()
    new_id = np.full(len(bins), -1, dtype=np.int64)
    new_id[keep_bin] = np.arange(int(keep_bin.sum()))
    offsets = clr.open('r')['indexes/bin1_offset'][:]
    chrom_offsets = clr.open('r')['indexes/chrom_offset'][:]

    def pixels():
        with clr.open('r') as f:
            for i in index:
                lo, hi = int(offsets[chrom_offsets[i]]), int(offsets[chrom_offsets[i + 1]])
                for a in range(lo, hi, COPY_ROWS):
                    b = min(hi, a + COPY_ROWS)
                    b1 = new_id[f['pixels/bin1_id'][a:b]]
                    b2 = new_id[f['pixels/bin2_id'][a:b]]
                    ok = b2 >= 0
                    yield pd.DataFrame({'bin1_id': b1[ok], 'bin2_id': b2[ok], 'count': f['pixels/count'][a:b][ok]})

    table = bins.loc[keep_bin].reset_index(drop=True)
    table['chrom'] = pd.Categorical(table.chrom.astype(str), categories=kept, ordered=True)
    cooler.create_cooler(str(path), table, pixels(), ordered=True, symmetric_upper=clr.storage_mode == 'symmetric-upper',
                         dtypes={'count': clr.pixels()[:1]['count'].dtype}, h5opts={}, assembly=clr.info.get('genome-assembly'))
    with clr.open('r') as source, h5py.File(path, 'r+') as dest:
        for col in source['bins']:
            if col in dest['bins'] and col not in ('chrom', 'start', 'end'):
                for key, value in source['bins'][col].attrs.items():
                    per_chrom = isinstance(value, np.ndarray) and value.shape == (len(names),)
                    dest['bins'][col].attrs[key] = value[index] if per_chrom else value
    return path


def _pool(members, inputs, out_path, weight, max_iters, nproc, initialize_from_members, notes, settings=None,
          balance=True):
    """`settings` ({label: weight attrs}): the balancing of thinned members, read on the maps as given (a thinned copy
    has no weights, so no member weights start the fit)."""
    import cooler
    members_with_weights = [(m, clr, settings[m['label']] if settings else weight_attrs(clr, weight))
                            for m, clr in inputs]
    attrs = members_with_weights[0][2]
    kw = {k: attrs[k] for k in BALANCE_KEYS if k in attrs and attrs[k] is not None}
    if not attrs:
        notes.append(f'{members[0]["label"]} has no stored balancing parameters on {weight!r}; the pooled map is '
                     'balanced with cooler defaults')
    cis_only, scope_note = _pool_scope({m['label']: bool(a.get('cis_only')) for m, _, a in members_with_weights})
    if cis_only is not None:
        kw['cis_only'] = cis_only
        kw.pop('trans_only', None)
        notes.append(scope_note)
    merge_timer = Timer()
    print(f'Merging raw pixels from {len(members)} maps', flush=True)
    merge_tool = _merge_pool(inputs, out_path, fast_merge=initialize_from_members, nproc=nproc,
                             cis_only=bool(kw.get('cis_only')))
    merge_seconds = merge_timer.seconds()
    if 'cis pixels only' in merge_tool:
        notes.append('The pool is balanced per chromosome (cis-only), so only its cis pixels were summed and stored '
                     '(the fit and every reading of the pooled map use cis pixels only).')
    clr = cooler.Cooler(str(out_path))
    if not balance:
        notes.append('The pooled map is not balanced: its raw counts are read (the caller normalizes them itself).')
        return str(out_path), {'pooled': True, 'members': [m['label'] for m in members], 'balanced': False,
                               'merge_tool': merge_tool, 'merge_seconds': merge_seconds,
                               'pooled_pixels': 'cis only' if 'cis pixels only' in merge_tool else 'all'}, notes
    kw['max_iters'] = int(max_iters)
    start, used = (_pool_initial_weights(members_with_weights, weight, kw) if initialize_from_members and not settings
                   else (None, []))
    if used:
        notes.append('Pooled ICE initialized from converged member weights in the same scope: ' + ', '.join(used) + '.')
    scope = 'cis-only' if kw.get('cis_only') else 'trans-only' if kw.get('trans_only') else 'genome-wide'
    print(f'Merged with {merge_tool} in {merge_seconds} s. Running {scope} ICE for up to {max_iters} iterations per fit'
          + (' from member weights' if used else '') + '.', flush=True)
    from _split import in_memory_fits
    balance_timer = Timer()
    compact_cis = bool(kw.get('cis_only') and clr.storage_mode == 'symmetric-upper')
    with in_memory_fits(nproc):
        stats = balance_copy(clr, nproc, 'weight', x0=start, **kw)
    balance_seconds = balance_timer.seconds()
    print(f'Pooled ICE finished in {balance_seconds} s', flush=True)
    converged = bool(np.all(stats['converged']))   # one flag per chromosome when cis_only
    if not converged:
        bad = nonconverged_chroms(clr, stats)
        notes.append(f'The pooled map did not converge in {max_iters} balancing iterations on ' + ', '.join(bad) + '.')
    return str(out_path), {'pooled': True, 'members': [m['label'] for m in members],
                           'balance_params': {k: v for k, v in kw.items() if k != 'max_iters'},
                           'converged': converged, 'nonconverged_chromosomes': nonconverged_chroms(clr, stats),
                           'max_iters': int(max_iters), 'balance_processes': int(nproc), 'initial_weight_members': used,
                           'merge_tool': merge_tool, 'merge_seconds': merge_seconds, 'balance_seconds': balance_seconds,
                           'balance_pixels': 'cis only' if compact_cis else 'all',
                           'pooled_pixels': 'cis only' if 'cis pixels only' in merge_tool else 'all'}, notes


def balance_with(clr, nproc, **kwargs):
    """cooler.balance_cooler over `nproc` worker processes started by spawn (a fresh interpreter each). A fork of a
    recipe process that already holds BLAS threads, an HDF5 handle or hictkpy can deadlock in the child. The chunk sums are reduced in order, so the weights
    are the same for any nproc. When an in-memory fit (_split._genome_fit / _cis_fit) is active and handles the map in
    process, no unused worker pool is spawned."""
    import cooler
    import cooler.balance as _ice
    in_mem = False
    if int(nproc) > 1:
        from _split import GENOME_FIT_MAX_PIXELS, _cis_fit, _genome_fit
        cis = bool(kwargs.get('cis_only'))
        if cis and _ice._balance_cisonly is _cis_fit:
            in_mem = True
        elif not cis and _ice._balance_genomewide is _genome_fit:
            in_mem = int(clr.info['nnz']) <= GENOME_FIT_MAX_PIXELS
    with _ice_progress():
        if int(nproc) <= 1 or in_mem:
            return cooler.balance_cooler(clr, **kwargs)
        import multiprocess
        with multiprocess.get_context('spawn').Pool(int(nproc)) as pool:
            return cooler.balance_cooler(clr, map=pool.map, **kwargs)


class _ice_progress:
    """Print cooler balance's own log as progress lines in the job log: each chromosome a cis-only fit starts, and the
    variance every ICE_PROGRESS_EVERY iterations (cooler logs it at INFO on every pass). Output only; no result changes."""

    def __enter__(self):
        import logging

        self.logger = logging.getLogger('cooler.balance')
        self.level, self.propagate = self.logger.level, self.logger.propagate
        self.handler = _IceProgressHandler()
        self.logger.addHandler(self.handler)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False    # not also every pass through a root handler some library configured
        return self

    def __exit__(self, *exc):
        self.logger.removeHandler(self.handler)
        self.logger.setLevel(self.level)
        self.logger.propagate = self.propagate
        return False


ICE_PROGRESS_EVERY = 25


class _IceProgressHandler:
    level = 0

    def __init__(self):
        self.region, self.iteration, self.start = 'genome', 0, time.time()

    def handle(self, record):
        message = record.getMessage()
        if message.startswith('variance is'):
            self.iteration += 1
            if self.iteration % ICE_PROGRESS_EVERY == 0:
                print(f'ICE {self.region}: iteration {self.iteration}, {message} '
                      f'({time.time() - self.start:.0f} s)', flush=True)
        else:
            self.region, self.iteration = message, 0
            print(f'ICE {message}: started ({time.time() - self.start:.0f} s)', flush=True)
        return True
