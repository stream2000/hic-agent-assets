"""Which loop detector a loop set comes from, read from the set's own facts (no parameter can say it wrongly).

- registered_loop_set records `detector` (the registry's files.features.loop.algorithm, e.g. HiCCUPS);
- call_loops records derivation.method cooltools.dots;
- an external set (importing) carries what its declaration says: declare.detector, else its declared source text;
- fixed_loops keeps the detector of its inputs (one name when they agree, else every name joined by ' + ') and writes
  `loop_source` (detector and resolution, source_of), which the sample summaries and cards name.
A retention that pairs two sets (reference positions against a sample's loops) names both, so a card can say when
the two sides come from different detectors (coach 11-15: part of such a retention is the detectors' difference)."""


def detector_of(facts):
    facts = facts or {}
    if facts.get('detector'):
        return str(facts['detector'])
    derivation = facts.get('derivation') or {}
    method = derivation.get('method')
    if method == 'cooltools.dots':
        return 'cooltools dots'
    if derivation.get('external'):
        return 'external set: ' + str(facts.get('source') or 'source not declared')
    if derivation.get('detector'):
        return str(derivation['detector'])
    if isinstance(derivation.get('source'), dict):
        return detector_of({'derivation': derivation['source']})
    return 'unknown'


def resolution_of(facts):
    """The bin sizes (bp) a loop set was called at, from its own facts: the registry's resolution of a registered set
    (a list when the file merges several resolutions, e.g. HiCCUPS 5/10/25 kb), the bin size cooltools dots was run at;
    a set made from another keeps what that one says (derivation.source)."""
    facts = facts or {}
    derivation = facts.get('derivation') or {}
    found = facts.get('resolution') or derivation.get('bin_size')
    if found:
        return [int(x) for x in (found if isinstance(found, (list, tuple)) else [found])]
    return resolution_of({'derivation': derivation['source']}) if isinstance(derivation.get('source'), dict) else []


def source_of(facts):
    """Detector and resolution of a loop set as one text ('cooltools dots, 20 kb', 'HiCCUPS, 5/10/25 kb'): what a count
    of its loops is a count of. Two counts are the same kind of count only when these agree."""
    sizes = resolution_of(facts)
    kb = all(s % 1000 == 0 for s in sizes)
    size = '/'.join(str(s // 1000 if kb else s) for s in sizes) + (' kb' if kb else ' bp') if sizes else ''
    detector = detector_of(facts)
    derivation = (facts or {}).get('derivation') or {}
    if derivation.get('method') == 'juicer_tools hiccups':
        if derivation.get('cpu') is True:
            detector += ' (CPU, experimental, searches within 8 Mb of the diagonal)'
        elif derivation.get('cpu') is False:
            detector += ' (GPU)'
    return ', '.join(x for x in (detector, size) if x)


def joined(names):
    names = list(dict.fromkeys(names))
    return names[0] if len(names) == 1 else ' + '.join(names)
