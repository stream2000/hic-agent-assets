"""Which right sets (peak sets) a measure reads: those of the asked condition, else (when every peak set declares a
condition no sample has) all of them, read as annotations that hold for every condition, else nothing (an error for a
split, a plain statement on a card).

Why (Rao mini, 11-16): the split asked for the peaks of the control condition (right_condition = untreated) while the
registered NIPBL and super-enhancer lists declare the condition "external annotation": no right set matched, nothing was
selected, and every loop fell in the no-peak group without a word, whatever the flank was. The boundary side has the same
asked-for condition (the control's peaks) and the same registered lists; its operators keep every right set and name it in
`right_condition`, so what had to be shared is this judgement: the card's filter on the control's peaks (tools/cards.py)
reads it from here, so the loop side, the boundary side and the cards decide it once.

No pandas import at module level: tools/cards.py loads this file too."""

NOTE = ('no peak set declares condition {asked!r}; the peak sets declare {have}, which is no condition of these samples, '
        'so they are read as annotations that hold for every condition')


def as_annotation(have, wanted, sample_conditions):
    """True when none of the peak sets' declared conditions (have) is the asked one (wanted) and none is a condition of
    the samples either: the sets are annotations (an external ChIP list, super-enhancers), read for every condition. False
    when the asked condition is there, when there are no peak sets, or when a set declares a sample condition other than
    the asked one (that is a missing peak set of the control, not an annotation)."""
    have = [str(h) for h in have]
    if not have or str(wanted) in have:
        return False
    return not set(have) & {str(c) for c in sample_conditions}


def read_conditions(have, wanted, sample_conditions):
    """The declared right_condition values a reading of the asked condition uses: the asked one when a set declares it,
    every declared value when the sets are annotations, else the asked one (no set has it: nothing is read)."""
    have = list(dict.fromkeys(str(h) for h in have))
    return have if as_annotation(have, wanted, sample_conditions) else [str(wanted)]


def choose(flags, wanted, sample_conditions):
    """(flags of the sets read, the condition(s) read as a text, a note: '' when the asked condition matched)."""
    have = list(dict.fromkeys(flags.right_condition.fillna('').astype(str))) if len(flags) else []
    asked = str(wanted)
    if asked in have or not have:
        return flags.loc[flags.right_condition.astype(str).eq(asked)], asked, ''
    if as_annotation(have, asked, sample_conditions):
        return flags, '; '.join(have), NOTE.format(asked=asked, have=', '.join(map(repr, have)))
    raise ValueError(f'no peak set has condition {asked!r} (the control the peaks are taken from); the peak sets are of '
                     f'{", ".join(map(repr, have))}: give peaks of that condition, or peak sets that declare no sample condition')
