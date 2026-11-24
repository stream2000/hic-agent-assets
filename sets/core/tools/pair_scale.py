"""The kind of scale a judged measure's pair numbers are in, read from its registry `pair_value`: shared by the build-time
check (render.py: scale_problems) and the cards (cards.py: _scale_line), so both say the same kinds."""
import re


# The scale a judged measure's margin and replicate-pair range are in (registry `pair_value`, the number the pair table
# holds for two samples) against the scale of the numbers its card lists (registry `unit`): a reader who sets a plain
# difference of the listed numbers against a log2 ruler reads a wrong answer (two engine answers on the Nakato 2023 time
# course, 2026-11-16). The card says both scales (tools/cards.py _scale_line); a measure that has a verdict and no
# registered scale cannot be rendered.
PAIR_SCALES = (('log2', re.compile(r'\blog2\b')), ('fraction', re.compile(r'^(fraction|share)\b')),
               ('correlation', re.compile(r'\bcorrelation\b')), ('difference', re.compile(r'\b(difference|distance)\b')))


def pair_scale(measure):
    """The kind of scale (log2 / fraction / correlation / difference) of a measure's pair numbers, read from its
    registry pair_value; None when it registers none or one no kind covers."""
    text = str((measure or {}).get('pair_value') or '')
    return next((kind for kind, pattern in PAIR_SCALES if pattern.search(text)), None)
