"""Which donor pairs TADCompare is run on: each compared sample with its one control sample.

A pair is a compared sample and the one control sample the dataset declares for it (`pairs`: the registry's
paired_control, else a shared biological unit, or the replicate number when the caller asked for it; the same mapping the
library's paired tests read). A condition is paired when every one of its samples has exactly one control among the
selected control samples and no control is shared by two of its samples. Any other condition has no pair: its samples
are listed with the reason, and the per-pair route runs nothing for it (the pooled route still compares its conditions).
Nothing is guessed from sample names, and nothing in the table is a donor name taken from the data's identity."""
import pandas as pd

from ._common import outputs

COLUMNS = ['condition_a', 'sample_a', 'condition_b', 'sample_b', 'pair', 'status', 'reason', 'pair_by']


def controls_of(pairs, sample, reference_samples):
    given = (pairs or {}).get(sample)
    given = [given] if isinstance(given, str) else list(given or [])
    return [c for c in given if c in reference_samples]


def design_rows(reference, pairs, compared, pair_by):
    """reference: {sample: condition} of the control; compared: {sample: condition} of the others, in the order given.
    One row per compared sample: its control and `paired`, or `not_paired` and why."""
    rows = []
    by_condition = {}
    for sample, condition in compared.items():
        by_condition.setdefault(condition, []).append(sample)
    for condition, samples in by_condition.items():
        found = {s: controls_of(pairs, s, reference) for s in samples}
        used = [c for cs in found.values() for c in cs]
        why = {}
        for s, cs in found.items():
            if not cs:
                why[s] = 'no declared control among the selected control samples'
            elif len(cs) > 1:
                why[s] = f"more than one declared control ({', '.join(cs)}): a pair has one control"
            elif used.count(cs[0]) > 1:
                sharing = [t for t, ts in found.items() if cs[0] in ts]
                why[s] = f"control {cs[0]} is shared by {', '.join(sharing)}: a donor pair has its own control"
        # one broken pair breaks the design of the condition: the shares of a condition are over pairs that all stand
        condition_why = '' if not why else 'the condition is not paired: ' + '; '.join(f'{s}: {w}' for s, w in why.items())
        for s in samples:
            ok = not why
            control = found[s][0] if ok else ''
            rows.append({'condition_a': reference.get(control, '') if ok else '', 'sample_a': control, 'condition_b': condition,
                         'sample_b': s, 'pair': f'{s} vs {control}' if ok else '', 'status': 'paired' if ok else 'not_paired',
                         'reason': '' if ok else condition_why, 'pair_by': pair_by})
    return rows


def run(ctx, inputs, params):
    reference = {obj.facts['sample']: obj.facts['condition'] for obj in inputs['reference']}
    compared = {obj.facts['sample']: obj.facts['condition'] for obj in inputs['treatment']
                if obj.facts['condition'] != params['reference_condition']}
    rows = design_rows(reference, params.get('pairs') or {}, compared, params.get('pair_by') or 'registry')
    table = pd.DataFrame(rows, columns=COLUMNS)
    # the control's condition is the reference condition, also for a condition left without a pair
    table['condition_a'] = params['reference_condition']
    # a plain TSV, the one file: the R script of tadcompare_pairs reads it as it is
    path = ctx.staging / 'result/tadcompare/pair_design.tsv'
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, sep='\t', index=False)
    paired = table[table.status == 'paired']
    return outputs({'design': path}, facts={'design': {'reference_condition': params['reference_condition']}},
                   stats={'n_pairs': int(len(paired)), 'n_conditions_paired': int(paired.condition_b.nunique()),
                          'n_conditions_not_paired': int(table[table.status != 'paired'].condition_b.nunique())})
