"""Genomics rules of the core set: the chromosomes and the compartment view an assembly gives, and the choices about
a signal track's reference. A rule here reads plain data the engine hands it (`given`) and imports nothing but the standard
library, so it can move to a genomics set unchanged.

A rule is an entry of RULES: `kind` (default | switch | override | map), `reads` (`params`: the parameters it reads;
`inputs`: engine-built inputs by name; `facts`: what it says it read), `says`, `source`, `split` (how many `:` parts of the
`default_from` string are arguments), `param_args` (the arguments that name a parameter) and `fn(args, given)`.
`given` is {"params": {...}, "inputs": {...}, "called": <names the call sets>, "name": <the parameter>}. A rule returns
{"value", "source"}, or {"defer": <another default_from>}, or {"refuse": {"what", "hint", "got"}}, with optional `why`
(said in the parameter's basis) and `facts` (what it read, for the plan record).

The chromosome-name functions below are the same rule as hicagent.chromnames and operators/_chromnames.py: UCSC and
Ensembl/NCBI spellings of one primary chromosome are one chromosome (chr9 and 9, chrM and MT where the lengths agree);
tests/core/engine/test_chromosome_spelling.py holds the copies to the same answers."""
import math
import re
from itertools import combinations

_PRIMARY = re.compile(r'[A-Za-z0-9]+')


def key(name):
    """The chromosome a name spells without chr (chr9 and 9 -> 9; chrM, M, MT -> M); a contig with an underscore, dot or dash
    after the prefix is its own key."""
    name = str(name)
    bare = name[3:] if name[:3].lower() == 'chr' else name
    if not _PRIMARY.fullmatch(bare):
        return name
    return 'M' if bare.upper() in ('M', 'MT') else bare


def is_primary(name):
    """A primary chromosome name (letters and digits after the optional chr); an unplaced or alternative contig is not."""
    name = str(name)
    return bool(_PRIMARY.fullmatch(name[3:] if name[:3].lower() == 'chr' else name))


def rename(names, target, lengths=None):
    """{name: the spelling of the same chromosome in target} for each of names that target has under another spelling."""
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


def autosomes(args, given):
    """The numbered chromosomes. With the assembly's table: the table's numbered chromosomes, spelled as the matrices spell
    them (chr9 for a 9-spelled table). Without one (Sscrofa11.1, mm39): the numbered chromosomes every registered matrix has,
    as the first matrix spells them; unplaced and alternative contigs are not numbered. A step's job respells them per input."""
    chroms, record = given["inputs"]["matrix_chroms"], given["inputs"]["reference"]
    if record is not None:
        numbered = [c for c in record["chroms"] if key(c).isdigit()]
        return dict(value=spell(numbered, chroms, record.get("chromsizes_lengths")), source="assembly",
                    facts=["reference.table"])
    if numbered := [c for c in chroms if key(c).isdigit()]:
        return dict(value=numbered, source="data", facts=["matrix.chromosomes"])
    assembly, name = given["inputs"]["assembly"], given["name"]
    tables = ", ".join(given["inputs"]["reference_tables"]) or "none"
    return dict(refuse=dict(
        what="no autosomes to default to",
        hint=f"The asset library has no table of {assembly} (its tables: {tables}), and the registered matrices share no "
             f"numbered chromosome ({show(chroms, 12) or 'none listed'}), so {name} has no default. Give {name} with the "
             "matrices' chromosomes to analyse.",
        got=list(chroms)), facts=["matrix.chromosomes"])


def matrix_chroms_except(args, given):
    """dataset.matrix_chroms_except:<chrom,chrom>: the chromosomes the registered matrices cover, as the registry spells them,
    except those named (key: chrY and Y are one); the lab standard of a question whose authors' products cover chrX. Unplaced
    and alternative contigs are left out too: "all chromosomes but chrY and chrM" means the assembly's primary chromosomes
    (its registered chromosome table; without one, the names that are primary by spelling). Without registered chromosome
    sizes the assembly's autosomes."""
    chroms, record = given["inputs"]["matrix_chroms"], given["inputs"]["reference"]
    if not chroms:
        return dict(defer="assembly.autosomes")
    left = {key(c) for c in args[0].split(",") if c}
    primary = {key(c) for c in record["chroms"]} if record else None
    return dict(value=[c for c in chroms if key(c) not in left and (key(c) in primary if primary else is_primary(c))],
                source="data", facts=["matrix.chromosomes"] + (["reference.table"] if record is not None else []))


def view(args, given):
    """The compartment view: arms where the assembly has a registered arm table, else whole chromosomes.
    assembly.view:<recipe parameter>:<value>=<view>,...: a recipe that allows one view only takes it (CustardPy's Juicer PC1
    is per whole chromosome, so compartment_method=custardpy_juicer gives chrom); any other value of the recipe parameter, the
    assembly's preferred view (the engine resolves the recipe parameter first)."""
    if args:
        recipe, mapping = args
        fixed = dict(pair.split("=", 1) for pair in mapping.split(",") if "=" in pair)
        if given["params"].get(recipe) in fixed:
            return dict(value=fixed[given["params"][recipe]], source="query")
    record = given["inputs"]["reference"]
    return dict(value="arms" if (record or {}).get("arms") else "chrom", source="assembly", facts=["reference.table"])


def signal_reference_condition(args, given):
    """The condition every selected signal track declares, when the call gave no signal_reference_condition: the reference of
    a signal-class comparison. Nothing when the tracks declare none or more than one."""
    if given["params"].get("signal_reference_condition") is not None or given["called"]:
        return dict(value=None)
    conditions = given["inputs"]["signal_conditions"]
    # library choice [A769]
    if len(set(conditions)) == 1 and conditions[0]:
        return dict(value=conditions[0], source="data", facts=["object.condition"],
                    why="All selected signal tracks declare this condition.")
    return dict(value=None)


def signal_class_baseline(args, given):
    """reference_class compares each class with the reference condition's tracks; when every selected track is the reference
    condition there is no other track to compare with: the call's own value is refused, a default becomes reference_all (each
    class against the overall signal median)."""
    baseline, reference = given["params"].get("signal_class_baseline"), given["params"].get("signal_reference_condition")
    conditions = given["inputs"]["signal_conditions"]
    if baseline == "reference_class" and reference is not None and conditions and all(c == reference for c in conditions):
        return dict(applies=True, value="reference_all", why="no signal track outside the reference condition",
                    facts=["object.condition"])
    return dict(applies=False)


def _floor(sizes):
    """The lowest two-sided p an exact test over these (n_ref, n_cond) strata can give: 2 / the number of assignments
    (the product over strata of C(n_ref + n_cond, n_ref)); a stratum with an empty side compares nothing and is left out
    (as the stratified test leaves it out); None when no stratum has both sides."""
    used = [(a, b) for a, b in sizes if a and b]
    if not used:
        return None
    return 2 / math.prod(math.comb(a + b, a) for a, b in used)


# What the units are called on the plan and the rows, by the registry field they were read from (the engine's own
# `biological_unit`, or a donor-type field a registry already has).
UNIT_NAMES = {"biological_unit": "biological units", "donor": "donors", "donor_id": "donors", "individual": "individuals",
              "individual_id": "individuals", "patient": "patients", "patient_id": "patients", "animal": "animals",
              "animal_id": "animals", "subject": "subjects", "subject_id": "subjects", "source_samples": "source samples"}
NO_UNIT = "no biological_unit (or donor-type field) registered: each sample is its own unit"


def _units(samples, facts):
    """({sample: unit}, unit name, fields read) of a comparison's samples: a sample without a registered unit is its own."""
    units = {s: facts.get(s, {}).get("unit") or s for s in samples}
    fields = sorted({facts[s]["unit_field"] for s in samples if facts.get(s, {}).get("unit_field")})
    if not fields:
        name = "samples"
    elif len({UNIT_NAMES.get(f, "units") for f in fields}) == 1 and all(facts.get(s, {}).get("unit_field") for s in samples):
        name = UNIT_NAMES.get(fields[0], "units")
    else:
        name = "units"       # some samples register a unit, others are their own
    return units, name, fields


def _pooled(r, c, facts):
    """{pooled map: [its members in the comparison]}: a pooled or merged map is left out of the units when a map it was made
    of is compared beside it (it is not independent of its members)."""
    present = set(r) | set(c)
    out = {}
    for s in (*r, *c):
        members = [m for m in facts.get(s, {}).get("pool_of") or [] if m in present]
        if members:
            out[s] = members
    return out


def _batch(value):
    """A sample's one batch (FIELDS.md batch: one value or a list); None for none or several."""
    if isinstance(value, list):
        value = value[0] if len(value) == 1 else None
    return None if value in (None, "") else str(value)


def _batch_strata(r, c, facts, units):
    """({sample: 'batch=<b>'}, confounded text) of a replicated comparison. A batch that holds units of both conditions is a
    block of the design: the test compares the conditions inside each batch and combines them, as cohort strata are (the
    limma User's Guide 9.4.2 "Blocking": design ~Block+Treatment, "the treatments are compared only within each block";
    diffHic and edgeR take batch as a blocking factor the same way). Batches that each hold one condition only cannot be told
    from the condition: no stratum, and the text says so. One batch, or none registered: nothing. A unit whose samples lie in
    different batches has no batch."""
    of = {}
    for side, samples in (("r", r), ("c", c)):
        for s in samples:
            b = _batch(facts.get(s, {}).get("batch"))
            u = (side, units[s])
            of[u] = b if of.get(u, b) == b else None
    sides = {}
    for (side, _), b in of.items():
        if b is not None:
            sides.setdefault(b, set()).add(side)
    if len(sides) < 2:
        return {}, None
    if not any(len(v) == 2 for v in sides.values()):
        return {}, ("batch and condition cannot be separated: "
                    + "; ".join(f"batch {b} holds only {'the reference' if v == {'r'} else 'the compared condition'}"
                                for b, v in sorted(sides.items())))
    strata = {}
    for side, samples in (("r", r), ("c", c)):
        for s in samples:
            if of.get((side, units[s])) is not None:
                strata[s] = f"batch={of[(side, units[s])]}"
    return strata, None


def design(args, given):
    """The design of each comparison a summary makes (stage 3, DESIGN-IMPL section 3): {comparisons: [{reference, condition,
    design, unit, n_ref, n_cond, strata?, pairs?, floor, ...}], steps?: [{from, to}]}.
    - comparisons: each compared condition against the reference, then every two `between_conditions` (in the order given,
      the first as the reference), as pair_contrast makes them;
    - unit: what the test counts, the independent biological unit (registry `biological_unit` or a donor-type field,
      `unit_field` names the field read; `units` {sample: unit} then maps each sample to its unit, and the operator averages a
      unit's samples before testing). Without one each sample is its own unit, `unit: samples` and `unit_note` says so.
      Aggregating to the experimental unit is the standard remedy for pseudoreplication (Hurlbert 1984; Lazic 2010, 2018;
      Zimmerman et al. 2021). n_ref and n_cond count units; `n_ref_samples` and `n_cond_samples` count samples when they
      differ. A pooled or merged map compared beside the maps it was made of is no unit: `pooled` {map: [members]} names it
      and the operator leaves it out of the test;
    - design: `paired` when every treated sample of a comparison against the reference has exactly one declared control
      (`paired_controls`) and no control serves two of them (`pairs`: [[treated, control]]; n_ref = n_cond = the units the
      pairs belong to, the treated sample's unit; a unit's pairs are averaged); `time_step` when the two conditions are
      consecutive in `condition_order`; else `replicated`. A between comparison is never paired: the declared pairs are the
      control's;
    - strata: {sample: cohort} for the samples of a replicated or time-step comparison that register a `cohort`, when they
      show two or more cohorts (the units test is then stratified; one that has none is left out of the map); a registered
      `batch` that holds units of both conditions is a stratum too (`batch=<b>`, joined to the cohort as `<cohort>|batch=<b>`),
      and batches that each hold one condition give `batch_confounded` (the fact "batch and condition cannot be separated")
      and no stratum (`_batch_strata`);
    - floor: the lowest two-sided p the exact test over units can reach (None with an empty side): 2 / C(n_ref + n_cond,
      n_ref), the product over strata, or 2 / 2**pairs. n <= 2 units on a side is left to the operator, which knows the
      finite values of each row;
    - steps: the consecutive conditions of `condition_order`, {from, to}.
    It reads the registry only through `given["inputs"]["comparison_samples"]` ({groups: {condition: [samples]}, facts:
    {sample: {cohort, batch, paired_control, unit, unit_field, pool_of}}}); the parameters are the bound
    `reference_condition`, `conditions`, `between_conditions`, `condition_order` and `paired_controls`."""
    params, data = given["params"], given["inputs"]["comparison_samples"]
    reference = params.get("reference_condition")
    groups, facts = data["groups"], data["facts"]
    order = [c for c in params.get("condition_order") or []]
    consecutive = set(zip(order, order[1:]))
    paired = params.get("paired_controls") or {}
    pairs = [(reference, c) for c in dict.fromkeys(params.get("conditions") or []) if c != reference and reference]
    pairs += list(combinations(dict.fromkeys(params.get("between_conditions") or []), 2))
    out = []
    for ref, cond in pairs:
        r, c = list(groups.get(ref, [])), list(groups.get(cond, []))
        pooled = _pooled(r, c, facts)
        r, c = [s for s in r if s not in pooled], [s for s in c if s not in pooled]
        units, unit, fields = _units([*r, *c], facts)
        ru, cu = list(dict.fromkeys(units[s] for s in r)), list(dict.fromkeys(units[s] for s in c))
        row = dict(reference=ref, condition=cond, design="replicated", unit=unit, n_ref=len(ru), n_cond=len(cu))
        if fields:
            row.update(unit_field=fields[0] if len(fields) == 1 else fields, units=units)
        else:
            row["unit_note"] = NO_UNIT
        if (len(r), len(c)) != (len(ru), len(cu)):
            row.update(n_ref_samples=len(r), n_cond_samples=len(c))
        if pooled:
            row["pooled"] = pooled
        controls = [paired.get(s) or [] for s in c]
        if ref == reference and c and all(len(k) == 1 for k in controls) and len({k[0] for k in controls}) == len(c) \
                and all(k[0] in r for k in controls):
            pair_units = list(dict.fromkeys(units[s] for s in c))
            row.update(design="paired", pairs=[[s, k[0]] for s, k in zip(c, controls)], n_ref=len(pair_units),
                       n_cond=len(pair_units), floor=2 / 2 ** len(pair_units))
        else:
            if (ref, cond) in consecutive:
                row["design"] = "time_step"
            cohort = {s: str(facts[s]["cohort"]) for s in (*r, *c) if "cohort" in facts.get(s, {})}
            if len(set(cohort.values())) < 2:
                cohort = {}
            batch, confounded = _batch_strata(r, c, facts, units)
            if confounded:
                row["batch_confounded"] = confounded
            if batch:
                cohort = {s: "|".join(x for x in (cohort.get(s), batch.get(s)) if x) for s in (*r, *c) if s in cohort or s in batch}
            if cohort:
                row["strata"] = cohort
                of = {}       # a unit's stratum: its samples' cohort ('' when they have none)
                for s in (*r, *c):
                    of.setdefault(units[s], cohort.get(s, ""))
                sizes = [(sum(1 for u in ru if of[u] == k), sum(1 for u in cu if of[u] == k)) for k in sorted(set(of.values()))]
                row["floor"] = _floor(sizes)
            else:
                row["floor"] = _floor([(len(ru), len(cu))])
        out.append(row)
    value = dict(comparisons=out)
    if consecutive:
        value["steps"] = [{"from": a, "to": b} for a, b in zip(order, order[1:])]
    return dict(value=value, source="data", facts=["registry.condition", "registry.paired_control", "registry.cohort",
                                                   "registry.biological_unit"])


RULES = {
    "assembly.autosomes": dict(
        kind="default", by="default_from", says="the numbered chromosomes of the assembly, as the matrices spell them",
        reads=dict(inputs=["matrix_chroms", "reference", "assembly", "reference_tables"]), fn=autosomes),
    "dataset.matrix_chroms_except": dict(
        kind="default", by="default_from", says="the primary chromosomes the matrices cover, except those named", split=1,
        reads=dict(inputs=["matrix_chroms", "reference"]), fn=matrix_chroms_except),
    "assembly.view": dict(
        kind="default", by="default_from", says="arms where the assembly has an arm table, else whole chromosomes", split=2,
        reads=dict(inputs=["reference"]), param_args=(0,), fn=view),
    "signal_reference_condition": dict(
        kind="default", by="request", says="the condition every selected signal track declares",
        reads=dict(params=["signal_reference_condition"], inputs=["signal_conditions"]), fn=signal_reference_condition),
    "signal_class_baseline": dict(
        kind="override", by="request", says="reference_all when no signal track lies outside the reference condition",
        reads=dict(params=["signal_class_baseline", "signal_reference_condition"], inputs=["signal_conditions"]),
        fn=signal_class_baseline),
    "design": dict(
        kind="default", by="request", says="the design of each comparison: replicated, paired or time_step, its independent unit, strata and floor",
        reads=dict(params=["reference_condition", "conditions", "between_conditions", "condition_order", "confirmed_groups",
                           "groups", "exclude_samples", "paired_controls"],
                   inputs=["comparison_samples"], facts=["registry.condition", "registry.paired_control", "registry.cohort",
                                                         "registry.biological_unit"]),
        fn=design),
}
