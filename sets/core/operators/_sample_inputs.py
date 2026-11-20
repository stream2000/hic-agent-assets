"""Describe sample collisions without treating matrix resolutions as repeats."""
from collections import defaultdict


def sample_conflicts(inputs, selections, include_samples=()):
    occurrences = defaultdict(list)
    for name, samples in selections.items():
        for index, sample in enumerate(samples):
            if isinstance(sample, str):
                occurrences[sample].append(f"{name}[{index}]")
    matrices = defaultdict(list)
    for index, obj in enumerate(inputs["matrices"]):
        sample = obj.facts["sample"]
        size = obj.facts.get("binning", {}).get("bin_size", "unknown")
        matrices[sample].append(
            f"matrices[{index}] (object_id={obj.object_id}, bin_size={size} bp, uri={obj.uri})")
    return "; ".join(
        f"sample={sample!r}: " + ", ".join(occurrences[sample] + matrices[sample])
        for sample in dict.fromkeys([*occurrences, *matrices])
        if len(occurrences[sample]) > 1 or len(matrices[sample]) > 1 or sample in include_samples)


def duplicate_matrix_samples(inputs):
    names = [obj.facts["sample"] for obj in inputs["matrices"]]
    return len(names) != len(set(names))
