The query names four measures (the fourth, feature_association, is the library's generic association measure); tools/render.py generates its parameters, input selection, family graph, deliveries and limits. It requires fixed external TADs and processed continuous ChIP tracks, and supports a caller already pooled reference via provide.reference_matrices.

Outline:

1. Reference map → existing GC-oriented compartment_call → reference bin classes.
2. Fixed TADs + reference classes → union coverage → strict threshold annotation.
3. Each matrix → existing expected and measure_domains at that same fixed geometry.
4. Contact measurements → same-domain reference changes → common-domain class means → existing compare_to_reference.
5. Processed signal → finite overlap-weighted domain means → same-domain changes → common-domain class means → existing compare_to_reference.
6. Per-domain, per-condition changes → feature_association (generic): reference E1 vs contact change, and signal change vs contact change, each over all domains, within E1 > 0 / E1 < 0, and after removing annotation-class means; Spearman main, Pearson beside, object bootstrap interval.

Reference classification defaults to all-finite regional quartiles, as in the 2023 source; signed classification is explicit. domain_coverage_fraction defaults to strict >0.7. Changing it reuses coverage, PC1, expected, contacts and signal measurements. Contact O/E and processed-signal weighting are registered adaptations of the paper/local workflow. Detailed sources, exact ties/zero/missing behavior and numerical limitations are in docs/queries/custardpy-compartment-domains.md.

Delivered tables are under the query's result directory. Per-domain changes share compartment_domain_changes/domains.tsv, distinguished by metric and sample; class summaries share compartment_domain_readouts/summary.tsv, distinguished by subset and annotation. Reference comparisons share compare_to_reference/per_condition.tsv, distinguished by analysis. Coordinates and independent sample facts connect rows; object hashes are provenance. Class support is the fixed domains finite in every selected sample in that measurement branch, with n_features/n_eligible/n_common reported. Singleton reference ranges and empty classes remain unavailable.

Processed input declarations require sample, condition, signal_unit, signal_normalization and half-open coordinates. One comparable mark/unit/normalization is supported per signal comparison. Raw ChIP processing and bigWig reading are outside this query. A caller-supplied pooled map must not also enter the sample measurement selection as a biological replicate.
