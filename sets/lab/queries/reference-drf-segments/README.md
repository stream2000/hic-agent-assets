# Reference-relative DRF segments

`reference-drf-segments` names four registered measures. `tools/render.py` generates its parameter,
input, family, output and delivery wiring. The method and evidence guide is
`docs/queries/custardpy-reference-drf.md`.

A call that names no role gets the lab standard (`standard_roles` above, `docs/queries/custardpy-reference-drf.md`
"Standard roles"): when the registry's groups are the lab's classes, the treated side is "cohesin and loaders", the
comparison side "others (including control)", the unloaders are on neither side, every registered sample on a side is a
unit, the reference map is the one merged map of the reference condition, and the segments are the CustardPy script's.
A role the call sets itself replaces the standard, and the delivery lists what changed.

Choose one reference matrix with `reference_samples` (default: see above). The two sides come from the registry's grouping when it has
one (a column of the sample table, `samples.<name>.table.<column>`): name `treated_groups` and `comparison_groups`
(values of `group_column`, default the only such column); the plan and the cards say which samples are on each side,
and every registered sample on a side is one unit, a merged map registered as its own sample included. Or give caller
groups (`groups`, with `reference_condition`, `selection_conditions`, `interval_samples` or `independent_units`); the
delivery then says where they differ from the registered grouping. `reference_condition` is the
confidence-interval comparison group, which can differ from the matrix reference. Maps the engine pooled itself never
increase n.

The graph measures each sample against that matrix, estimates independent-unit intervals, screens
group means, merges touching selected bins, computes shared reference/sample PC1, relates segments
to reference sign transitions, and delivers aligned PC1/DRF profiles plus selected-local-matrix cosine.
Existing processed PC1 can be supplied through `drf_reference_track`/`drf_tracks`.

Tables live under `result/reference_drf*`: per-sample values; per-group intervals and membership;
screened bins; segments; transition relationships; local profiles; sample/condition cosine pairs and
distributions; optional groups. Canonical coordinate/sample/condition columns identify scientific rows.

The metric is CustardPy's natural-log1p/RPM/median reference-relative DRF, separate from the existing
single-sample downstream/upstream log2 ratio. Defaults and limitations live in the measure registry and
parameter vocabulary. Selected-set similarity is descriptive and has declared sample overlap.
