# Working on the HiCAgent asset set

- This repository is the asset set: measures, queries, recipes, method notes and the image registry. The runtime that
  reads it is `hicrun` in the core repository, where it is the `assets/` submodule.
- Write or change a measure, query or recipe by [AUTHORING.md](AUTHORING.md). Check the catalog
  (`hic list`, `hic describe`, `hic describe --detail`) for an existing measure first, and prefer extending one that
  performs the same analysis.
- Every parameter has a `level` and a `source`, and a new or changed measure is compared with a reference computed
  directly by the standard tool (`reference:` in the definition says which). A default holds only what the data or a
  source really settles; a choice that depends on the data, or a fork the data cannot settle, is shown to the agent as
  a decision point (`decision:`, `problems:`, `readings:`), not fixed as a default whose change would move another
  query's conclusion.
- The set's full checks (`checks/run.sh <images> <core checkout> <scratch>`) are an integration test: the maintainers
  run them before an evaluation run is launched and before a release. After a change, run by name the checks of what
  you touched (`run.sh <images> <core> <scratch> check_keywords check_yaml_columns`): those of the measures, recipes
  and code you changed, and check_keywords, check_yaml_columns, check_decision_fields and check_param_guidance when you
  change definition fields.
- Do not edit the documents in a feature change. Say in the change's description what they must now say: a new or
  changed definition field for `AUTHORING.md`, a change to why measures are built the way they are for
  `MEASURE-DESIGN.md`. The maintainers update the documents and their mirrors together in one reviewed change, before
  the set is next given to an agent and before a release. The definition text in the YAML (`question`, `not_for`,
  `says`, `decision:`) is part of the definition and changes with it.
- Keep lab paths, host names and personal names out of the set.
- In the lab, read `DOCS-MAP.local.md` at the root of the core repository's main checkout first (untracked); it
  points to the lab's document map for each need.
