# Working on the HiCAgent asset library

- The working set is `sets/light`, on branch `t3/light-runtime`. The `main` checkout does not contain it yet. The
  runtime that reads it is `hicrun` in the core repository.
- Write or change a measure, query or recipe by [sets/light/AUTHORING.md](sets/light/AUTHORING.md). Check the catalog
  (`hic find`, `hic describe`) for an existing measure first, and prefer extending one that performs the same
  analysis.
- Every parameter has a `level`, a `source` and a default. A new or changed measure is compared with a reference
  computed directly by the standard tool (`golden:` in the definition).
- Run the set's checks with `sets/light/checks/run.sh` after a change.
- Keep lab paths, host names and personal names out of the set.
- In the lab, the map of the documents you will re-read (trunk branches, scoring, questions, launching runs,
  decisions) is `$HICAGENT_RUNS/impl/DOCS-MAP.md`.
