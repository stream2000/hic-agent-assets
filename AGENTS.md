# Working on the HiCAgent asset library

- The working set is `sets/light`. Work lands on branch `t3/light-runtime`; `main` carries the same set and is synced
  to it at each public release. The runtime that reads it is `hicrun` in the core repository.
- Write or change a measure, query or recipe by [sets/light/AUTHORING.md](sets/light/AUTHORING.md). Check the catalog
  (`hic find`, `hic describe`) for an existing measure first, and prefer extending one that performs the same
  analysis.
- Every parameter has a `level` and a `source`, and a new or changed measure is compared with a reference computed
  directly by the standard tool (`golden:` in the definition). A default holds only what the data or a source really
  settles; a choice that depends on the data, or a fork the data cannot settle, is shown to the agent as a decision
  point (`decision:`, `problems:`, `readings:`), not fixed as a default whose change would move another query's
  conclusion.
- Run the set's checks with `sets/light/checks/run.sh` after a change.
- Change the documents in the same commit: a new or changed definition field updates `sets/light/AUTHORING.md`; a
  change to why measures are built the way they are updates `sets/light/MEASURE-DESIGN.md`.
- Keep lab paths, host names and personal names out of the set.
- In the lab, read `DOCS-MAP.local.md` at the root of the core repository's main checkout first (untracked); it
  points to the lab's document map for each need.
