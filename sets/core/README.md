# HiCAgent asset library — standard set

This repository is the standard, versioned asset set that the HiCAgent engine runs: shipped queries, measure
definitions, operators and their code, fragments, checks, reference registrations, the glossary, and the set's
tools (`tools/render.py` composes generated parts and runs the library self-check).

The engine (`hicagent`) takes this repository as a git submodule at `assets/`, pinned to one commit. You do not edit
that checkout in place. To change or extend the set, work in your own layer: a workspace's local layer, a fork of
this repository, or an extension set of your own. The engine documentation (`docs/design/` in the engine repository) describes how
the engine finds and pins sets, the override rules and how a run records the set version it used.

`assetset.yaml` names the set and its release; every run's receipt records the set's content hash (`library`),
its file manifest hash and the registered revision it ran.

Files that describe the repository rather than the set (`README.md`, `LICENSE`, `NOTICE`, `.gitignore`,
`.gitattributes`) are not part of the set's identity:
editing them changes no version and no reuse key.

Licence: Apache-2.0 (`LICENSE`).
