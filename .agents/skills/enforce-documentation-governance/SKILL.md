---
name: enforce-documentation-governance
description: Use when creating, editing, moving, deleting, or reviewing HiveMemory documentation, including READMEs, roadmaps, plans, ideas, todos, ADRs, and archives, or assessing whether branch work can enter current documentation.
---

# HiveMemory documentation

Use repository-relative paths. Before editing or reviewing, classify the affected content and read the relevant sections of `docs/DOCUMENTATION.md`, the authority for documentation changes.

## Find the applicable rules

- Use §§2–3 to decide where a claim belongs and what evidence supports it. For entry pages, metadata, or mechanism descriptions, consult §§4, 6, or 7 respectively.
- For working documents, governance, baselines, research, ADRs, and archives, follow §§8–10 and the matching directory README. ADRs live under `docs/architecture/decisions/` and baselines follow `docs/governance/README.md`.
- Use `docs/ROADMAP.md` for priorities. Update an Idea only for substantive changes in direction or understanding. Develop the design in one Plan draft. Follow `docs/plans/README.md` for blockers, maturity, and stage acceptance.
- Trace commitments to existing constraints or explicit owner decisions. Present options and consequences neutrally. Work out follow-up details as replaceable proposals. Check for decisions hidden in examples or acceptance criteria.
- Before promoting branch work, check every condition in §§2.7–2.8 against the implementation, tests, migrations, acceptance, and review. Keep unfinished design in working documents. Update each affected mechanism at its authoritative location.

## Verify the change

Check evidence, ownership, retained rationale, metadata, and links. For moves, deletions, or closeout, trace inbound links, indexes, and archive entries (§§10, 12). Check accompanying code comments against §11.

After changes to Plans, Ideas, Todo, or their indexes, run `python scripts/status_map.py check`. Review the diff and run `git diff --check`. Report any unsupported claims, unresolved links, or promotion gaps.
