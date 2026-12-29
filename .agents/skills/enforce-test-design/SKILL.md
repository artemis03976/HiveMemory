---
name: enforce-test-design
description: Use when writing, moving, deleting, or reviewing HiveMemory tests, fixing bugs or changing behavior that needs coverage, working on fixtures, fakes, mocks, or markers, or changing pytest, coverage, or CI test configuration.
---

# HiveMemory test design

Use repository-relative paths. Before changing or reviewing tests, read the applicable sections of `docs/governance/testing/test-design-standards.md`. It governs test design and review.

## Choose the behavior and boundary

1. Identify the plausible production defect and the observable result that would expose it (§2). For regressions, reproduce the failure before fixing it when practical.
2. Locate the decision in production code. Search existing tests by error, reason, route, or symbol. Extend coverage at the lowest layer that exercises the decision (§4). Follow §4.5 for contract or ownership changes and §4.6 for unrelated test debt.
3. Use §3 for directories and runtime markers, §§5–6 for assertions and mocks, and §§7–8 for naming, fixtures, and isolation. Keep the tested boundary real. Never weaken assertions or skip a valid regression to pass.

## Verify the result

Use §§9–10 for coverage and review. Identify which defects the assertions would catch (§2). Skip mutation testing, including manual fault seeding, by default.

For staged plans, run only the tests affected by each stage. Save the full test suite and static checks for final acceptance of the whole plan (§3.5).

Check `pyproject.toml` and `.github/workflows/ci.yml` for current commands and exclusions. Run `real_infra`, `live_llm`, or `slow` cases only with the required resources, time, and cost authorization.

Report the protected behavior, its owning layer, test changes, commands and results, exclusions, and remaining gaps. In reviews, explain which defect could escape or which legitimate change could break a brittle test.
