---
name: author-plan
description: Author the next Dog & Bird implementation plan in docs/plans/ from the approved design specs, prior lessons, and measured baselines. Use when drafting Plans 3-7 or revising an existing plan.
---

# Authoring Dog & Bird Plans

Use this skill when writing a new stage plan (Plans 3–7) or revising a plan. Recommend `/plan` if the user wants an interactive planning/approval pass before implementation.

## 1. Required reading before drafting

1. [14-delivery-stages.md](../../../docs/specs/2026-11-27-bird-guided-blind-jump/14-delivery-stages.md) — stage scope, oracle stand-ins, and the "Test existing models first" gate.
2. All topic specs in `docs/specs/2026-11-27-bird-guided-blind-jump/` relevant to the stage.
3. Prior lessons in `docs/lessons/` (for unresolved items, hardware constraints, and physics/config findings).
4. [training/README.md](../../../training/README.md) — measured `num_envs`, GPU memory, baseline numbers, and open items.
5. `AGENTS.md` — non-negotiable rules, stack choices, and stop points.

## 2. Plan structure

Save new plans to `docs/plans/YYYY-MM-DD-plan-N-<slug>.md` with:
- **Header:** Goal, Architecture, Tech Stack, Spec links, Plan series position, and Demo at the end of this plan.
- **Decisions in this plan:** Explicitly distinguish user decisions from agent-proposed defaults (so the user can overrule any call before execution).
- **Global Constraints:** Stage-relevant subset of `AGENTS.md` rules, stop points, environment boundaries, and `$DOGBIRD_DATA` conventions.
- **Review Focus:** 3–5 concrete failure modes and the exact test names that pin each one.
- **Tasks (checkbox `- [ ]` steps):**
  - **Task 1 must test existing/off-the-shelf candidates first** against written pass criteria (e.g., PIE walker, `elevation_mapping_cupy`) before building custom replacements.
  - Every task lists: **Files** (`Create:`, `Modify:`, `Test:`), **Interfaces** (`Consumes:`, `Produces:` with exact symbols/signatures/topics), failing tests first, implementation steps, verification commands, and commit message.

## 3. Approval & handoff

Present the plan summary (and artifact if using `/plan` with `RequestFeedback: true`) highlighting open design calls for the user to confirm before invoking `execute-plan`.
