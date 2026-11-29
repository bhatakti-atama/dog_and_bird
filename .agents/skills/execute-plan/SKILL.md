---
name: execute-plan
description: Execute an implementation plan from docs/plans/ task-by-task using Antigravity's native step tracking, subagent delegation, local run ledgers in .agents/runs/, and Dog & Bird stop points. Use when implementing or resuming a plan (such as Plan 2 or Plans 3-7).
---

# Executing Dog & Bird Plans

Use this skill when implementing or resuming a plan in `docs/plans/`.

## 1. Load context before editing

1. Read the target plan in `docs/plans/` (check any `Status:` or `Resume here` section first).
2. Read the design specs cited by the plan under `docs/specs/2026-11-27-bird-guided-blind-jump/`.
3. Read prior lessons in `docs/lessons/` and current measured baselines/open items in `training/README.md`.
4. Check `.agents/runs/<plan-slug>/progress.md` if resuming an in-progress plan.

## 2. Set up tracking & run ledger

- Use `update_steps` to publish the active tasks to the user, updating step status as each task finishes.
- Use `update_focus` when transitioning between reading, implementing, testing, or training phases.
- Maintain a git-ignored ledger at `.agents/runs/<plan-slug>/progress.md` (with `plan-path` pointing to the plan file) recording:
  - Pre-flight interface checks across tasks (`produces` / `consumes`).
  - Every `Ruling:` (design or implementation choice made during execution, reason, and cost if wrong).
  - Each completed task's commit range and exact test command + result.
  - Training/check logs under `.agents/runs/<plan-slug>/`.

## 3. Execute tasks with TDD & subagents

For each task in the plan:
1. **Verify interfaces** against already-built modules before writing code.
2. **Write failing tests first** and run `pytest` (or the stack's test runner) to confirm they fail for the expected reason.
3. **Implement cleanly** without duplicating logic or modifying unrelated modules.
4. **Delegate when helpful** via `invoke_subagent`:
   - Use `research` for broad codebase or upstream `third_party/` lookups.
   - Use `self` (with `Workspace: "inherit"` for sequential tasks or `"branch"` for independent work/review) when isolating context-heavy execution or running a fresh-eyes review on the completed branch.
5. **Verify before committing:** run the task's tests and affected suite, check `git status` and current branch, then commit with the plan's commit message.

## 4. Mandatory stop points & hardware guards

Stop immediately and report to the user (never loosen limits or tolerances) if:
- Any robot model joint range, effort limit, or velocity limit exceeds `config/robots/go2_edu.yaml`.
- Training physics (MuJoCo Warp) and demo/eval physics (CPU MuJoCo) disagree by more than **2 cm**.
- Never run two GPU training jobs at once or run training while a live simulator demo is running.

## 5. Plan completion checklist

Before declaring a plan finished:
1. Run the **full test suite** at the branch tip and record the real output.
2. Render review media (< 1 MB per video) into `docs/media/<date>_<feature>_<commit>/` with a `README.md` verification record (commit SHA, full test result, what to look for, PASS/FAIL verdict, regeneration command).
3. Write `docs/lessons/<date>-<plan-slug>.md` (summary, what we learned, problems hit, actions for later plans, open questions, decisions on record).
4. Mark the plan status executed in `docs/plans/...`, and update `README.md` (progress table) and `AGENTS.md` (status and next steps).
5. When merging a completed plan branch into `main`, always **squash-merge** (`git merge --squash <branch>`) to keep `main` history clean and linear.
6. After merging into `main`, update the root `README.md` with current progress (what is built and verified so far) and refresh its embedded showcase media/GIF if new visual results were produced.
