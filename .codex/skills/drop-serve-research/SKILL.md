---
name: drop-serve-research
description: Design, execute, or review hypothesis-driven experiments for the Agibot physical-grasp table-tennis serve project. Use for research planning, diagnostics, evaluation, result interpretation, baseline updates, P6/P7/P8 decisions, or requests to continue the serve project. Do not use for unrelated repository maintenance.
---

# Drop-serve research loop

Use this skill to keep research questions, execution, evidence, and decisions separate.

## Required context

Read, in order:

1. repository `AGENTS.md`;
2. `docs/research_agent/PROJECT_STATUS.md`;
3. only the contract, report, code, and raw evidence relevant to the current request.

Do not infer the active stage from the newest filename or from chat history.

## Select one mode

### Discuss

Use when the user asks what a result means or which direction to choose. Inspect original evidence, label conclusion strength, identify the current bottleneck, and propose at most the smallest decisive next experiment. Do not mutate code or run experiments unless requested.

### Contract

Use when the user asks for a plan, next experiment, or delegation package. Start from `docs/research_agent/EXPERIMENT_CONTRACT_TEMPLATE.md`. Define one falsifiable question, frozen baseline, controls, coverage, metrics, budget, stopping conditions, and decision branches. Keep it `Draft` until the user approves execution or explicitly asks to run the same scope.

### Execute

Use when the user asks to run or implement an approved experiment. Confirm the contract and baseline before edits. Progress through static checks, smoke, quick screen, and formal evaluation only as authorized. Save new artifacts without overwriting old evidence. Stop at the contract decision point.

### Review

Use when the user asks whether an experiment passed or whether a conclusion is valid. Recompute from raw artifacts when practical. Check coverage, denominators, configuration identity, failed episodes, held-out separation, and conclusion scope. Use `docs/research_agent/RUN_REPORT_TEMPLATE.md` for a formal report.

## Research invariants

- Treat raw episode data plus the matching manifest as evidence; reports and plots are views.
- A physics, event, metric, reference, or controller change can invalidate downstream gates.
- Never promote historical P7/P8 results to the physical-grasp-v1 baseline without revalidation.
- Do not start PPO merely because a scripted or model-based baseline is imperfect. First identify whether the failure is observability, source physics, control authority, or optimization.
- Do not claim improvement from a landed-only subset without reporting all-episode coverage and failure rates.
- Keep development selection separate from final held-out evaluation.
- State what was tested and what remains untested.

## Status updates

Update `PROJECT_STATUS.md` only when new evidence satisfies the repository acceptance rules. Preserve invalidated history. If a decision would change the research route, formal baseline, budget, or acceptance threshold, present it to the user instead of deciding silently.
