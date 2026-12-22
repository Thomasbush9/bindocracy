# Review evidence and propose one bounded experiment

Read the campaign context path in the supervisor activation. It contains the objective, fixed filters, evaluations, prior generation parameters, available evidence paths, remaining budgets, and an optional mandatory stop reason.

1. Compare baseline and completed rounds: eligible score distribution, filter pass rate, qualifying candidates, failures and limitations. Read CSVs when the summaries do not establish a claim. The full cohort matters, not just the maximum.
2. Review whether the last hypothesis was supported or contradicted. Attribute uncertainty honestly. This public assessment belongs in `observation` and `rationale`.
3. If the goal is reached or context has a mandatory stop reason, choose `stop`. Otherwise propose one allowed parameter tuple or stop if no justified experiment remains. Do not change the target, fixed scorer, filters, candidate count, job concurrency, resource limits or budget.
4. Write `proposal.json` in your current activation workspace, then return. Python will validate it before admitting any scientific run. Never submit anything yourself.

The only accepted JSON fields are:

```json
{
  "schema_version": 1,
  "action": "run",
  "observation": "A concise factual comparison with uncertainty; cite actual measurements.",
  "hypothesis": "A falsifiable hypothesis, not a claim of established mechanism.",
  "rationale": "Why this allowed change is worth the bounded experiment, including alternatives and limitations.",
  "expected_outcome": "Which measured changes would support or contradict the hypothesis.",
  "evidence": ["baseline/evaluation.json"],
  "parameters": {
    "binder_length": 80,
    "recycle_strategy": "thinking_medium",
    "seed_base": 43,
    "jobs": 1,
    "designs_per_job": 20,
    "batch_size": 1
  }
}
```

Values above illustrate the proposal schema, not a preapproved experiment. Select values from schema-2 campaign.json `parameter_rules` and evidence paths from campaign-context.json. Supply the complete parameter map for `run`; do not add arbitrary configuration fields. The exact map must differ from all recorded baseline/round maps. Generation jobs must multiply by designs per job to the fixed candidate count; batch size must divide designs per job. Jobs run serially on one H100. Each generation worker plus the all-candidate scorer consumes a full worker-walltime reservation. Do not trade scoring quality, target identity or resources for additional samples.

For `stop`, omit `parameters` entirely and keep the other fields. Explain what was learned, whether any candidate actually passed the strict objective and fixed filters, and why stopping is appropriate. If no new hypothesis is justified, state that explicitly. Exhausting the budget is an honest outcome, not permission to weaken the goal.
