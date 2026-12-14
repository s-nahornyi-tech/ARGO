# Models and effort of the agents

Each of the six agents that work on this repository names its model and its effort level in the frontmatter of its role file under `.claude/agents/`. The values are taken over from WixQA-RAG, where the owner chose them on 2026-11-30; the run agent's are those of its WixQA-RAG role file. WixQA-RAG's spec agent becomes the plan agent here, with the same model and effort, because ARGO has no specs.

These are the agents that build ARGO. The agents inside ARGO's graph (supervisor, runner, judge, optimizer) are a different thing, configured in `src/argo/`.

Status: chosen as a starting point, no run. No measurement compared these values with others.

## The choice

| Agent | What it does | Model | Effort | Reason |
|---|---|---|---|---|
| `plan-agent` | Writes the issue and the experiment document | `opus` | `high` | A mistake in the plan of the work carries into every later step |
| `code-review-agent` | Checks the diff against the issue and `PROJECT.md` | `opus` | `high` | The last check before the owner merges; the reviewer is not weaker than the author |
| `coding-agent` | Writes the implementation | `opus` | `medium` | Bounded by the issue and by tests written first, and checked by review |
| `testing-agent` | Writes the tests before the implementation | `sonnet` | `high` | Tests come first and the coding agent may not change them, so a weak test becomes binding |
| `devops-agent` | Owns CI/CD | `sonnet` | `medium` | Routine work under explicit rules |
| `run-agent` | Starts paid runs by label, after the owner's yes | `sonnet` | `high` | Narrow work, where care about the checks matters more than speed |

## The principles behind it

- The stronger model goes where a mistake costs the most: plans, review and code.
- A reviewer is not weaker than the author whose work it checks.
- Effort is raised where care matters more than speed, and lowered for work bounded by explicit rules.
- The full cost of a task counts: a cheaper model that needs several attempts can cost more than a stronger one that needs one.

## When to revisit

- The code review agent often finds defects in the tests: move `testing-agent` to `opus`.
- The coding agent makes the tests pass at the first attempt on most tasks: try `coding-agent` on `sonnet`.

A change is a pull request that edits the role file and this document together.

## How the settings apply

- The `model` field takes an alias (`opus`, `sonnet`, `haiku`), a full model identifier, or `inherit`. Without the field, an agent runs on the model of the main session.
- The `effort` field takes `low`, `medium`, `high`, `xhigh` or `max`; the levels available depend on the model. It overrides the effort level of the session.
- The environment variable `CLAUDE_CODE_EFFORT_LEVEL`, when set, overrides the `effort` field of every agent.
