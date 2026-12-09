# HyperRL — AGENTS.md

Standalone RL runtime. Start with `.agent/rules/hyper-rl.md` and `docs/design.md`.
Read `.agent/rules/code-style.md` before editing. Preserve algorithm and policy-publication semantics.
HyperParallel is installed from the pinned official wheel; never substitute a source checkout silently.

## Commands

```bash
python scripts/train_rl.py --help
python -m pytest tests/ut
python .agent/scripts/check_agents_catalog.py
python -m pre_commit run --all-files
./build.sh
```

NPU system tests live in tests/st and require explicit invocation and available hardware.
CPU tests do not prove learning or distributed numerical correctness.
Use conventional commits. Keep changes focused; do not publish or push without authorization.

### Skills

| Skill | Description |
| --- | --- |
| **autogit** | GitCode workflow and local checks; configure repository remotes before use |
| **code-review** | Detailed code and distributed-correctness review |
| **add-unit-test** | Unit test development guide |

### Commands

Commands under .agent/commands delegate to the corresponding skills.

### Agents

| Agent | Description |
| --- | --- |
| **planner** | Read-only implementation planning |
| **code-verifier** | Style and targeted validation |
| **code-reviewer** | Full review |
| **simple-code-reviewer** | Quick review |

### Rules

General rules cover code style, tests and distributed usage. hyper-rl.md owns RL-specific contracts.
Agent hooks are harness-specific; use pre-commit and CI for enforced checks.
