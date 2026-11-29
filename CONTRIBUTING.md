# Contributing to HyperRL

Read [AGENTS.md](AGENTS.md), [code style](.agent/rules/code-style.md), and [RL rules](.agent/rules/hyper-rl.md).
Use the [validated runtime](docs/installation.md) with the pinned HyperParallel wheel.
Run from this repository root; HyperRL itself does not require an editable installation.

```bash
python scripts/train_rl.py --help
python -m pytest tests/ut
python .agent/scripts/check_agents_catalog.py
python -m pre_commit run --all-files
```

NPU system tests under tests/st require explicit hardware allocation.
Preserve the Docker runtime helper for vLLM plugin registration.
Use conventional commits and report validation and unrun checks in each pull request.
