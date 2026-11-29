# CI integration

No external Jenkins job is provisioned by this checkout.
Use the validated consistency image and install the pinned Hyper wheel and run HyperRL from the checkout.
Run `python -m pytest tests/ut` for CPU contracts. NPU ST under tests/st requires explicit resource allocation.
Run `.agent/scripts/check_agents_catalog.py`, pre-commit checks and `./build.sh` before release.
