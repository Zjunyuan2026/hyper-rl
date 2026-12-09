# Standalone HyperRL setup

The source baseline is official master `cb2dabb516bcbbb8a46a6abf62f29cd1f0b3f08d`.
Hyper core remains an external Python package dependency. This lightweight branch
does not bundle wheels or Docker build binaries. Reuse the prepared environment;
obtain missing runtime packages separately. Provenance is recorded in `UPSTREAM.json`;
[the wheel manifest](../.artifacts/manifest.json) records its version, platform and SHA256.

Use the prepared consistency image with Python 3.12 on Linux aarch64.
HyperParallel contains a native extension and requires this Python version and architecture.
Check the dependency inside the training container before running from the repository root:

```bash
python -c 'from importlib.metadata import version; print(version("hyper_parallel"))'
python -m pip check
python scripts/train_rl.py --help
python scripts/train_rl.py CONFIG.yaml
```

Select a YAML recipe from `examples/` and provide its model, data and hardware resources.
The prepared runtime supplies Torch/NPU/vLLM and other dependencies. Check it with `python -m pip check`.
HyperRL runs directly from source without a root editable installation.

For vLLM training, existing launchers call `bash docker/install_runtime.sh`.
This first requires the exact installed HyperParallel version
`1.2.0.dev20261128+gcb2dabb5`, then installs a temporary copy of the RL plugin package,
so vLLM subprocesses can discover `vllm.general_plugins`. Package metadata is built in temporary storage.
Keep the checkout on `PYTHONPATH` in container launchers to select its RL implementation.

Only `.artifacts/manifest.json` is tracked by Git; wheels, local artifacts,
`.validation/`, checkpoints and test results remain ignored. A compatible image
that already supplies the exact pinned package needs no dependency reinstallation.
For a new environment, obtain that exact wheel through your environment provider,
verify its SHA256 against the manifest, and install it explicitly with `--no-deps`.
Do not substitute an arbitrary package version or source checkout.
Models, datasets and each example's third-party runtime dependencies are external.

To update Hyper later, obtain a matching wheel and update `.artifacts/manifest.json`,
`requirements.txt` and `docker/install_runtime.sh` together. Rerun import,
entrypoint and CPU checks before device acceptance.
These standard package requirements can later be managed with uv without changing RL imports.
