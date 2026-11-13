# Contributing

Changes to the maintained implementation are developed in this repository.
Any consuming research repository should pin an exact submodule commit. After
a code change is reviewed and validated here, update that pointer in a separate
change so the source revision remains explicit.

## Start from a clean checkout

```bash
git clone https://github.com/Thavarshan/frozen-vision-self-training-code.git
cd frozen-vision-self-training-code
uv sync --locked --extra cpu-ci --extra dev
```

The `cpu-ci` extra selects CPU PyTorch wheels. For accelerator-specific local
work, install the appropriate PyTorch build for the host and then synchronize
the remaining locked dependencies without selecting `cpu-ci`.

## Code and documentation requirements

- Keep Python 3.10.12–3.13 compatibility and pass `mypy --strict`.
- Annotate every function, method, callback, fixture, and module-level data
  structure. Use the shared aliases and `TypedDict` records where appropriate.
- Add a multiline Google-style docstring to every module, class, function,
  method, test helper, and example helper. Callables describe their purpose,
  relevant `Args`, `Returns` or `Yields`, `Raises`, and operational `Notes`.
- Use `Notes` to state array dimensions, units, randomness, state mutation,
  filesystem effects, cache identity, and scientific assumptions when relevant.
- Explain non-obvious behavior and scientific choices in comments. Comments
  should explain why an operation is needed and what invariant it preserves;
  do not narrate obvious syntax.
- Validate untrusted JSON, CLI text, and environment values before narrowing
  them into typed records. Keep any cast local and explain it beside the cast.
- Keep scientific-library typing workarounds inside small adapters. Avoid
  file-wide ignores and blanket missing-import suppressions.
- Do not commit datasets, downloaded weights, caches, checkpoints, generated
  results, or private manuscript content.

## Verify a change

```bash
uv run ruff check code/ tests/ examples/
uv run ruff format --check code/ tests/ examples/
uv run python code/check_docstrings.py code/ tests/ examples/
uv run mypy --strict code/ tests/ examples/
uv run python code/check_training_docs.py
uv run pytest
```

CI uses generated features and mocked loaders. It must never download a dataset
or pretrained model. Add a regression test for each behavior change and retain
synthetic inputs in temporary directories. Do not run full research training
as a test.

## Synthetic example

The `examples/synthetic_training.py` command uses NumPy-generated feature rows
and an explicitly configured short CPU run. It writes its temporary model log
and checkpoint under a temporary directory and removes them when it exits.
It demonstrates the software path only; its accuracy values have no scientific
meaning.

## Submodule workflow

When working in a repository that consumes this implementation as a submodule,
clone it recursively so the pinned implementation is available:

```bash
git clone --recurse-submodules <repository-url>
```

If it was cloned without recursion, use `git submodule update --init --recursive`.
Update the pointer only after the implementation commit is pushed and the
consumer-specific integration checks pass:

```bash
git -C implementation fetch origin
git -C implementation checkout <reviewed-implementation-commit>
git add implementation
git commit -m "chore: update implementation submodule"
```

Never point the research repository at a moving branch. A commit that has not
been pushed to the implementation remote cannot be fetched by GitHub Actions.

## Changelog and release metadata

Add user-visible changes to the Unreleased section of CHANGELOG.md. Before a
release, create a dated version section and synchronize pyproject.toml,
CITATION.cff, and codemeta.json. Python package prerelease versions use PEP 440
spelling (for example, 0.1.0rc2); citation and Git tags use 0.1.0-rc.2 and
v0.1.0-rc.2 respectively. Publish a GitHub release with reviewed notes after CI
passes. Keep existing release tags immutable.
