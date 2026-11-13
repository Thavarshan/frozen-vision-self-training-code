# Frozen Vision Self-Training Implementation

This repository contains the maintained implementation and practical training
guides for experiments with classifiers trained on frozen vision features. It
supports deterministic feature-cache validation, supervised and EMA-teacher
self-training runs, and paired statistical summaries.

The repository is deliberately a source distribution. It does not contain
manuscripts, result records, split-index artifacts, pretrained weights,
checkpoints, or feature caches. Generated data and results stay in ignored
`data/` and `results/` directories.

## Quick start

Use Python 3.10.12 through 3.13. The lockfile records the complete development
environment. `cpu-ci` is the CPU-only PyTorch configuration used by automated
checks; omit it when installing a platform-specific accelerator build.

```bash
uv sync --locked --extra cpu-ci --extra dev
uv run python code/run_experiment.py --help
uv run python code/extract_shard.py --help
```

Run the deterministic, synthetic CPU example without downloading a dataset or
pretrained model:

```bash
uv run python examples/synthetic_training.py
```

Actual feature extraction or training is an explicit, state-changing operation.
Those commands can download datasets and pretrained weights, consume compute,
and write caches, checkpoints, logs, split indices, and JSON results. Review the
guides before running them.

## Training guides

- [Installation and compute](docs/training/installation-and-compute.md)
- [Datasets and partitions](docs/training/datasets-and-partitions.md)
- [Feature extraction and cache integrity](docs/training/feature-extraction.md)
- [Training and evaluation](docs/training/training-and-evaluation.md)
- [Statistical analysis and provenance](docs/training/analysis-and-provenance.md)
- [Troubleshooting](docs/training/troubleshooting.md)

The guides distinguish the executable defaults from scientific assumptions.
The provided synthetic example and tests are for software checks only; they are
not experimental results.

## Repository layout

| Path | Purpose |
| --- | --- |
| `code/ssl_lib/` | Dataset, backbone, cache, training, configuration, and provenance library. |
| `code/run_experiment.py` | Unified extraction and training entry point. |
| `code/compute_stats.py` | Paired screening and confirmatory statistical summaries. |
| `code/ci_*.py`, `code/extract_shard.py` | Validated helpers used by training and extraction workflows. |
| `tests/` | Synthetic tests that avoid remote data and model downloads. |
| `examples/` | Small deterministic examples using generated features only. |
| `docs/training/` | Installation, protocol, operation, and troubleshooting guides. |

## Quality checks

```bash
uv run ruff check code/ tests/ examples/
uv run ruff format --check code/ tests/ examples/
uv run python code/check_docstrings.py code/ tests/ examples/
uv run mypy --strict code/ tests/ examples/
uv run python code/check_training_docs.py
uv run pytest
```

## Citation, license, and attribution

Use the software citation in [`CITATION.cff`](CITATION.cff). The contributor
and upstream acknowledgments are in [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md).
Project-authored
software and documentation are distributed under [Apache-2.0](LICENSE). The
implementation depends on external datasets and pretrained model providers;
see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and
[`code/model_provenance.json`](code/model_provenance.json). No external data or
weights are bundled here.

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before changing the implementation.
This repository uses strict type checking, typed array aliases, and multiline
Google-style docstrings. Training outputs and caches must remain generated
artifacts, not source changes.

## Releases and software metadata

See [CHANGELOG.md](CHANGELOG.md) for version history and the repository's
[releases](https://github.com/Thavarshan/frozen-vision-self-training-code/releases)
for source archives and release notes. Software metadata is maintained in
[pyproject.toml](pyproject.toml), [CITATION.cff](CITATION.cff), and
[codemeta.json](codemeta.json). The [NOTICE](NOTICE) records project attribution.
