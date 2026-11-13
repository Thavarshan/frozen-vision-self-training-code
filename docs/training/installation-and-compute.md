# Installation and compute

## Supported Python and dependencies

The project supports Python 3.10.12 through 3.13. `uv.lock` is the reproducible
dependency resolution. Create an environment with:

```bash
uv sync --locked --extra cpu-ci --extra dev
```

The `cpu-ci` extra selects CPU wheels for PyTorch and torchvision. For a local
CUDA or other accelerator environment, install the matching PyTorch build from
the official PyTorch instructions, then install this project's remaining
dependencies using the lockfile without the CPU extra. The `clip` extra adds
OpenCLIP; the `cost` extra adds fvcore for optional cost measurements.

## Compute expectations

Feature extraction loads an image dataset and a pretrained vision backbone.
It can use substantial network bandwidth, local storage, and memory. Classifier
training operates on cached embeddings and can still require long CPU or GPU
runs. Model profiling can load the full pretrained encoders and should be
invoked separately from routine analysis.

The deterministic software checks run on CPU with synthetic arrays and mocked
dataset/model loaders. They do not require a dataset, model download, cache,
checkpoint, or trained result. `examples/synthetic_training.py` exercises a
small real training loop on generated feature matrices and deletes its
temporary checkpoints when complete.

## Generated filesystem state

By default, dataset downloads, feature caches, split indices, checkpoints, logs,
and run JSON are written beneath the implementation checkout in `data/` and
`results/`. These directories are ignored by Git. Check available disk space
before extraction; each cached dataset/backbone pair stores train and test
features plus integrity metadata.

If training is started from an external workflow, that workflow may supply a
separate split directory and collect result files into its own checkout.
The implementation source identity continues to identify this repository's
commit and source hashes.
