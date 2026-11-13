# Feature extraction and cache integrity

## Cache layout

Feature caches are stored under
`data/features/<dataset>/<backbone>/` and contain `train.npz`, `test.npz`, and
metadata. Each archive stores feature matrices, integer labels, class names,
feature width, model identity, and source fingerprint. Features are float32
arrays with shape `[number_of_examples, feature_dimension]`; labels are
one-dimensional integer arrays aligned row-for-row with those features.

The cache validator checks expected sample counts, shape, dtype, finite values,
metadata identity, and checksums. A modern cache must also match the model and
source provenance. Older checksum-free caches are rejected unless the caller
explicitly supplies `--allow-legacy-cache`; accepting one is recorded in the
result provenance and should be a conscious, documented choice.

## Whole-dataset extraction

The unified runner can create a missing cache before training:

```bash
uv run python code/run_experiment.py \
  --extract cifar100 --backbone dinov2_vitb14
```

This downloads data or model weights when needed, so it is an explicit
compute/network operation. Check provider terms and the available disk space
before starting.

## Sharded extraction

Workflow helpers divide an ordered dataset into non-overlapping contiguous
ranges. Run each shard with the same dataset and backbone:

```bash
uv run python code/extract_shard.py \
  --dataset cifar10 --backbone dinov2_vitb14 \
  --shard 0 --num-shards 4 --out /tmp/fvs-shards
```

Repeat with shard indices `1`, `2`, and `3`, retaining all generated NPZ files
in the output directory. Validate the expected shard filenames and then combine:

```bash
uv run python code/ci_validate_shards.py \
  --directory /tmp/fvs-shards --shard-count 4
uv run python code/extract_shard.py \
  --combine /tmp/fvs-shards \
  --dataset cifar10 --backbone dinov2_vitb14
```

Combination verifies exact interval coverage, label agreement, and matching
model/source identities before writing the standard cache. Missing, duplicate,
overlapping, corrupt, or mismatched shards stop the operation. Do not treat a
partially combined directory as a usable cache.
