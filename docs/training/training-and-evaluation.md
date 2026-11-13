# Training and evaluation

## Run configuration

The unified runner supports a registered dataset, backbone, label budget,
training configuration, and one or more non-negative seeds:

```bash
uv run python code/run_experiment.py \
  --dataset cifar100 --backbone dinov2_vitb14 \
  --budget 25 --config full --seeds 42 123 456
```

This command can download a dataset or model, build a missing feature cache,
train a classifier, create checkpoints and logs, and write one result JSON per
seed. Use `--dry-run` for a tier only after reviewing its requested scope.
`--quiet` suppresses progress output but does not change the stored training
log. Use a unique `--tag` for variants; `--set` overrides require an explicit
tag so they cannot silently replace canonical results.

## Two training arms

The supervised-only arm trains a classifier on the labelled frozen embeddings.
The self-training arm applies the registered pseudo-label recipe to
unlabelled embeddings and updates an exponential-moving-average (EMA) teacher.
The image encoder remains frozen; gradients update the classifier head. The
configuration registry in `code/ssl_lib/configs.py` is authoritative for
defaults and named ablations.

The implementation keeps teacher and student state distinct. EMA updates
parameters and buffers from the student after optimizer steps; checkpoint
selection evaluates the configured model on validation embeddings. Final test
labels are not used to select epochs. A no-validation-selection configuration
uses its final epoch rather than validation-based best-checkpoint selection.
These implementation details are recorded in the training history and result
provenance.

## Resume and overwrite safety

Before training, the runner builds a provenance manifest containing the run
identity, validated configuration, cache fingerprint, partition/index hashes,
implementation revision and source hashes, and environment identity. An
existing modern result is skipped only when this manifest matches exactly.
Conflicting files fail instead of being silently overwritten. Historical
records that do not contain sufficient provenance are preserved and are not
implicitly accepted as a resumable modern run.

Review the destination and free space before running. Each run may write a
selected checkpoint, a log, and a JSON record under `results/`.
