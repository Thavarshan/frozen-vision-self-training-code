# Troubleshooting

## Cache rejected

Read the validator error and compare dataset, backbone, sample counts, feature
dimension, model metadata, and recorded checksums. Re-extract the full cache
when the source identity or feature bytes are uncertain. Use
`--allow-legacy-cache` only for a reviewed old cache without integrity
metadata; the runner records this exception in each new run.

## Model or dataset download failed

Confirm network access and provider availability, then check disk space and the
provider's current download instructions. The loaders use their declared
upstream providers; the project does not mirror restricted data or weights.
For sharded extraction, all jobs must use the same dataset ordering, backbone,
source revision, and transform.

## Shards cannot be combined

Run the shard validator and confirm the exact expected count. A missing range,
duplicate range, wrong labels, altered file, or provenance mismatch prevents
combination. Rerun the missing or invalid shard into a clean temporary
directory rather than appending files from separate extraction attempts.

## Existing result cannot be resumed

The result path may contain a historical record without a provenance manifest,
or its cache, configuration, split, code, or environment identity may differ.
Preserve the file, review the difference, and use a new unique tag for an
intentionally distinct run. Do not use force to turn a different execution
into the old record.

## Training or profiling is slow

The feature encoder is used during extraction; classifier training uses cached
features. Confirm that a valid cache exists before training, select the intended
device, limit CPU threads where needed, and run one explicit cell before
dispatching a large matrix. Profiling pretrained backbones is separate from
the synthetic CI test suite.
