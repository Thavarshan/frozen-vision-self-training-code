# Datasets and partitions

## Supported inputs

The registered dataset identifiers are `cifar10`, `cifar100`, `eurosat`, and
`cub200`. The registered frozen encoders are `dinov2_vitb14`, `dino_vitb16`,
and `clip_vitb16`. The exact image dimensions, normalization, embedding widths,
and currently declared model providers are recorded in
[`../../code/model_provenance.json`](../../code/model_provenance.json).

The loaders may download original datasets and model weights when they are not
already cached. The project does not redistribute either. Review upstream
dataset and model terms before downloading or using those materials, especially
for uses outside research and education. Refer to
[`../../THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md) for the boundary
between project source and external inputs.

## Training and held-out partitions

For CIFAR datasets, the official training split is the classifier-training
pool. The implementation selects a fixed number of labelled rows per class
from that pool using the run seed. The remaining rows are the unlabelled pool
for pseudo-label training. Both supervised-only and self-training arms must
use the same labelled indices for a paired run.

The official CIFAR test pool is divided into validation and final test
positions by a deterministic stratified partition. EuroSAT uses a deterministic
stratified 80/20 training/held-out split because its loader has no official
partition. CUB uses the dataset's supplied train/test metadata. Validation
examples are used for checkpoint selection; final test labels are read only
for the selected model's final evaluation.

Generated partition indices are stored under `results/splits/`. A research
checkout may supply its reviewed historical split files via the runner's
`--split-dir` option. If no file exists, the implementation generates the
documented deterministic partition and writes it to the selected split
directory. Do not overwrite reviewed split files during a reproduction run.

## Labelled subset selection

The labelled subset is stratified by class and seeded independently for each
run. The RNG, class traversal order, and dataset label vector affect the
selected positions. The complement becomes the unlabelled pool. The run record
stores hashes of the labelled and unlabelled index arrays so a resume checks
that the inputs still match.

These rules describe the current implementation. They do not establish that
any separately reported historical run used the same dataset bytes, upstream
weights, or partition files unless its provenance record contains those
identities.
