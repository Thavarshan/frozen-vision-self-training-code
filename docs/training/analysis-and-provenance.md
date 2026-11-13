# Statistical analysis and provenance

## Analysis inputs and output paths

Analysis commands read generated result JSON from `results/` by default. Use
`--results-root` to point them at another result tree. For example, write
recomputed summaries outside the inputs:

```bash
uv run python code/compute_stats.py \
  --results-root /path/to/reviewed/results \
  --output-dir /tmp/fvs-analysis
uv run python code/noval_stats.py \
  --results-root /path/to/reviewed/results \
  --output-dir /tmp/fvs-analysis
uv run python code/make_figures.py \
  --results-root /path/to/reviewed/results \
  --output-dir /tmp/fvs-figures
```

Omitting output paths is read-only. Complete paired analysis validates the
registered primary cell and seed design before calculating summaries. The
opt-in `--allow-incomplete` mode is exploratory; it records partial family
sizes, skips unsupported tests, and does not write into the input result tree.

## Paired design and multiplicity

Each paired observation is the self-training accuracy minus supervised-only
accuracy for the same dataset, backbone, budget, seed, and labelled subset.
Screening and confirmatory seed groups remain separate. Benjamini–Hochberg
adjustment is performed within the registered family for each stage; it must
not be recomputed across an arbitrary subset unless the analysis is explicitly
marked exploratory.

The summary reports paired differences in percentage points, confidence
intervals, paired tests, and (where configured) equivalence tests. A failed or
incomplete design must not be described as complete evidence. These outputs
are statistical summaries and do not establish a causal mechanism.

## Provenance boundaries

Result JSON records contain a hashed manifest. The source fingerprint identifies
the implementation commit and hashes the runner, library, dependency manifests,
and model-provenance file. The cache fingerprint identifies the feature bytes
and extraction metadata. Partition and labelled-subset hashes identify sample
membership without placing private dataset labels in the manifest.

Runs dispatched from the private research repository also record a
`workflow_context` with the exact parent-workflow commit and implementation
commit. Feature-cache `meta.json` records this same context when extraction is
dispatched by a research workflow; shard combination rejects a different parent
revision before committing the cache. The research workflow collector requires
both values in training results to match its checked-out revisions before it
merges uploaded JSON into private results. A direct local run has no
parent-workflow revision unless `--orchestrator-revision` is explicitly
supplied.

Missing historical identities remain unknown. A new source commit or source
hash is not evidence that an old run used that implementation. Never edit old
result provenance to make it appear to match a new code revision.
