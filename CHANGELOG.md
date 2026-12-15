# Changelog

## Unreleased

The main generation, checkpoint, and reporting changes were delivered in [#683](https://github.com/nolabs-ai/deepfabric/pull/683) and [#686](https://github.com/nolabs-ai/deepfabric/pull/686).

### Added

- `generation.topic_sample_mode` to select `independent`, `sequential`, or `bulk` generation.
  - `independent` mode preserves the previous sample-generation behavior and remains the default.
  - `sequential` generation uses previously successful samples from the same topic as context.
  - `bulk` generation collects seeds or complete records for all samples in one request, depending on `shared_scope`.
  - In test generations, `sequential` and `bulk` improved diversity when generating multiple samples per topic.
  - See [Sample Generation Modes](https://deepfabric.readthedocs.io/en/latest/dataset-generation/sampling-modes/) for illustrations and details.
- `generation.shared_scope` to select `seed` (the default) or `full` sharing for sequential or bulk modes.
  - `seed`: sequential context contains only prior user requests or configured seed-field values; bulk collects these seeds together, then completes each separately.
  - `full`: sequential context contains prior complete samples; bulk generates complete records together in one request.
- Keyword-only `num_samples` that takes precedence over previous `num_steps`; existing callers can still use `num_steps * batch_size`.
- Custom prompt template files using `{{ }}` variables for topic generation, topic expansion, and sample generation, including sequential follow-up samples.
- Opt-in prompt tracing and dry-run previews to review prompts before sending them to providers.
- Provider-observed token reporting, with session totals and cumulative usage across checkpoint resumes.
- Optional run reports with generation metrics, configuration provenance, and topic/output mappings. Reports include template paths and hashes.
- Output collision choices for checkpoints, topics, and datasets, collected at startup before any files are cleared.
- Automatic numeric suffixes (`_1`, `_2`, etc.) for output files when filenames are already in use. Failure exports, run reports, and prompt traces use this by default without prompting.
- `--overwrite` to replace existing topic and dataset files on successful save without prompting. Failed or stopped runs save partial datasets under a new filename.
- Retry export protection: a retry replaces its previous dataset export only if the file still matches its saved size and SHA-256 hash; otherwise, it uses a new filename.

#### Release tooling

- A manually triggered workflow to prepare draft releases from the tagged changelog,
  with GitHub-generated notes as a fallback.
- A local script to backfill published release notes into the changelog.

### Changed

- Topic-based sample generation assigns each topic its full sample quota in one pass instead of revisiting topics across cycles.
- Built-in prompt templates are now stored in individual files.
- Graph nodes are indexed by UUID for lookup. ([#678](https://github.com/nolabs-ai/deepfabric/pull/678))
- Tool-generation retries receive validation errors, including missing executions and strict execution-limit violations, as feedback across independent, sequential, and bulk/seed modes. ([#692](https://github.com/nolabs-ai/deepfabric/pull/692))
- `--retry-failed` implies `--resume` and processes both outstanding slots and failures. When only failures remain, the checkpoint menu defaults to retrying them.
- **Breaking for Python event consumers:** Callers that interpret progress events from `create_data_with_events()` or `create_data_with_events_async()` must update for topic allocation and slot outcomes (see the event mapping under Removed). There is no compatibility adapter or deprecation period. Standard CLI use and Python callers that only consume the final dataset require no updates for this event-format change. ([#683](https://github.com/nolabs-ai/deepfabric/pull/683))

#### Breaking: Checkpoint format and migration

- Checkpoint format changes from version 4 to version 5, recording the exact allocation plan and identifying sample slots by `(topic_uuid, sample_ordinal)`. ([#683](https://github.com/nolabs-ai/deepfabric/pull/683))
- Resume now rejects target or topic-plan changes.
- Version-4 checkpoints cannot resume directly. Start fresh in a separate checkpoint directory or migrate offline from a source checkout:

```bash
python tools/migrate_checkpoint.py \
  --checkpoint-dir old-checkpoints \
  --config original-config.yaml \
  --topics original-topics.json \
  --output-dir migrated-checkpoints
```

- Migration requires the original configuration and saved topics, and writes to a new destination without modifying the originals.
- Migration reconstructs the target with legacy batch rounding but cannot independently verify the original settings.
- See the [migration documentation](https://deepfabric.readthedocs.io/en/latest/dataset-generation/configuration/#migrating-version-4-checkpoints) for details.

### Removed

- **Breaking for Python event consumers:** Removed legacy cycle events and fields from the public generation event stream. ([#683](https://github.com/nolabs-ai/deepfabric/pull/683))

| Previous event or field | New contract |
| --- | --- |
| `cycle_start` and `cycle_complete` | Removed; use `topic_group_start` for admission, per-slot `batch_complete` for progress, and lifecycle events for the outcome; no group-completion event is emitted. |
| `cycles_needed`, `final_cycle_size`, and cycle-completion summaries | Replaced by `generation_start` fields: `generation_mode="topic_allocation"`, `target`, `unique_topics`, `selected_topics`, `base_quota`, and `remainder`. |
| Cycle-derived concurrency and progress | Use `concurrency` or `batch_size`, `group` and `total_groups` on `topic_group_start`, and slot outcome counts. |

**Additional Python event field changes:**

- Topic-mode `generation_start` renames `previously_completed` to `previously_processed`.
- `base_quota` and `remainder` now describe allocation across available topics.
- Completion events add `new_samples` and `new_failures` alongside cumulative counts.

### Fixed

- Fixed explicit sample targets being rounded up to a multiple of `batch_size`. The final batch can contain fewer topics or samples to match the requested target.
- Fixed missing ancestry context for interior graph nodes. Generation now receives the full root-to-node path, following the first parent when a node has multiple parents. ([#678](https://github.com/nolabs-ai/deepfabric/pull/678))
- `num_samples: auto` now counts the same graph topics used for sample generation, following first-parent traversal. ([#681](https://github.com/nolabs-ai/deepfabric/pull/681))
- Checkpoints are retained when a completed run has failed samples, allowing those slots to be retried after completion without regenerating successful samples.
- Fixed resume discovery to use the configured checkpoint directory. Checkpoint choices occur before generating or saving topics.
- Fixed custom-schema generation ignoring the configured temperature, including zero, on initial attempts and retries.

**Full Changelog**: [v4.13.0...HEAD](https://github.com/nolabs-ai/deepfabric/compare/v4.13.0...HEAD)

## v4.13.0 and earlier

Changelogs for [v4.13.0](https://github.com/nolabs-ai/deepfabric/releases/tag/v4.13.0)
and [earlier releases](https://github.com/nolabs-ai/deepfabric/releases) are available on GitHub.
