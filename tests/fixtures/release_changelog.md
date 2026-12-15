# Changelog

## [Unreleased]

- Future changes are not part of this release.

## [1.2.3] - 2026-12-07

### Changed

- **Breaking:** Checkpoints use a new format. See [migration][migration-guide].

#### Checkpoint migration

```bash
python tools/migrate_checkpoint.py \
  --output-dir migrated-checkpoints
## This heading is part of the code block.
```

### Removed

| Previous event or field | New contract |
| --- | --- |
| `cycle_start` | `topic_group_start` |

## [1.0.0] - 2020-01-01

- Older changes are not part of this release.

[migration-guide]: https://example.com/checkpoint-migration
