# Preparing a release

`CHANGELOG.md` is the curated record. Release preparation reads it from an existing
tag, creates a **draft**, and never changes the repository. The existing publication
workflow uploads to PyPI only after a maintainer publishes the GitHub Release.

## Before tagging

1. Review `Unreleased`, including breaking changes and migration instructions.
   Pick the version and release date, and ensure package version metadata agrees.
2. Move the entries to `## [VERSION] - YYYY-MM-DD`, **without the tag's leading `v`.**
   Restore an empty `## Unreleased` above it. Use the Keep a Changelog categories;
   migration subheadings belong below the relevant category, at level four or deeper.
3. Update or add a link under `Unreleased` comparing the new tag to `HEAD`.
   Commit and merge before creating and pushing the tag.

   > [!NOTE]
   > The workflow does not automatically add a comparison link to curated draft
   > notes. If needed, include it in the version section, for example:

   ```markdown
   **Full Changelog**: [v1.2.2...v1.2.3](https://github.com/nolabs-ai/deepfabric/compare/v1.2.2...v1.2.3)
   ```

4. Optionally, check extraction locally before tagging:

   ```sh
   python tools/release-utils/extract_release_notes.py CHANGELOG.md v1.2.3 /tmp/deepfabric-release-notes.md
   ```

   Inspect the output, particularly migration commands and reference links. Use
   absolute documentation links. The extractor preserves reference definitions
   but does not resolve relative URLs, check remote links, or judge note completeness.

## Prepare and publish

After pushing the tag, open the **Actions** page, select **Prepare Draft Release**
from the workflows, and click **Run workflow**. Choose the branch containing the
intended workflow and enter a Git tag that has already been pushed. The workflow
must exist on the default branch to appear in Actions. A missing Git tag fails the run.

The workflow prepares the draft based on the notes available for the tag:

| Changelog status | Preparation behavior |
| --- | --- |
| Valid section for the tag | Create a draft with the curated notes. |
| File or version section missing | Warn and create a draft with GitHub-generated notes. |
| Invalid or empty section | Fail without creating a release; correct the notes. |

- Tags require three numeric components, an optional `v`, optional prerelease
  suffix (such as `-rc.1` or `rc1`), and optional `+build` metadata; maximum
  length is 128 characters.
- Use level-two version headings. Duplicate sections, invalid dates, unclosed
  fences, and unreadable changelogs fail the run. `Unreleased` is never used as
  a substitute for a missing version.
- Preparation does not modify the changelog.

The job summary contains a link to the release draft it creates. Review the release notes,
then publish the draft manually. Publication triggers the PyPI and Tools-SDK Docker
workflows.

## Backfill a published release

After publishing a release without curated notes, run the backfill script locally
to add the final release notes to the changelog:

```sh
# Preview; reads GitHub but does not modify the changelog.
python tools/release-utils/backfill_release_notes.py v1.2.3 --repo OWNER/REPO --dry-run

# Fetch again and apply locally; review the displayed diff before committing.
python tools/release-utils/backfill_release_notes.py v1.2.3 --repo OWNER/REPO
```

The script preserves existing entries and refuses duplicate versions, ambiguous
date ordering, and unclosed fences. For releases on the same date, it uses version
order where possible and warns you to review the result. Authenticated GitHub CLI
(`gh`) with read access and the project's Python dependencies are required.

Review headings, comparison links, and any overlap with `Unreleased`, then commit
the result through a separate PR. Backfill does not change the published tag.
