"""Release tools with real files and mocked subprocess I/O; no git/gh is executed."""

# ruff: noqa: PLR2004

import json
import subprocess
import sys

from pathlib import Path

import pytest
import yaml

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "release-utils"
sys.path.insert(0, str(TOOLS))

import backfill_release_notes as backfill_cli  # noqa: E402
import extract_release_notes as extractor  # noqa: E402
import prepare_release as preparation  # noqa: E402
import release_github  # noqa: E402

from changelog_utils import normalize_tag  # noqa: E402

ROOT = TOOLS.parents[1]
REPO = "owner/project"
TAG = "v1.2.3"
URL = "https://github.com/owner/project/releases/tag/v1.2.3"
NOTES = "## [1.2.3] - 2026-12-07\n\n### Added\n\n- A useful change.\n"


@pytest.fixture(autouse=True)
def forbid_external_processes(monkeypatch):
    def forbidden(*args, **kwargs):  # noqa: ARG001
        pytest.fail("External subprocess attempted; git/gh must never run in these tests")

    monkeypatch.setattr(subprocess, "run", forbidden)


@pytest.fixture
def changelog(tmp_path):
    path = tmp_path / "CHANGELOG.md"
    path.write_text(NOTES)
    return path


@pytest.fixture
def fake_github(monkeypatch):
    """Patch the actual subprocess boundary, preserving the real gh adapter."""
    calls = []
    responses = []

    def run(arguments, **kwargs):
        assert arguments[0] == "gh"
        assert kwargs == {"check": True, "capture_output": True, "text": True}
        calls.append(arguments[1:])
        assert responses, f"Unexpected GitHub call: {arguments}"
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return subprocess.CompletedProcess(arguments, 0, response, "")

    monkeypatch.setattr(subprocess, "run", run)
    return calls, responses


def details(**overrides):
    result = {
        "tagName": TAG,
        "body": "## What's Changed\n\n- Reviewed change.\n",
        "publishedAt": "2026-12-07T23:45:00Z",
        "isDraft": True,
        "url": URL,
    }
    result.update(overrides)
    return json.dumps(result)


@pytest.mark.parametrize(
    "tag", ["1.2.3", "v1.2.3", "v1.2.3-rc.1", "v0.0.0-release-test.1", "1.2.3rc1", "1.2.3+build.1"]
)
def test_tag_normalization(tag):
    assert normalize_tag(tag) == tag.removeprefix("v")


@pytest.mark.parametrize(
    "tag",
    ["Unreleased", "main", "v1.2", "--draft", "1.2.3/branch", "v1.2.3\n", "1.2.3..x", "1.2.3;echo"],
)
def test_invalid_tag(tag):
    with pytest.raises(ValueError, match="Invalid release tag"):
        normalize_tag(tag)


@pytest.mark.parametrize("tag", [TAG, "1.2.3"])
def test_exact_section(changelog, tag):
    changelog.write_text(
        "## [Unreleased]\n\n- Future.\n\n" + NOTES + "\n## [1.2.30] - 2026-12-01\n\n- Other.\n"
    )
    result = extractor.extract(changelog, tag)
    assert result.status == "available"
    assert result.body == "### Added\n\n- A useful change.\n"
    assert "Future" not in result.body and "Other" not in result.body


def test_prerelease(changelog):
    changelog.write_text(NOTES.replace("1.2.3", "1.2.3-rc.1"))
    assert extractor.extract(changelog, "v1.2.3-rc.1").status == "available"


def test_rich_markdown_and_footer_references(changelog):
    body = """### Changed

| Before | After |
| --- | --- |
| old | new |

```bash
## [9.9.9] - 2020-01-01
python tools/migrate_checkpoint.py \\
  --output-dir migrated
```

~~~text
## [1.2.3] - 2026-12-07
~~~

See [migration][guide], [shortcut], [collapsed][] and ![image][asset].
"""
    changelog.write_text(
        "## [1.2.3] - 2026-12-07\n\n"
        + body
        + "\n## [1.0.0] - 2020-01-01\n\n- Old.\n\n[guide]: https://example.com/migrate\n[shortcut]: https://example.com/short\n[collapsed]: https://example.com/collapsed\n[asset]: https://example.com/image.png\n[unused]: https://example.com/unused\n"
    )
    result = extractor.extract(changelog, TAG)
    assert result.status == "available"
    assert body.strip() in result.body
    for name in ["guide", "shortcut", "collapsed", "asset"]:
        assert f"[{name}]: https://" in result.body
    assert "[unused]:" not in result.body


@pytest.mark.parametrize(
    "heading",
    [
        "## [1.2.3]",
        "## 1.2.3 - 2026-12-07",
        "### [1.2.3] - 2026-12-07",
        "## [v1.2.3] - 2026-12-07",
        "## [1.2.3] - 2026-02-30",
        "## [1.2.3] - tomorrow",
    ],
)
def test_malformed_requested_section_is_invalid(changelog, heading):
    changelog.write_text(heading + "\n\n- Intended curated notes.\n")
    assert extractor.extract(changelog, TAG).status == "invalid"


@pytest.mark.parametrize(
    "body",
    [
        "",
        "\n",
        "### Added\n\n### Fixed\n",
        "<!-- TODO -->\n### Added\n",
        "<!--\n## [1.2.3] - 2026-12-07\n-->\n",
    ],
)
def test_empty_section_is_invalid(changelog, body):
    changelog.write_text("## [1.2.3] - 2026-12-07\n\n" + body)
    assert extractor.extract(changelog, TAG).status == "invalid"


def test_duplicate_section_is_invalid(changelog):
    changelog.write_text(NOTES + "\n" + NOTES)
    assert "Duplicate" in extractor.extract(changelog, TAG).reason


def test_unclosed_fence_is_invalid(changelog):
    changelog.write_text(NOTES + "\n```bash\n## [1.0.0] - 2020-01-01\n")
    assert "Unclosed" in extractor.extract(changelog, TAG).reason


def test_unfamiliar_category_is_allowed(changelog):
    changelog.write_text(NOTES.replace("### Added", "### Highlights"))
    assert extractor.extract(changelog, TAG).status == "available"


def test_missing_file(tmp_path):
    assert extractor.extract(tmp_path / "absent", TAG).status == "missing"


def test_missing_section_reports_unreleased(changelog):
    changelog.write_text("## [Unreleased]\n\n- Future work.\n" + NOTES.replace("1.2.3", "1.0.0"))
    result = extractor.extract(changelog, TAG)
    assert result.status == "missing"
    assert "Unreleased contains entries" in result.reason
    assert not result.body


def test_partial_match_is_missing(changelog):
    changelog.write_text(NOTES.replace("1.2.3", "1.2.30"))
    assert extractor.extract(changelog, TAG).status == "missing"


@pytest.mark.parametrize("kind", ["directory", "encoding", "permission"])
def test_unreadable_input_is_invalid(tmp_path, monkeypatch, kind):
    path = tmp_path / "input"
    if kind == "directory":
        path.mkdir()
    elif kind == "encoding":
        path.write_bytes(b"\xff\xfe")
    else:

        def denied(*args, **kwargs):  # noqa: ARG001
            raise PermissionError("denied")

        monkeypatch.setattr(Path, "read_text", denied)
    assert extractor.extract(path, TAG).status == "invalid"


@pytest.mark.parametrize("contents", ["## [Unreleased]\n", "## [1.2.3]\n"])
def test_no_stale_output_on_missing_or_invalid(changelog, tmp_path, contents):
    changelog.write_text(contents)
    output = tmp_path / "notes.md"
    output.write_text("stale notes")
    result = extractor.write_extraction(changelog, TAG, output)
    assert result.status != "available"
    assert not output.exists()


def test_cli_contract(changelog, tmp_path, monkeypatch, capsys):
    output = tmp_path / "notes.md"
    monkeypatch.setattr(sys, "argv", ["extract", str(changelog), TAG, str(output)])
    assert extractor.main() == 0
    assert json.loads(capsys.readouterr().out)["status"] == "available"
    assert output.read_text().startswith("### Added")
    changelog.unlink()
    assert extractor.main() == 3
    assert json.loads(capsys.readouterr().out)["status"] == "missing"
    changelog.write_text("## [1.2.3]\n- Broken\n")
    assert extractor.main() == 2
    assert json.loads(capsys.readouterr().out)["status"] == "invalid"


def test_input_cannot_be_output(changelog):
    with pytest.raises(ValueError, match="differ"):
        extractor.write_extraction(changelog, TAG, changelog)
    assert changelog.read_text() == NOTES


@pytest.mark.parametrize("curated", [True, False])
def test_prepare_two_sources(changelog, tmp_path, fake_github, monkeypatch, capsys, curated):
    calls, responses = fake_github
    if not curated:
        changelog.write_text("## [Unreleased]\n\n- Future changes.\n")
    responses.extend(["[[]]", URL, details()])
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    output = tmp_path / "notes.md"
    assert preparation.prepare(REPO, TAG, changelog, output) == URL
    create = calls[1]
    assert create[:3] == ["release", "create", TAG]
    assert "--draft" in create and "--verify-tag" in create
    assert create[create.index("--title") + 1] == TAG
    assert ("--notes-file" in create) == curated
    assert ("--generate-notes" in create) != curated
    assert URL in summary.read_text()
    if not curated:
        assert "Unreleased contains entries" in summary.read_text()
        assert "::warning::" in capsys.readouterr().out


def test_existing_release_preserves_notes_even_if_changelog_invalid(
    changelog, tmp_path, fake_github
):
    calls, responses = fake_github
    changelog.write_text("## [1.2.3]\n")
    responses.append(json.dumps([[], [{"tag_name": TAG, "html_url": URL}]]))
    assert preparation.prepare(REPO, TAG, changelog, tmp_path / "notes") == URL
    assert len(calls) == 1


def test_invalid_notes_never_create_release(changelog, tmp_path, fake_github):
    calls, responses = fake_github
    changelog.write_text("## [1.2.3]\n\n- Intended notes.\n")
    responses.append("[[]]")
    with pytest.raises(release_github.ReleaseError, match="Malformed"):
        preparation.prepare(REPO, TAG, changelog, tmp_path / "notes")
    assert len(calls) == 1


@pytest.mark.parametrize("stage", ["list", "create", "verify"])
def test_operational_failure_never_falls_back(changelog, tmp_path, fake_github, stage):
    calls, responses = fake_github
    failure = subprocess.CalledProcessError(1, ["gh"], stderr="authentication/network failure")
    responses.extend(
        {"list": [failure], "create": ["[[]]", failure], "verify": ["[[]]", URL, failure]}[stage]
    )
    with pytest.raises(release_github.ReleaseError, match="GitHub CLI failed"):
        preparation.prepare(REPO, TAG, changelog, tmp_path / "notes")
    assert all("--generate-notes" not in call for call in calls)


def test_generated_note_creation_failure(changelog, tmp_path, fake_github):
    calls, responses = fake_github
    changelog.unlink()
    responses.extend(["[[]]", subprocess.CalledProcessError(1, ["gh"], stderr="generation failed")])
    with pytest.raises(release_github.ReleaseError, match="generation failed"):
        preparation.prepare(REPO, TAG, changelog, tmp_path / "notes")
    assert len(calls) == 2 and "--generate-notes" in calls[1]


@pytest.mark.parametrize("override", [{"body": ""}, {"isDraft": False}, {"tagName": "v9.9.9"}])
def test_verify_created_draft(changelog, tmp_path, fake_github, override):
    _, responses = fake_github
    responses.extend(["[[]]", URL, details(**override)])
    with pytest.raises(release_github.ReleaseError):
        preparation.prepare(REPO, TAG, changelog, tmp_path / "notes")


def test_backfill_preserves_unreleased_and_old_entries():
    text = "# Changelog\n\n## [Unreleased]\n\n- Future work.\n\n## [1.0.0] - 2020-01-01\n\n- Original.\n\n[1.0.0]: https://example.com/old\n"
    result = backfill_cli.backfill(
        text, TAG, "2026-12-07T23:45:00Z", "## What's Changed\n\n- Reviewed.\n", URL
    )
    assert result.index("## [Unreleased]") < result.index("## [1.2.3]") < result.index("## [1.0.0]")
    assert "- Future work." in result and "- Original." in result
    assert "### What's Changed\n\n- Reviewed." in result
    assert "[1.0.0]: https://example.com/old" in result
    assert f"[1.2.3]: {URL}" in result


def test_backfill_older_release_goes_after_newer_section():
    text = (
        "# Changelog\n\n## [Unreleased]\n\n- Future.\n\n"
        + NOTES.replace("1.2.3", "2.0.0")
        + "\n[2.0.0]: https://example.com/new\n"
    )
    result = backfill_cli.backfill(text, TAG, "2026-01-01T00:00:00Z", "- Old notes.", URL)
    assert result.index("## [2.0.0]") < result.index("## [1.2.3]") < result.index("[2.0.0]:")


def test_backfill_orders_same_day_versions(capsys):
    text = "# Changelog\n\n## [2.0.0] - 2026-12-07\n\n- Newer notes.\n"
    result = backfill_cli.backfill(text, TAG, "2026-12-07T23:45:00Z", "- Older notes.", URL)
    assert result.index("## [2.0.0]") < result.index("## [1.2.3]")
    assert "review their order" in capsys.readouterr().err


def test_backfill_orders_same_day_newer_version_before_older():
    text = "# Changelog\n\n## [1.0.0] - 2026-12-07\n\n- Older notes.\n"
    result = backfill_cli.backfill(text, TAG, "2026-12-07T23:45:00Z", "- Newer notes.", URL)
    assert result.index("## [1.2.3]") < result.index("## [1.0.0]")


def test_backfill_warns_when_same_day_versions_cannot_be_compared(capsys):
    text = "# Changelog\n\n## [1.2.3-release-test.1] - 2026-12-07\n\n- Notes.\n"
    result = backfill_cli.backfill(text, TAG, "2026-12-07T23:45:00Z", "- Notes.\n", URL)
    assert result.index("## [1.2.3-release-test.1]") < result.index("## [1.2.3]")
    assert "cannot be compared" in capsys.readouterr().err


def test_backfill_preserves_fenced_headings_and_date():
    body = "## What's Changed\n\n```bash\n## literal\npython migrate.py\n```\n"
    result = backfill_cli.backfill("", TAG, "2026-12-08T00:30:00+01:00", body, URL)
    assert "## [1.2.3] - 2026-12-07" in result
    assert "```bash\n## literal\npython migrate.py\n```" in result
    assert "## [Unreleased]" in result


@pytest.mark.parametrize("text", [NOTES, NOTES.replace("## [1.2.3]", "## 1.2.3"), NOTES + NOTES])
def test_backfill_never_replaces_existing_version(text):
    with pytest.raises(ValueError, match="already exists"):
        backfill_cli.backfill(text, TAG, "2026-12-07T00:00:00Z", "- New notes", URL)


@pytest.mark.parametrize(
    "text, body", [("```\n", "- Notes"), ("", "```\n"), ("", "<!-- empty -->")]
)
def test_backfill_invalid_markdown(text, body):
    with pytest.raises(ValueError):
        backfill_cli.backfill(text, TAG, "2026-12-07T00:00:00Z", body, URL)


@pytest.mark.parametrize("write", [True, False])
def test_backfill_cli_preview_and_write(changelog, fake_github, monkeypatch, capsys, write):
    calls, responses = fake_github
    changelog.write_text("# Changelog\n\n## [Unreleased]\n\n- Future.\n")
    original = changelog.read_text()
    responses.append(details(isDraft=False))
    arguments = ["backfill", TAG, "--repo", REPO, "--changelog", str(changelog)]
    monkeypatch.setattr(sys, "argv", arguments + ([] if write else ["--dry-run"]))
    assert backfill_cli.main() == 0
    assert len(calls) == 1 and calls[0][:2] == ["release", "view"]
    assert (changelog.read_text() != original) == write
    assert "+## [1.2.3] - 2026-12-07" in capsys.readouterr().out
    if write:
        assert extractor.extract(changelog, TAG).status == "available"


@pytest.mark.parametrize(
    "override", [{"isDraft": True}, {"publishedAt": None}, {"body": ""}, {"tagName": "wrong"}]
)
def test_backfill_rejects_unpublished_or_invalid_release(
    changelog, fake_github, monkeypatch, override
):
    _, responses = fake_github
    release = json.loads(details(isDraft=False))
    release.update(override)
    responses.append(json.dumps(release))
    original = changelog.read_text()
    monkeypatch.setattr(
        sys, "argv", ["backfill", TAG, "--repo", REPO, "--changelog", str(changelog)]
    )
    assert backfill_cli.main() == 1
    assert changelog.read_text() == original


def test_fixture_migration_content_survives_extraction():
    fixture = ROOT / "tests/fixtures/release_changelog.md"
    result = extractor.extract(fixture, TAG)
    assert result.status == "available"
    expected_body = fixture.read_text().split("## [1.2.3] - 2026-12-07\n", 1)[1]
    expected_body = expected_body.split("\n## [1.0.0]", 1)[0].strip("\n")
    assert result.body == (
        expected_body + "\n\n[migration-guide]: https://example.com/checkpoint-migration\n"
    )


def test_workflow_configuration_and_publishing_tag():
    workflow = yaml.load(
        (ROOT / ".github/workflows/prepare-release.yml").read_text(),
        Loader=yaml.BaseLoader,  # noqa: S506 - BaseLoader constructs strings only
    )
    assert list(workflow["on"]) == ["workflow_dispatch"]
    assert workflow["permissions"] == {"contents": "write"}
    assert workflow["concurrency"]["cancel-in-progress"] == "false"
    steps = workflow["jobs"]["prepare"]["steps"]
    checkout = next(step for step in steps if step.get("with", {}).get("path") == "release-source")
    assert checkout["with"]["ref"] == "refs/tags/${{ inputs.release_tag }}"
    assert checkout["with"]["persist-credentials"] == "false"
    run = steps[-1]["run"]
    assert '"$RELEASE_TAG"' in run and '"$RELEASE_REPOSITORY"' in run
    assert (
        "release-source/CHANGELOG.md" in run
        and "release-tooling/tools/release-utils/prepare_release.py" in run
    )
    publish = yaml.load(
        (ROOT / ".github/workflows/publish.yml").read_text(),
        Loader=yaml.BaseLoader,  # noqa: S506 - BaseLoader constructs strings only
    )
    assert publish["on"]["release"]["types"] == ["published"]
    checkout = publish["jobs"]["pypi-publish"]["steps"][0]
    # No explicit branch ref overrides checkout's release-event ref/tag behavior.
    assert "ref" not in checkout.get("with", {})


def test_multiline_references_and_shortcut_images(changelog):
    changelog.write_text(
        '## [1.2.3] - 2026-12-07\n\nSee [guide] and ![asset].\n\n## [1.0.0] - 2020-01-01\n\n- Old.\n\n[guide]:\n  https://example.com/migrate\n  "Migration title"\n[asset]: https://example.com/image.png\n'
    )
    result = extractor.extract(changelog, TAG)
    assert '[guide]:\n  https://example.com/migrate\n  "Migration title"' in result.body
    assert "[asset]: https://example.com/image.png" in result.body


def test_indented_code_is_preserved(changelog):
    changelog.write_text("## [1.2.3] - 2026-12-07\n\n    python migrate.py\n")
    assert extractor.extract(changelog, TAG).body == "    python migrate.py\n"


def test_unclosed_fence_cannot_hide_intended_section(changelog):
    changelog.write_text("## [Unreleased]\n\n```\n" + NOTES)
    assert extractor.extract(changelog, TAG).status == "invalid"


@pytest.mark.parametrize("raw", ["bad JSON", "{}", "[{}]", '[["invalid"]]'])
def test_bad_release_listing_is_operational_failure(fake_github, raw):
    _, responses = fake_github
    responses.append(raw)
    with pytest.raises(release_github.ReleaseError, match="release-list"):
        preparation.existing_release(REPO, TAG)


def test_backfill_read_failure_does_not_write(changelog, fake_github, monkeypatch):
    _, responses = fake_github
    responses.append(subprocess.CalledProcessError(1, ["gh"], stderr="network error"))
    original = changelog.read_text()
    monkeypatch.setattr(
        sys, "argv", ["backfill", TAG, "--repo", REPO, "--changelog", str(changelog)]
    )
    assert backfill_cli.main() == 1
    assert changelog.read_text() == original


def test_backfill_existing_reference_and_crlf_are_preserved():
    text = "# Changelog\r\n\r\n## [Unreleased]\r\n\r\n- Future.\r\n\r\n[1.2.3]: https://example.com/compare\r\n"
    result = backfill_cli.backfill(text, TAG, "2026-12-07T00:00:00Z", "- Reviewed.", URL)
    assert "[1.2.3]: https://example.com/compare\r\n" in result
    assert result.count("[1.2.3]:") == 1
    assert "\n" not in result.replace("\r\n", "")


@pytest.mark.parametrize(
    "body", ["```bash\n```\n", '### Added\n\n[ref]:\n  https://example.com\n  "Title"\n']
)
def test_empty_fences_and_reference_only_sections_are_empty(changelog, body):
    changelog.write_text("## [1.2.3] - 2026-12-07\n\n" + body)
    assert extractor.extract(changelog, TAG).status == "invalid"


def test_atomic_backfill_write_failure_preserves_original(changelog, fake_github, monkeypatch):
    _, responses = fake_github
    responses.append(details(isDraft=False))
    changelog.write_text("# Changelog\n\n## [Unreleased]\n\n- Future.\n")
    original = changelog.read_bytes()

    def fail_replace(*args, **kwargs):  # noqa: ARG001
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    monkeypatch.setattr(
        sys, "argv", ["backfill", TAG, "--repo", REPO, "--changelog", str(changelog)]
    )
    assert backfill_cli.main() == 1
    assert changelog.read_bytes() == original
    assert list(changelog.parent.iterdir()) == [changelog]


def test_backfill_rejects_ambiguous_ordering():
    text = NOTES.replace("1.2.3", "1.0.0").replace("2026-12-07", "2020-01-01") + NOTES.replace(
        "1.2.3", "2.0.0"
    )
    with pytest.raises(ValueError, match="reverse chronological"):
        backfill_cli.backfill(text, TAG, "2026-12-07T00:00:00Z", "- Reviewed.", URL)


def test_unexpected_extractor_error_never_falls_back(changelog, tmp_path, fake_github, monkeypatch):
    calls, responses = fake_github
    responses.append("[[]]")

    def broken(*args, **kwargs):  # noqa: ARG001
        raise RuntimeError("unexpected extraction error")

    monkeypatch.setattr(preparation, "write_extraction", broken)
    with pytest.raises(RuntimeError, match="unexpected extraction"):
        preparation.prepare(REPO, TAG, changelog, tmp_path / "notes")
    assert len(calls) == 1
