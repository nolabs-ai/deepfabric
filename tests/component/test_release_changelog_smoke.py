"""Smoke-check the live changelog format without asserting editorial content."""

import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/release-utils"))

from changelog_utils import (  # noqa: E402
    RELEASE_HEADING,
    RELEASE_LEVEL,
    has_content,
    parse_document,
    section_end,
)
from extract_release_notes import extract  # noqa: E402


def test_repository_changelog_extracts_without_format_errors(tmp_path):
    source = ROOT / "CHANGELOG.md"
    text = source.read_text()
    document = parse_document(text)
    # Check whichever versions are present; neither release numbers nor prose are fixed.
    for heading in document.headings:
        match = RELEASE_HEADING.fullmatch(heading.text)
        if heading.level == RELEASE_LEVEL and match:
            result = extract(source, match[1])
            assert result.status == "available", result.reason
        if heading.level == RELEASE_LEVEL and heading.text.casefold() in {
            "unreleased",
            "[unreleased]",
        }:
            end = section_end(document, heading)
            body = "".join(document.lines[heading.line + 1 : end])
            if not has_content(body):
                continue  # An empty Unreleased section after a release is valid.
            lines = document.lines.copy()
            lines[heading.line] = "## [0.0.0-changelog-smoke] - 2000-01-01\n"
            copy = tmp_path / "CHANGELOG.md"
            copy.write_text("".join(lines))
            result = extract(copy, "0.0.0-changelog-smoke")
            assert result.status == "available", result.reason
