"""Create a draft from extractor outcomes. The workflow first checks out the tag."""

from __future__ import annotations

import argparse
import html
import json
import os
import sys

from pathlib import Path

from changelog_utils import normalize_tag
from extract_release_notes import write_extraction
from release_github import ReleaseError, gh, release_details, validate_repository


def existing_release(repository: str, tag: str) -> str | None:
    # A successful paginated list distinguishes absence from auth/network errors.
    raw = gh("api", f"repos/{repository}/releases", "--paginate", "--slurp")
    try:
        pages = json.loads(raw)
        if not isinstance(pages, list) or any(not isinstance(page, list) for page in pages):
            raise ValueError("Expected an array of release pages")
        releases = [release for page in pages for release in page]
        if any(not isinstance(release, dict) for release in releases):
            raise ValueError("Expected release objects")
        return next(
            (release["html_url"] for release in releases if release["tag_name"] == tag), None
        )
    except (ValueError, TypeError, KeyError) as exc:
        raise ReleaseError("GitHub returned invalid release-list JSON") from exc


def report(tag: str, source: str, reason: str, url: str) -> None:
    print(f"{source}: {reason}\n{url}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write(
                f"## Release preparation: {html.escape(tag)}\n\n"
                f"Notes source: **{source}**\n\n{html.escape(reason)}\n\n"
                f"[Review release]({url})\n"
            )


def prepare(repository: str, tag: str, changelog: Path, output: Path) -> str:
    validate_repository(repository)
    normalize_tag(tag)
    url = existing_release(repository, tag)
    if url:
        report(tag, "existing release", "Notes preserved; no changes made.", url)
        return url
    result = write_extraction(changelog, tag, output)
    if result.status == "invalid":
        raise ReleaseError(result.reason)
    arguments = [
        "release",
        "create",
        tag,
        "--repo",
        repository,
        "--verify-tag",
        "--draft",
        "--title",
        tag,
    ]
    if result.status == "available":
        source = "curated changelog"
        arguments.extend(["--notes-file", str(output)])
    elif result.status == "missing":
        source = "GitHub-generated notes"
        escaped = result.reason.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::warning::{escaped}")
        arguments.append("--generate-notes")
    else:
        raise ReleaseError(f"Unexpected extractor outcome: {result.status}")
    gh(*arguments)
    release = release_details(repository, tag)
    if release.get("isDraft") is not True:
        raise ReleaseError("Created release is not a draft; inspect it on GitHub")
    url = release["url"]
    report(tag, source, result.reason, url)
    return url


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--changelog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        prepare(args.repo, args.tag, args.changelog, args.output)
    except (ReleaseError, OSError, ValueError) as exc:
        print(f"Release preparation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
