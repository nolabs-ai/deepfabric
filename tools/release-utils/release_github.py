"""GitHub CLI boundary shared by preparation and backfill; mocked in local tests."""

from __future__ import annotations

import json
import re
import subprocess


class ReleaseError(Exception):
    """An operational failure; never eligible for generated-note fallback."""


def validate_repository(repository: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Repository must be OWNER/REPO")


def gh(*arguments: str) -> str:
    try:
        result = subprocess.run(  # noqa: S603
            ["gh", *arguments],  # noqa: S607
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise ReleaseError("GitHub CLI (gh) is required") from exc
    except subprocess.CalledProcessError as exc:
        raise ReleaseError(f"GitHub CLI failed: {exc.stderr.strip() or exc}") from exc
    return result.stdout.strip()


def release_details(repository: str, tag: str) -> dict:
    raw = gh(
        "release",
        "view",
        tag,
        "--repo",
        repository,
        "--json",
        "tagName,body,publishedAt,isDraft,url",
    )
    try:
        release = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ReleaseError("GitHub returned invalid release JSON") from exc
    if not isinstance(release, dict) or release.get("tagName") != tag:
        raise ReleaseError("GitHub returned a different release tag")
    if not isinstance(release.get("body"), str) or not release["body"].strip():
        raise ReleaseError("Release notes are empty")
    if not isinstance(release.get("url"), str) or not release["url"].startswith("https://"):
        raise ReleaseError("Release URL is missing or invalid")
    return release
