"""Extract a version body. Exit 0=available, 3=missing, 2=invalid; stdout is JSON."""

from __future__ import annotations

import argparse
import json
import sys

from dataclasses import asdict, dataclass
from pathlib import Path

from changelog_utils import (
    append_references,
    atomic_write,
    has_content,
    heading_version,
    normalize_tag,
    parse_document,
    section_end,
    validate_release_heading,
)


@dataclass
class Extraction:
    status: str
    reason: str
    body: str = ""


def extract(path: Path, tag: str) -> Extraction:  # noqa: PLR0911
    """Classify expected format failures; operational surprises still raise."""
    version = normalize_tag(tag)
    try:
        document = parse_document(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Extraction("missing", f"Changelog file does not exist: {path}")
    except (OSError, UnicodeError) as exc:
        return Extraction("invalid", f"Cannot read changelog: {exc}")
    matches = [h for h in document.headings if heading_version(h) == version]
    if len(matches) > 1:
        return Extraction("invalid", f"Duplicate sections for {version}")
    if not matches:
        unreleased = [
            h for h in document.headings if h.text.casefold() in {"unreleased", "[unreleased]"}
        ]
        populated = any(
            has_content("".join(document.lines[h.line + 1 : section_end(document, h)]))
            for h in unreleased
        )
        if document.unclosed_fence is not None:
            hidden = parse_document("".join(document.lines[document.unclosed_fence + 1 :]))
            if any(heading_version(h) == version for h in hidden.headings):
                return Extraction("invalid", f"Unclosed code fence obscures section {version}")
        reason = f"No section for {version}"
        if populated:
            reason += "; Unreleased contains entries and was not used"
        return Extraction("missing", reason)
    heading = matches[0]
    try:
        validate_release_heading(heading, version)
    except ValueError as exc:
        return Extraction("invalid", str(exc))
    end = section_end(document, heading)
    if document.unclosed_fence is not None and heading.line < document.unclosed_fence < end:
        return Extraction("invalid", f"Unclosed code fence in section {version}")
    body = "".join(document.lines[heading.line + 1 : end]).strip("\r\n") + "\n"
    if not has_content(body):
        return Extraction("invalid", f"Empty section for {version}")
    return Extraction(
        "available", f"Curated notes for {version}", append_references(body, document.references)
    )


def write_extraction(path: Path, tag: str, output: Path) -> Extraction:
    if path.resolve() == output.resolve():
        raise ValueError("Output must differ from changelog input")
    output.unlink(missing_ok=True)
    result = extract(path, tag)
    if result.status == "available":
        atomic_write(output, result.body)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("changelog", type=Path)
    parser.add_argument("tag")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        result = write_extraction(args.changelog, args.tag, args.output)
    except (OSError, ValueError) as exc:
        result = Extraction("invalid", str(exc))
    print(json.dumps({key: value for key, value in asdict(result).items() if key != "body"}))
    return {"available": 0, "missing": 3, "invalid": 2}[result.status]


if __name__ == "__main__":
    sys.exit(main())
