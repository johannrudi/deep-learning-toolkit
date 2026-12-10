"""Test that the maintained docs cite only paths that exist.

- maintained docs: `README.md`, the `AGENTS.md` files, the guides, and `src/`
- plans and release notes: snapshots, so their paths are not checked
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Maintained docs as globs relative to the root
MAINTAINED = [
    "README.md",
    "AGENTS.md",
    "docs/AGENTS.md",
    "docs/guides/**/*.md",
    "docs/dev/guides/**/*.md",
    "src/**/*.py",
]

# Markdown links `[text](target)` and reference definitions `[label]: target`
LINK = re.compile(r"\]\(([^()\s]+)\)|^\[[^\]^][^\]]*\]:\s*(\S+)", re.MULTILINE)

# Paths in backticks that start at `docs/`
CITED = re.compile(r"`(docs/[^`\s]+)`")

# Fenced code blocks and inline code, which are not prose
FENCE = re.compile(r"^(```|~~~)[^\n]*\n.*?^\1", re.MULTILINE | re.DOTALL)
CODE = re.compile(r"`[^`\n]*`")

# URL schemes, which mark a link as external
SCHEME = re.compile(r"[a-z][a-z0-9+.-]*:")


def docs() -> list[Path]:
    """List the maintained docs.

    Returns:
        The existing files that match `MAINTAINED`.
    """
    found = {p for pattern in MAINTAINED for p in ROOT.glob(pattern) if p.is_file()}
    return sorted(found)


def missing(path: Path) -> list[str]:
    """Find the paths that a doc cites but that do not exist.

    - relative links: resolved from the doc's directory, in Markdown prose only
    - backticked `docs/` paths: resolved from the root; a `*` matches as a glob
    - paths with placeholders (`<`, `{`, `$`, `…`) or a final `/`: skipped as patterns

    Args:
        path: The doc to check.

    Returns:
        The cited paths that do not exist.
    """
    text = path.read_text(encoding="utf-8")
    found = []

    # check relative links in Markdown prose
    if path.suffix == ".md":
        text = FENCE.sub("", text)
        for m in LINK.finditer(CODE.sub("", text)):
            target = (m.group(1) or m.group(2) or "").split("#")[0]
            if not target or SCHEME.match(target):
                continue
            if not (path.parent / target).exists():
                found.append(target)

    # check backticked paths from the root
    for m in CITED.finditer(text):
        cited = m.group(1)
        if cited.endswith("/") or any(c in cited for c in "<>{}$…"):
            continue
        if "*" in cited:
            exists = any(ROOT.glob(cited))
        else:
            exists = (ROOT / cited).exists()
        if not exists:
            found.append(cited)

    return found


@pytest.mark.parametrize("path", docs(), ids=lambda p: str(p.relative_to(ROOT)))
def test_doc_links(path: Path) -> None:
    """Test that a maintained doc cites only paths that exist."""
    found = missing(path)
    rel = path.relative_to(ROOT)
    assert not found, f"expected existing paths in {rel}, got missing {found}"
