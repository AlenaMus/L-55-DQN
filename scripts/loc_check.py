"""Quick LOC counter that ignores blank lines and the module docstring."""
from __future__ import annotations

import sys
import tokenize
from pathlib import Path


def count_loc(path: Path) -> int:
    """Count non-blank lines, excluding the module docstring.

    Args:
        path: Path to a Python file.

    Returns:
        LOC count under the CLAUDE.md rule.
    """
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    if not lines:
        return 0

    # Find the module docstring span (if any) using tokenize.
    doc_start = doc_end = None
    try:
        with path.open("rb") as fh:
            for tok in tokenize.tokenize(fh.readline):
                if tok.type == tokenize.ENCODING:
                    continue
                if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE):
                    continue
                if tok.type == tokenize.STRING:
                    doc_start, doc_end = tok.start[0], tok.end[0]
                break
    except Exception:
        doc_start = doc_end = None

    n = 0
    for i, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        if doc_start is not None and doc_start <= i <= doc_end:
            continue
        n += 1
    return n


def main(argv: list[str]) -> int:
    """CLI: print LOC for each input path.

    Args:
        argv: Command-line arguments after the script name.

    Returns:
        Exit code.
    """
    if not argv:
        print("usage: loc_check.py <file.py> [...]", file=sys.stderr)
        return 1
    bad = 0
    for s in argv:
        p = Path(s)
        n = count_loc(p)
        flag = " (>150!)" if n > 150 else ""
        print(f"{n:4d}  {p}{flag}")
        if n > 150:
            bad += 1
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
