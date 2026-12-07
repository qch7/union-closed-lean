#!/usr/bin/env python3
"""Check the Lean source rules that Palomar's verifier applies (PalomarPolicy, CONTRIBUTING.md,
"Lean source requirements"):

* every regular `.lean` file uses the module system (the first non-comment token is `module`);
  `lakefile.lean` is exempt from this rule;
* every `.lean` file has at most 10,000 physical lines (blank and comment lines count);
* no `.lean` symlinks; `.git` and `.lake` are skipped;
* `Challenge.lean` stays within 1,000 lines and 100 KiB (warning above 300 lines / 32 KiB).

Usage: python check_lean_sources.py [root]      (default: the parent of this script's directory)
Exit code 1 if any rule is violated.
"""
import re
import sys
from pathlib import Path

MAX_LINES = 10_000
SKIP = {".git", ".lake"}


def strip_leading_comments(text):
    """Drop whitespace, `--` line comments and (non-doc) `/- ... -/` block comments before the header."""
    i, n = 0, len(text)
    while i < n:
        if text[i].isspace():
            i += 1
        elif text.startswith("--", i):
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
        elif text.startswith("/-", i) and not text.startswith("/-!", i) and not text.startswith("/--", i):
            depth, i = 1, i + 2
            while i < n and depth:
                if text.startswith("/-", i):
                    depth, i = depth + 1, i + 2
                elif text.startswith("-/", i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
        else:
            break
    return text[i:]


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    bad = []
    count = 0
    for p in sorted(root.rglob("*.lean")):
        if SKIP & set(p.relative_to(root).parts):
            continue
        count += 1
        rel = p.relative_to(root)
        if p.is_symlink():
            bad.append(f"{rel}: symlink")
            continue
        data = p.read_bytes()
        text = data.decode("utf-8")
        lines = text.count("\n") + (0 if text.endswith("\n") or not text else 1)
        if lines > MAX_LINES:
            bad.append(f"{rel}: {lines} lines (> {MAX_LINES})")
        if p.name != "lakefile.lean" and not re.match(r"module(\s|$)", strip_leading_comments(text)):
            bad.append(f"{rel}: does not start with `module`")
        if p.name == "Challenge.lean":
            if lines > 1000 or len(data) > 100 * 1024:
                bad.append(f"{rel}: Challenge too large ({lines} lines, {len(data)} bytes)")
            elif lines > 300 or len(data) > 32 * 1024:
                print(f"warning: {rel}: Challenge above the preferred size ({lines} lines, {len(data)} bytes)")
    print(f"checked {count} .lean files under {root}")
    for b in bad:
        print("VIOLATION", b)
    print("OK" if not bad else f"{len(bad)} violation(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
