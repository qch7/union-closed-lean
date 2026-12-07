#!/usr/bin/env python3
"""Port `lean/UCFormal/*.lean` to Lean's module system (required by Palomar).

Mechanical rule, applied to every file that does not already start with `module`:

    import A                         module
    import B             ==>
    <rest>                           public import A
                                     public import B

                                     @[expose] public section
                                     <rest>

* `public import` keeps the whole dependency interface visible downstream.
* `@[expose] public section` makes every declaration public and exposes the *bodies* of definitions,
  which the `decide +kernel` checks in other modules need in order to unfold the checkers.
* Nothing else in the file is touched: namespaces, `set_option`, proofs stay byte-for-byte.

Usage:  python port_to_module.py <dir-with-lean-files> [--check]
        --check only lists files that would change (exit 1 if any).
The generators in `generators/` emit the same header via `module_header()` so that regenerating
reproduces the ported files exactly.
"""
import sys
from pathlib import Path

SECTION = "@[expose] public section"


def module_header(imports):
    """Header text for a ported file: `module`, public imports, public exposed section."""
    out = ["module", ""]
    if imports:
        out += [f"public import {m}" for m in imports]
        out += [""]
    out += [SECTION]
    return "\n".join(out)


def port(text):
    if text.lstrip().startswith("module"):
        return text  # already ported
    lines = text.split("\n")
    i = 0
    imports = []
    while i < len(lines) and lines[i].startswith("import "):
        imports.append(lines[i][len("import "):].strip())
        i += 1
    rest = "\n".join(lines[i:])
    return module_header(imports) + "\n" + rest


def main():
    root = Path(sys.argv[1])
    check = "--check" in sys.argv[2:]
    changed = []
    for p in sorted(root.rglob("*.lean")):
        if ".lake" in p.parts:
            continue  # dependencies and build state
        # byte-exact: the repo stores files as-is (`* -text`)
        raw = p.read_bytes().decode("utf-8")
        new = port(raw)
        if new != raw:
            changed.append(p)
            if not check:
                p.write_bytes(new.encode("utf-8"))
    print(f"{'would change' if check else 'changed'} {len(changed)} file(s)")
    sys.exit(1 if (check and changed) else 0)


if __name__ == "__main__":
    main()
