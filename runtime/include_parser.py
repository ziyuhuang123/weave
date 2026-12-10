"""Strict ``<weave/...>`` include parser with a recursive SHA-256 closure.

Rules
  * ``#include <weave/...>`` is the only way to include V1 code.  It is resolved inside the
    supplied include roots and recursed; a dangling name or a cycle is an error.
  * ``#include <cutlass/...>``, ``<cuda/...>`` or any other angle include is an external
    dependency: recorded, never recursed, never resolved here.
  * ``#include "..."`` is rejected: V1 headers have no local-include escape hatch.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

INCLUDE_WEAVE = re.compile(r"^#include <weave/([A-Za-z0-9_./-]+)>$")
ANY_INCLUDE = re.compile(r"^\s*#\s*include\b(.*)$")


@dataclass(frozen=True)
class IncludeClosure:
    source: Path
    files: tuple[Path, ...]
    digests: dict[str, str]
    external: tuple[str, ...]
    sha256: str

    @property
    def headers(self) -> tuple[Path, ...]:
        return tuple(path for path in self.files if path != self.source)


def _label(path: Path, roots: Sequence[Path]) -> str:
    resolved = path.resolve()
    for root in roots:
        try:
            return resolved.relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            continue
    return path.name


def _resolve(name: str, roots: Sequence[Path]) -> Path:
    for root in roots:
        candidate = Path(root) / "weave" / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"dangling include <weave/{name}>; searched {[str(r) for r in roots]}")


def parse_closure(source: str | Path, include_dirs: Sequence[str | Path]) -> IncludeClosure:
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"source not found: {source}")
    roots = [Path(d) for d in include_dirs]
    seen: dict[Path, str] = {}
    order: list[Path] = []
    stack: list[Path] = []
    external: set[str] = set()

    def visit(path: Path) -> None:
        real = path.resolve()
        if real in stack:
            chain = " -> ".join(p.name for p in (*stack, real))
            raise ValueError(f"include cycle: {chain}")
        if real in seen:
            return
        text = path.read_text(encoding="utf-8", errors="replace")
        seen[real] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        order.append(path)
        stack.append(real)
        for lineno, raw in enumerate(text.splitlines(), 1):
            line = raw.rstrip("\r")
            if not ANY_INCLUDE.match(line):
                continue
            match = INCLUDE_WEAVE.match(line)
            if match is not None:
                visit(_resolve(match.group(1), roots))
                continue
            if line.lstrip().startswith('#include "'):
                raise ValueError(f"{path}:{lineno}: quoted include is not allowed: {line!r}")
            target = line.split("<", 1)[1].split(">", 1)[0] if "<" in line else line
            external.add(target)
        stack.pop()

    visit(source)
    digests = {_label(path, roots): seen[path.resolve()] for path in order}
    payload = "".join(f"{label}\0{digests[label]}\n" for label in sorted(digests))
    return IncludeClosure(source=source, files=tuple(order), digests=digests,
                          external=tuple(sorted(external)),
                          sha256=hashlib.sha256(payload.encode("utf-8")).hexdigest())