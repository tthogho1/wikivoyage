"""Place hierarchy for the ``ancestors`` field: follow ``is_part_of`` from page to page.

Wikivoyage's ``{{IsPartOf|...}}`` names only the direct parent (Ishigaki → "Yaeyama Islands"). The
assemble stage resolves the whole chain over every stage-1 page, nearest first:

    Ishigaki → ["Yaeyama Islands", "Okinawa", "Japan", "East Asia", "Asia"]

so a search can select every place inside Okinawa, at any depth, with one
``array_contains(ancestors, "Okinawa")`` filter. A parent that has no page of its own (page type not
extracted, or a red link) is still added, and the chain stops there.
"""
from __future__ import annotations

from typing import Iterable, Optional

MAX_DEPTH = 16  # = max_capacity of the ancestors field


def title_key(title: Optional[str]) -> str:
    """MediaWiki title equivalence: underscores are spaces, runs of spaces collapse, the first letter is
    case-insensitive."""
    t = " ".join((title or "").replace("_", " ").split())
    return t[:1].upper() + t[1:]


def parent_map(pages: Iterable[dict]) -> dict[str, tuple[str, str]]:
    """title key → (title as written on its page, its is_part_of)."""
    out: dict[str, tuple[str, str]] = {}
    for p in pages:
        title = p.get("title") or ""
        key = title_key(title)
        if key:
            out[key] = (title, p.get("is_part_of") or "")
    return out


def ancestors(title: Optional[str], is_part_of: Optional[str], parents: dict[str, tuple[str, str]],
              max_depth: int = MAX_DEPTH) -> list[str]:
    """Parents of ``title``, nearest first, using each parent's page title spelling when it has a page.
    Stops at a parent without a page, at a cycle, or after ``max_depth`` names."""
    out: list[str] = []
    seen = {title_key(title)}
    cur = is_part_of
    while cur and len(out) < max_depth:
        key = title_key(cur)
        if not key or key in seen:
            break
        seen.add(key)
        entry = parents.get(key)
        if entry is None:
            out.append(" ".join(cur.replace("_", " ").split()))
            break
        out.append(entry[0])
        cur = entry[1]
    return out
