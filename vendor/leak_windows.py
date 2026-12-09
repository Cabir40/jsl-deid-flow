"""Cut a de-identified note into overlapping windows for the PHI leak check (steps/audit.py): each window is scored by
the guard model, and a note is flagged when any window's P(leak) is over the threshold. Long notes hide a lone leak, so
short windows find more leaks with fewer false alarms than whole notes.

Windows are about `size` characters, cut at a line break, else a sentence end, else a space, and each one overlaps the
previous by `overlap` characters, so an identifier cut by a window edge is also seen whole in the next window.
Placeholders (<NAME>, [**...**], ***) are never cut in half.
"""
from __future__ import annotations

import re

PLACEHOLDER = re.compile(r"<[A-Z_]{2,30}>|\[\*\*[^\]]*\*\*\]|\*{3,}")


def mask(text: str, spans) -> str:
    out, pos = [], 0
    for s, e, lab in sorted((int(x[0]), int(x[1]), str(x[2]).upper()) for x in spans):
        if s < pos:                                  # overlapping span: extend the current mask
            continue
        out += [text[pos:s], f"<{lab}>"]
        pos = e
    return "".join(out + [text[pos:]])


def windows(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """[(start, end)] covering the text; each window starts `overlap` chars before the previous one ended."""
    protected = [(m.start(), m.end()) for m in PLACEHOLDER.finditer(text)]
    inside = lambda p: any(a < p < b for a, b in protected)
    out, start, n = [], 0, len(text)
    while start < n:
        end = min(n, start + size)
        if end < n:
            lo = start + size // 2
            for pat in ("\n", ". ", " "):
                cut = text.rfind(pat, lo, end)
                while cut > lo and inside(cut + len(pat)):
                    cut = text.rfind(pat, lo, cut)
                if cut > lo:
                    end = cut + len(pat)
                    break
        if text[start:end].strip():
            out.append((start, end))
        if end >= n:
            break
        nxt = max(start + 1, end - overlap)
        sp = text.find(" ", nxt, end)                # start the next window on a word boundary
        start = sp + 1 if sp != -1 else nxt
        while inside(start) and start < end:
            start += 1
    return out
