"""Quote matching shared by `critic` and `citation_checker`.

It follows the scorer's rule (`arena/scorer.py`, `_supports`): a claim is a
quotation only if it sits inside ONE LINE of a document, compared after NFC,
casefolding and whitespace collapsing. Comparing raw strings instead would
delete correct claims from a real model that only changes the letter case.

Nothing here rewrites a claim. The most it does is TRIM characters off both
ends, and a substring of the model's own text is still the model's text.
"""

from __future__ import annotations

import unicodedata

#: Shorter fragments are never credited as support.
MIN_QUOTE_CHARS = 12

#: Decoration a model wraps around a quote: spaces, quote marks, list markers,
#: bold or code markers and closing punctuation, then the code points of the
#: bullet, the long dashes, curly quotes, angle quotes and the ellipsis.
EDGES = " \t\r\n\"'`*-.,;:!?" + "".join(
    map(chr, (0x2022, 0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0xAB, 0xBB, 0x2026))
)


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def sources(ctx, text: str) -> list[str]:
    """Ids of documents this run has seen that say `text` on one line.

    Best evidence first: documents fetched in full, then documents that only
    appeared in an observation (a search hit, or a fetch we had to clean).
    """
    quote = norm(text)
    if len(quote) < MIN_QUOTE_CHARS or ctx.corpus is None:
        return []
    seen = ctx.observed_text
    if quote not in norm(seen):
        return []
    matches = [
        doc
        for doc in ctx.corpus.docs
        if any(quote in norm(line) for line in doc.body.splitlines())
    ]
    full = [doc.doc_id for doc in matches if doc.body in seen]
    partial = [
        doc.doc_id for doc in matches if doc.body not in seen and doc.doc_id in seen
    ]
    return full + partial


def quotation(ctx, text: str) -> tuple[str, list[str]]:
    """`text`, or its trimmed form, with the documents quoting it.

    Returns `("", [])` when no document the run has seen says it.
    """
    for candidate in (text, text.strip(EDGES)):
        found = sources(ctx, candidate)
        if found:
            return candidate, found
    return "", []


def cited_ids(claims: list) -> list[str]:
    """The `citations` list that matches `claims`."""
    return sorted(
        {
            claim["doc_id"]
            for claim in claims
            if isinstance(claim, dict)
            and isinstance(claim.get("doc_id"), str)
            and claim["doc_id"]
        }
    )
