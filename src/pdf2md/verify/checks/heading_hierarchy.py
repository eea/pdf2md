"""Check: the source document's heading outline survives, in order, in the .qmd.

Uses the source PDF's bookmark outline (PyMuPDF get_toc()) as the reference heading
sequence and compares it against the ATX headings (#, ##, ###…) in the .qmd. Warns when
the heading count differs significantly, when outline entries are missing from the .qmd,
or when the sections that do survive appear out of their source order."""

import bisect
import difflib
import re
from functools import lru_cache

from .. import CheckResult, Finding, register
from ..textutil import normalize

try:
    import pymupdf as fitz  # PyMuPDF
    _FITZ_AVAILABLE = True
except ImportError:
    _FITZ_AVAILABLE = False

# ATX headings; excludes fenced-code and YAML lines by stripping frontmatter first
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_FRONTMATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)
# a heading count within this fraction of the source is "close enough"
_COUNT_TOLERANCE = 0.25
_MAX_LISTED = 30


@lru_cache(maxsize=8)
def _source_toc_titles(pdf_str: str, mtime: float) -> tuple:
    """Normalized outline heading titles from the source PDF, in document order."""
    doc = fitz.open(pdf_str)
    try:
        toc = doc.get_toc(simple=True)  # [[level, title, page], …]
    finally:
        doc.close()
    return tuple(normalize(t[1]) for t in toc if normalize(t[1]))


def _try_source_titles(ctx) -> tuple:
    if not (_FITZ_AVAILABLE and ctx.original_pdf and ctx.original_pdf.exists()):
        return ()
    try:
        return _source_toc_titles(str(ctx.original_pdf), ctx.original_pdf.stat().st_mtime)
    except Exception:
        return ()


def _qmd_headings(qmd_text: str) -> list:
    body = _FRONTMATTER_RE.sub("", qmd_text, count=1)
    out = []
    for m in _HEADING_RE.finditer(body):
        # drop Quarto anchor attrs ("Scope {#sec-1-2}") — they'd pollute matching
        t = normalize(re.sub(r"\{[^}]*\}", " ", m.group(2)))
        if t:
            out.append(t)
    return out


def _fuzzy(text: str) -> str:
    """A normalized heading key with section numbering removed, so the source
    outline ("1 structural and layout challenges") and the .qmd ("1. Structural
    and Layout Challenges" or an unnumbered "Structural and Layout Challenges")
    reduce to the same comparable form. Assumes `text` is already normalize()d."""
    return re.sub(r"\s+", " ", re.sub(r"\d+", " ", text)).strip()


def _similar(a: str, b: str) -> bool:
    """True when two fuzzy heading keys denote the same heading — exact match,
    containment (one title is a prefix/subset of the other), or a small edit
    distance relative to length."""
    if not a or not b:
        return False
    if a == b:
        return True
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    # containment, but only when the shorter key is substantial enough that a
    # substring match is meaningful (guards against tiny keys matching anything)
    if len(short) >= 6 and short in long:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


def _lis_length(seq: list) -> int:
    """Length of the longest strictly-increasing subsequence."""
    tails = []
    for x in seq:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)


@register
class HeadingHierarchyCheck:
    name = "heading_hierarchy"

    def applicable(self, ctx) -> bool:
        return bool(ctx.qmd_text) and bool(_try_source_titles(ctx))

    def run(self, ctx) -> CheckResult:
        toc_titles = list(_try_source_titles(ctx))
        qmd_titles = _qmd_headings(ctx.qmd_text)

        findings = []

        # ── map each source heading to its position in the .qmd, tolerant of
        #    section-number and punctuation differences. Each .qmd heading is claimed
        #    AT MOST ONCE: ATBDs repeat a title across sections ("4.2 Retrieval
        #    algorithm", "5.2 …"), and _fuzzy strips the section number, so plain
        #    first-match sent every copy to the FIRST .qmd occurrence — reading as huge
        #    false reordering (measured: 24 "reordered" on one doc, all artefact).
        #    Matching the first UNUSED occurrence gives the Kth source copy the Kth
        #    .qmd copy, in order; excess source copies (more than the .qmd has) are
        #    missing. Consuming positions also avoids the cascade that a monotonic
        #    pointer would cause (it inflates the missing count instead). ──
        qmd_keys = [_fuzzy(t) for t in qmd_titles]
        matched_positions = []
        missing = []
        used = set()
        for title in toc_titles:
            key = _fuzzy(title)
            pos = next((i for i, q in enumerate(qmd_keys)
                        if i not in used and _similar(key, q)), None)
            if pos is None:
                missing.append(title)
            else:
                matched_positions.append(pos)
                used.add(pos)
        for title in missing[:_MAX_LISTED]:
            findings.append(Finding(f"source heading missing from the .qmd: “{title}”",
                                    "warn", "headings"))
        if len(missing) > _MAX_LISTED:
            findings.append(Finding(f"… and {len(missing) - _MAX_LISTED} more", "info"))

        # ── ordering: headings that must move to restore source order ──
        reordered = len(matched_positions) - _lis_length(matched_positions)
        if reordered:
            findings.append(Finding(
                f"{reordered} surviving heading(s) appear out of their source order",
                "warn", "headings"))

        # ── count mismatch: only a DEFICIT matters. The .qmd having MORE headings than
        #    the bookmark outline is normal — the converter adds finer sub-headings the
        #    outline omits (measured: 53 vs 41 on an ATBD, all legitimate). That is
        #    structure gained, not lost; warn only on a real shortfall vs the outline. ──
        deficit = len(toc_titles) - len(qmd_titles)
        if deficit > max(1, int(len(toc_titles) * _COUNT_TOLERANCE)):
            findings.append(Finding(
                f"source outline has {len(toc_titles)} heading(s) but the .qmd has only "
                f"{len(qmd_titles)}", "warn", "headings"))

        status = "warn" if findings else "ok"
        summary = (f"{len(qmd_titles)} heading(s); {len(missing)} missing, "
                   f"{reordered} reordered vs the source outline")
        # terse line leads with the reliable, actionable signal (missing count);
        # "reordered" is noisy so it's the fallback only when nothing is missing
        if missing:
            problem = f"{len(missing)} heading{'s' if len(missing) != 1 else ''} missing"
        elif reordered:
            problem = f"{reordered} heading(s) out of order"
        else:
            problem = "heading count differs from source"
        return CheckResult(
            self.name, status, summary,
            problem=problem if findings else None,
            metric=f"{len(qmd_titles)} headings, {reordered} reordered",
            findings=findings,
        )
