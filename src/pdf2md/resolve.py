"""Pass-2 post-processing on the converter's raw .qmd output.

Deterministic, local cleanup: resolve FIG_n tokens to real image paths, normalize
frontmatter to satisfy validate_qmd_files.py, and a handful of HTML-table fixes
for the HTML→Typst path.
"""

import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

# body figure: ![caption](FIG_3). Alt may be EMPTY — the prompt itself instructs
# "![](FIG_n)" for caption-less figures, so `.+?` left those tokens unresolved.
_FIG_IMG_RE = re.compile(r"!\[(.*?)\]\s*\.?\s*\(\s*(FIG_(\d+))[^)]*\)")
# figure inside a raw-HTML table cell: <img src="FIG_3" …> (whole tag captured, so
# an unresolvable token can be replaced by a marker instead of a broken <img>)
_FIG_HTML_RE = re.compile(r'(<img\b[^>]*\bsrc\s*=\s*["\'])\s*(FIG_(\d+))\s*(["\'][^>]*/?>)', re.IGNORECASE)


def _rel(file_name: str, qmd_path: Path, media_dirname: str) -> str:
    """Relative (Unix-style) path from the .qmd to a media file."""
    return f"{media_dirname}/{file_name}"


_FIG_LABEL_RE = re.compile(r"^\s*(fig(?:ure)?\.?\s*\d+|table\s*\d+)", re.I)


def _ensure_caption_label(caption: str, detection_caption: str) -> str:
    """Keep the figure's 'Figure N' label. The converter often writes a descriptive
    alt ('MODIS tile layout …') and drops the label, so with plain ![](img) (no Quarto
    crossref) the figure renders unnumbered. Detection captured the label verbatim
    ('Figure 1. MODIS tile layout …'), so prepend it when the alt lacks one."""
    if _FIG_LABEL_RE.match(caption):
        return caption
    m = _FIG_LABEL_RE.match(detection_caption or "")
    if not m:
        return caption
    label = m.group(1).rstrip(". ")
    return f"{label}. {caption}" if caption else label


def resolve_fig_tokens(body: str, figures: list, qmd_path: Path, media_dirname: str) -> tuple:
    """Replace FIG_n image tokens with real media paths.

    figures is the detections.json "figures" list (dicts with fig_id + file).
    Returns (resolved_body, report); report keys: resolved (swapped to a real
    image), hallucinated (FIG_n with no matching crop), unreferenced (detected
    but never cited).
    """
    by_id = {f["fig_id"]: f for f in figures if f.get("fig_id")}
    resolved, hallucinated, referenced = [], [], set()

    def _sub(m):
        caption, token, _num = m.group(1), m.group(2), m.group(3)
        referenced.add(token)
        fig = by_id.get(token)
        if fig and fig.get("file"):
            resolved.append(token)
            rel = _rel(fig["file"], qmd_path, media_dirname)
            return f"![{_ensure_caption_label(caption, fig.get('caption', ''))}]({rel})"
        # referenced but no matching detection; leave a render-safe marker
        hallucinated.append(token)
        marker = f"figure not found: {caption}" if caption else f"figure not found ({token})"
        log.warning("Converter referenced %s with no matching detection; marker inserted", token)
        return f"*⚠ {marker}*"

    def _sub_html(m):
        prefix, token, _num, suffix = m.group(1), m.group(2), m.group(3), m.group(4)
        referenced.add(token)
        fig = by_id.get(token)
        if fig and fig.get("file"):
            resolved.append(token)
            return f"{prefix}{_rel(fig['file'], qmd_path, media_dirname)}{suffix}"
        hallucinated.append(token)
        log.warning("Converter referenced %s (in HTML) with no matching detection; "
                    "tag replaced by a marker", token)
        # a broken <img src=…> renders as a dead image box; a text marker doesn't
        return f"*⚠ figure not found ({token})*"

    new_body = _FIG_IMG_RE.sub(_sub, body)
    new_body = _FIG_HTML_RE.sub(_sub_html, new_body)

    # bare FIG_n still unresolved (odd spacing or unexpected form)
    leftover = re.findall(r"(?:\(\s*FIG_\d+\s*\)|src=[\"']\s*FIG_\d+)", new_body)
    if leftover:
        log.warning("Leftover FIG_ tokens after resolution: %s", leftover)

    unreferenced = [fid for fid in by_id if fid not in referenced]
    if unreferenced:
        log.warning(
            "%d detected figure(s) were NOT referenced by the converter: %s",
            len(unreferenced), unreferenced,
        )
        # Record in an HTML comment: visible in the .qmd source but never rendered
        # (Pandoc drops HTML comments). An unreferenced detection is often a false
        # positive (e.g. a cropped formula fragment); the verify report flags real misses.
        notes = ["<!-- figures detected in Phase 1 but not placed by the converter",
                 "     (review and place manually if any is a real figure):"]
        for fid in unreferenced:
            f = by_id[fid]
            rel = _rel(f["file"], qmd_path, media_dirname)
            cap = f.get("caption") or "(no caption)"
            notes.append(f"       {fid}: {cap} -> {rel}")
        notes.append("-->")
        new_body = new_body.rstrip() + "\n\n" + "\n".join(notes) + "\n"

    report = {
        "resolved": resolved,
        "hallucinated": hallucinated,
        "unreferenced": unreferenced,
    }
    log.info(
        "Figure tokens: %d resolved, %d unknown, %d unreferenced",
        len(resolved), len(hallucinated), len(unreferenced),
    )
    return new_body, report


# ── Adoption of model-found images ──────────────────────────────────────────────
# The converter sees rasters detection never stamped (tiny colour swatches inside
# tables, icons) and continues the FIG numbering for them. Those invented tokens
# mark where a real image belongs, so before treating them as hallucinations we
# try to crop the matching undetected raster and adopt it as a regular figure.

_ANY_FIG_RE = re.compile(r"FIG_(\d+)")
_MIN_ADOPT_PT = 3.0        # ignore sub-3pt slivers (rules, underline artifacts)
_MAX_ADOPT_FILL_PT = 150   # vector fills above this are shading/backgrounds, not swatches
_ADOPT_DPI = 200


def _plain_context(body: str, pos: int, span: int = 200) -> str:
    """Plain lowercase text preceding pos: tags/markdown stripped, whitespace folded."""
    chunk = body[max(0, pos - span):pos]
    chunk = re.sub(r"<[^>]+>", " ", chunk)
    chunk = re.sub(r"[|!\[\]()*#`>-]", " ", chunk)
    return " ".join(chunk.lower().split())


def adopt_unstamped_figures(body: str, figures: list, source_pdf: Path,
                            media_dir: Path) -> int:
    """Crop images the converter referenced beyond the detected set and add them
    to `figures` (mutated in place) so the normal resolver places them.

    Per stray token: locate its source page (context text match, falling back to
    the nearest detected token's page), then hand out that page's undetected
    rasters in reading order. Unmatched tokens are left for the marker path.
    Returns the number of figures adopted."""
    known = {f.get("fig_id") for f in figures}
    strays = []                     # (first position, fig_id) in document order
    seen = set()
    for m in _ANY_FIG_RE.finditer(body):
        fid = m.group(0)
        if fid not in known and fid not in seen:
            seen.add(fid)
            strays.append((m.start(), fid))
    if not strays or not source_pdf or not source_pdf.exists():
        return 0

    try:
        import pymupdf as fitz
    except ImportError:
        return 0
    import hashlib

    from .regions import extract_region

    page_of_known = {f["fig_id"]: f.get("page") for f in figures
                     if f.get("fig_id") and f.get("page") is not None}
    doc = fitz.open(str(source_pdf))
    try:
        page_texts = {}

        def _page_text(pno):
            if pno not in page_texts:
                page_texts[pno] = " ".join(doc[pno].get_text().lower().split())
            return page_texts[pno]

        def _locate(pos: int):
            ctx = _plain_context(body, pos)[-60:]
            if len(ctx) >= 20:
                for pno in range(doc.page_count):
                    if ctx in _page_text(pno):
                        return pno
            # fallback: page of the nearest preceding detected token
            for m in reversed(list(_ANY_FIG_RE.finditer(body, 0, pos))):
                p = page_of_known.get(m.group(0))
                if p is not None:
                    return p
            return None

        # strays grouped per located page, document order preserved
        by_page = {}
        for pos, fid in strays:
            pno = _locate(pos)
            if pno is not None and 0 <= pno < doc.page_count:
                by_page.setdefault(pno, []).append(fid)

        adopted = 0
        for pno, fids in by_page.items():
            page = doc[pno]
            detected = [fitz.Rect(f["bbox"]) for f in figures
                        if f.get("page") == pno and f.get("bbox")]

            def _free(r):
                center = fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
                return not any(d.contains(center) for d in detected)

            candidates = []
            for img in page.get_images(full=True):
                try:
                    rects = page.get_image_rects(img[0])
                except Exception:           # noqa: BLE001 — one bad xref is not fatal
                    continue
                candidates += [fitz.Rect(r) for r in rects
                               if r.width >= _MIN_ADOPT_PT and r.height >= _MIN_ADOPT_PT
                               and _free(r)]
            # colour swatches in tables are usually vector FILLS, not rasters
            # (observed: 394 fills vs 4 rasters on a palette page). Small fills
            # only — a big vector figure would have been detected and stamped.
            for dr in page.get_drawings():
                if "f" not in dr["type"]:
                    continue
                r = fitz.Rect(dr["rect"])
                if not (_MIN_ADOPT_PT <= r.width <= _MAX_ADOPT_FILL_PT
                        and _MIN_ADOPT_PT <= r.height <= _MAX_ADOPT_FILL_PT):
                    continue
                if not _free(r):
                    continue
                center = fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
                if any(c.contains(center) for c in candidates):
                    continue                # nested/duplicate fill of the same cell
                candidates.append(r)
            candidates.sort(key=lambda r: (round(r.y0), r.x0))
            for fid, rect in zip(fids, candidates):
                # same rule as the figure pipeline: copy the stored stream when the
                # rect IS one image, else render (vector swatches always render)
                data, ext, _how = extract_region(doc, page, tuple(rect), _ADOPT_DPI)
                name = f"img-{hashlib.md5(data).hexdigest()}.{ext}"
                media_dir.mkdir(parents=True, exist_ok=True)
                (media_dir / name).write_bytes(data)
                figures.append({"fig_id": fid, "file": name, "page": pno,
                                "bbox": list(rect), "rtype": "figure",
                                "origin": "adopted-from-model"})
                adopted += 1
        if adopted:
            log.info("Adopted %d model-referenced image(s) detection missed "
                     "(%d stray token(s) total)", adopted, len(strays))
        return adopted
    finally:
        doc.close()


# Zero/none border declaration in the forms the model emits, dropped from inline
# style="…". Quarto/Typst treats `border:0` inconsistently (thick black stroke,
# or "invalid border shorthand 0" warning + ignore). A borderless table is the
# ABSENCE of a border (Typst template defaults nested tables to stroke:none).
_STYLE_ATTR_RE = re.compile(r'style\s*=\s*(?P<q>["\'])(?P<body>.*?)(?P=q)', re.IGNORECASE | re.DOTALL)
_ZERO_BORDER_DECL_RE = re.compile(
    r"""
    \s*                                   # leading space
    border(?:-(?:top|right|bottom|left))? # border or border-<side>
    (?:-width)?                           # optional -width
    \s*:\s*                               # colon
    (?:                                   # a zero/none value:
        0(?:px|pt|em|rem|%)?              #   0, 0px, 0pt, …
      | none                              #   none
    )
    \s*;?                                 # optional trailing semicolon
    """,
    re.IGNORECASE | re.VERBOSE,
)


def sanitize_zero_borders(qmd_text: str) -> tuple:
    """Strip zero/`none` border declarations from inline HTML `style` attributes.

    The model emits `style="…; border:0"` on nested layout tables despite the
    prompt, and `border:0` is not a reliable "no border" in HTML→Typst. Removing
    it lets the table fall through to the template's `stroke: none` default.
    Idempotent. Returns (clean_text, count).
    """
    removed = 0

    def _clean_style(m):
        nonlocal removed
        quote, body = m.group("q"), m.group("body")
        new_body, n = _ZERO_BORDER_DECL_RE.subn("", body)
        removed += n
        new_body = re.sub(r"\s*;\s*;", ";", new_body)          # collapse double ;
        new_body = new_body.strip().strip(";").strip()
        if not new_body:
            return ""                                          # drop empty style=""
        return f"style={quote}{new_body}{quote}"

    out = _STYLE_ATTR_RE.sub(_clean_style, qmd_text)
    return out, removed


_CENTER_DECL_RE = re.compile(r"\s*text-align\s*:\s*center\s*;?", re.IGNORECASE)
_FIRST_TR_RE = re.compile(r"<tr\b.*?</tr\s*>", re.IGNORECASE | re.DOTALL)


def _top_level_table_spans(text: str) -> list:
    """(start, end) of each top-level <table>…</table>, depth-aware so a nested
    layout sub-table isn't treated as a separate table."""
    spans, depth, start = [], 0, None
    for m in re.finditer(r"<table\b|</table\s*>", text, re.IGNORECASE):
        if m.group().lower().startswith("<table"):
            if depth == 0:
                start = m.start()
            depth += 1
        else:
            depth = max(0, depth - 1)
            if depth == 0 and start is not None:
                spans.append((start, m.end()))
                start = None
    return spans


def neutralize_header_center(qmd_text: str) -> tuple:
    """Drop `text-align:center` from the first row of each top-level table.

    A centered first row (the model's header band, usually a colspan cell)
    makes pandoc push that center onto the whole HTML→Typst column-align tuple,
    centering EVERY body cell. The template already centers the header row
    (`show table.cell.where(y: 0): set align(center)`), so dropping the inline
    center lets Quarto emit `align: (auto, …)` — body cells fall back to left,
    header still centers. Nested layout tables untouched. Idempotent.
    Returns (clean_text, count).
    """
    removed = 0
    # Rewrite right-to-left so earlier spans' offsets stay valid as we mutate.
    out = qmd_text
    for start, end in reversed(_top_level_table_spans(qmd_text)):
        seg = out[start:end]
        tr = _FIRST_TR_RE.search(seg)            # first row only
        if not tr:
            continue
        new_tr, n = _CENTER_DECL_RE.subn("", tr.group(0))
        if not n:
            continue
        # tidy any style="" / "; ;" / leading-";" left behind
        new_tr = re.sub(r"\s*;\s*;", ";", new_tr)
        new_tr = re.sub(r'style\s*=\s*(["\'])\s*;?\s*\1', "", new_tr)
        removed += n
        out = out[:start] + seg[:tr.start()] + new_tr + seg[tr.end():] + out[end:]
    return out, removed


_HTML_BLOCK_RE = re.compile(r"```\{=html\}\n(?P<inner>.*?)\n```", re.DOTALL)
_CAPTION_EL_RE = re.compile(r"[ \t]*<caption\b[^>]*>(?P<text>.*?)</caption>\s*", re.DOTALL | re.IGNORECASE)

# Caption blue, matching the template's figure.caption show rule
# (`caption-blue = rgb("#3E6893")`). Hardcoded, not the template variable, so a
# bare `quarto render doc.qmd` without the _meta theme still compiles.
_TBL_CAPTION_FILL = '#3E6893'

# A trailing Pandoc attribute block (e.g. `{tbl-colwidths="[30,70]"}`) carries
# table metadata, never display text — and column widths are already encoded in
# the divider row by fix_table_colwidths, so it is redundant here. Strip it.
# ponytail: only a single trailing {...} at end-of-string; a caption that ends
# in literal braces (improbable for table titles) would be over-trimmed.
_CAPTION_ATTR_RE = re.compile(r"\s*\{[^}]*\}\s*$")


def build_tbl_caption(caption_text: str) -> str:
    """Build a `.tbl-caption` div for `caption_text` (already whitespace-collapsed).

    Raw-HTML tables can't use Quarto's pipe `: caption` (doesn't attach to
    `{=html}` blocks) or `#tbl-` crossref (auto-numbering doubles the source's
    manual "Table N:"). This plain div renders the caption verbatim in HTML, PDF
    (raw-typst `#set text` scoped to the block), and gfm (raw-typst dropped,
    plain text remains). No `#tbl-` id, so the source's own number stays.

    Returns "" when there is no visible caption text (empty, or attribute-only):
    emitting a div whose body is a bare `{...}` attribute leaves a line that
    Pandoc binds to the preceding typst fence, which flips Quarto to the jupyter
    engine and crashes the build. Callers skip an empty return.
    """
    caption_text = _CAPTION_ATTR_RE.sub("", caption_text).strip()
    if not caption_text:
        return ""
    # #set applies to the end of the ENCLOSING SCOPE, and a Quarto div does not open
    # one — a bare "#set text(fill: …)" here therefore recolours every page after the
    # first table caption. Scope it to the caption by passing the text as content.
    escaped = caption_text
    for ch in ('\\', '#', '[', ']', '*', '_', '$', '@', '<', '>', '`'):
        escaped = escaped.replace(ch, '\\' + ch)
    return (
        "::: {.tbl-caption}\n"
        "```{=typst}\n"
        f'#text(size: 9pt, fill: rgb("{_TBL_CAPTION_FILL}"))[{escaped}]\n'
        "```\n"
        ":::"
    )


def lift_html_table_captions(qmd_text: str) -> tuple:
    """Lift an HTML `<caption>` out of each raw-HTML table into a `.tbl-caption` div.

    The converter keeps the caption inside the `<table>`, but Quarto's HTML→Typst
    writer silently discards `<caption>`. Move it to a `.tbl-caption` div above
    the table (see `build_tbl_caption`). Idempotent.

    When the converter packs MULTIPLE captioned tables into one `{=html}` fence,
    the fence is split into one per table so every caption sits with its own table
    — otherwise the Typst writer renders only the first and drops the rest. Nested
    tables fall back to stacking every caption at the top rather than risk an
    unsafe split. Returns (text, count).
    """
    lifted = 0

    def _lift_one(seg):
        """(div, seg_without_caption) for the FIRST <caption> in `seg`; else (None, seg)."""
        cap = _CAPTION_EL_RE.search(seg)
        if not cap:
            return None, seg
        text = re.sub(r"\s+", " ", cap.group("text")).strip()
        if not text:
            return None, seg
        return build_tbl_caption(text), _CAPTION_EL_RE.sub("", seg, count=1)

    def _fence(body):
        return "```{=html}\n" + body.strip("\n") + "\n```"

    def _repl(m):
        nonlocal lifted
        inner = m.group("inner")
        n_caps = len(_CAPTION_EL_RE.findall(inner))
        if n_caps == 0:
            return m.group(0)
        if n_caps == 1:
            div, new_inner = _lift_one(inner)
            if div is None:
                return m.group(0)
            lifted += 1
            return f"{div}\n\n{_fence(new_inner)}"
        # multiple captioned tables: split into one fence per table when flat
        # (each </table>-delimited segment holds a single table)
        segs = [s for s in re.split(r"(?<=</table>)", inner) if s.strip()]
        if all(s.count("<table") <= 1 for s in segs):
            out = []
            for s in segs:
                div, body = _lift_one(s)
                if div is not None:
                    lifted += 1
                    out.append(f"{div}\n\n{_fence(body)}")
                else:
                    out.append(_fence(body))
            return "\n\n".join(out)
        # nested/ambiguous: stack every caption at the top, keep one fence, so
        # none is dropped when clean pairing isn't possible
        divs, new_inner = [], inner
        for _ in range(n_caps):
            d, new_inner = _lift_one(new_inner)
            if d is None:
                break
            divs.append(d)
            lifted += 1
        return "\n\n".join(divs) + f"\n\n{_fence(new_inner)}"

    return _HTML_BLOCK_RE.sub(_repl, qmd_text), lifted


# A <tr> with no <td> (whitespace/comments only). The converter emits these to
# "account for" rows covered by a rowspan, but Pandoc turns a cell-less row into
# bare commas in the Typst table (`,\n,\n,`) — a hard compile error. The row is
# redundant (earlier rowspans already fill those positions), so drop it. Pattern
# is precise so a row with a nested <table>/<td> never matches.
_EMPTY_TR_RE = re.compile(
    r"[ \t]*<tr\b[^>]*>\s*(?:<!--.*?-->\s*)*</tr\s*>\s*\n?",
    re.DOTALL | re.IGNORECASE,
)


# Cells whose rowspan reaches over a dropped row must shrink with it. Dropping the
# row alone leaves every such span one row too long, so the NEXT row lands in a
# fully-covered position: Pandoc silently discards all of its cells (data loss) and
# still emits the bare comma the drop was meant to prevent.
_TABLE_RE = re.compile(r"<table\b.*?</table\s*>", re.DOTALL | re.IGNORECASE)
_TR_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr\s*>", re.DOTALL | re.IGNORECASE)
_CELL_OPEN_RE = re.compile(r"<t[dh]\b([^>]*)>", re.IGNORECASE)
_ROWSPAN_ATTR_RE = re.compile(r'rowspan\s*=\s*["\']?(\d+)', re.IGNORECASE)


def _shrink_spans_over_empty_rows(qmd_text: str) -> str:
    """Decrement every rowspan that covers a cell-less row, per table."""
    def _fix(table_m):
        html = table_m.group(0)
        rows = list(_TR_RE.finditer(html))
        empty_rows, spans = [], []
        for ri, row in enumerate(rows):
            opens = list(_CELL_OPEN_RE.finditer(row.group(1)))
            if not opens:
                empty_rows.append(ri)
                continue
            for cell in opens:
                rs = _ROWSPAN_ATTR_RE.search(cell.group(1))
                if not rs:
                    continue
                base = row.start(1) + cell.start(1)
                spans.append({"row": ri, "n": int(rs.group(1)),
                              "at": (base + rs.start(1), base + rs.end(1))})
        if not empty_rows or not spans:
            return html
        for er in empty_rows:
            for sp in spans:
                if sp["row"] < er <= sp["row"] + sp["n"] - 1:
                    sp["n"] -= 1
        for sp in sorted(spans, key=lambda s: s["at"], reverse=True):
            start, end = sp["at"]
            html = html[:start] + str(max(1, sp["n"])) + html[end:]
        return html

    return _TABLE_RE.sub(_fix, qmd_text)


def drop_empty_table_rows(qmd_text: str) -> tuple:
    """Remove cell-less ``<tr>`` rows (whitespace/comments only) from HTML tables,
    shrinking the rowspans that reached over them so the grid stays consistent.

    Returns (clean_text, count). Idempotent.
    """
    out, n = _EMPTY_TR_RE.subn("", _shrink_spans_over_empty_rows(qmd_text))
    return out, n


# Invalid HTML entities LLMs invent, mapped to the Unicode glyph (renders in both
# the HTML and Typst writers). E.g. `&sqrt;` doesn't exist (valid is &radic;), so
# a transcribed formula would render the literal text "&sqrt;". Extend as needed.
_INVALID_ENTITIES = {
    "&sqrt;": "√",       # U+221A SQUARE ROOT (valid entity is &radic;)
}


def fix_invalid_entities(qmd_text: str) -> tuple:
    """Replace known-invalid HTML entities with their Unicode equivalent so
    formulas render in HTML and Typst. Idempotent. Returns (text, count)."""
    total = 0
    for bad, good in _INVALID_ENTITIES.items():
        c = qmd_text.count(bad)
        if c:
            qmd_text = qmd_text.replace(bad, good)
            total += c
    return qmd_text, total


# empty-alt image: `![](path)` (optional trailing `{attrs}`). The converter emits
# this and drops the caption on the next line as plain prose.
_EMPTY_ALT_IMG_RE = re.compile(r"^!\[\]\((?P<path>[^)]+)\)(?P<attr>\{[^}]*\})?\s*$")
# caption line: "Figure 12: …" or "Fig. 3. …"
_FIG_CAPTION_RE = re.compile(r"^(?:Figure|Fig\.?)\s+\d+\s*[:.]\s*\S")


def fold_figure_captions(qmd_text: str) -> tuple:
    """Fold a `Figure N: …` caption left on the line after an empty-alt image back
    into the image's alt text, so Quarto renders it as a figure caption.

        ![](img.png)
        Figure 2: Level of reporting

    →   ![Figure 2: Level of reporting](img.png)

    Fires only on an empty alt directly followed by a caption-pattern line, so it
    never swallows ordinary prose. Idempotent. Returns (text, count)."""
    lines = qmd_text.split("\n")
    out, i, n = [], 0, 0
    while i < len(lines):
        m = _EMPTY_ALT_IMG_RE.match(lines[i])
        if m and i + 1 < len(lines) and _FIG_CAPTION_RE.match(lines[i + 1].strip()):
            cap = lines[i + 1].strip().replace("[", r"\[").replace("]", r"\]")
            out.append(f"![{cap}]({m.group('path')}){m.group('attr') or ''}")
            n += 1
            i += 2
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out), n


def _coerce_date(val: str) -> str:
    """Coerce a date to YYYY-MM-DD (the PR gate's required format).

    A full YYYY-MM-DD passes through; a year-only ("2011") or year-month value is
    padded with "-01"; anything unparseable is returned unchanged (operator fixes).
    """
    val = (val or "").strip().strip('"').strip("'")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", val):
        return val
    m = re.search(r"(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?", val)
    if m:
        return f"{m.group(1)}-{m.group(2) or '01'}-{m.group(3) or '01'}"
    return val


def _apply_template_frontmatter(qmd_text: str, template_ref) -> str:
    """Merge LLM output values into a template YAML structure.

    When --template is used, the LLM often ignores the injected prompt
    and produces a minimal YAML. This post-processes the output: it reads
    the template, extracts the LLM's discovered values (title, subtitle,
    date, description), and writes a merged YAML that keeps the template
    structure but uses the LLM's values where keys match.
    """
    # Ensure YAML block exists
    fm_re = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
    m = fm_re.match(qmd_text.lstrip())
    if not m:
        qmd_text = "---\n---\n\n" + qmd_text.lstrip()
        return qmd_text
    
    # template_ref is True (bool) when no actual path available — keep as-is
    if template_ref is True or not isinstance(template_ref, (str, Path)):
        return qmd_text
    
    tp = str(template_ref)
    
    # Fetch template
    try:
        if tp.startswith("http://") or tp.startswith("https://"):
            from urllib.request import urlopen
            tmpl = urlopen(tp, timeout=10).read().decode("utf-8")
        else:
            tmpl = Path(tp).read_text(encoding="utf-8")
    except Exception:
        return qmd_text
    
    # Extract template YAML
    mt = re.search(r"^---\s*\n(.*?)\n---", tmpl, re.DOTALL | re.MULTILINE)
    if not mt:
        return qmd_text
    template_lines = mt.group(1).split("\n")
    
    # Extract LLM YAML values
    llm_yaml = m.group(1)
    llm_vals = {}
    for line in llm_yaml.split("\n"):
        line = line.strip()
        if ":" in line and not line.startswith("#"):
            k, _, v = line.partition(":")
            k, v = k.strip(), v.strip().lstrip(chr(34)).rstrip(chr(34)).lstrip(chr(39)).rstrip(chr(39))
            if v:
                llm_vals[k] = v
    
    # Merge: template structure, LLM values for content keys
    CONTENT_KEYS = {"title", "subtitle", "date", "description", "author"}
    merged = []
    skip_cont = False
    for line in template_lines:
        if skip_cont:
            if line and line[0] in (" ", "	"):
                continue
            skip_cont = False
        s = line.strip()
        if ":" in s and not s.startswith("#"):
            k = s.split(":", 1)[0].strip()
            indent = " " * (len(line) - len(line.lstrip()))
            if k in llm_vals and k in CONTENT_KEYS:
                v = llm_vals[k]
                need_q = " " in v or ":" in v
                if need_q:
                    merged.append(f"{indent}{k}: '{v}'")
                else:
                    merged.append(f"{indent}{k}: {v}")
                skip_cont = True
                continue
        merged.append(line)
    
    body = qmd_text[m.end():]
    if not body.startswith(chr(10)):
        body = chr(10) + body
    return "---\n" + "\n".join(merged) + "\n---" + body

def normalize_frontmatter(
    qmd_text: str, category: str = "uncategorized", date: str = None,
    cover_fields: dict = None,
    keep_template_fields = False,  # bool or template path/URL
) -> str:
    """Ensure the .qmd frontmatter carries the fields the PR gate requires.

    Always forces `category` (taxonomy label the model must not guess). Injects
    `date` if the model omitted one (validate_qmd_files.py requires it); a
    model-supplied date is kept. Prepends a minimal block if there's no frontmatter.

    `cover_fields` (title/subtitle/date/version from cover extraction) wins over
    the converter's guesses where non-empty — the cover extraction read the actual
    cover page. Empty cover values fall back to the converter's value.
    """
    fm_re = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)

    if keep_template_fields:
        return _apply_template_frontmatter(qmd_text, keep_template_fields)

    m = fm_re.match(qmd_text.lstrip())
    cat_line = f"category: {category}"

    def _set_or_add(fm: str, key: str, value: str) -> str:
        """Force `key: 'value'` in the frontmatter block."""
        if not value:
            return fm
        quoted = "'" + value.replace("'", "''") + "'"
        pat = re.compile(r"^\s*" + re.escape(key) + r"\s*:.*$", re.MULTILINE)
        if pat.search(fm):
            return pat.sub(f"{key}: {quoted}", fm, count=1)
        return fm.rstrip() + f"\n{key}: {quoted}"

    def _inject(fm: str) -> str:
        # category always forced (controlled vocabulary)
        if re.search(r"^\s*category\s*:", fm, re.MULTILINE):
            fm = re.sub(r"^\s*category\s*:.*$", cat_line, fm, count=1, flags=re.MULTILINE)
        else:
            fm = fm.rstrip() + "\n" + cat_line
        # cover fields override the converter's guesses where non-empty
        if cover_fields:
            for key in ("title", "subtitle", "version"):
                val = cover_fields.get(key, "")
                if val:
                    fm = _set_or_add(fm, key, val)
        # date precedence: model-supplied > cover's > `date` fallback (today's,
        # which the operator should correct). date is required, so always set one.
        if not re.search(r"^\s*date\s*:", fm, re.MULTILINE):
            cover_date = cover_fields.get("date", "") if cover_fields else ""
            chosen = cover_date or (date or "")
            if chosen:
                fm = fm.rstrip() + f"\ndate: '{chosen}'"
                if not cover_date and chosen == date:
                    log.warning("No date on cover or in converter output — defaulting to %s "
                                "(operator should correct)", date)
        # coerce whatever date is present to YYYY-MM-DD (the PR gate requires it)
        dm = re.search(r"^\s*date\s*:\s*(.+)$", fm, re.MULTILINE)
        if dm:
            coerced = _coerce_date(dm.group(1))
            if coerced != dm.group(1).strip().strip('"').strip("'"):
                log.info("Coerced date %r → %r", dm.group(1).strip(), coerced)
            fm = re.sub(r"^\s*date\s*:.*$", f"date: '{coerced}'", fm,
                        count=1, flags=re.MULTILINE)
        # subtitle is required by the PR gate; emit an empty one when none supplied
        if not re.search(r"^\s*subtitle\s*:", fm, re.MULTILINE):
            fm = fm.rstrip() + "\nsubtitle: ''"
        return fm

    if not m:
        log.warning("Converter output had no YAML frontmatter — prepending a minimal block")
        fields = [cat_line]
        cover_date = cover_fields.get("date", "") if cover_fields else ""
        chosen_date = cover_date or (date or "")
        if chosen_date:
            fields.append(f"date: '{_coerce_date(chosen_date)}'")
        if cover_fields:
            for key in ("title", "version"):
                if cover_fields.get(key):
                    v = cover_fields[key].replace("'", "''")
                    fields.append(f"{key}: '{v}'")
        # subtitle required by the PR gate — emit it even when empty
        sub = (cover_fields or {}).get('subtitle', '').replace("'", "''")
        fields.append(f"subtitle: '{sub}'")
        return f"---\n{chr(10).join(fields)}\n---\n\n{qmd_text.lstrip()}"

    body_start = qmd_text.lstrip()[m.end():]
    return f"---\n{_inject(m.group(1))}\n---\n" + body_start


def strip_wrapping_fence(qmd_text: str) -> str:
    """Remove an outer ``` fence the model sometimes wraps the whole document in.

    Line-based (not a whole-text regex) to tolerate ```qmd / ```yaml openers and
    code fences inside the body: drop a leading fence line and, if present, the
    matching trailing bare fence.
    """
    t = qmd_text.strip()
    lines = t.splitlines()
    if lines and re.match(r"^```[\w-]*\s*$", lines[0]):
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return t


_HR_DASH_RE = re.compile(r"^\s*-{3,}\s*$")


def neutralize_body_thematic_breaks(qmd_text: str) -> tuple:
    """Convert body `---` thematic-break lines to `***`. Returns (text, count).

    Pandoc reads a `---` … `---` block (after a blank line) as a YAML metadata
    block and errors when the content isn't a key:value mapping — the converter
    sometimes wraps a footnote/aside in `---` rules, which crashes the render with
    a `readBlockMapping`/`extractYaml` error. `***` renders identically as a
    thematic break but is never parsed as YAML or a setext heading.

    Leaves the document's leading frontmatter delimiters and anything inside ```
    fences untouched. Idempotent.
    """
    lines = qmd_text.split("\n")
    start = 0
    if lines and lines[0].strip() == "---":          # skip leading frontmatter block
        for i in range(1, len(lines)):
            if lines[i].strip() in ("---", "..."):
                start = i + 1
                break
    in_fence = False
    n = 0
    for i in range(start, len(lines)):
        if lines[i].lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence and _HR_DASH_RE.match(lines[i]):
            lines[i] = "***"
            n += 1
    return "\n".join(lines), n


def close_unbalanced_fences(qmd_text: str) -> tuple:
    """Append a closing ``` if a fenced block is left open at end-of-document.

    The converter occasionally omits the closing ``` of the last raw-HTML table
    block, leaving the ```{=html} block unterminated; Pandoc then swallows the
    whole table as plain text (no grid, no cell colours). An odd count of fence
    lines means one is still open at EOF. Idempotent.
    Returns (text, closed).
    """
    open_fences = sum(1 for ln in qmd_text.splitlines() if ln.lstrip().startswith("```"))
    if open_fences % 2 == 1:
        return qmd_text.rstrip("\n") + "\n```\n", True
    return qmd_text, False
