"""Pass-2 conversion (Step 4).

Sends the chrome-stripped, placeholder-injected PDF to the LLM, then resolves the
FIG_n tokens to the cropped Phase-1 figures and normalizes the frontmatter. No figure
detection here — Steps 0-3 already cropped them and stamped [FIG_n] boxes; this pass
just transcribes and references each figure by its token.
"""

import base64
import logging
import os
from pathlib import Path

from .llm_client import call_openrouter
from .prompt import build_user_prompt, inject_template_frontmatter, parse_prompt_file
from .resolve import (
    adopt_unstamped_figures,
    close_unbalanced_fences,
    drop_empty_table_rows,
    fix_invalid_entities,
    fold_figure_captions,
    lift_html_table_captions,
    neutralize_body_thematic_breaks,
    neutralize_header_center,
    normalize_frontmatter,
    resolve_fig_tokens,
    sanitize_zero_borders,
    strip_wrapping_fence,
)

log = logging.getLogger(__name__)

DEFAULT_CONVERT_PROMPT = (
    Path(__file__).resolve().parent / "prompt_templates" / "convert_prompt_qmd.md"
)
DEFAULT_CATEGORY = "uncategorized"


def convert_placeholdered(
    placeholders_pdf: Path,
    figures: list,
    out_qmd: Path,
    *,
    format: str = "qmd",
    api_key: str,
    model: str,
    media_dirname: str,
    prompt_file: Path = DEFAULT_CONVERT_PROMPT,
    category: str = DEFAULT_CATEGORY,
    default_date: str = None,
    cover_fields: dict = None,
    template_path: Path | str | None = None,
    on_delta=None,
    timeout: int = 300,
    max_tokens: int = None,
    table_slots: list = None,
) -> dict:
    """Convert a placeholdered PDF to .qmd and resolve its FIG_n tokens.

    Writes out_qmd, returns {"qmd": Path, "figures": {...}, "cost_usd": float}. With
    `on_delta` set the convert call streams; the resolved .qmd is identical either way.
    """
    # Dynamic format prompt selection if prompt_file is default
    if prompt_file == DEFAULT_CONVERT_PROMPT:
        prompt_name = f"convert_prompt_{format}.md"
        prompt_path = Path(__file__).resolve().parent / "prompt_templates" / prompt_name
        if not prompt_path.exists():
            prompt_path = Path(__file__).resolve().parent / "prompt_templates" / "convert_prompt_qmd.md"
        system_instruction, user_template = parse_prompt_file(prompt_path)
    else:
        system_instruction, user_template = parse_prompt_file(prompt_file)
    user_prompt = build_user_prompt(user_template, placeholders_pdf.name)

    # --template only applies to Quarto output (frontmatter is a .qmd concept, and
    # only qmd is wired for render/verify). Ignore it for md/gfm, but say so.
    use_template = template_path is not None and format == "qmd"
    if template_path is not None and format != "qmd":
        log.warning("--template is ignored for --format %s (Quarto .qmd only)", format)
    if use_template:
        system_instruction = inject_template_frontmatter(system_instruction, template_path)
        log.info("[Pass 2] Template injected — prompt is %d chars", len(system_instruction))

    if table_slots:
        from .tableslots import PROMPT_SECTION
        system_instruction += PROMPT_SECTION.format(nfig=len(figures),
                                                    ntbl=len(table_slots))
        log.info("[Pass 2] %d table slot(s) placeholdered — expecting markers",
                 len(table_slots))

    # Placeholders PDF is small (figures/chrome stripped), so inline base64 fits any
    # page count; the re-sent PDF prefix is billed at the implicit-cache rate.
    b64 = base64.b64encode(placeholders_pdf.read_bytes()).decode("ascii")
    file_data = "data:application/pdf;base64," + b64

    try:
        import pymupdf as fitz
        total_pages = fitz.open(str(placeholders_pdf)).page_count
    except Exception:                       # noqa: BLE001 — page count is a hint, not required
        total_pages = 0

    log.info("[Pass 2] Converting %s → .qmd …", placeholders_pdf.name)
    raw, usage = call_openrouter(
        api_key=api_key,
        model=model,
        engine="native",
        system_instruction=system_instruction,
        user_prompt=user_prompt,
        file_data=file_data,
        filename=placeholders_pdf.name,
        timeout=timeout,
        max_tokens=max_tokens,
        total_pages=total_pages,
        return_usage=True,
        stream=on_delta is not None,
        on_delta=on_delta,
    )

    text = strip_wrapping_fence(raw)
    text, fence_closed = close_unbalanced_fences(text)
    if fence_closed:
        log.warning("[Pass 2] Converter left a fenced block unterminated — appended a closing ``` "
                    "(an unclosed ```{=html} table renders as plain text)")
    # the model references images detection never stamped (e.g. colour swatches
    # in tables) by inventing FIG numbers past the detected range — crop and
    # adopt those before resolution so they place like any detected figure
    run_dir = out_qmd.parent
    stem = placeholders_pdf.name[: -len(".placeholders.pdf")]
    crop_src = next((p for p in (run_dir / f"{stem}.working.pdf",
                                 run_dir / f"{stem}.source.pdf") if p.exists()), None)
    adopted = adopt_unstamped_figures(text, figures, crop_src, run_dir / media_dirname)
    text, fig_report = resolve_fig_tokens(text, figures, out_qmd, media_dirname)
    fig_report["adopted"] = adopted
    # fill table-slot markers from focused crops BEFORE the table sanitizers below,
    # so filled tables get the same caption-lift/border/entity treatment
    tbl_report = {}
    if table_slots and crop_src:
        from .tableslots import fill_table_slots
        text, tbl_report = fill_table_slots(text, table_slots, crop_src, api_key)
    text, n_folded = fold_figure_captions(text)
    if n_folded:
        log.info("[Pass 2] Folded %d stray 'Figure N:' caption line(s) back into the "
                 "image alt (else they render as body text, not a figure caption)", n_folded)
    text, n_empty_rows = drop_empty_table_rows(text)
    if n_empty_rows:
        log.info("[Pass 2] Dropped %d cell-less <tr> row(s) (would compile to invalid Typst)", n_empty_rows)
    text, n_entities = fix_invalid_entities(text)
    if n_entities:
        log.info("[Pass 2] Replaced %d invalid HTML entity(ies) with Unicode (e.g. &sqrt; → √)", n_entities)
    text, n_borders = sanitize_zero_borders(text)
    if n_borders:
        log.info("[Pass 2] Stripped %d zero/none border declaration(s) from HTML styles", n_borders)
    text, n_hdr = neutralize_header_center(text)
    if n_hdr:
        log.info("[Pass 2] Removed text-align:center from %d table header row(s) "
                 "(template centers row 0; inline center would center every body cell)", n_hdr)
    text, n_caps = lift_html_table_captions(text)
    if n_caps:
        log.info("[Pass 2] Lifted %d HTML <caption> into a table-figure div "
                 "(Quarto drops <caption>; the div renders it as a styled caption above the table)", n_caps)
    text, n_hr = neutralize_body_thematic_breaks(text)
    if n_hr:
        log.info("[Pass 2] Converted %d body '---' rule(s) to '***' "
                 "(a body '---…---' block is misread by Quarto as a YAML metadata block)", n_hr)
    # pass the real path (gated to qmd) so the template-merge post-process can read it
    text = normalize_frontmatter(text, category, default_date, cover_fields=cover_fields,
                                 keep_template_fields=template_path if use_template else None)

    out_qmd.parent.mkdir(parents=True, exist_ok=True)
    # atomic write: resume keys off the .qmd's existence, so a Ctrl-C mid-write must
    # not leave a truncated file that reads as "already done"
    tmp = out_qmd.with_suffix(out_qmd.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out_qmd)
    log.info("[Pass 2] Wrote %s", out_qmd.name)

    from .cost import usage_cost
    return {"qmd": out_qmd, "figures": fig_report, "table_slots": tbl_report,
            "cost_usd": usage_cost(usage) + tbl_report.get("cost", 0.0)}