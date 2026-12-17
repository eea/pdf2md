#!/usr/bin/env python3
"""Tests for the pdf2md verify package (plugin checks)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from pdf2md.verify import (  # noqa: E402
    CHECKS, CheckResult, VerifyContext, _load_checks, overall_status, run_verify, write_report,
)
from pdf2md.verify import textutil as tu  # noqa: E402


# ── textutil ────────────────────────────────────────────────────────────────────

class TestTextUtil:
    def test_normalize_dehyphenates_and_folds(self):
        assert tu.normalize("interpre-\ntation") == "interpretation"
        assert tu.normalize("Café RÉSUMÉ!") == "cafe resume"

    def test_qmd_to_plain_strips_frontmatter_and_syntax(self):
        qmd = ('---\ntitle: "T"\n---\n\n# Heading\n\n'
               '![Figure 5: cap](media/img-x.png)\n\n'
               '| A | B |\n|---|---|\n| 1 | 2 |\n\nText with [a link](http://x).\n')
        plain = tu.qmd_to_plain(qmd)
        assert "title:" not in plain          # frontmatter gone
        assert "Figure 5: cap" in plain       # caption kept
        assert "img-x.png" not in plain       # image path gone
        assert "a link" in plain and "http" not in plain
        assert "A" in plain and "1" in plain  # table cells kept

    def test_literal_lt_does_not_swallow_following_prose(self):
        # a literal '<' in prose (e.g. "(< 30%)") must NOT open a phantom HTML tag that
        # eats everything up to the next real '>' far below — that dropped whole prose
        # sections from coverage and produced false "missing sentence" warnings.
        qmd = ("Water bodies (< 30%) are excluded.\n\n"
               "# Results\n\nThe accuracy exceeds the threshold.\n\n"
               '<table>\n<tr><td>cell</td></tr>\n</table>\n')
        plain = tu.qmd_to_plain(qmd)
        assert "the accuracy exceeds the threshold" in plain.lower()
        assert "results" in plain.lower()
        assert "cell" in plain.lower()        # real tag still stripped, cell text kept

    def test_shingles_overlap(self):
        a = tu.shingles(tu.tokens("the quick brown fox jumps"))
        b = tu.shingles(tu.tokens("the quick brown fox"))
        assert b & a  # shared 4-gram


# ── registry / runner ───────────────────────────────────────────────────────────

class TestRegistry:
    def test_all_checks_register(self):
        _load_checks()
        names = {c.name for c in CHECKS}
        assert {"frontmatter", "structural_counts", "figure_placement",
                "text_coverage", "table_coverage"} <= names

    def test_runner_skips_inapplicable_and_aggregates(self, tmp_path):
        ctx = VerifyContext(
            run_dir=tmp_path, original_pdf=tmp_path / "nope.pdf",
            working_pdf=tmp_path / "w.pdf", qmd_path=tmp_path / "d.qmd",
            qmd_text="", detections={"figures": []}, media_dir=tmp_path,
        )
        results = run_verify(ctx)
        assert results  # ran without raising
        assert overall_status(results) in {"ok", "warn", "fail"}


# ── frontmatter check ────────────────────────────────────────────────────────────

class TestFrontmatterCheck:
    def _ctx(self, tmp_path, qmd):
        return VerifyContext(run_dir=tmp_path, original_pdf=tmp_path / "x.pdf",
                             working_pdf=tmp_path / "w.pdf", qmd_path=tmp_path / "d.qmd",
                             qmd_text=qmd, detections={"figures": []}, media_dir=tmp_path)

    def test_ok(self, tmp_path):
        from pdf2md.verify.checks.frontmatter import FrontmatterCheck
        qmd = '---\ntitle: "T"\nsubtitle: "S"\ncategory: uncategorized\ndate: "2020-01-01"\n---\nBody\n'
        r = FrontmatterCheck().run(self._ctx(tmp_path, qmd))
        assert r.status == "ok"

    def test_missing_and_bad_category(self, tmp_path):
        from pdf2md.verify.checks.frontmatter import FrontmatterCheck
        qmd = '---\ntitle: "T"\ncategory: bogus\n---\nBody\n'
        r = FrontmatterCheck().run(self._ctx(tmp_path, qmd))
        assert r.status == "fail"
        msgs = " ".join(f.message for f in r.findings)
        assert "subtitle" in msgs and "date" in msgs and "bogus" in msgs


# ── figure_placement check ───────────────────────────────────────────────────────

class TestFigurePlacementCheck:
    def _ctx(self, tmp_path, qmd, figs):
        return VerifyContext(run_dir=tmp_path, original_pdf=tmp_path / "x.pdf",
                             working_pdf=tmp_path / "w.pdf", qmd_path=tmp_path / "d.qmd",
                             qmd_text=qmd, detections={"figures": figs}, media_dir=tmp_path)

    def test_all_placed(self, tmp_path):
        from pdf2md.verify.checks.figure_placement import FigurePlacementCheck
        figs = [{"fig_id": "FIG_1", "file": "img-a.png", "page": 0, "bbox": [0, 0, 1, 1]}]
        qmd = "![cap](dir-media/img-a.png)\n"
        r = FigurePlacementCheck().run(self._ctx(tmp_path, qmd, figs))
        assert r.status == "ok" and r.metric == 100.0

    def test_unreferenced_and_unresolved(self, tmp_path):
        from pdf2md.verify.checks.figure_placement import FigurePlacementCheck
        figs = [{"fig_id": "FIG_1", "file": "img-a.png", "page": 0, "bbox": [0, 0, 1, 1]},
                {"fig_id": "FIG_2", "file": "img-b.png", "page": 0, "bbox": [0, 0, 1, 1]}]
        qmd = "![cap](dir-media/img-a.png)\n\n![oops](FIG_9)\n"  # FIG_2 unreferenced, FIG_9 unresolved
        r = FigurePlacementCheck().run(self._ctx(tmp_path, qmd, figs))
        assert r.status == "fail"  # unresolved token
        msgs = " ".join(f.message for f in r.findings)
        assert "FIG_2" in msgs and "FIG_9" in msgs

    def test_sets_terse_problem_on_unresolved_token(self, tmp_path):
        from pdf2md.verify.checks.figure_placement import FigurePlacementCheck
        figs = [{"fig_id": "FIG_1", "file": "img-a.png", "page": 0, "bbox": [0, 0, 1, 1]}]
        qmd = "![cap](FIG_9)\n"                       # unresolved token → fail
        r = FigurePlacementCheck().run(self._ctx(tmp_path, qmd, figs))
        assert r.status == "fail" and r.problem == "1 figure token(s) unresolved"

    def test_no_detections_falls_back_to_media_dir(self, tmp_path):
        # detections.json gone (cleaned-up / improve-only rerun): crops on disk
        # are the inventory — no "unknown crop" spam, no misleading "0/0" summary
        from pdf2md.verify.checks.figure_placement import FigurePlacementCheck
        (tmp_path / "img-a.png").write_bytes(b"x")
        qmd = "![cap](dir-media/img-a.png)\n"
        r = FigurePlacementCheck().run(self._ctx(tmp_path, qmd, []))
        assert r.status == "ok"
        assert "no detection inventory" in r.summary and "1 image reference" in r.summary

    def test_no_detections_missing_file_still_warns(self, tmp_path):
        from pdf2md.verify.checks.figure_placement import FigurePlacementCheck
        qmd = "![cap](dir-media/img-gone.png)\n"
        r = FigurePlacementCheck().run(self._ctx(tmp_path, qmd, []))
        assert r.status == "warn"
        assert any("img-gone.png" in f.message for f in r.findings)


# ── footnote_placement mark counting ─────────────────────────────────────────────

class TestFootnoteMarkCounting:
    def test_unit_superscripts_not_counted(self):
        from pdf2md.verify.checks.footnote_placement import _line_footnote_marks
        assert _line_footnote_marks("6,002,168 km² (covering the EEA-38 + UK)") == 0
        assert _line_footnote_marks("Sealed: 0 m² and 90,000km² grouped") == 0
        assert _line_footnote_marks("a volume of 3 m³ was measured") == 0

    def test_real_footnote_mark_counted(self):
        from pdf2md.verify.checks.footnote_placement import _line_footnote_marks
        assert _line_footnote_marks("the nomenclature³ was applied") == 1
        assert _line_footnote_marks("see the guidance¹ and annex") == 1

    def test_exponent_on_symbol_not_counted(self):
        from pdf2md.verify.checks.footnote_placement import _line_footnote_marks
        assert _line_footnote_marks("with a R² higher than 0.9") == 0
        assert _line_footnote_marks("(σ⁰) of wet snow in comparison") == 0

    def test_math_caret_not_counted(self):
        from pdf2md.verify.checks.footnote_placement import _CARET_REF
        assert not _CARET_REF.findall("(floor(B/2^7) %% 2 == 0)")
        assert _CARET_REF.findall("as noted^1 in the manual")


# ── math_presence line classification ────────────────────────────────────────────

class TestMathLineClassification:
    def test_real_equation_counts(self):
        from pdf2md.verify.checks.math_presence import _line_is_math
        assert _line_is_math("σ = √(∑ w² σ²)")
        assert _line_is_math("x = ∫ f(t) dt + ε")
        assert _line_is_math("$$\\sigma = 1$$")

    def test_error_bar_prose_not_math(self):
        from pdf2md.verify.checks.math_presence import _line_is_math
        # accuracy prose with ± glyphs — reads as math on a raw symbol count
        assert not _line_is_math("89.9% (± 1.90%) in Italy-Malta, 89.9% (± 1.50%) in Portugal")

    def test_table_row_with_set_notation_not_math(self):
        from pdf2md.verify.checks.math_presence import _line_is_math
        assert not _line_is_math("| Broadleaved trees | Water ∪ Biotic ∪ Abiotic | NO |")
        assert not _line_is_math("<td>Water ∪ Biotic ∪ Abiotic</td>")


# ── structural_counts (qmd table counter) ────────────────────────────────────────

class TestStructuralCounts:
    def test_qmd_table_count(self):
        from pdf2md.verify.checks.structural_counts import _count_qmd_tables
        qmd = "intro\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\nmid\n\n| X |\n|---|\n| y |\n"
        assert _count_qmd_tables(qmd) == 2

    def test_table_count_is_informational_never_warns(self, tmp_path, monkeypatch):
        # find_tables over-segments → many source "tables"; .qmd has none. The
        # table count must NOT drive a warn (table_coverage owns content); the
        # count still appears in the summary for context.
        from pdf2md.verify.checks import structural_counts as sc
        monkeypatch.setattr(sc, "_count_source_tables", lambda p: 31)
        pdf = tmp_path / "src.pdf"
        pdf.write_bytes(b"%PDF stub")
        ctx = VerifyContext(run_dir=tmp_path, original_pdf=pdf, working_pdf=pdf,
                            qmd_path=tmp_path / "d.qmd",
                            qmd_text="---\ntitle: T\n---\n\nprose, no tables\n",
                            detections={"figures": []}, media_dir=tmp_path)
        r = sc.StructuralCountsCheck().run(ctx)
        assert r.status == "ok"
        # informational wording: source count framed as a rough region count, not a
        # target the .qmd must hit (avoids implying a dropped table)
        assert "see table_coverage" in r.summary
        assert "0 in .qmd" in r.summary and "~31 source region" in r.summary
        assert "0/31" not in r.summary
        assert r.findings == []


# ── table_coverage (qmd grid parse + match) ──────────────────────────────────────

class TestTableCoverage:
    def test_qmd_grids_and_match(self):
        from pdf2md.verify.checks.table_coverage import _qmd_grids, _best_match
        qmd = "| Name | Value |\n|---|---|\n| OID | unique id |\n| Red | colour |\n"
        grids = _qmd_grids(qmd)
        assert grids and "name" in grids[0] and "unique id" in grids[0]
        src = ["name", "value", "oid", "unique id", "red", "colour"]
        match, score = _best_match(src, grids)
        assert score >= 0.7

    def _ctx(self, tmp_path, qmd):
        pdf = tmp_path / "src.pdf"
        pdf.write_bytes(b"%PDF-1.7 stub")    # exists; _source_grids is monkeypatched
        return VerifyContext(run_dir=tmp_path, original_pdf=pdf, working_pdf=pdf,
                             qmd_path=tmp_path / "d.qmd", qmd_text=qmd,
                             detections={"figures": []}, media_dir=tmp_path)

    def _qmd_with_words(self, words):
        rows = "".join(f"| {w} |\n" for w in words)
        return f"---\ntitle: T\n---\n\n| H |\n|---|\n{rows}"

    def test_weighted_coverage_warns_when_substantial_table_dropped(self, tmp_path, monkeypatch):
        from pdf2md.verify.checks import table_coverage as tc
        present = [f"word{i}" for i in range(40)]
        absent = [f"absent{i}" for i in range(40)]      # a whole big table missing
        monkeypatch.setattr(tc, "_source_grids", lambda p: [(0, present), (4, absent)])
        r = tc.TableCoverageCheck().run(self._ctx(tmp_path, self._qmd_with_words(present)))
        assert r.status == "warn"          # weighted ~50% < 85%
        assert r.metric < 85
        assert any("table 2" in f.location for f in r.findings)

    def test_oversized_table_excluded_from_coverage(self):
        # a 58-col confusion matrix is cropped as a figure → not a transcription target
        from pdf2md.verify.checks.table_coverage import _is_oversized
        assert _is_oversized([["x"] * 58 for _ in range(59)]) is True
        assert _is_oversized([["a", "b", "c"], ["1", "2", "3"]]) is False   # normal table

    def test_weighted_coverage_ok_when_only_a_fragment_is_missing(self, tmp_path, monkeypatch):
        from pdf2md.verify.checks import table_coverage as tc
        present = [f"word{i}" for i in range(40)]
        fragment = ["x", "y", "z"]                       # a find_tables sliver (3 tokens)
        monkeypatch.setattr(tc, "_source_grids", lambda p: [(0, present), (1, fragment)])
        r = tc.TableCoverageCheck().run(self._ctx(tmp_path, self._qmd_with_words(present)))
        assert r.status == "ok"            # weighted ~93% ≥ 85%; sliver can't trip it
        assert r.findings == []            # fragment filtered out of diagnostics (< _MIN_TOKENS)


# ── text_coverage regression (the headline test) ─────────────────────────────────

class TestTextCoverage:
    def _pdf(self, tmp_path, sentences):
        import pymupdf as fitz
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)
        y = 200
        for s in sentences:
            page.insert_text((72, y), s, fontsize=11)
            y += 20
        p = tmp_path / "src.pdf"
        doc.save(str(p))
        doc.close()
        return p

    def _ctx(self, tmp_path, pdf, qmd):
        return VerifyContext(run_dir=tmp_path, original_pdf=pdf, working_pdf=pdf,
                             qmd_path=tmp_path / "d.qmd", qmd_text=qmd,
                             detections={"figures": []}, media_dir=tmp_path)

    def test_flags_a_dropped_sentence(self, tmp_path):
        from pdf2md.verify.checks.text_coverage import TextCoverageCheck
        sents = [
            "The quick brown fox jumps over the lazy dog every morning.",
            "First boxes in both rows show the land cover status visible on image.",
            "Change polygons should have a size of at least five hectares.",
        ]
        pdf = self._pdf(tmp_path, sents)
        # qmd contains sentence 1 and 3 but DROPS sentence 2
        qmd = ('---\ntitle: "T"\n---\n\n'
               + sents[0] + "\n\n" + sents[2] + "\n")
        r = TextCoverageCheck().run(self._ctx(tmp_path, pdf, qmd))
        assert r.status == "warn"
        assert r.metric is not None and r.metric < 100
        joined = " ".join(f.message for f in r.findings).lower()
        assert "first boxes" in joined  # the dropped sentence is reported

    def test_full_coverage_when_all_present(self, tmp_path):
        from pdf2md.verify.checks.text_coverage import TextCoverageCheck
        sents = [
            "The quick brown fox jumps over the lazy dog every morning.",
            "Change polygons should have a size of at least five hectares.",
        ]
        pdf = self._pdf(tmp_path, sents)
        qmd = '---\ntitle: "T"\n---\n\n' + "\n\n".join(sents) + "\n"
        r = TextCoverageCheck().run(self._ctx(tmp_path, pdf, qmd))
        assert r.status == "ok" and r.metric == 100.0


class TestOversizedTables:
    def _ctx(self, tmp_path, qmd, detections):
        pdf = tmp_path / "src.pdf"
        pdf.write_bytes(b"%PDF stub")          # _count_oversized... is monkeypatched
        return VerifyContext(run_dir=tmp_path, original_pdf=pdf, working_pdf=pdf,
                             qmd_path=tmp_path / "d.qmd", qmd_text=qmd,
                             detections=detections, media_dir=tmp_path)

    def test_warns_when_oversized_table_dropped(self, tmp_path, monkeypatch):
        from pdf2md.verify.checks import oversized_tables as ot
        monkeypatch.setattr(ot, "_count_oversized_source_tables", lambda p: 4)
        r = ot.OversizedTableCheck().run(self._ctx(tmp_path, "prose, no tables", {"figures": []}))
        assert r.status == "warn" and "DROPPED" in r.summary

    def test_ok_when_cropped_as_figures(self, tmp_path, monkeypatch):
        from pdf2md.verify.checks import oversized_tables as ot
        monkeypatch.setattr(ot, "_count_oversized_source_tables", lambda p: 4)
        dets = {"figures": [{"origin": "oversized-table"} for _ in range(4)]}
        r = ot.OversizedTableCheck().run(self._ctx(tmp_path, "x", dets))
        assert r.status == "ok" and "cropped" in r.summary

    def test_ok_when_no_oversized_source_tables(self, tmp_path, monkeypatch):
        from pdf2md.verify.checks import oversized_tables as ot
        monkeypatch.setattr(ot, "_count_oversized_source_tables", lambda p: 0)
        r = ot.OversizedTableCheck().run(self._ctx(tmp_path, "x", {"figures": []}))
        assert r.status == "ok"


# ── report writer ────────────────────────────────────────────────────────────────

def test_write_report(tmp_path):
    results = [CheckResult("a", "ok", "fine"), CheckResult("b", "warn", "hmm")]
    p = write_report(results, tmp_path)
    assert p.exists() and (tmp_path / "verify.json").exists()
    data = json.loads((tmp_path / "verify.json").read_text())
    assert data["overall"] == "warn" and len(data["checks"]) == 2


def test_report_folds_before_after_repair_delta(tmp_path):
    # the single verify report must carry the before→after coverage inline
    # (no separate postfix_report.md) and print the FINAL numbers
    results = [
        CheckResult("text_coverage", "warn", "…", metric=99.2,
                    detail={"missing_count": 5, "total": 354}),
        CheckResult("table_coverage", "ok", "…", metric=95.9, detail={"n_tables": 8}),
    ]
    meta = {"stem": "d", "postfixes": ["missing_text: 8 items recovered from 6 pages"],
            "text_cov_before": 98.6, "table_cov_before": 95.1}
    text = write_report(results, tmp_path, meta=meta).read_text()
    assert "text 98.6% → 99.2%" in text and "tables 95.1% → 95.9%" in text
    assert "already include automatic repairs" in text
    assert "postfix_report.md" not in text          # no pointer to a second file
    assert not (tmp_path / "postfix_report.md").exists()


def test_write_report_header_costs(tmp_path):
    results = [CheckResult("a", "ok", "fine")]
    meta = {"stem": "doc", "pages": 131, "model": "m", "date": "23 Jul 2026",
            "cost_convert": 4.59, "cost_repair": 0.22}
    text = write_report(results, tmp_path, meta=meta).read_text()
    header = text.splitlines()[2]
    assert "conversion" in header and "repair" in header
    assert "131 pages" in header
    # repair bit is dropped when nothing was repaired
    meta.pop("cost_repair")
    text = write_report(results, tmp_path, meta=meta).read_text()
    assert "conversion" in text.splitlines()[2] and "repair" not in text.splitlines()[2]


def test_write_report_format(tmp_path):
    results = [
        CheckResult("text_coverage", "warn", "96.5% of source text found", metric=0.965,
                    detail={"effective": 0.992, "recovered": 10, "missing_count": 16,
                            "reworded_count": 4, "total": 500, "present": 480,
                            "clusters": [{"pages": (84, 86), "count": 9,
                                          "samples": ["Some missing sentence here."],
                                          "qmd_heading": "Annex 2"}],
                            "scattered": 7}),
        CheckResult("table_coverage", "ok", "tables fine", metric=0.98,
                    detail={"n_tables": 12, "thin": []}),
        CheckResult("figure_placement", "ok", "80/86 figures placed"),
    ]
    meta = {"stem": "doc", "pages": 131, "model": "google/gemini-2.5-flash",
            "date": "23 Jul 2026", "postfixes": ["tables: re-emitted 2 missing table(s)"]}
    p = write_report(results, tmp_path, meta=meta)
    text = p.read_text()
    # machine-readable line replay depends on
    assert "<!-- verify: overall=warn" in text and "text_coverage=0.965" in text
    # no em/en dashes anywhere in generated output
    assert "—" not in text and "–" not in text
    # exactly one horizontal separator
    assert text.count("\n---\n") == 1
    # verdict icon, issue section, passed table
    assert "\U0001F7E1" in text and "Annex 2" in text and "figure_placement" not in text
    # replay can parse it back
    from pdf2md.replay import _parse_verify_report
    parsed = _parse_verify_report(p)
    assert parsed["status"] == "warn" and parsed["metrics"]["text_coverage"] == 0.965


# ── HTML-table awareness (complex tables emitted as raw HTML) ─────────────────

class TestHtmlTableAwareness:
    def test_table_coverage_parses_html_table(self):
        from pdf2md.verify.checks.table_coverage import _qmd_grids, _best_match
        qmd = ('```{=html}\n<table>\n'
               '<tr><td>Level 1</td><td>Level 2</td></tr>\n'
               '<tr><td>1 Urban</td><td>1.1 Urban fabric</td></tr>\n'
               '</table>\n```\n')
        grids = _qmd_grids(qmd)
        # HTML tables come back as one token-bag per top-level table
        assert grids and "1 urban" in grids[0][0]
        src = ["level 1", "level 2", "1 urban", "1 1 urban fabric"]
        _, score = _best_match(src, grids)
        assert score >= 0.9  # all source tokens present → near-full coverage

    def test_structural_counts_counts_html_table(self):
        from pdf2md.verify.checks.structural_counts import _count_qmd_tables
        qmd = "intro\n\n```{=html}\n<table><tr><td>a</td></tr></table>\n```\n"
        assert _count_qmd_tables(qmd) == 1

    def test_qmd_to_plain_keeps_html_cell_text(self):
        from pdf2md.verify.textutil import qmd_to_plain
        qmd = '```{=html}\n<table><tr><td>Continuous urban fabric IMD &lt;30%</td></tr></table>\n```\n'
        plain = qmd_to_plain(qmd)
        assert "Continuous urban fabric" in plain and "<td>" not in plain


# ── Nested HTML tables (the det07 bug) ────────────────────────────────────────

class TestNestedHtmlTables:
    def test_top_level_split_keeps_nested_inside(self):
        from pdf2md.verify.textutil import top_level_html_tables
        html = ('<table><tr><td>before</td></tr>'
                '<tr><td><table><tr><td>inner</td></tr></table></td></tr>'
                '<tr><td>after nested</td></tr></table>')
        tops = top_level_html_tables(html)
        assert len(tops) == 1                       # ONE top-level table
        assert "inner" in tops[0] and "after nested" in tops[0]  # nested + tail kept

    def test_table_coverage_not_truncated_by_nesting(self):
        from pdf2md.verify.checks.table_coverage import _qmd_grids, _best_match
        qmd = ('```{=html}\n<table>'
               '<tr><td>Input Data Sources</td></tr>'
               '<tr><td><table><tr><td>Products SPOT-5</td></tr></table></td></tr>'
               '<tr><td>Methodology</td></tr>'
               '<tr><td>Geographic Coverage</td></tr></table>\n```\n')
        grids = _qmd_grids(qmd)
        # "methodology" comes AFTER the nested table — must still be covered
        _, score = _best_match(["input data sources", "products spot 5", "methodology",
                                "geographic coverage"], grids)
        assert score >= 0.9


class TestWideTableLegibilityCheck:
    def _ctx(self, tmp_path, qmd):
        return VerifyContext(run_dir=tmp_path, original_pdf=tmp_path / "x.pdf",
                             working_pdf=tmp_path / "w.pdf", qmd_path=tmp_path / "d.qmd",
                             qmd_text=qmd, detections={"figures": []}, media_dir=tmp_path)

    def test_ok_when_no_small_fonts(self, tmp_path):
        from pdf2md.verify.checks.wide_table_legibility import WideTableLegibilityCheck
        qmd = '```{=typst}\n#set page(flipped: true, paper: "a3")\n#set text(size: 8pt)\n```\n'
        r = WideTableLegibilityCheck().run(self._ctx(tmp_path, qmd))
        assert r.status == "ok"

    def test_warns_on_6pt_and_5pt(self, tmp_path):
        from pdf2md.verify.checks.wide_table_legibility import WideTableLegibilityCheck
        qmd = ("```{=typst}\n#set text(size: 6pt)\n```\n"
               "```{=typst}\n#set text(size: 5pt)\n```\n")
        r = WideTableLegibilityCheck().run(self._ctx(tmp_path, qmd))
        assert r.status == "warn"
        assert "6pt" in r.summary and "5pt" in r.summary
        assert r.findings and r.findings[0].severity == "warn"

# ── table_coverage: union matching (converter re-segments tables) ───────────────

from pdf2md.verify.checks.table_coverage import (  # noqa: E402
    _best_match, _tokens_of, _union_match,
)


def test_union_match_recovers_a_split_table():
    # the converter split one source table across two .qmd tables; a single best-match
    # sees only half, the union sees all of it
    src = ["alpha beta gamma", "delta epsilon zeta"]
    q1, q2 = ["alpha beta gamma"], ["delta epsilon zeta"]
    _m, single = _best_match(src, [q1, q2])
    matched, content, used = _union_match(_tokens_of(src), [_tokens_of(q1), _tokens_of(q2)])
    assert single == 0.5
    assert content == 1.0 and used == 2
    assert matched == _tokens_of(src)


def test_union_match_ignores_non_contributing_tables():
    # unrelated .qmd tables must not be pulled into the union (keeps it bounded,
    # so "spans a few tables" never degrades into "appears anywhere")
    src = _tokens_of(["a b c d e f g h i j k l m n o p q r s t"])
    qsets = [_tokens_of(["a b c d e f g h i j"])] + [_tokens_of(["zz"]) for _ in range(5)]
    _matched, content, used = _union_match(src, qsets)
    assert used == 1 and content == 0.5


def test_union_match_empty_source_is_covered():
    matched, content, used = _union_match(set(), [_tokens_of(["x y"])])
    assert content == 1.0 and used == 0 and matched == set()


class TestLayoutArtifact:
    """_is_layout_artifact: drop whole-page prose that find_tables misreads as a table
    (<=2 populated rows) and printed TOCs, but keep real multi-row full-page tables."""

    class _Page:
        def __init__(self, text): self._t = text
        def get_text(self): return self._t

    def test_sidebar_prose_is_rejected(self):
        # whole page in ~1 populated row (flowing text + grey side column) → artifact
        from pdf2md.verify.checks.table_coverage import _is_layout_artifact
        prose = ("Users should use the VPP parameter layers together with their "
                 "corresponding quality assurance layers for most applications.")
        rows = [[prose, "5.0 Issue 2.0 Copernicus Land Monitoring Service EEA"]]
        page = self._Page(prose + " 5.0 Issue 2.0 Copernicus Land Monitoring Service EEA")
        assert _is_layout_artifact(page, rows) is True

    def test_real_full_page_table_is_kept(self):
        # fills the page BUT has many populated rows → real table, keep it
        from pdf2md.verify.checks.table_coverage import _is_layout_artifact
        rows = [["Band", "Resolution", "Unit"], ["PPI", "500 m", "index"],
                ["QFLAG", "500 m", "bitmask"], ["SOSD", "500 m", "day"],
                ["EOSD", "500 m", "day"], ["MAXV", "500 m", "index"]]
        page = self._Page("Band Resolution Unit PPI 500 m index QFLAG bitmask SOSD "
                          "day EOSD MAXV")
        assert _is_layout_artifact(page, rows) is False

    def test_toc_is_rejected(self):
        from pdf2md.verify.checks.table_coverage import _is_layout_artifact
        rows = [["1 Introduction ........... 4"], ["2 Product overview ....... 8"],
                ["3 Algorithm ............. 12"], ["4 File naming ........... 25"]]
        page = self._Page("contents 1 Introduction 4 2 Product overview 8 3 Algorithm 12")
        assert _is_layout_artifact(page, rows) is True


class TestProseCallout:
    def test_prose_callout_detected(self):
        from pdf2md.verify.checks.table_coverage import _is_prose_callout
        # one populated column of paragraph text (other column empty) -> prose box
        rows = [["Although longer time series are generally preferred in phenology "
                 "estimation because they improve smoothing stability and reduce edge "
                 "effects, a shorter window can still work well.", ""],
                ["Nevertheless regions with irregular seasonality or persistent cloud "
                 "contamination may remain more sensitive to the input window length.", ""]]
        assert _is_prose_callout(rows) is True

    def test_two_column_glossary_kept(self):
        from pdf2md.verify.checks.table_coverage import _is_prose_callout
        rows = [["SOSD", "start of season date, the day the season begins for the pixel"],
                ["EOSD", "end of season date, the day the season ends for the pixel"],
                ["MAXD", "date of maximum value within the growing season for the pixel"]]
        assert _is_prose_callout(rows) is False   # 2 populated columns -> real table

    def test_short_value_table_kept(self):
        from pdf2md.verify.checks.table_coverage import _is_prose_callout
        rows = [["Band", "Res"], ["PPI", "500m"], ["QA", "500m"]]
        assert _is_prose_callout(rows) is False

    def test_formula_region_excluded(self):
        from pdf2md.verify.checks.table_coverage import _is_formula
        # a numbered equation find_tables misreads as a 1-row 2-col "table"
        assert _is_formula([["NDSI= (P_green - P_SWIR1)/(P_green + P_SWIR1).", "(Eq. 2)"]]) is True
        # operator-dense single line without a label still recognised
        assert _is_formula([["BSI = ((a+b)-(c+d))/((a+b)+(c+d))"]]) is True
        # a real 2-column data table is NOT a formula
        assert _is_formula([["Band", "Resolution"], ["PPI", "500m"], ["QA", "500m"]]) is False
        # a revision/change-log table is NOT excluded anymore (kept + counted)
        assert _is_formula([["Ed.", "Rev.", "Date", "Purpose"],
                            ["1", "0", "28/01/2020", "Creation"]]) is False


class TestHeadingOccurrenceMatch:
    def test_repeated_titles_not_false_reordered(self, tmp_path):
        # a doc that repeats a section title (ATBD pattern) must not read as reordered
        import pymupdf as fitz
        from pdf2md.verify.checks.heading_hierarchy import HeadingHierarchyCheck
        from pdf2md.verify import VerifyContext
        doc = fitz.open()
        for _ in range(8):
            doc.new_page()
        doc.set_toc([[1, "Section A", 1], [2, "Retrieval algorithm", 1],
                     [1, "Section B", 3], [2, "Retrieval algorithm", 3],
                     [1, "Section C", 5], [2, "Retrieval algorithm", 5]])
        src = tmp_path / "d.source.pdf"; doc.save(str(src)); doc.close()
        qmd = ("# Section A\n\n## Retrieval algorithm\n\ntext\n\n"
               "# Section B\n\n## Retrieval algorithm\n\ntext\n\n"
               "# Section C\n\n## Retrieval algorithm\n\ntext\n")
        ctx = VerifyContext(run_dir=tmp_path, original_pdf=src, working_pdf=src,
                            qmd_path=tmp_path / "d.qmd", qmd_text=qmd,
                            detections={}, media_dir=tmp_path)
        r = HeadingHierarchyCheck().run(ctx)
        assert "0 reordered" in r.summary or "reordered" not in r.summary, r.summary


def test_uri_in_qmd_normalizes_doubled_doi():
    from pdf2md.verify.checks.link_preservation import _uri_in_qmd
    # fitz's single-slash doubled-DOI annotation matches a collapsed body
    ann = "https://doi.org/https:/doi.org/10.1016/j.rse.2020.111685"
    body = "see <https://doi.org/10.1016/j.rse.2020.111685>.".lower()
    assert _uri_in_qmd(ann, body) is True
    # a genuinely-absent link still reports missing
    assert _uri_in_qmd("https://example.org/gone", body) is False


def test_is_cover_or_toc_catches_midsentence_and_plaindigit_affiliations():
    from pdf2md.verify.checks.text_coverage import _is_cover_or_toc
    # actual MRVPP page-2 cover sentences that leaked into "missing text"
    s1 = ("Copernicus Land Monitoring Service (CLMS) Project Officer: Luca Battistella "
          "European Environment Agency (EEA) Kongens Nytorv 6 - 1050 Copenhagen K.")
    s2 = ("Hongxiao Jin1, Zhanzhang Cai1, Lars Eklundh1, Else Swinnen2, Walter Horsten2, "
          "Tim Ng2 1) ULUND, 2) VITO Disclaimer:")
    assert _is_cover_or_toc(s1) is True      # mid-sentence "Project Officer:"
    assert _is_cover_or_toc(s2) is True      # "1) ULUND, 2) VITO" + "Disclaimer:"
    # body prose must NOT be filtered
    assert _is_cover_or_toc(
        "The project officer roles are defined in section 2, and the model runs daily.") is False
    assert _is_cover_or_toc(
        "We fit a spline to the PPI time series to reduce noise across seasons.") is False


def test_link_preservation_skips_editor_links_and_matches_doi_core():
    from pdf2md.verify.checks.link_preservation import _EDITOR_LINK_RE, _uri_in_qmd
    # #1 draw.io / diagrams.net editor links are excluded (figure-editor, not citations)
    assert _EDITOR_LINK_RE.search("https://app.diagrams.net/?page-id=x#Gabc")
    assert _EDITOR_LINK_RE.search("https://www.draw.io/?page-id=x#Gabc")
    assert not _EDITOR_LINK_RE.search("https://land.copernicus.eu/products/x")
    # #2 proxy-host DOI matches on the bare core present in the body
    ann = "https://doi-org.insu.bib.cnrs.fr/10.1016/0034-4257(89)90101-6"
    body = "see https://doi.org/10.1016/0034-4257(89)90101-6 for details".lower()
    assert _uri_in_qmd(ann, body) is True
    # a genuinely-absent URL still reports missing
    assert _uri_in_qmd("https://example.org/gone", body) is False
