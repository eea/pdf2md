"""LLM network layer for the pdf2md tool.

Provider is OpenRouter today; nothing above this module depends on that (the model
comes from --model at runtime). Owns transport selection (base64/URL/skip), the
chat-completions request with the file-parser plugin, retry/backoff, and error
classification.
"""

import argparse
import base64
import json
import logging
import re
import time
from pathlib import Path
from typing import Optional

import requests

log = logging.getLogger(__name__)

# ── Network constants ─────────────────────────────────────────────────────────

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_TIMEOUT_S = 300
MAX_ATTEMPTS = 4

# HTTP status codes / strings that trigger specific handling
_TRANSIENT_STATUSES = {502, 503, 529}
# finish reasons where the model refused rather than failed, so retrying won't help.
# Gemini reports copyright blocking as RECITATION, others say content_filter.
_BLOCKED_FINISH = ("recitation", "content_filter", "safety", "prohibited_content", "blocklist")
_TRANSIENT_STRINGS = ("overloaded", "unavailable", "bad gateway", "service unavailable")
_CONTEXT_STRINGS = ("maximum context", "too many tokens", "context length", "context window")


class _TooLargeError(RuntimeError):
    """Server rejected the payload as too large (HTTP 413)."""


# ── Transport selection ────────────────────────────────────────────────────────

def _derive_url(pdf_path: Path, args: argparse.Namespace) -> Optional[str]:
    """Return a public URL for the PDF if one can be derived, else None."""
    if args.pdf_url:
        return args.pdf_url
    if args.public_base_url:
        base = args.public_base_url.rstrip("/")
        return f"{base}/{pdf_path.name}"
    return None


def _choose_transport(pdf_path: Path, args: argparse.Namespace) -> tuple:
    """Return (transport, file_data, skip_reason).

    transport  : "base64" | "url" | "skip"
    file_data  : the file_data string for the request, or None on skip
    skip_reason: human-readable skip message, or None
    """
    size_mb = pdf_path.stat().st_size / (1024 * 1024)
    if size_mb <= args.max_inline_mb:
        raw = pdf_path.read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        file_data = f"data:application/pdf;base64,{b64}"
        return "base64", file_data, None

    # too big to inline; fall back to URL transport
    url = _derive_url(pdf_path, args)
    if url:
        log.info(
            "%s is %.1f MB (> %.0f MB limit) — using URL transport: %s",
            pdf_path.name, size_mb, args.max_inline_mb, url,
        )
        return "url", url, None

    reason = (
        f"{pdf_path.name} is {size_mb:.1f} MB which exceeds the {args.max_inline_mb:.0f} MB "
        f"inline limit and no public URL is available.\n"
        f"  → Publish the PDF and re-run with:\n"
        f"      --pdf-url <public-url>\n"
        f"    or set --public-base-url <base> to derive the URL automatically."
    )
    return "skip", None, reason


# ── Error classification ───────────────────────────────────────────────────────

def _is_quota_error(s: str) -> bool:
    s = s.lower()
    return any(t in s for t in ("429", "quota", "rate limit", "rate_limit", "too many requests"))


def _is_transient_error(status_code: Optional[int], s: str) -> bool:
    if status_code in _TRANSIENT_STATUSES:
        return True
    sl = s.lower()
    return any(t in sl for t in _TRANSIENT_STRINGS)


def _is_context_overflow(s: str) -> bool:
    sl = s.lower()
    return any(t in sl for t in _CONTEXT_STRINGS)


def _is_too_large(status_code: Optional[int], s: str) -> bool:
    if status_code == 413:
        return True
    sl = s.lower()
    return any(t in sl for t in ("payload too large", "request too large", "request entity too large"))


def _is_credits_error(status_code: Optional[int], s: str) -> bool:
    """No credits, or spend cap hit. HTTP 402, or the message text."""
    if status_code == 402:
        return True
    sl = s.lower()
    return any(
        t in sl
        for t in ("insufficient credits", "purchased credits", "purchase more", "negative credit")
    )


def _extract_retry_delay(s: str, default: float = 60.0) -> float:
    m = re.search(r"retry[_\s]+(?:after|in)[:\s]+(\d+(?:\.\d+)?)", s, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*s(?:ec(?:onds?)?)?", s, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return default


# ── Continuation (long-output) support ─────────────────────────────────────────
# A doc whose Markdown exceeds the output cap can't emit in one reply. Rather than
# slice the source PDF (loses cross-section context), we keep the whole PDF in context
# and stream the *output* across calls, trimming seams to a block boundary (never mid-table).
#
# We do NOT feed the whole output-so-far back each call — that grows input linearly with
# page count and caps the doc at ~500 pages (the context window). Instead each continuation
# gets only a bounded TAIL of the output plus a deterministic resume anchor (the last
# heading, regex-extracted), so per-call input stays ~constant. The real ceiling then
# becomes the PDF itself fitting the context window (~1200 text pages), not output length.
# (A model-emitted progress cursor was tried and removed: across 6 live docs / 24 truncated
# chunks it fired 0 times — truncation always cut it off before the end-marker.)
_MAX_CONTINUATIONS = 40   # tail-only keeps each call cheap, so a high cap is safe; the real
                          # wall is the PDF fitting context. Keep partial + warn if hit.
_TAIL_CHARS = 8000        # ~2 pages of output fed back as the exact-resume anchor


def _heading_outline(text: str, max_lines: int = 200) -> str:
    """A compact map of what's been converted so far — the emitted headings, in order.
    Fed back on each continuation so the model keeps its sense of overall progress; the
    tail alone loses it and the model concludes early (observed: a 131-page doc stopped
    at p106, dropping the last quarter). Bounded — collapses the head of a huge outline."""
    heads = re.findall(r"^\s*(#{1,6}\s+.+?)\s*$", text, re.MULTILINE)
    if not heads:
        return ""
    if len(heads) > max_lines:
        heads = [f"… ({len(heads) - max_lines} earlier sections omitted) …"] + heads[-max_lines:]
    return "\n".join(heads)


def _output_tail(text: str, max_chars: int = _TAIL_CHARS) -> str:
    """The last ~max_chars of `text`, advanced to start at a blank-line boundary so the
    tail begins on a clean block (not mid-paragraph). Bounded, so feeding it back does
    not grow with total output length."""
    tail = text[-max_chars:]
    if len(text) > max_chars:
        nl = tail.find("\n\n")
        if nl != -1:
            tail = tail[nl + 2:]              # ponytail: start-of-tail readability only;
    return tail                              # the tail END is the real (block-trimmed) anchor


def _build_continue_message(outline: str, tail: str, total_pages: int = 0) -> str:
    """Assemble the continuation prompt. Three anchors fight the two failure modes:
    the heading OUTLINE + known PAGE COUNT give progress awareness (so the model doesn't
    conclude early), and the verbatim TAIL gives the exact resume point."""
    pages = (f"The source PDF has {total_pages} pages — keep going until you have "
             f"converted its LAST page.\n" if total_pages else "")
    progress = (f"Sections you have ALREADY produced (do not repeat any of these):\n"
                f"{outline}\n\n" if outline else "")
    return (
        "You are continuing an in-progress conversion of the SAME PDF (still in context). "
        "It is NOT finished. Do NOT conclude, summarise, or stop early — if you are unsure "
        "whether content remains, assume it does and keep converting.\n" + pages + "\n"
        + progress +
        "The final text you produced was:\n---\n" + tail + "\n---\n"
        "Continue from immediately AFTER that text. Output ONLY new Markdown — do not "
        "repeat anything above, do not restart, do not re-emit the YAML frontmatter."
    )


_MAX_REPEAT_RUN = 30        # identical consecutive lines; real docs stay under ~10
_MAX_CHARS_PER_PAGE = 6000  # sanity bound, real docs run ~2300 chars/page
_LOOP_WINDOW = 2000
_LOOP_MAX_PERIOD = 600
_LOOP_MAX_CUTS = 3          # resume attempts after cutting a loop


def _loop_cut(text: str):
    """Detect a repetition loop at the end of `text`.

    The model occasionally gets stuck repeating a short pattern (a table cell, a run
    of dashes) until the token cap kicks in, which leaves the loop at the end of the
    chunk. Works on characters rather than lines because the pattern often contains
    no newline at all. Returns the offset just past the first copy of the repeating
    unit (so a legit first instance survives), or None.
    """
    n = len(text)
    window = min(n, _LOOP_WINDOW)
    if window < 800:
        return None
    w = text[-window:]
    if not w.strip():
        return None
    for p in range(1, _LOOP_MAX_PERIOD + 1):
        if window - p < window // 2:
            break
        if w[p:] == w[:-p]:
            j = n - window
            while j > 0 and text[j - 1] == text[j - 1 + p]:
                j -= 1
            return j + p
    return None


def _excise_loops(text: str):
    """Strip repetition loops anywhere in `text`, keeping one copy of each unit.

    Needed on top of _loop_cut because the model can also recover mid-generation,
    leaving the loop buried between stretches of good output. Returns
    (cleaned_text, chars_removed).
    """
    removed = 0
    # multi-line runs: keep a single line of any run past _MAX_REPEAT_RUN
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        j = i
        while j + 1 < len(lines) and lines[j + 1].strip() == s:
            j += 1
        if s and (j - i + 1) >= _MAX_REPEAT_RUN:
            out.append(lines[i])
            removed += sum(len(lines[k]) + 1 for k in range(i + 1, j + 1))
        else:
            out.extend(lines[i:j + 1])
        i = j + 1
    text = "\n".join(out)

    # intra-line loops: a short unit repeated massively inside one enormous line
    def _shrink(m):
        nonlocal removed
        removed += len(m.group(0)) - len(m.group(1))
        return m.group(1)

    cleaned = []
    for ln in text.split("\n"):
        if len(ln) > 4000:
            ln = re.sub(r"(.{2,60}?)(?:\1){30,}", _shrink, ln)
        cleaned.append(ln)
    return "\n".join(cleaned), removed


def _save_runaway(text: str, filename: str) -> str:
    """Dump looping output to a temp file so the failure can be inspected later."""
    try:
        import tempfile
        f = tempfile.NamedTemporaryFile(
            mode="w", suffix=".runaway.txt", delete=False,
            prefix=Path(filename).stem + "-")
        f.write(text[-100_000:])
        f.close()
        return f.name
    except Exception:                       # noqa: BLE001 — diagnostics are best-effort
        return ""


def _is_truncated(finish) -> bool:
    """Did the model hit its output-token ceiling? ('length' via OpenRouter, 'MAX_TOKENS' native.)"""
    return bool(finish and str(finish).lower() in ("length", "max_tokens"))


def _trim_to_block_boundary(text: str) -> tuple:
    """Split `text` at the last blank-line boundary that leaves no code fence or
    HTML table open, returning (safe, carry). `carry` (the partial trailing block)
    is regenerated whole next call so seams never land mid-table/fence. Returns
    (text, "") when no clean boundary exists (one block > the whole output)."""
    idx = len(text)
    while True:
        cut = text.rfind("\n\n", 0, idx)
        if cut == -1:
            return text, ""            # no earlier boundary — continue in place
        cut += 2
        head = text[:cut]
        fences_balanced = head.count("```") % 2 == 0
        tables_balanced = (len(re.findall(r"<table\b", head, re.I))
                           == len(re.findall(r"</table\s*>", head, re.I)))
        if fences_balanced and tables_balanced:
            return head, text[cut:]
        idx = cut - 2


def _dedup_seam(acc: str, cont: str, window: int = 2000) -> str:
    """Strip any leading overlap where a continuation re-emits text already in
    `acc` (a model ignoring 'do not repeat'). Requires a ≥24-char match so
    coincidental short overlaps aren't stripped."""
    if not acc or not cont:
        return cont
    tail = acc[-window:]
    for k in range(min(len(tail), len(cont)), 24, -1):
        if tail.endswith(cont[:k]):
            return cont[k:]
    return cont


def _merge_usage(dst: dict, src: dict) -> None:
    """Accumulate token counts and USD cost across continuation calls."""
    for k, v in (src or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            dst[k] = dst.get(k, 0) + v
        else:
            dst.setdefault(k, v)


# ── API call ──────────────────────────────────────────────────────────────────

def call_openrouter(
    *,
    api_key: str,
    model: str,
    engine: str,
    system_instruction: str,
    user_prompt: str,
    file_data: str,
    filename: str,
    timeout: int = DEFAULT_TIMEOUT_S,
    dry_run: bool = False,
    return_usage: bool = False,
    stream: bool = False,
    on_delta=None,
    max_tokens: int = None,
    temperature: float = None,   # None = provider default; 0 = greedy (least random)
    total_pages: int = 0,   # source page count; fed to continuations to prevent early stop
):
    """POST to OpenRouter chat-completions, return the model's text response.

    With ``stream=True`` reads incrementally, firing ``on_delta`` per chunk; the
    accumulated text matches the non-stream path. With ``return_usage=True``
    returns ``(text, usage_dict)`` (usage carries the USD ``cost``), else ``text``.

    Retries quota (429), transient (502/503/529), and network timeouts. Raises
    _TooLargeError on 413 (caller tries URL fallback) and RuntimeError on context
    overflow or persistent failure after MAX_ATTEMPTS.
    """
    if dry_run:
        log.info("[DRY RUN] Would POST to %s with model=%s engine=%s", OPENROUTER_URL, model, engine)
        log.info("[DRY RUN] file_data prefix: %s…", file_data[:80])
        return ("", {}) if return_usage else ""

    cap = max_tokens or _model_max_tokens(model)
    # The PDF lives in this base message, re-sent every call (source never sliced).
    base_messages = [
        {"role": "system", "content": system_instruction},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                # Cache breakpoint on the PDF: maps to Gemini's prompt cache, so each
                # continuation bills the byte-identical PDF prefix at the cached rate.
                {"type": "file", "file": {"filename": filename, "file_data": file_data},
                 "cache_control": {"type": "ephemeral"}},
            ],
        },
    ]

    accumulated, merged_usage, prev_safe = "", {}, None
    loop_cuts = 0
    for i in range(_MAX_CONTINUATIONS):
        messages = list(base_messages)
        if accumulated:
            # Tail-only continuation: bounded tail + resume anchor, NOT the whole output,
            # so per-call input stays flat regardless of page count (PDF stays in context).
            messages.append({"role": "user", "content": _build_continue_message(
                _heading_outline(accumulated), _output_tail(accumulated), total_pages)})
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": cap,
            "plugins": [{"id": "file-parser", "pdf": {"engine": engine}}],
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if stream:
            payload["stream"] = True
        content, usage, finish = _post_with_retries(
            api_key=api_key, payload=payload, label=filename, timeout=timeout,
            stream=stream, on_delta=on_delta, allow_truncation=True)
        _merge_usage(merged_usage, usage)
        content = _dedup_seam(accumulated, content or "")
        prev_len = len(accumulated)
        accumulated += content

        # Repetition guard: cut an active loop and let the next continuation resume
        # past it (a retry usually escapes). The seam dedup can't help here — the
        # loop happens inside a single generation, not at the seam.
        cut = _loop_cut(accumulated)
        if cut is not None:
            loop_cuts += 1
            dump = _save_runaway(accumulated, filename)
            log.error("Repetition loop in %s — cut %d char(s), resuming (%d/%d)%s",
                      filename, len(accumulated) - cut, loop_cuts, _LOOP_MAX_CUTS,
                      "; dump: " + dump if dump else "")
            accumulated = accumulated[:cut].rstrip() + "\n"
            if loop_cuts >= _LOOP_MAX_CUTS:
                break
            continue
        if total_pages and len(accumulated) > total_pages * _MAX_CHARS_PER_PAGE:
            dump = _save_runaway(accumulated, filename)
            log.error("Output for %s hit the size cap (%d chars, ~%d pages); stopping%s",
                      filename, len(accumulated), total_pages,
                      "; dump: " + dump if dump else "")
            if prev_len > 0:
                accumulated = accumulated[:prev_len].rstrip() + "\n"
            else:
                # first chunk already over the cap: keep a prefix, not nothing
                keep = total_pages * (_MAX_CHARS_PER_PAGE // 2)
                safe, _c = _trim_to_block_boundary(accumulated[:keep])
                accumulated = safe or accumulated[:keep]
            break

        if not _is_truncated(finish):
            break
        if not content.strip():
            break   # no progress — stop rather than loop on an empty continuation
        # Trim to a block boundary and drop the partial trailing block so the model
        # regenerates it whole. If no boundary can advance (a block bigger than one
        # output, e.g. a giant table), keep the partial and let the model continue it.
        safe, _carry = _trim_to_block_boundary(accumulated)
        if safe and safe != prev_safe:
            accumulated = safe
        prev_safe = safe
        if i == _MAX_CONTINUATIONS - 1:
            log.error(
                "Continuation cap (%d) reached for %s — output kept but likely "
                "incomplete; verify text_coverage will flag missing content.",
                _MAX_CONTINUATIONS, filename)

    # final sweep for loops the model recovered from on its own
    accumulated, excised = _excise_loops(accumulated)
    if excised:
        log.warning("Excised %d char(s) of repetition loops from %s", excised, filename)
    return (accumulated, merged_usage) if return_usage else accumulated


# Detection returns a small JSON object; observed gemini-2.5-pro completions
# (thinking + output) ran 7-13k tokens, so this leaves ~2x headroom. The cap
# matters because OpenRouter rejects a request whose max_tokens the balance can't
# cover upfront (an uncapped detect call needs ~$0.65/page of headroom it won't
# spend). Only the detector is capped; conversion keeps the full budget.
DETECT_MAX_TOKENS=8192
# 3.5-flash's mandatory reasoning eats small max_tokens caps; not for detection (boxes flip to y-first)
MINIMAL_REASONING = {"effort": "minimal"}

# ── Model output limits (OpenRouter caps) ──────────────────────────────────────
# Conservative defaults; the model may support more, but we cap here for safety.
# Per-model overrides go here if ever needed; API-reported limits used otherwise.
_CONVERSION_MAX_TOKENS = {}
_CONVERSION_DEFAULT_MAX = 16384


def validate_key(api_key: str, timeout: int = 10) -> tuple:
    """Pre-flight: is this OpenRouter key actually accepted? Returns (ok, message).

    Hits GET /api/v1/key (no generation, effectively free). ok=True on 200. A
    definitive 401/402 returns ok=False with a friendly, actionable message so the
    run stops before spending. A network/timeout error returns ok=True (skip the
    check) — a flaky connection must not block an otherwise-valid run."""
    import json
    import urllib.error
    import urllib.request
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/key",
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "pdf2md/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            json.loads(resp.read())
        return True, "ok"
    except urllib.error.HTTPError as e:
        if e.code == 401:
            return False, (
                "Your OpenRouter API key was rejected (HTTP 401 'User not found'). "
                "The key is invalid, revoked, or belongs to a different account. "
                "Set a valid OPENROUTER_API_KEY, or run 'pdf2md --setup'.")
        if e.code == 402:
            return False, (
                "Your OpenRouter account has no credit (HTTP 402). Add credits at "
                "https://openrouter.ai/settings/credits, or use a ':free' model via --model.")
        return False, f"OpenRouter rejected the key check (HTTP {e.code})."
    except Exception as e:                  # noqa: BLE001 — never block on a flaky check
        log.debug("key validation skipped (network error): %s", e)
        return True, "skipped (network error)"


def _fetch_openrouter_limits(api_key: str = "") -> dict:
    """Query OpenRouter /models for top_provider.max_completion_tokens per model.
    Cached to ~/.pdf2md/model_limits.json for 24h."""
    import json, time
    cache_path = Path.home() / ".pdf2md" / "config.json"
    now = time.time()

    # Return cached if fresh (< 24h)
    if cache_path.exists():
        try:
            cfg = json.loads(cache_path.read_text())
            limits = cfg.get("model_limits", {})
            if now - limits.get("_fetched_at", 0) < 86400:
                return limits
        except Exception:
            pass

    # Fetch from OpenRouter (public endpoint, no auth needed)
    try:
        import urllib.request
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/models",
            headers={"User-Agent": "pdf2md/1.0"}
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
    except Exception:
        log.warning("Could not fetch model limits from OpenRouter — using defaults")
        return {}

    limits = {"_fetched_at": now}
    for m in data.get("data", []):
        tp = m.get("top_provider", {})
        max_tok = tp.get("max_completion_tokens")
        if max_tok:
            limits[m["id"]] = max_tok
        # capability metadata for the pre-flight model check
        meta = limits.setdefault("_meta", {})
        meta[m["id"]] = {
            "modalities": (m.get("architecture") or {}).get("input_modalities") or [],
            "context_length": m.get("context_length"),
        }

    # Persist into config.json under model_limits key
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        cfg = {}
        if cache_path.exists():
            try:
                cfg = json.loads(cache_path.read_text())
            except Exception:
                pass
        cfg["model_limits"] = limits
        cache_path.write_text(json.dumps(cfg, indent=2))
    except Exception:
        pass

    return limits


# rough tokens per source page, for context-fit estimates (measured ~800 on our docs)
_TOKENS_PER_PAGE = 800
_GUARDRAIL_NOTE_PAGES = 100   # long published docs: show the copyright-guardrail note


def check_model_fit(model: str, pages: int = 0, limits: dict = None) -> list:
    """Sanity-check --model against the cached OpenRouter metadata, before any spend.

    Returns a list of {"level": "error"|"warn"|"info", "msg": ...} for the CLI/UI to
    show. `limits` is injectable for tests.
    """
    notes = []
    if limits is None:
        limits = _fetch_openrouter_limits()
    meta = (limits.get("_meta") or {}).get(model)

    if meta is not None:
        mods = meta.get("modalities") or []
        if mods and "file" not in mods:
            notes.append({"level": "error", "msg": (
                f"{model} does not accept file input (supports: {', '.join(mods)}) — "
                f"it cannot read PDFs. Use a file-capable model such as "
                f"google/gemini-3.5-flash.")})
        ctx = meta.get("context_length")
        if ctx and pages and pages * _TOKENS_PER_PAGE > ctx * 0.9:
            notes.append({"level": "error", "msg": (
                f"~{pages} pages (~{pages * _TOKENS_PER_PAGE // 1000}k tokens) will not "
                f"fit {model}'s {ctx // 1000}k-token context window — the document is "
                f"too long for this model.")})

    # provider quirks the metadata doesn't expose
    if model.startswith("anthropic/") and pages > 100:
        notes.append({"level": "warn", "msg": (
            f"Anthropic models reject PDFs over 100 pages (this one has {pages}) — "
            f"the conversion will likely fail.")})
    if pages > _GUARDRAIL_NOTE_PAGES:
        notes.append({"level": "info", "msg": (
            "Long published documents can trip copyright/recitation guardrails on some "
            "models (seen with gemini-pro variants): coverage collapses with no clear "
            "error. If that happens, switch models.")})
    return notes


def _model_max_tokens(model: str) -> int:
    """Return the conversion max_tokens ceiling for a model.
    Resolution order: hardcoded override → OpenRouter API → default."""
    # 1. Hardcoded overrides (for models where we want conservative caps)
    for prefix, limit in _CONVERSION_MAX_TOKENS.items():
        if model.startswith(prefix):
            return limit

    # 2. Query OpenRouter API for actual model limit
    limits = _fetch_openrouter_limits()
    if model in limits:
        return limits[model]

    # 3. Try prefix match against API models
    for api_model, limit in limits.items():
        if model.startswith(api_model) or api_model.startswith(model):
            return limit

    return _CONVERSION_DEFAULT_MAX

# Force a JSON object, not free-form reasoning: gemini-2.5-pro intermittently
# returns prose-only or empty output here. JSON mode fixes the "no parseable JSON"
# failures; reasoning still happens internally.
DETECT_RESPONSE_FORMAT = {"type": "json_object"}


def call_vision(
    *,
    api_key: str,
    model: str,
    system_instruction: str,
    user_prompt: str,
    image_data_uris: list,
    timeout: int = DEFAULT_TIMEOUT_S,
    max_tokens: int = DETECT_MAX_TOKENS,
    response_format: Optional[dict] = DETECT_RESPONSE_FORMAT,
    reasoning: Optional[dict] = None,
    return_usage: bool = False,
):
    """POST page images (data URIs) to a multimodal model, return its text.

    Used by the figure detector. No file-parser plugin, so the model sees the
    images directly and the coordinate frame is the image we sent (dimensions we
    control). response_format defaults to JSON mode. With ``return_usage=True``
    returns ``(text, usage_dict)``, else ``text``. Same retry/error semantics as
    call_openrouter.
    """
    content = [{"type": "text", "text": user_prompt}]
    content += [
        {"type": "image_url", "image_url": {"url": uri}} for uri in image_data_uris
    ]
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": content},
        ],
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        payload["response_format"] = response_format
    if reasoning is not None:
        payload["reasoning"] = reasoning
    text, usage = _post_with_retries(
        api_key=api_key, payload=payload, label="figure-detection", timeout=timeout
    )
    return (text, usage) if return_usage else text


def _log_usage(usage: Optional[dict], label: str) -> None:
    """Log token counts and cost from an OpenRouter usage block, if present."""
    if not usage:
        return
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    cost = usage.get("cost")
    log.info(
        "usage[%s]: prompt=%s completion=%s total=%s%s%s",
        label,
        usage.get("prompt_tokens"),
        usage.get("completion_tokens"),
        usage.get("total_tokens"),
        f" cached={cached}" if cached else "",
        f" cost=${cost:.6f}" if isinstance(cost, (int, float)) else "",
    )


def _headers(api_key: str) -> dict:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/eea/CLMS_documents",
        "X-Title": "CLMS pdf2md",
    }


def _consume_sse(resp, on_delta) -> tuple:
    """Read an OpenRouter SSE stream into (content, usage, finish_reason).

    Accumulates `choices[0].delta.content`, firing `on_delta(piece)` per chunk (a
    UI callback whose exceptions must not break the conversion). The `usage` block
    arrives on a late chunk.
    """
    # text/event-stream has no charset, so requests defaults to Latin-1 (RFC 2616)
    # and mangles UTF-8 (curly quotes, →, em-dash, °, accents). The body is UTF-8.
    resp.encoding = "utf-8"
    parts, usage, finish = [], {}, None
    for raw in resp.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        data_str = raw[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if chunk.get("usage"):
            usage = chunk["usage"]
        for ch in (chunk.get("choices") or []):
            piece = (ch.get("delta") or {}).get("content")
            if piece:
                parts.append(piece)
                if on_delta:
                    try:
                        on_delta(piece)
                    except Exception:   # noqa: BLE001 — UI must not break conversion
                        pass
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    return "".join(parts), usage, finish


def _post_with_retries(*, api_key: str, payload: dict, label: str, timeout: int,
                       stream: bool = False, on_delta=None,
                       allow_truncation: bool = False) -> tuple:
    """POST a chat-completions payload with retry/backoff and error classification.

    Shared by call_openrouter and call_vision. With ``stream=True`` reads content
    incrementally from the SSE stream, firing ``on_delta`` per chunk. Returns
    ``(content, usage_dict)`` — or ``(content, usage_dict, finish_reason)`` when
    ``allow_truncation`` is set, so the caller can continue a truncated output
    instead of failing. Raises _TooLargeError on 413 and RuntimeError on context
    overflow, no-credits, non-retryable errors, or persistent failure after
    MAX_ATTEMPTS.
    """
    headers = _headers(api_key)
    # ask OpenRouter to include cost + token accounting in usage
    payload.setdefault("usage", {"include": True})
    last_exc = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        log.info("[attempt %d/%d] Calling %s …", attempt, MAX_ATTEMPTS, payload.get("model"))
        try:
            resp = requests.post(OPENROUTER_URL, headers=headers, json=payload,
                                 timeout=timeout, stream=stream)
            status = resp.status_code

            if status == 200:
                if stream:
                    content, usage, finish = _consume_sse(resp, on_delta)
                else:
                    data = resp.json()
                    usage = data.get("usage") or {}
                    choice = (data.get("choices") or [{}])[0]
                    content = (choice.get("message") or {}).get("content")
                    finish = choice.get("finish_reason") or choice.get("native_finish_reason")
                _log_usage(usage, label)
                # guardrail refusal (Gemini: RECITATION) — the model won't reproduce
                # this document, so don't burn retries on it
                if finish and str(finish).lower() in _BLOCKED_FINISH:
                    raise RuntimeError(
                        f"{label}: generation blocked by the model's content guardrails "
                        f"(finish_reason={finish}). This typically means copyright/"
                        f"recitation protection refused to reproduce the document — "
                        f"common for published PDFs on some models. Try a different model."
                    )
                # Truncation (hit output-token ceiling): conversion passes
                # allow_truncation to continue across calls; detect/postfix have small
                # bounded outputs, so a truncated JSON/patch there is a real error.
                if _is_truncated(finish) and not allow_truncation:
                    spent = (usage or {}).get("completion_tokens", 0)
                    if not (content or "").strip() and spent > 500:
                        # whole budget spent on hidden reasoning (or guardrails ate
                        # the text); a retry would do the same
                        raise RuntimeError(
                            f"{label}: the model consumed {spent} completion tokens but "
                            f"returned no text. Its reasoning may have exhausted the "
                            f"budget, or content/copyright guardrails suppressed the "
                            f"output. Try a non-reasoning or different model."
                        )
                    raise RuntimeError(
                        f"Output truncated for {label}: the model hit its output-token "
                        f"limit (finish_reason={finish}) and returned an incomplete "
                        f"result (~{len(content or '')} chars). The document is too long "
                        f"to convert in a single pass — split it or convert in sections."
                    )
                if content:
                    return (content, usage, finish) if allow_truncation else (content, usage)
                # Empty 200: thinking models (e.g. gemini-2.5-pro) intermittently
                # return no content. A stream yielding zero content tokens is the
                # same failure; retry.
                spent = (usage or {}).get("completion_tokens", 0)
                log.warning(
                    "[attempt %d/%d] Empty 200 response (finish_reason=%s, "
                    "completion_tokens=%s) — retrying",
                    attempt, MAX_ATTEMPTS, finish, spent,
                )
                hint = ""
                if spent and spent > 500:
                    # tokens billed but nothing came back — reasoning burn or guardrails
                    hint = (f" The model consumed {spent} completion tokens yet returned "
                            f"no text — its reasoning may have exhausted the budget, or "
                            f"content/copyright guardrails suppressed the output. Try a "
                            f"non-reasoning or different model.")
                last_exc = RuntimeError(f"empty response (finish_reason={finish}).{hint}")
                time.sleep(3 * attempt)
                continue

            body = resp.text
            err_str = f"HTTP {status}: {body}"

            # context overflow: report, don't retry
            if _is_context_overflow(body):
                raise RuntimeError(
                    f"Context overflow for {label}: model reports the input "
                    f"is too long to process in one pass. Detail: {body[:400]}"
                )

            # too large: caller tries URL fallback or skips
            if _is_too_large(status, body):
                raise _TooLargeError(
                    f"{label} exceeds the model's inline payload limit "
                    f"(HTTP {status}). Try URL transport."
                )

            # no credits or spend cap: report, don't retry. Usually a free-tier
            # account that never purchased credits, or the key's spend cap.
            if _is_credits_error(status, body):
                raise RuntimeError(
                    f"OpenRouter rejected the request for lack of credits (HTTP {status}).\n"
                    f"  This usually means the account behind OPENROUTER_API_KEY has not "
                    f"purchased credits — free-tier accounts can only call ':free' models.\n"
                    f"  Fix: add credits at https://openrouter.ai/settings/credits (a few "
                    f"dollars unlocks all paid models; a short PDF costs cents), or use a key "
                    f"from a funded account, or pass a ':free' model via --model.\n"
                    f"  Detail: {body[:300]}"
                )

            # quota / rate-limit: back off and retry
            if _is_quota_error(err_str):
                delay = _extract_retry_delay(body) + 1
                log.warning(
                    "[attempt %d/%d] Quota/rate-limit error — waiting %.0fs: %s",
                    attempt, MAX_ATTEMPTS, delay, body[:200],
                )
                time.sleep(delay)
                last_exc = RuntimeError(err_str)
                continue

            # transient server error: exponential backoff
            if _is_transient_error(status, body):
                delay = 5 * (2 ** (attempt - 1))
                log.warning(
                    "[attempt %d/%d] Transient error (HTTP %d) — waiting %.0fs",
                    attempt, MAX_ATTEMPTS, status, delay,
                )
                time.sleep(delay)
                last_exc = RuntimeError(err_str)
                continue

            # non-retryable API error
            raise RuntimeError(f"OpenRouter API error for {label}: {err_str}")

        except (requests.Timeout, requests.ConnectionError,
                requests.exceptions.ChunkedEncodingError) as exc:
            # transient network blips: back off and retry rather than aborting a
            # long multi-page run
            delay = 5 * attempt
            log.warning(
                "[attempt %d/%d] Network error (%s) — waiting %.0fs before retry",
                attempt, MAX_ATTEMPTS, type(exc).__name__, delay,
            )
            time.sleep(delay)
            last_exc = RuntimeError(f"Network error on attempt {attempt}: {exc}")
            continue

        except (_TooLargeError, RuntimeError):
            raise

        except Exception as exc:
            raise RuntimeError(f"Unexpected error calling OpenRouter for {label}: {exc}") from exc

    raise RuntimeError(f"All {MAX_ATTEMPTS} attempts failed for {label}. Last error: {last_exc}")