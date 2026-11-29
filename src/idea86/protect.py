"""X4 mitigation: compression with dialect-marker words force-kept (decisions log: X4 design).

Kept apart from compress.py on purpose: compress.py is one of the modules frozen by the first
pre-commitment (E2 and E5a ran with it) and stays byte-identical. This module only wraps it:

  L1  llmlingua's structured compression: marker spans in <llmlingua, compress=False> segments
      (rate 1.0, every token kept), the rest at (rho * W - M) / (W - M) for W words of which M are
      protected, so the whole text keeps rho of its words.
  L2  llmlingua-2's own word probabilities, with every word that overlaps a marker set to 1.0 before
      the package's percentile threshold; the same share of tokens is kept, others are dropped.
  SC  Selective Context's own lexical units, with every unit that overlaps a marker given a
      self-information above all others before the package's percentile threshold.

`protect` in a job is a list of word-token indices into survival.tokens(text).
"""
from __future__ import annotations

import re
import time
import types

from .compress import LLMLinguaFamily, _path, achieved_keep_rate, make_selective_context, record, sc_compress
from .survival import tokens

FORCED_INFO = 1e9


def protect_spans(text: str, protect: list[int]) -> list[tuple[int, int]]:
    """Character spans of the protected word tokens, adjacent ones (separated only by spaces) merged."""
    toks = tokens(text)
    spans = sorted((toks[i].start, toks[i].end) for i in set(protect) if 0 <= i < len(toks))
    out: list[list[int]] = []
    for a, b in spans:
        if out and not text[out[-1][1]:a].strip():
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def other_rate(text: str, protect: list[int], rho: float) -> float:
    """Keep rate for the unprotected words so that the whole text keeps rho of its words (never 0,
    which llmlingua would read as 'no rate given')."""
    W, M = len(tokens(text)), len(set(protect))
    if W <= M:
        return 1.0
    return max(1e-6, min(1.0, (rho * W - M) / (W - M)))


def structured_text(text: str, spans: list[tuple[int, int]], rate: float) -> str:
    parts, prev = [], 0
    for a, b in spans:
        if a > prev:
            parts.append(f"<llmlingua, rate={rate:.6f}>{text[prev:a]}</llmlingua>")
        parts.append(f"<llmlingua, compress=False>{text[a:b]}</llmlingua>")
        prev = b
    if prev < len(text):
        parts.append(f"<llmlingua, rate={rate:.6f}>{text[prev:]}</llmlingua>")
    return "".join(parts)


def force_words(words: list[str], probs: list[list[float]], st: dict) -> None:
    """Set to 1.0 the probabilities of llmlingua-2 words (in text order) that overlap a protected span;
    each word is located in the original text from a moving cursor."""
    text, spans = st["text"], st["spans"]
    for i, w in enumerate(words):
        pure = w.replace("▁", "").strip()
        if not pure:
            continue
        k = text.find(pure, st["cursor"])
        if k < 0:
            st["misaligned"] += 1
            continue
        e = k + len(pure)
        st["cursor"] = e
        if any(a < e and k < b for a, b in spans):
            probs[i] = [1.0] * len(probs[i])
            st["forced"] += 1


def install_l2_hook(PC) -> None:
    """Wrap llmlingua 0.2.2's private word-merging step (called once per chunk in __compress) so that,
    while a protected text is compressed, its marker words get probability 1.0."""
    name = "_PromptCompressor__merge_token_to_word"
    orig = getattr(PC, name)
    if getattr(orig, "_idea86_protect", False):
        return

    def merged(self, *args, **kwargs):
        words, probs, probs_nf = orig(self, *args, **kwargs)
        st = getattr(self, "_idea86_protect", None)
        if st:
            force_words(words, probs, st)
        return words, probs, probs_nf
    merged._idea86_protect = True
    setattr(PC, name, merged)


def unit_spans(context: str, units: list[str]) -> list[tuple[int, int] | None]:
    """Character span in `context` of each Selective Context unit, in order; a run of U+FFFD stands for
    the non-ASCII character(s) it replaced; a unit of only U+FFFD or spaces gets None (as in the E5a
    fix; repeated here because mechanism.py is frozen)."""
    repl, nonascii = "�", r"[^\x00-\x7f]*?"
    out, pos = [], 0
    for u in units:
        s_ = u.strip()
        if not s_ or not s_.strip(repl):
            out.append(None)
            continue
        if repl in s_:
            pat = "".join(nonascii if part.startswith(repl) else re.escape(part)
                          for part in re.split(f"({repl}+)", s_) if part)
            m = re.compile(pat).search(context, pos)
            if m is None:
                raise ValueError(f"unit {s_!r} not found in the cleaned text")
            i, j = m.start(), m.end()
        else:
            i = context.find(s_, pos)
            if i < 0:
                raise ValueError(f"unit {s_!r} not found in the cleaned text")
            j = i + len(s_)
        out.append((i, j))
        pos = j
    return out


def forced_info(units: list[str], info: list[float], st: dict) -> list[float]:
    spans = unit_spans(st["context"], list(units))
    out = [FORCED_INFO if sp and any(a < sp[1] and sp[0] < b for a, b in st["spans"]) else v for sp, v in zip(spans, info)]
    st["forced"] = sum(1 for v in out if v == FORCED_INFO)
    return out


# ---------------------------------------------------------------- per compressor

def l1_protected(fam: LLMLinguaFamily, text: str, protect: list[int], rho: float) -> dict:
    spans = protect_spans(text, protect)
    if not spans:
        return fam.l1(text, rho)
    if "<" in text:
        return {"compressed_prompt": None, "excluded": "angle_bracket_in_text"}
    r = other_rate(text, protect, rho)
    w = fam.window(text)
    res = fam.llama.structured_compress_prompt([structured_text(text, spans, r)], rate=r, use_context_level_filter=False,
                                               use_token_level_filter=True, iterative_size=w, condition_in_question="none")
    return {**res, "iterative_size": w, "other_rate": r}


def l2_protected(fam: LLMLinguaFamily, text: str, protect: list[int], rho: float) -> dict:
    install_l2_hook(fam._PC)
    st = {"text": text, "spans": protect_spans(text, protect), "cursor": 0, "misaligned": 0, "forced": 0}
    fam.xlmr._idea86_protect = st if st["spans"] else None
    try:
        res = fam.l2(text, rho)
    finally:
        fam.xlmr._idea86_protect = None
    return {**res, "forced_words": st["forced"], "misaligned_words": st["misaligned"]}


def make_protected_sc(path_gpt2: str):
    sc = make_selective_context(path_gpt2)
    base = sc.self_info_mask

    def self_info_mask(self, sents, self_info, mask_level):
        st = getattr(self, "_idea86_protect", None)
        if st and mask_level == "phrase":
            self_info = forced_info(sents, self_info, st)
        return base(sents, self_info, mask_level)
    sc.self_info_mask = types.MethodType(self_info_mask, sc)
    sc._idea86_protect = None
    return sc


def sc_protected(sc, text: str, protect: list[int], rho: float, level: str, max_tokens: int) -> dict:
    if not protect:
        return sc_compress(sc, text, rho, level, max_tokens)
    n_gpt2 = len(sc.tokenizer(text, add_special_tokens=False)["input_ids"]) + 1
    if n_gpt2 > max_tokens:
        return {"compressed_prompt": None, "excluded": "over_gpt2_window", "gpt2_tokens": n_gpt2}
    context = sc.beautify_context(text)
    ct, tt = tokens(context), tokens(text)
    if [t.norm for t in ct] != [t.norm for t in tt]:
        return {"compressed_prompt": None, "excluded": "cleaning_changed_words"}
    st = {"context": context, "spans": [(ct[i].start, ct[i].end) for i in sorted(set(protect)) if i < len(ct)], "forced": 0}
    sc._idea86_protect = st
    try:
        out, _ = sc(text, reduce_ratio=1 - rho, reduce_level=level)
    finally:
        sc._idea86_protect = None
    return {"compressed_prompt": out, "gpt2_tokens": n_gpt2, "forced_units": st["forced"]}


def run_protected_jobs(jobs: list[dict], compressor: str, cfg) -> list[dict]:
    if compressor in ("L1", "L2"):
        fam = LLMLinguaFamily(_path(cfg, "llama2") if compressor == "L1" else None,
                              _path(cfg, "xlmr") if compressor == "L2" else None)
        fn = (lambda j: l1_protected(fam, j["text"], j["protect"], j["rho"])) if compressor == "L1" else \
             (lambda j: l2_protected(fam, j["text"], j["protect"], j["rho"]))
    elif compressor == "SC":
        sc = make_protected_sc(_path(cfg, "gpt2"))
        fn = lambda j: sc_protected(sc, j["text"], j["protect"], j["rho"],  # noqa: E731
                                    cfg["compress"]["sc_reduce_level"], cfg["compress"]["sc_max_gpt2_tokens"])
    else:
        raise SystemExit(f"X4 protects L1, L2 and SC only, not {compressor}")
    out = []
    for j in jobs:
        t0 = time.perf_counter()
        res = fn(j)
        rec = record({k: v for k, v in j.items() if k != "protect"}, res, time.perf_counter() - t0)
        rec["protected_words"] = len(set(j["protect"]))
        for k in ("forced_words", "forced_units", "misaligned_words", "other_rate"):
            if k in res:
                rec[k] = res[k]
        out.append(rec)
    return out


__all__ = ["run_protected_jobs", "protect_spans", "other_rate", "structured_text", "force_words", "unit_spans",
           "forced_info", "achieved_keep_rate"]
