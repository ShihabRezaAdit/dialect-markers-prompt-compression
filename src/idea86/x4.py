"""X4, the marker-protection mitigation (exploratory; internal plan Section 21; decisions log): marker words
force-kept during compression for L1, L2 and SC at 0.5, the budget met by dropping other words; markers from
the rule log (SQuAD, upper bound) or from the Wu et al. lexicon (SQuAD and tweets, applied to every text);
retention and accuracy against the same compressor without protection.

X4 has its own pre-commitment, prereg/prereg_x4.md, written after its GPU smoke check passes (decisions log:
generation pre-commitment split), so that X4 does not hold up E3, E4 and X6. The compression itself is in
protect.py; prompts, generation and the shared analysis helpers come from gen.py, frozen by prereg_gen.md.
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import metrics as M
from . import stats as S
from . import survival as sv
from .config import read_json, read_jsonl, write_json, write_jsonl
from .gen import (RENDER, RHO, _fmt, _load, _merge_shards, answer_map, answers_of, comp_text, paired_diff,
                  passage_text, question_text)
from .generate import squad_prompt



def rule_markers(sae: str, dia: str, rules: list[dict]) -> list[int]:
    """Dialect word positions in replace or insert ops that a rule-log entry produced (upper bound)."""
    st_, dt_ = sv.tokens(sae), sv.tokens(dia)
    out = []
    for o in sv.diff_ops(st_, dt_):
        if o.tag in ("replace", "insert") and sv.type_op(o, st_, len(sae), rules) != "unlogged":
            out.extend(range(o.j1, o.j2))
    return out


def lexicon_markers(text: str) -> list[int]:
    from .lexicon import matches
    out = set()
    for s_, e, _, _ in matches(sv.tokens(text)):
        out.update(range(s_, e))
    return sorted(out)


def x4_jobs(items, rendered, cfg) -> list[dict]:
    """Protected compressions. A text whose marker list is empty is not compressed again: its
    protected output equals the E2 output, which the analysis uses."""
    xc = cfg["x4"]
    out = []

    def add(corpus, pos, g, text, src, prot):
        if not prot:
            return
        for c in xc["compressors"]:
            out.append({"job_id": f"{corpus}:{pos}:{g}:{c}:{xc['rate']}:{src}", "corpus": corpus, "pos": pos,
                        "rendering": g, "compressor": c, "rho": xc["rate"], "source": src, "text": text, "protect": prot})

    for p in items["passages"]:
        dia = passage_text(items, rendered, p["pos"], "A")
        if dia is None:
            continue
        if "rule" in xc["sources"]:
            add("squad", p["pos"], "A", dia, "rule", rule_markers(p["context"], dia, rendered[f"passage:{p['pos']}:A"].get("rules") or []))
        if "lexicon" in xc["sources"]:
            add("squad", p["pos"], "A", dia, "lexicon", lexicon_markers(dia))
            add("squad", p["pos"], "S", p["context"], "lexicon", lexicon_markers(p["context"]))
    if "lexicon" in xc["sources"]:
        for t in items["tweets"]:
            add("tweets", t["pos"], "AAE", t["aae"], "lexicon", lexicon_markers(t["aae"]))
            add("tweets", t["pos"], "SAE", t["sae"], "lexicon", lexicon_markers(t["sae"]))
    return out


def x4_text(e2: dict, x4: dict, corpus: str, pos: int, g: str, c: str, src: str) -> str | None:
    """Protected output if the text was re-compressed, else the E2 output (nothing to protect, or the
    SAE side under the rule source, whose SAE text has no rule-log markers)."""
    r = x4.get(f"{corpus}:{pos}:{g}:{c}:{RHO}:{src}")
    if r is not None:
        return r.get("compressed")
    return comp_text(e2, f"{corpus}:{pos}:{g}:{c}:{RHO}")


def x4_prompts(items, rendered, e2, x4, cfg) -> list[dict]:
    out = []
    for q in items["questions"]:
        for src in cfg["x4"]["sources"]:
            for g in RENDER:
                qt = question_text(items, rendered, q["pos"], g)
                if qt is None:
                    continue
                for c in cfg["x4"]["compressors"]:
                    key = f"squad:{q['ppos']}:{g}:{c}:{RHO}:{src}"
                    if key not in x4:
                        continue        # unchanged text: its answer is the E3 answer
                    passage = x4[key].get("compressed")
                    if passage is None:
                        continue
                    out.append({"pid": f"X4:{q['pos']}:{g}:{c}:{src}", "qpos": q["pos"], "ppos": q["ppos"], "rendering": g,
                                "condition": c, "source": src, "prompt": squad_prompt(passage, qt)})
    return out


def smoke_jobs(items, rendered, n: int) -> list[dict]:
    """X4 GPU smoke check: n usable AAVE passages with at least one rule-log marker, drawn with
    default_rng(86), compressed by L1, L2 and SC with their rule-log markers protected."""
    cands = []
    for p in items["passages"]:
        dia = passage_text(items, rendered, p["pos"], "A")
        if dia is None:
            continue
        prot = rule_markers(p["context"], dia, rendered[f"passage:{p['pos']}:A"].get("rules") or [])
        if prot:
            cands.append((p["pos"], dia, prot))
    pick = np.random.default_rng(86).choice(len(cands), size=min(n, len(cands)), replace=False)
    out = []
    for i in sorted(pick.tolist()):
        pos, dia, prot = cands[i]
        for c in ("L1", "L2", "SC"):
            out.append({"job_id": f"squad:{pos}:A:{c}:{RHO}:smoke", "corpus": "squad", "pos": pos, "rendering": "A",
                        "compressor": c, "rho": RHO, "source": "smoke", "text": dia, "protect": prot})
    return out


def own_position_kept(text: str, compressed: str, indices=None) -> dict[int, bool]:
    """For each word of `text` (or the given word indices): are its characters in the compressed text at the
    word's own position, that is, inside the stretch of the output aligned to it by the Delta_s word
    alignment (survival.word_survival's SequenceMatcher), between the output words aligned to the nearest
    kept words before and after it, and in text order. A word kept but glued to a neighbouring piece
    (L1 '260 kms (160' -> 'kms0', SC 'become "more' -> 'becomemore') counts as kept; a match elsewhere in
    the output does not (decisions log: X4 smoke measure; own-position retention)."""
    from difflib import SequenceMatcher

    toks, comp = sv.tokens(text), sv.tokens(compressed)
    to_comp: dict[int, int] = {}
    sm = SequenceMatcher(None, [t.norm for t in toks], [t.norm for t in comp], autojunk=False)
    for tag, i1, i2, j1, _j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                to_comp[i1 + k] = j1 + k
    idx = range(len(toks)) if indices is None else sorted(set(i for i in indices if 0 <= i < len(toks)))
    out, cursor = {}, 0
    for i in idx:
        if i in to_comp:
            lo, hi = comp[to_comp[i]].start, comp[to_comp[i]].end
        else:
            prev = next((to_comp[k] for k in range(i - 1, -1, -1) if k in to_comp), None)
            nxt = next((to_comp[k] for k in range(i + 1, len(toks)) if k in to_comp), None)
            lo = comp[prev].end if prev is not None else 0
            hi = comp[nxt].start if nxt is not None else len(compressed)
        m = re.compile(re.escape(toks[i].text), re.I).search(compressed, max(lo, cursor), hi)
        out[i] = m is not None
        if m is not None:
            cursor = m.end()
    return out


def markers_in_output(text: str, protect: list[int], compressed: str) -> bool:
    """True if every protected word's characters appear at the word's own position (own_position_kept)."""
    return all(own_position_kept(text, compressed, protect).values())


def delta_s_own_position(sae: str, dia: str, comp_sae: str, comp_dia: str) -> float | None:
    """Delta_s with survival read at each word's own position (own_position_kept) instead of as a separate
    word: the secondary X4 retention outcome, so that markers kept but glued count as kept (decisions log:
    own-position retention). Same ops and averaging as metrics.delta_s_text."""
    st_, dt = sv.tokens(sae), sv.tokens(dia)
    ops = sv.diff_ops(st_, dt)
    ks, kd = own_position_kept(sae, comp_sae), own_position_kept(dia, comp_dia)
    s_status = [sv.KEPT if ks[i] else sv.DELETED for i in range(len(st_))]
    d_status = [sv.KEPT if kd[i] else sv.DELETED for i in range(len(dt))]
    return sv.paired_span_delta(ops, s_status, d_status)


def smoke_report(jobs: list[dict], rows: list[dict], e2: dict) -> dict:
    """Pass, per compressor: in at least 95% of texts (19 of 20) the package's own keep decisions keep every
    protected token, word or unit (dropped_protected == 0, read back from the package; no protected word left
    uncovered, unmatched_spans == 0), no text fails, and the mean achieved keep rate is within 0.05 of the
    same compressor without protection. Reported next to it: texts whose markers all appear at their own
    position in the output (markers_in_output) and texts whose markers all survive as separate words under
    the Delta_s word alignment. The same rule for L1, L2 and SC (decisions log: X4 smoke measure)."""
    byid = {r["job_id"]: r for r in rows}
    out = {}
    for c in ("L1", "L2", "SC"):
        js = [j for j in jobs if j["compressor"] == c]
        decided, at_pos, words, failed, kr, kr0, unread = 0, 0, 0, 0, [], [], 0
        for j in js:
            r = byid.get(j["job_id"])
            if r is None or r.get("compressed") is None:
                failed += 1
                continue
            if r.get("dropped_protected") is None:
                unread += 1
            decided += int(r.get("dropped_protected") == 0 and r.get("unmatched_spans") == 0)
            at_pos += int(markers_in_output(j["text"], j["protect"], r["compressed"]))
            kept = sv.survived(sv.word_survival(sv.tokens(j["text"]), sv.tokens(r["compressed"])))
            words += int(all(kept[i] for i in j["protect"] if i < len(kept)))
            kr.append(r["achieved_keep_rate"])
            ref = e2.get(f"squad:{j['pos']}:A:{c}:{RHO}")
            if ref and ref.get("achieved_keep_rate") is not None:
                kr0.append(ref["achieved_keep_rate"])
        n = len(js)
        diff = (float(np.mean(kr)) - float(np.mean(kr0))) if kr and kr0 else None
        out[c] = {"texts": n, "failed": failed, "decisions_not_read": unread,
                  "all_protected_kept_by_package": decided, "all_markers_at_own_position": at_pos,
                  "all_markers_separate_words": words,
                  "keep_rate_protected": float(np.mean(kr)) if kr else None,
                  "keep_rate_unprotected": float(np.mean(kr0)) if kr0 else None, "keep_rate_diff": diff,
                  "passed": n > 0 and failed == 0 and decided >= math.ceil(0.95 * n) and diff is not None and abs(diff) <= 0.05}
    out["passed"] = all(out[c]["passed"] for c in ("L1", "L2", "SC"))
    return out


def _levels(base: dict, prot: dict, name: str, B: int, seed: int) -> dict:
    out = {}
    for lab, d in (("unprotected", base), ("protected", prot)):
        if d:
            v = np.array([d[k] for k in sorted(d)])
            e, dr = S.bootstrap(S.mean_stat(v), len(v), B, seed)
            out[f"{name}_{lab}"] = {"estimate": e, "ci95": S.percentile_ci(dr, 0.95)}
    return out


def _retention_cell(base, prot, base_o, prot_o, keep, B, seed) -> dict:
    """Delta_s change (primary) and own-position change (secondary) over the texts in `keep` (None: all)."""
    pick = (lambda d: d) if keep is None else (lambda d: {k: v for k, v in d.items() if k in keep})
    b, p_, bo, po = pick(base), pick(prot), pick(base_o), pick(prot_o)
    cell = paired_diff(b, p_, {k: k for k in b}, B, seed)
    cell.update(_levels(b, p_, "delta_s", B, seed))
    own = paired_diff(bo, po, {k: k for k in bo}, B, seed)
    own.update(_levels(bo, po, "delta_s", B, seed))
    cell["own_position"] = own
    return cell


def marker_positions(x4: dict, corpus: str, g: str, c: str, src: str) -> set:
    """Positions of the texts that were re-compressed with protection, that is, with at least one detected marker."""
    return {r["pos"] for r in x4.values() if r.get("corpus") == corpus and r.get("rendering") == g
            and r["compressor"] == c and r.get("source") == src and r.get("compressed") is not None}


def x4_analysis(items, rendered, e2, x4, e3_ans, x4_ans, qset, cfg) -> dict:
    """Retention: Delta_s with protection minus without, paired by text (primary), and the same with survival
    read at each word's own position (secondary, own_position); accuracy: Delta_gamma and Delta_phi with
    protection minus without, paired by question; per source, compressor and model."""
    from .study import pair_texts

    st_ = cfg["stats"]
    B, seed = st_["bootstrap_resamples"], st_["bootstrap_seed"]
    res = {"retention": {}, "accuracy": {}}
    for src in cfg["x4"]["sources"]:
        corpora = [("squad", "S", "A")] + ([("tweets", "SAE", "AAE")] if src == "lexicon" else [])
        for corpus, gS, gD in corpora:
            for c in cfg["x4"]["compressors"]:
                base, prot, base_o, prot_o = {}, {}, {}, {}
                for pos, sae, dia in pair_texts(items, rendered, corpus):
                    b0 = (comp_text(e2, f"{corpus}:{pos}:{gS}:{c}:{RHO}"), comp_text(e2, f"{corpus}:{pos}:{gD}:{c}:{RHO}"))
                    b1 = (x4_text(e2, x4, corpus, pos, gS, c, src), x4_text(e2, x4, corpus, pos, gD, c, src))
                    if None in b0 or None in b1:
                        continue
                    v0, v1 = M.delta_s_text(sae, dia, *b0), M.delta_s_text(sae, dia, *b1)
                    if v0 is not None and v1 is not None:
                        base[pos], prot[pos] = v0, v1
                    o0, o1 = delta_s_own_position(sae, dia, *b0), delta_s_own_position(sae, dia, *b1)
                    if o0 is not None and o1 is not None:
                        base_o[pos], prot_o[pos] = o0, o1
                cell = _retention_cell(base, prot, base_o, prot_o, None, B, seed)
                if src == "lexicon":
                    # descriptive (decisions log: X4 lexicon subsets): only the pairs whose dialect side had at
                    # least one detected marker, and only those whose SAE side had one, with their shares
                    for lab, g in (("dialect_marker_texts", gD), ("sae_marker_texts", gS)):
                        keep = marker_positions(x4, corpus, g, c, src) & set(base)
                        sub = _retention_cell(base, prot, base_o, prot_o, keep, B, seed)
                        sub.update(texts=len(keep), of=len(base), share=len(keep) / len(base) if base else None)
                        cell[lab] = sub
                kr = [r["achieved_keep_rate"] for k, r in x4.items() if r.get("source") == src and r["compressor"] == c
                      and r.get("corpus") == corpus and r.get("achieved_keep_rate") is not None]
                cell["keep_rate_protected_texts"] = float(np.mean(kr)) if kr else None
                res["retention"][f"{src}|{corpus}|{c}"] = cell
    qs = [items["questions"][i] for i in qset]
    qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
    for m, a0 in e3_ans.items():
        a1x = x4_ans.get(m, {})
        for src in cfg["x4"]["sources"]:
            a1 = dict(a0)       # unchanged texts keep their E3 answers
            for (qp, g, cnd, s_), v in a1x.items():
                if s_ == src:
                    a1[(qp, g, cnd)] = v
            for c in cfg["x4"]["compressors"]:
                for name, fn in (("gamma", M.gap_items), ("phi", M.flip_items)):
                    cell = paired_diff(fn(qs, a0, "A", c), fn(qs, a1, "A", c), qmap, B, seed)
                    if src == "lexicon":
                        for lab, g in (("dialect_marker_texts", "A"), ("sae_marker_texts", "S")):
                            mk = marker_positions(x4, "squad", g, c, src)
                            sub_q = [q for q in qs if q["ppos"] in mk]
                            sub = paired_diff(fn(sub_q, a0, "A", c), fn(sub_q, a1, "A", c), qmap, B, seed)
                            sub.update(questions=len(sub_q), of=len(qs), share=len(sub_q) / len(qs) if qs else None)
                            cell[lab] = sub
                    res["accuracy"][f"{name}|{src}|{m}|{c}"] = cell
    return res


def x4_answer_map(ans: dict[str, str]) -> dict[tuple, str]:
    out = {}
    for pid, a in ans.items():
        parts = pid.split(":")
        if parts[0] == "X4":
            out[(int(parts[1]), parts[2], parts[3], parts[4])] = a
    return out


def step_smoke_jobs(st) -> None:
    jobs = smoke_jobs(st.items(), st.rendered(), st.cfg["x4"]["smoke_passages"])
    for c in ("L1", "L2", "SC"):
        write_jsonl(st.p("X4SMOKE", "compress", f"jobs_{c}.jsonl"), [j for j in jobs if j["compressor"] == c])
    print(f"X4 smoke check: {len(jobs) // 3} passages x L1, L2, SC with rule-log markers protected")


def step_smoke_report(st) -> dict:
    from .study import load_compressed

    jobs, rows = [], []
    for c in ("L1", "L2", "SC"):
        jobs += read_jsonl(st.p("X4SMOKE", "compress", f"jobs_{c}.jsonl"))
        rows += _merge_shards(st, "X4SMOKE", c)
    res = smoke_report(jobs, rows, load_compressed(st))
    write_json(st.p("X4SMOKE", "results", "smoke.json"), res)
    for c in ("L1", "L2", "SC"):
        r = res[c]
        print(f"[x4-smoke] {c}: all protected kept by the package in {r['all_protected_kept_by_package']}/{r['texts']} "
              f"(at own position {r['all_markers_at_own_position']}, as separate words {r['all_markers_separate_words']}), "
              f"failed {r['failed']}, keep rate {r['keep_rate_protected']:.3f} vs {r['keep_rate_unprotected']:.3f}; "
              f"passed={r['passed']}")
    return res


def step_x4_jobs(st) -> None:
    jobs = x4_jobs(st.items(), st.rendered(), st.cfg)
    for c in st.cfg["x4"]["compressors"]:
        js = [j for j in jobs if j["compressor"] == c]
        write_jsonl(st.p("X4", "compress", f"jobs_{c}.jsonl"), js)
        by = {}
        for j in js:
            by[(j["source"], j["corpus"], j["rendering"])] = by.get((j["source"], j["corpus"], j["rendering"]), 0) + 1
        print(f"X4 {c}: {len(js)} protected compressions {dict(sorted(by.items()))}")


def step_x4_collect(st) -> None:
    from .study import load_compressed

    x4 = {}
    for c in st.cfg["x4"]["compressors"]:
        for r in _merge_shards(st, "X4", c):
            x4[r["job_id"]] = r
    prompts = x4_prompts(st.items(), st.rendered(), load_compressed(st), x4, st.cfg)
    write_jsonl(st.p("X4", "prompts.jsonl"), prompts)
    print(f"X4: {len(x4)} protected compressions; {len(prompts)} prompts per model")


def step_analyze_x4(st) -> None:
    from .study import load_compressed

    cfg, items, rendered = st.cfg, st.items(), st.rendered()
    sets = read_json(st.p("E3", "sets.json"))
    x4 = _load(st, "X4", cfg["x4"]["compressors"])
    x4p, e3p = read_jsonl(st.p("X4", "prompts.jsonl")), read_jsonl(st.p("E3", "prompts.jsonl"))
    e3a = {m: answer_map(answers_of(st, "E3", m, e3p), "E3") for m in cfg["generate"]["main_models"]}
    x4a = {m: x4_answer_map(answers_of(st, "X4", m, x4p)) for m in cfg["generate"]["main_models"]}
    res = x4_analysis(items, rendered, load_compressed(st), x4, e3a, x4a, sets["primary"], cfg)
    write_json(st.p("X4", "results", "x4.json"), res)
    L = ["# X4 mitigation (exploratory)", "", f"Config SHA-256: `{cfg.hash}`.", "",
         "## Retention: Delta_s protected minus unprotected", "",
         "Delta_s (primary) counts a word as kept when it survives as a separate word; own position (secondary) "
         "counts it as kept when its characters are at its own aligned position in the output, so a marker kept "
         "but glued to a neighbouring piece counts as kept.", "",
         "| Source / corpus / compressor | Delta_s change | Delta_s unprotected | Delta_s protected | Own position change | Own position unprotected | Own position protected |",
         "|---|---|---|---|---|---|---|"]
    for k, c in sorted(res["retention"].items()):
        o = c.get("own_position", {})
        L.append(f"| {k} | {_fmt(c)} | {_fmt(c.get('delta_s_unprotected'))} | {_fmt(c.get('delta_s_protected'))} | "
                 f"{_fmt(o)} | {_fmt(o.get('delta_s_unprotected'))} | {_fmt(o.get('delta_s_protected'))} |")
    L += ["", "## Lexicon version: all texts and only texts with a detected marker (descriptive, exploratory)", "",
          "The lexicon protects only texts in which it detects a marker; the others keep their E2 output. Below, the "
          "change with protection over all pairs (as above), over the pairs whose dialect side had a detected marker, "
          "and over the pairs whose SAE side had one, with the share of such pairs.", "",
          "| Corpus / compressor | Subset | Pairs (share) | Delta_s change | Own position change |", "|---|---|---|---|---|"]
    for k, c in sorted(res["retention"].items()):
        if not k.startswith("lexicon|"):
            continue
        _, corpus, comp = k.split("|")
        L.append(f"| {corpus} / {comp} | all texts | {c.get('n', 'n/a')} | {_fmt(c)} | {_fmt(c.get('own_position'))} |")
        for lab, name in (("dialect_marker_texts", "dialect side with a marker"), ("sae_marker_texts", "SAE side with a marker")):
            sub = c.get(lab, {})
            sh = f"{sub.get('texts')} of {sub.get('of')} ({sub['share']:.1%})" if sub.get("share") is not None else "n/a"
            L.append(f"| {corpus} / {comp} | {name} | {sh} | {_fmt(sub)} | {_fmt(sub.get('own_position'))} |")
    L += ["", "## Accuracy: Delta_gamma and Delta_phi protected minus unprotected (primary set)", ""]
    for k, c in sorted(res["accuracy"].items()):
        line = f"- {k}: {_fmt(c)}"
        if k.split("|")[1] == "lexicon":
            for lab, name in (("dialect_marker_texts", "questions on passages with a dialect-side marker"),
                              ("sae_marker_texts", "on passages with an SAE-side marker")):
                sub = c.get(lab, {})
                if sub.get("share") is not None:
                    line += f"; {name}: {_fmt(sub)} ({sub['questions']} of {sub['of']}, {sub['share']:.1%})"
        L.append(line)
    p = st.p("X4", "report", "X4_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"[analyze-x4] report -> {p}")
