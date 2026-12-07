"""Robustness analyses, part A (exploratory; decisions log, 7 December 2026): from saved main-study outputs.

Added after the main experiments, for robustness; exploratory; outside every Holm family. No new compression
or generation except A5, which re-compresses 100 SAE SQuAD passages with LLMLingua (L1) on one GPU.

  A1  Re-scoring SQuAD answers (E3 cells, X4 and X4b) under two scoring variants, next to the original scoring:
        v1  dialect-symmetric normalisation: SQuAD v1.1 normalisation, then also the determiner substitutes that
            the rendering's active features put in place of a/an/the are removed, in every answer and gold;
            the substitutes are read off the E1 rule logs (replace ops with one SAE article and one other
            dialect word, typed by a logged feature; a word is a substitute with at least MIN_SUB_OPS such ops);
        v2  the gold set extended with the aligned span of each gold answer in the rendered AAVE passage
            (word alignment of the SAE and AAVE passages, as for Delta_s); each answer scores the max over
            the SAE golds and the aligned AAVE spans; original normalisation.
      Recomputed: EM and F1 per model, rendering and condition; the accuracy gap without compression
      (SAE minus AAVE, F1 and EM); Delta_gamma for L1, L2, SC and R; the X4 change (rule-log and lexicon
      protection minus none) and the X4b changes in Delta_gamma. Flips do not use gold answers: the script
      recomputes the flip cells and stops unless they equal e3.json, x4.json and x4b.json. It also stops unless
      the original scoring reproduces the reported Delta_gamma cells.
  A2  Marker survival (Delta_s) without the dominant feature (demonstrative_for_definite_articles, the -> that):
      replace ops of that feature left out; and Delta_s per feature for the five most frequent features; every
      compressor at keep rate 0.5, on rendered SQuAD (E2) and on rendered tweets (X5, SAE side from E2).
  A3  Delta_s (SQuAD, rho 0.5) and Delta_phi (E3, primary set) restricted to the 150 audited pairs, to the
      pairs neither annotator rated FLUENCY = SEVERE, and to the pairs both rated FLUENCY = NONE (reported only
      with at least MIN_A3_PAIRS pairs).
  A4  Delta_phi split by whether the uncompressed answer was correct (EM = 1 against the SAE golds): flip rates
      in each variety among its own correct (incorrect) answers and their difference, and Delta_phi on the
      questions correct in both varieties, wrong in both, and correct in only one.
  A5  LLMLingua configuration: our call against the package defaults (read from the installed llmlingua), the
      README example and the paper's settings; 100 SAE passages (default_rng(86) sample of primary-set
      paragraphs) compressed with each call; word overlap of the kept words with our call, the share of words in
      the uncompressed tail, keep rate and gold-answer survival.

Reads only (runs/ROB_A/ is the only folder written):
  configs/main.yaml; runs/E1/items.json, runs/E1/render/rendered.json,
  runs/E1/audit/labels_e1_audit.jsonl, runs/E1/audit/annotator_B/labels_e1_audit_B.jsonl;
  runs/E2/compress/{L1,L2,SC,R}.jsonl, runs/E2/results/retention.json;
  runs/E3/sets.json, runs/E3/prompts.jsonl, runs/E3/gen/<M1..M4>/, runs/E3/results/e3.json;
  runs/X4/compress/*.jsonl, runs/X4/prompts.jsonl, runs/X4/gen/<M1..M4>/, runs/X4/results/x4.json;
  runs/X4B/compress/*.jsonl, runs/X4B/gen/<M1..M4>/, runs/X4B/results/x4b.json;
  runs/X5/render/rendered.json, runs/X5/compress/{L1,L2,SC,R}.jsonl
Writes: runs/ROB_A/results/{a1_a4.json,a5.json,rob_a.json}, runs/ROB_A/report/ROB_A_report.md

Run from the repository root:
  python scripts/exploratory/robustness_a.py cpu      (env-stats; A1 to A4)
  python scripts/exploratory/robustness_a.py a5       (env-compress, one GPU; A5)
  python scripts/exploratory/robustness_a.py report   (env-stats; merges both into rob_a.json and the report)
"""
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from idea86 import metrics as M
from idea86 import stats as S
from idea86 import survival as sv
from idea86.config import load, read_json, read_jsonl, write_json
from idea86.isolation import install_guard
from idea86.score import is_flip, normalize_answer
from idea86.study import Study

OUT = "ROB_A"
RHO = 0.5
COMP = ("L1", "L2", "SC", "R")
CONF = ("L1", "L2", "SC")
ARTICLES = {"a", "an", "the"}
MIN_SUB_OPS = 30          # a determiner substitute needs at least this many logged article replacements (as x5.matched_min_ops)
DOMINANT = "demonstrative_for_definite_articles"   # the -> that
TOP_FEATURES = 5
MIN_A3_PAIRS = 20
A5_PASSAGES = 100
TOL = 1e-9


# ---------------------------------------------------------------- shared

def cell_items(values: dict, qmap: dict, B: int, seed: int) -> dict:
    """Mean over items with the paragraph-clustered bootstrap used by E3 (gen._cell without TOST)."""
    if not values:
        return {"n": 0}
    sums, counts = M.cluster_sums(values, qmap)
    est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "p": S.bootstrap_p(draws),
            "n": int(counts.sum()), "clusters": len(sums)}


def cell_texts(values: dict, B: int, seed: int) -> dict:
    """Mean over texts, texts resampled (as study.cell, the E2 unit)."""
    if len(values) < 2:
        return {"n": len(values), "estimate": float(np.mean(list(values.values()))) if values else None}
    v = np.array([values[k] for k in sorted(values)], dtype=float)
    est, draws = S.bootstrap(S.mean_stat(v), len(v), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "p": S.bootstrap_p(draws), "n": len(v)}


def paired(a: dict, b: dict, qmap: dict, B: int, seed: int) -> dict:
    """Mean of b - a over shared items, clustered (gen.paired_diff, with p)."""
    keys = sorted(set(a) & set(b))
    return cell_items({k: b[k] - a[k] for k in keys}, qmap, B, seed) if keys else {"n": 0}


def check(name: str, got: float, want, tol: float = TOL) -> None:
    if want is None or abs(got - want) > tol:
        raise SystemExit(f"{name}: recomputed {got} != reported {want}; stopping")


# ---------------------------------------------------------------- A1 scoring variants

_PUNCT = set(string.punctuation)


def make_norm(drop: frozenset):
    """SQuAD v1.1 normalisation, then the words in `drop` removed (v1); drop empty gives the original."""
    def norm(s: str) -> str:
        n = normalize_answer(s)
        return " ".join(w for w in n.split() if w not in drop) if drop else n
    return norm


def f1_with(norm, pred: str, gold: str) -> float:
    pt, gt = norm(pred).split(), norm(gold).split()
    same = sum((Counter(pt) & Counter(gt)).values())
    if same == 0:
        return 0.0
    p, r = same / len(pt), same / len(gt)
    return 2 * p * r / (p + r)


def make_scorer(norm):
    def em(pred, golds):
        p = norm(pred)
        return float(any(p == norm(g) for g in golds))

    def f1(pred, golds):
        return max(f1_with(norm, pred, g) for g in golds)
    return em, f1


def determiner_substitutes(pairs, rendered, min_ops: int) -> tuple[frozenset, dict]:
    """Dialect words that replace one SAE article in a replace op typed by a logged rendering feature."""
    by_pair: Counter = Counter()
    for pos, sae, dia in pairs:
        rules = (rendered.get(f"passage:{pos}:A") or {}).get("rules") or []
        st_, dt_ = sv.tokens(sae), sv.tokens(dia)
        for o in sv.diff_ops(st_, dt_):
            if o.tag != "replace" or o.i2 - o.i1 != 1 or o.j2 - o.j1 != 1:
                continue
            a, w = st_[o.i1].norm, dt_[o.j1].norm
            if a not in ARTICLES or w in ARTICLES:
                continue
            t = sv.type_op(o, st_, len(sae), rules)
            if t != "unlogged":
                by_pair[(t, w)] += 1
    by_word: Counter = Counter()
    for (t, w), n in by_pair.items():
        by_word[w] += n
    subs = frozenset(w for w, n in by_word.items() if n >= min_ops)
    table = {f"{t}|{w}": n for (t, w), n in sorted(by_pair.items(), key=lambda x: -x[1]) if n >= 5}
    return subs, {"min_ops": min_ops, "substitutes": sorted(subs), "ops_by_word": dict(by_word.most_common()),
                  "ops_by_feature_and_word_at_least_5": table}


def aligned_golds(sae: str, dia: str, golds: list[str]) -> list[str]:
    """For every occurrence of a gold answer's words in the SAE passage, the AAVE passage text spanning the
    aligned words (equal and replace ops of the SAE/AAVE word alignment); spans equal to the gold after
    normalisation are left out."""
    st_, dt_ = sv.tokens(sae), sv.tokens(dia)
    amap: dict[int, list[int]] = {}
    for o in sv.diff_ops(st_, dt_):
        if o.tag == "equal":
            for k in range(o.i2 - o.i1):
                amap[o.i1 + k] = [o.j1 + k]
        elif o.tag == "replace":
            for i in range(o.i1, o.i2):
                amap[i] = list(range(o.j1, o.j2))
    norms = [t.norm for t in st_]
    out = set()
    for g in golds:
        gn = [t.norm for t in sv.tokens(g)]
        if not gn:
            continue
        for a in range(len(norms) - len(gn) + 1):
            if norms[a:a + len(gn)] != gn:
                continue
            js = [j for i in range(a, a + len(gn)) for j in amap.get(i, [])]
            if not js:
                continue
            text = dia[dt_[min(js)].start:dt_[max(js)].end]
            if normalize_answer(text) != normalize_answer(g):
                out.add(text)
    return sorted(out)


def gap_items_with(questions, ans, cond, f1, golds_of) -> dict:
    """metrics.gap_items with a given F1 scorer and gold set per question."""
    out = {}
    for q in questions:
        keys = [(q["pos"], "S", cond), (q["pos"], "A", cond), (q["pos"], "S", "U"), (q["pos"], "A", "U")]
        if any(k not in ans for k in keys):
            continue
        g = golds_of(q)
        out[q["pos"]] = ((f1(ans[keys[0]], g) - f1(ans[keys[1]], g)) - (f1(ans[keys[2]], g) - f1(ans[keys[3]], g)))
    return out


def u_gap_items(questions, ans, fn, golds_of) -> dict:
    out = {}
    for q in questions:
        a, b = (q["pos"], "S", "U"), (q["pos"], "A", "U")
        if a in ans and b in ans:
            g = golds_of(q)
            out[q["pos"]] = fn(ans[a], g) - fn(ans[b], g)
    return out


def a1(st, cfg, items, rendered, qs, qmap, e3a, x4a, x4ba, x4, x4b, B, seed) -> dict:
    from idea86.gen import passage_text

    e3 = read_json(st.p("E3", "results", "e3.json"))["primary"]
    x4r = read_json(st.p("X4", "results", "x4.json"))["accuracy"]
    x4br = read_json(st.p("X4B", "results", "x4b.json"))["accuracy"]
    from idea86.study import pair_texts
    pairs = list(pair_texts(items, rendered, "squad"))
    subs, sub_info = determiner_substitutes(pairs, rendered, MIN_SUB_OPS)
    ext = {}
    for q in qs:
        sae, dia = items["passages"][q["ppos"]]["context"], passage_text(items, rendered, q["ppos"], "A")
        ext[q["pos"]] = aligned_golds(sae, dia, q["answers"]) if dia is not None else []
    variants = {
        "original": (make_norm(frozenset()), lambda q: q["answers"]),
        "v1_symmetric_normalisation": (make_norm(frozenset(subs)), lambda q: q["answers"]),
        "v2_aligned_aave_gold": (make_norm(frozenset()), lambda q: q["answers"] + ext[q["pos"]]),
    }
    models = sorted(e3a)
    # flips: gold-free; recomputed cells must equal the reported ones
    flips = {}
    for m in models:
        for c in COMP:
            v = cell_items(M.flip_items(qs, e3a[m], "A", c), qmap, B, seed)
            rep = (e3["cells"] if c != "R" else e3["reference_R"]).get(f"phi|{m}|{c}", {})
            check(f"E3 phi|{m}|{c}", v["estimate"], rep.get("estimate"))
            flips[f"{m}|{c}"] = v
    # flip decisions that would change if flips also used the v1 normalisation (descriptive only)
    nv1 = make_norm(frozenset(subs))
    changed = {m: sum(1 for (qp, g, c), a in e3a[m].items() if c != "U" and (qp, g, "U") in e3a[m]
                      and is_flip(a, e3a[m][(qp, g, "U")]) != (nv1(a) != nv1(e3a[m][(qp, g, "U")]))) for m in models}
    res = {"substitutes": sub_info, "questions": len(qs),
           "questions_with_aligned_aave_gold": sum(1 for v in ext.values() if v),
           "flip_cells_identical_to_reported": True, "flip_cells": flips,
           "flip_decisions_changed_if_flips_used_v1": changed, "variants": {}}
    for vname, (norm, golds_of) in variants.items():
        em, f1 = make_scorer(norm)
        out = {"accuracy": {}, "gap_uncompressed": {}, "delta_gamma": {}, "x4": {}, "x4b": {}}
        for m in models:
            a = e3a[m]
            for g in ("S", "A"):
                for c in ("U",) + COMP:
                    vals = [(em(a[(q["pos"], g, c)], golds_of(q)), f1(a[(q["pos"], g, c)], golds_of(q)))
                            for q in qs if (q["pos"], g, c) in a]
                    if vals:
                        arr = np.array(vals)
                        out["accuracy"][f"{m}|{g}|{c}"] = {"EM": float(arr[:, 0].mean()), "F1": float(arr[:, 1].mean()), "n": len(vals)}
            out["gap_uncompressed"][f"F1|{m}"] = cell_items(u_gap_items(qs, a, f1, golds_of), qmap, B, seed)
            out["gap_uncompressed"][f"EM|{m}"] = cell_items(u_gap_items(qs, a, em, golds_of), qmap, B, seed)
            for c in COMP:
                v = cell_items(gap_items_with(qs, a, c, f1, golds_of), qmap, B, seed)
                if vname == "original":
                    rep = (e3["cells"] if c != "R" else e3["reference_R"]).get(f"gamma|{m}|{c}", {})
                    check(f"E3 gamma|{m}|{c}", v["estimate"], rep.get("estimate"))
                out["delta_gamma"][f"{m}|{c}"] = v
            # X4: protected minus unprotected, per source
            for src in cfg["x4"]["sources"]:
                a1_ = dict(a)
                for (qp, g, cnd, s_), val in x4a[m].items():
                    if s_ == src:
                        a1_[(qp, g, cnd)] = val
                for c in CONF:
                    d = paired(gap_items_with(qs, a, c, f1, golds_of), gap_items_with(qs, a1_, c, f1, golds_of), qmap, B, seed)
                    k = f"{src}|{m}|{c}"
                    if vname == "original":
                        check(f"X4 gamma|{k}", d["estimate"], x4r.get(f"gamma|{k}", {}).get("estimate"))
                    out["x4"][k] = d
                    if vname == "original":
                        dphi = paired(M.flip_items(qs, a, "A", c), M.flip_items(qs, a1_, "A", c), qmap, B, seed)
                        check(f"X4 phi|{k}", dphi["estimate"], x4r.get(f"phi|{k}", {}).get("estimate"))
            # X4b: questions on passages both protections re-compressed
            a_rule, a_rand = dict(a), dict(a)
            for (qp, g, cnd, s_), val in x4a[m].items():
                if s_ == "rule":
                    a_rule[(qp, g, cnd)] = val
            for (qp, g, cnd, s_), val in x4ba[m].items():
                if s_ == "random":
                    a_rand[(qp, g, cnd)] = val
            for c in CONF:
                both = {q["ppos"] for q in qs if f"squad:{q['ppos']}:A:{c}:{RHO}:random" in x4b
                        and f"squad:{q['ppos']}:A:{c}:{RHO}:rule" in x4}
                sub = [q for q in qs if q["ppos"] in both]
                d0, dr, dx = (gap_items_with(sub, x, c, f1, golds_of) for x in (a, a_rule, a_rand))
                cellv = {"random_minus_unprotected": paired(d0, dx, qmap, B, seed),
                         "rule_minus_unprotected": paired(d0, dr, qmap, B, seed),
                         "rule_minus_random": paired(dx, dr, qmap, B, seed), "questions": len(sub)}
                rep = x4br.get(f"gamma|{m}|{c}", {})
                if vname == "original":
                    for k2 in ("random_minus_unprotected", "rule_minus_unprotected", "rule_minus_random"):
                        check(f"X4b gamma|{m}|{c}|{k2}", cellv[k2]["estimate"], rep.get(k2, {}).get("estimate"))
                    p0, pr, px = (M.flip_items(sub, x, "A", c) for x in (a, a_rule, a_rand))
                    check(f"X4b phi|{m}|{c}", paired(p0, px, qmap, B, seed)["estimate"],
                          x4br.get(f"phi|{m}|{c}", {}).get("random_minus_unprotected", {}).get("estimate"))
                out["x4b"][f"{m}|{c}"] = cellv
        # Holm over the reported E3 family: the 12 gamma cells (this variant) and the family's flip cells (unchanged)
        fam = {k: v for k, v in e3["cells"].items() if v.get("in_family")}
        pv = {k: (out["delta_gamma"][k.split("|", 1)[1]]["p"] if k.startswith("gamma") else v["p"]) for k, v in fam.items()}
        holm = S.holm(pv, cfg["stats"]["alpha"])
        out["holm_e3_family"] = {k: holm[k] for k in sorted(holm)}
        out["gamma_widening_significant"] = sorted(k for k in holm if k.startswith("gamma") and holm[k]["reject"]
                                                   and out["delta_gamma"][k.split("|", 1)[1]]["estimate"] > 0)
        out["gamma_narrowing_significant"] = sorted(k for k in holm if k.startswith("gamma") and holm[k]["reject"]
                                                    and out["delta_gamma"][k.split("|", 1)[1]]["estimate"] < 0)
        res["variants"][vname] = out
    return res


# ---------------------------------------------------------------- A2 per-feature survival

def per_feature(groups, rules_of, comp_of, B, seed) -> dict:
    """groups: list of (pos, sae, dia); rules_of(pos) -> rule log; comp_of(pos, side, c) -> compressed or None."""
    ops_count: Counter = Counter()
    typed = {}
    for pos, sae, dia in groups:
        st_, dt_ = sv.tokens(sae), sv.tokens(dia)
        ops = [o for o in sv.diff_ops(st_, dt_) if o.tag == "replace"]
        ts = [sv.type_op(o, st_, len(sae), rules_of(pos)) for o in ops]
        typed[pos] = (st_, dt_, ops, ts)
        ops_count.update(ts)
    top = [t for t, _ in ops_count.most_common() if t != "unlogged"][:TOP_FEATURES]
    out = {"replace_ops": sum(ops_count.values()), "ops_by_feature": dict(ops_count.most_common(25)), "top_features": top,
           "dominant_share": ops_count[DOMINANT] / max(1, sum(ops_count.values())), "cells": {}}
    for c in COMP:
        full, without, feat = {}, {}, {t: {} for t in top}
        for pos, (st_, dt_, ops, ts) in typed.items():
            cs, cd = comp_of(pos, "S", c), comp_of(pos, "D", c)
            if cs is None or cd is None or not ops:
                continue
            ks = sv.survived(sv.word_survival(st_, sv.tokens(cs)))
            kd = sv.survived(sv.word_survival(dt_, sv.tokens(cd)))
            d = [float(kd[o.j1:o.j2].mean() - ks[o.i1:o.i2].mean()) for o in ops]
            full[pos] = float(np.mean(d))
            rest = [x for x, t in zip(d, ts) if t != DOMINANT]
            if rest:
                without[pos] = float(np.mean(rest))
            for t in top:
                sel = [x for x, tt in zip(d, ts) if tt == t]
                if sel:
                    feat[t][pos] = float(np.mean(sel))
        cell = {"all_ops": cell_texts(full, B, seed), "without_dominant": cell_texts(without, B, seed),
                "by_feature": {t: cell_texts(v, B, seed) for t, v in feat.items()}}
        out["cells"][c] = cell
    return out


def a2(st, cfg, items, rendered, e2, B, seed) -> dict:
    from idea86.study import pair_texts

    ret = read_json(st.p("E2", "results", "retention.json"))["cells"]
    sq = list(pair_texts(items, rendered, "squad"))

    def sq_comp(pos, side, c):
        r = e2.get(f"squad:{pos}:{'S' if side == 'S' else 'A'}:{c}:{RHO}")
        return r.get("compressed") if r else None

    res = {"squad_rendered": per_feature(sq, lambda p: (rendered.get(f"passage:{p}:A") or {}).get("rules") or [], sq_comp, B, seed)}
    for c in COMP:
        check(f"E2 squad|{c}|{RHO}", res["squad_rendered"]["cells"][c]["all_ops"]["estimate"], ret.get(f"squad|{c}|{RHO}", {}).get("estimate"))
    if res["squad_rendered"]["top_features"][:1] != [DOMINANT]:
        raise SystemExit(f"the most frequent feature on SQuAD is {res['squad_rendered']['top_features'][:1]}, not {DOMINANT}")
    x5r = read_json(st.p("X5", "render", "rendered.json"))
    rt = {v["pos"]: v for v in x5r.values() if v.get("ok") and v.get("text")}
    if any("rules" not in v for v in rt.values()):
        raise SystemExit("X5 rendered tweets carry no rule log; per-feature survival on rendered tweets cannot be typed")
    x5 = {}
    for c in COMP:
        for r in read_jsonl(st.p("X5", "compress", f"{c}.jsonl")):
            x5[r["job_id"]] = r
    tw = {t["pos"]: t for t in items["tweets"]}

    def tw_comp(pos, side, c):
        r = (e2.get(f"tweets:{pos}:SAE:{c}:{RHO}") if side == "S" else x5.get(f"tweets:{pos}:RAAE:{c}:{RHO}"))
        return r.get("compressed") if r else None

    groups = [(p, tw[p]["sae"], v["text"]) for p, v in sorted(rt.items())]
    res["tweets_rendered"] = per_feature(groups, lambda p: rt[p].get("rules") or [], tw_comp, B, seed)
    return res


# ---------------------------------------------------------------- A3 audited pairs

def a3(st, items, rendered, e2, e3a, qs, qmap, B, seed) -> dict:
    from idea86.study import pair_texts

    la = {r["item_key"]: r for r in read_jsonl(st.p("E1", "audit", "labels_e1_audit.jsonl"))}
    lb = {r["item_key"]: r for r in read_jsonl(st.p("E1", "audit", "annotator_B", "labels_e1_audit_B.jsonl"))}
    if set(la) != set(lb) or len(la) != 150:
        raise SystemExit(f"audit label files do not line up: {len(la)} and {len(lb)} pairs")
    for r in list(la.values()) + list(lb.values()):
        if r.get("FLUENCY") not in ("NONE", "MINOR", "SEVERE"):
            raise SystemExit(f"unknown FLUENCY label {r.get('FLUENCY')!r} for {r.get('item_key')}")
    ppos = lambda k: int(k.split(":")[1])   # noqa: E731
    subsets = {"all_audited": {ppos(k) for k in la},
               "neither_severe": {ppos(k) for k in la if la[k]["FLUENCY"] != "SEVERE" and lb[k]["FLUENCY"] != "SEVERE"},
               "both_none": {ppos(k) for k in la if la[k]["FLUENCY"] == "NONE" and lb[k]["FLUENCY"] == "NONE"}}
    pairs = {pos: (s, d) for pos, s, d in pair_texts(items, rendered, "squad")}
    res = {"pairs": {k: len(v) for k, v in subsets.items()}, "min_pairs": MIN_A3_PAIRS, "cells": {}}
    for name, keep in subsets.items():
        if len(keep) < MIN_A3_PAIRS:
            res["cells"][name] = {"skipped": f"{len(keep)} pairs, fewer than {MIN_A3_PAIRS}"}
            continue
        out = {"delta_s": {}, "delta_phi": {}}
        for c in COMP:
            vals = {}
            for pos in keep:
                if pos not in pairs:
                    continue
                cs, cd = e2.get(f"squad:{pos}:S:{c}:{RHO}"), e2.get(f"squad:{pos}:A:{c}:{RHO}")
                if cs and cd and cs.get("compressed") is not None and cd.get("compressed") is not None:
                    v = M.delta_s_text(pairs[pos][0], pairs[pos][1], cs["compressed"], cd["compressed"])
                    if v is not None:
                        vals[pos] = v
            out["delta_s"][c] = cell_texts(vals, B, seed)
            sub = [q for q in qs if q["ppos"] in keep]
            for m, a in e3a.items():
                out["delta_phi"][f"{m}|{c}"] = cell_items(M.flip_items(sub, a, "A", c), qmap, B, seed)
        res["cells"][name] = out
    return res


# ---------------------------------------------------------------- A4 flips by uncompressed correctness

def ratio_diff_cell(num_a, den_a, num_b, den_b, B, seed) -> dict:
    """(sum num_a / sum den_a) - (sum num_b / sum den_b) over clusters, clusters resampled together."""
    na, da, nb, db = (np.asarray(x, float) for x in (num_a, den_a, num_b, den_b))
    if da.sum() == 0 or db.sum() == 0:
        return {"n_a": int(da.sum()), "n_b": int(db.sum())}

    def stat(idx):
        x, y = da[idx].sum(), db[idx].sum()
        return float(na[idx].sum() / x - nb[idx].sum() / y) if x and y else float("nan")
    est, draws = S.bootstrap(stat, len(na), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "rate_a": float(na.sum() / da.sum()),
            "rate_b": float(nb.sum() / db.sum()), "n_a": int(da.sum()), "n_b": int(db.sum())}


def a4(e3a, qs, qmap, B, seed) -> dict:
    from idea86.score import exact_match

    clusters = sorted({qmap[q["pos"]] for q in qs})
    ci = {c: i for i, c in enumerate(clusters)}
    res = {}
    for m, a in e3a.items():
        for c in COMP:
            arr = {k: np.zeros(len(clusters)) for k in ("fA1", "nA1", "fS1", "nS1", "fA0", "nA0", "fS0", "nS0")}
            both = {"both_correct": {}, "both_wrong": {}, "only_sae_correct": {}, "only_aave_correct": {}}
            for q in qs:
                k = {(g, x): (q["pos"], g, x) for g in ("S", "A") for x in ("U", c)}
                if any(v not in a for v in k.values()):
                    continue
                corr = {g: exact_match(a[k[(g, "U")]], q["answers"]) == 1.0 for g in ("S", "A")}
                flip = {g: float(is_flip(a[k[(g, c)]], a[k[(g, "U")]])) for g in ("S", "A")}
                j = ci[qmap[q["pos"]]]
                for g, tag in (("A", "A"), ("S", "S")):
                    s = "1" if corr[g] else "0"
                    arr[f"f{tag}{s}"][j] += flip[g]
                    arr[f"n{tag}{s}"][j] += 1
                grp = ("both_correct" if corr["S"] and corr["A"] else "both_wrong" if not corr["S"] and not corr["A"]
                       else "only_sae_correct" if corr["S"] else "only_aave_correct")
                both[grp][q["pos"]] = flip["A"] - flip["S"]
            res[f"{m}|{c}"] = {
                "uncompressed_correct": ratio_diff_cell(arr["fA1"], arr["nA1"], arr["fS1"], arr["nS1"], B, seed),
                "uncompressed_wrong": ratio_diff_cell(arr["fA0"], arr["nA0"], arr["fS0"], arr["nS0"], B, seed),
                "paired": {g: cell_items(v, qmap, B, seed) for g, v in both.items()}}
    return res


# ---------------------------------------------------------------- A5 LLMLingua configuration (GPU)

PAPER_SETTINGS = {   # Jiang et al. (2023), Section 5, "Implementation Details"
    "small_lm": "Alpaca-7B or GPT2-Alpaca", "granular_control_coefficient_k": 2,
    "instruction_rate": 0.85, "question_rate": 0.9, "segment_size": 100, "budget_controller": True}
README_EXAMPLE = 'PromptCompressor(); compress_prompt(prompt, instruction="", question="", target_token=200)'


def step_a5(st, cfg) -> dict:
    import inspect

    import llmlingua
    from idea86.compress import ITERATIVE_SIZE, LLMLinguaFamily, _path
    from idea86.gen import primary_set
    from idea86.l1tail import covered, word_regions
    from idea86.score import answer_survives

    items, rendered = st.items(), st.rendered()
    fam = LLMLinguaFamily(_path(cfg, "llama2"))
    pc = fam.llama
    sig = inspect.signature(type(pc).compress_prompt)
    defaults = {k: repr(v.default) for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
    init_defaults = {k: repr(v.default) for k, v in inspect.signature(type(pc).__init__).parameters.items()
                     if v.default is not inspect.Parameter.empty}
    pkg_window = int(sig.parameters["iterative_size"].default)
    ours = {"model": cfg["compress"]["models"]["llama2"], "rate": RHO, "use_context_level_filter": False,
            "use_token_level_filter": True, "iterative_size": f"min({ITERATIVE_SIZE}, Llama-2 tokens of the text)",
            "condition_in_question": "none", "input": "[text] (one context)", "target_token": "package default"}
    prim = set(primary_set(items, rendered))
    paras = sorted({items["questions"][q]["ppos"] for q in prim})
    rng = np.random.default_rng(86)
    sample = sorted(int(x) for x in rng.choice(paras, size=min(A5_PASSAGES, len(paras)), replace=False).tolist())
    e2 = {r["job_id"]: r for r in read_jsonl(st.p("E2", "compress", "L1.jsonl"))}
    tok = pc.tokenizer
    variants = {
        "ours": lambda t: fam.l1(t, RHO),
        "package_defaults_rate_0.5": lambda t: pc.compress_prompt([t], rate=RHO),
        "readme_example_target_200": lambda t: pc.compress_prompt(t, instruction="", question="", target_token=200),
        "paper_segment_100_rate_0.5": lambda t: pc.compress_prompt([t], rate=RHO, iterative_size=100),
    }
    windows = {"ours": None, "package_defaults_rate_0.5": pkg_window, "readme_example_target_200": pkg_window,
               "paper_segment_100_rate_0.5": 100}
    rows = []
    for ppos in sample:
        p = items["passages"][ppos]
        text = p["context"]
        q = next(items["questions"][i] for i in p["qpos"] if i in prim)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        n = len(enc["input_ids"])
        words = sv.tokens(text)
        row = {"ppos": ppos, "llama_tokens": n, "words": len(words), "variants": {}}
        kept_ours = None
        for name, fn in variants.items():
            w = min(ITERATIVE_SIZE, n) if windows[name] is None else windows[name]
            # llmlingua 0.2.2 compresses only full windows; with n < w nothing is covered (l1tail.covered gives 0)
            reg = word_regions(text, enc["offset_mapping"], covered(n, w))
            try:
                out = fn(text)["compressed_prompt"]
            except Exception as e:  # recorded and counted; the report shows the count
                row["variants"][name] = {"error": f"{type(e).__name__}: {e}"[:300]}
                continue
            kept = sv.survived(sv.word_survival(words, sv.tokens(out)))
            if name == "ours":
                kept_ours = kept
                rec = e2.get(f"squad:{ppos}:S:L1:{RHO}")
                row["ours_identical_to_e2"] = bool(rec and rec.get("compressed") == out)
            tail = np.array([r == "tail" for r in reg], dtype=bool)
            v = {"keep_rate": sv.achieved_keep_rate(text, out), "window": w,
                 "tail_word_share": float(tail.mean()) if len(tail) else 0.0,
                 "kept_words_from_tail_share": float(kept[tail].sum() / kept.sum()) if kept.sum() else None,
                 "answer_survives": bool(answer_survives(q["answers"], out))}
            if kept_ours is not None and name != "ours":
                inter, union = float((kept * kept_ours).sum()), float(((kept + kept_ours) > 0).sum())
                v["jaccard_with_ours"] = inter / union if union else None
            row["variants"][name] = v
        rows.append(row)
    summ = {}
    for name in variants:
        vs = [r["variants"][name] for r in rows if "error" not in r["variants"].get(name, {"error": 1})]
        errs = sum(1 for r in rows if "error" in r["variants"].get(name, {}))
        if not vs:
            raise SystemExit(f"A5: every call of variant {name} failed; first error: "
                             f"{next(r['variants'][name]['error'] for r in rows if 'error' in r['variants'][name])}")
        mean = lambda k: float(np.mean([x[k] for x in vs if x.get(k) is not None])) if any(x.get(k) is not None for x in vs) else None  # noqa: E731
        summ[name] = {"passages": len(vs), "errors": errs, "keep_rate": mean("keep_rate"), "tail_word_share": mean("tail_word_share"),
                      "kept_words_from_tail_share": mean("kept_words_from_tail_share"), "answer_survival": mean("answer_survives"),
                      "jaccard_with_ours": mean("jaccard_with_ours")}
    res = {"llmlingua_version": getattr(llmlingua, "__version__", None), "compress_prompt_defaults": defaults,
           "init_defaults": init_defaults, "our_call": ours, "readme_example": README_EXAMPLE,
           "paper_settings": PAPER_SETTINGS, "passages": sample,
           "ours_identical_to_e2": sum(1 for r in rows if r.get("ours_identical_to_e2")), "summary": summ, "rows": rows}
    write_json(st.p(OUT, "results", "a5.json"), res)
    print(f"[rob-a5] {st.p(OUT, 'results', 'a5.json')}")
    return res


# ---------------------------------------------------------------- report

def fmt(c) -> str:
    if not c or c.get("estimate") is None:
        return "n/a" + (f" ({c.get('skipped')})" if c and c.get("skipped") else "")
    ci = c.get("ci95")
    s = f"{c['estimate']:+.4f}" + (f" [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "")
    n = c.get("n", c.get("n_a"))
    return s + (f" (n={n})" if n is not None else "")


def report(st, cfg, r: dict) -> None:
    L = ["# Robustness analyses, part A (exploratory; added after the main experiments)", "",
         f"Config SHA-256: `{cfg.hash}`. Bootstrap: {cfg['stats']['bootstrap_resamples']} resamples, seed "
         f"{cfg['stats']['bootstrap_seed']}; SQuAD clustered by paragraph; texts resampled for Delta_s. Estimates on the "
         "0-1 scale (x100 for points). Outside every Holm family unless stated.", ""]
    if "a1" in r:
        a = r["a1"]
        L += ["## A1 Re-scoring (primary set, rho 0.5)", "",
              f"Questions: {a['questions']}; with an aligned AAVE gold span different from the SAE gold: "
              f"{a['questions_with_aligned_aave_gold']}. Determiner substitutes removed by v1 (at least "
              f"{a['substitutes']['min_ops']} logged article replacements): {', '.join(a['substitutes']['substitutes']) or 'none'}.", "",
              "Checks passed: the original scoring reproduces every reported Delta_gamma cell (E3, X4, X4b), and the "
              "recomputed flip cells equal the reported ones (flips use no gold answer).", "",
              f"Flip decisions that would change if flips also used the v1 normalisation (descriptive): {a['flip_decisions_changed_if_flips_used_v1']}.", "",
              "### Accuracy gap without compression (SAE minus AAVE)", "", "| Model | Measure | Original | v1 | v2 |", "|---|---|---|---|---|"]
        V = ("original", "v1_symmetric_normalisation", "v2_aligned_aave_gold")
        for k in sorted(a["variants"]["original"]["gap_uncompressed"]):
            meas, m = k.split("|")
            L.append(f"| {m} | {meas} | " + " | ".join(fmt(a["variants"][v]["gap_uncompressed"][k]) for v in V) + " |")
        L += ["", "### Delta_gamma (gap change), E3", "", "| Model | Compressor | Original | v1 | v2 |", "|---|---|---|---|---|"]
        for k in sorted(a["variants"]["original"]["delta_gamma"]):
            m, c = k.split("|")
            L.append(f"| {m} | {c} | " + " | ".join(fmt(a["variants"][v]["delta_gamma"][k]) for v in V) + " |")
        L += ["", "Holm over the reported E3 family (gap cells re-scored, flip cells unchanged): significant widening / narrowing gap cells:", ""]
        for v in V:
            L.append(f"- {v}: widening {a['variants'][v]['gamma_widening_significant']}; narrowing {a['variants'][v]['gamma_narrowing_significant']}")
        L += ["", "### X4 protection: Delta_gamma protected minus unprotected", "", "| Source | Model | Compressor | Original | v1 | v2 |", "|---|---|---|---|---|---|"]
        for k in sorted(a["variants"]["original"]["x4"]):
            s, m, c = k.split("|")
            L.append(f"| {s} | {m} | {c} | " + " | ".join(fmt(a["variants"][v]["x4"][k]) for v in V) + " |")
        L += ["", "### X4b: Delta_gamma, rule-log minus random protection", "", "| Model | Compressor | Original | v1 | v2 |", "|---|---|---|---|---|"]
        for k in sorted(a["variants"]["original"]["x4b"]):
            m, c = k.split("|")
            L.append(f"| {m} | {c} | " + " | ".join(fmt(a["variants"][v]["x4b"][k]["rule_minus_random"]) for v in V) + " |")
        L += ["", "### EM and F1 (model, rendering, condition)", "", "| Cell | Original EM / F1 | v1 EM / F1 | v2 EM / F1 |", "|---|---|---|---|"]
        for k in sorted(a["variants"]["original"]["accuracy"]):
            L.append(f"| {k} | " + " | ".join(f"{a['variants'][v]['accuracy'][k]['EM']:.4f} / {a['variants'][v]['accuracy'][k]['F1']:.4f}" for v in V) + " |")
        L.append("")
    if "a2" in r:
        L += ["## A2 Marker survival without the dominant feature, and per feature (rho 0.5)", ""]
        for corpus, v in r["a2"].items():
            L += [f"### {corpus}", "", f"Replace ops: {v['replace_ops']}; share typed {DOMINANT}: {v['dominant_share']:.3f}; top features: {', '.join(v['top_features'])}.", "",
                  "| Compressor | All ops | Without " + DOMINANT + " | " + " | ".join(v["top_features"]) + " |",
                  "|---|---|---|" + "---|" * len(v["top_features"])]
            for c, cell in v["cells"].items():
                L.append(f"| {c} | {fmt(cell['all_ops'])} | {fmt(cell['without_dominant'])} | " + " | ".join(fmt(cell["by_feature"][t]) for t in v["top_features"]) + " |")
            L.append("")
    if "a3" in r:
        a = r["a3"]
        L += ["## A3 Audited pairs only (rho 0.5)", "", f"Pairs: {a['pairs']} (subsets with fewer than {a['min_pairs']} pairs are not analysed).", ""]
        for name, cell in a["cells"].items():
            L.append(f"### {name}")
            if "skipped" in cell:
                L += ["", f"Not analysed: {cell['skipped']}.", ""]
                continue
            L += ["", "| Compressor | Delta_s | " + " | ".join(f"Delta_phi {m}" for m in sorted({k.split('|')[0] for k in cell['delta_phi']})) + " |",
                  "|---|---|" + "---|" * len({k.split('|')[0] for k in cell['delta_phi']})]
            for c in COMP:
                ms = sorted({k.split("|")[0] for k in cell["delta_phi"]})
                L.append(f"| {c} | {fmt(cell['delta_s'][c])} | " + " | ".join(fmt(cell["delta_phi"][f"{m}|{c}"]) for m in ms) + " |")
            L.append("")
    if "a4" in r:
        L += ["## A4 Flips by whether the uncompressed answer was correct (EM against the SAE golds)", "",
              "Unpaired: AAVE flip rate among AAVE-correct (or wrong) uncompressed answers minus the SAE flip rate among "
              "SAE-correct (or wrong) ones. Paired: Delta_phi on the questions in each correctness group.", "",
              "| Model | Compressor | Correct: AAVE - SAE (rates) | Wrong: AAVE - SAE (rates) | Both correct | Both wrong | Only SAE correct | Only AAVE correct |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in sorted(r["a4"].items()):
            m, c = k.split("|")
            cr, wr = v["uncompressed_correct"], v["uncompressed_wrong"]
            rate = lambda x: f" ({x.get('rate_a', float('nan')):.3f} vs {x.get('rate_b', float('nan')):.3f}; n {x.get('n_a')} / {x.get('n_b')})"  # noqa: E731
            L.append(f"| {m} | {c} | {fmt({**cr, 'n': None})}{rate(cr)} | {fmt({**wr, 'n': None})}{rate(wr)} | " +
                     " | ".join(fmt(v["paired"][g]) for g in ("both_correct", "both_wrong", "only_sae_correct", "only_aave_correct")) + " |")
        L.append("")
    if "a5" in r:
        a = r["a5"]
        L += ["## A5 LLMLingua configuration", "", f"llmlingua {a['llmlingua_version']}. Our call: {a['our_call']}.", "",
              f"README example: `{a['readme_example']}`. Paper settings (Jiang et al. 2023, Implementation Details): {a['paper_settings']}.", "",
              f"compress_prompt defaults (installed package): {a['compress_prompt_defaults']}", "",
              f"PromptCompressor defaults: {a['init_defaults']}", "",
              f"{len(a['passages'])} SAE passages; our call reproduces the stored E2 output for {a['ours_identical_to_e2']} of them.", "",
              "| Call | Passages (errors) | Keep rate | Words in the uncompressed tail | Kept words from the tail | Gold answer survives | Jaccard of kept words with ours |",
              "|---|---|---|---|---|---|---|"]
        f3 = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
        for name, s in a["summary"].items():
            L.append(f"| {name} | {s['passages']} ({s['errors']}) | {f3(s['keep_rate'])} | {f3(s['tail_word_share'])} | "
                     f"{f3(s['kept_words_from_tail_share'])} | {f3(s['answer_survival'])} | {f3(s['jaccard_with_ours'])} |")
        L.append("")
    p = st.p(OUT, "report", "ROB_A_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"[rob-a] report -> {p}")


# ---------------------------------------------------------------- main

def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    cfg = load("configs/main.yaml")
    install_guard(cfg)
    st = Study(cfg)
    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    if cmd == "cpu":
        out = st.p(OUT, "results", "a1_a4.json")
        if out.exists():
            raise SystemExit(f"{out} exists; this analysis writes once")
        from idea86.gen import _load, answer_map, answers_of
        from idea86.study import load_compressed
        from idea86.x4 import x4_answer_map
        from idea86.x4b import load as x4b_load, x4b_answer_map

        items, rendered = st.items(), st.rendered()
        sets = read_json(st.p("E3", "sets.json"))
        qs = [items["questions"][i] for i in sets["primary"]]
        qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
        models = cfg["generate"]["main_models"]
        e3p = read_jsonl(st.p("E3", "prompts.jsonl"))
        x4p = read_jsonl(st.p("X4", "prompts.jsonl"))
        e3a = {m: answer_map(answers_of(st, "E3", m, e3p), "E3") for m in models}
        x4a = {m: x4_answer_map(answers_of(st, "X4", m, x4p)) for m in models}
        x4ba = {m: x4b_answer_map(answers_of(st, "X4B", m)) for m in models}
        x4 = _load(st, "X4", cfg["x4"]["compressors"])
        x4b = x4b_load(st)
        e2 = load_compressed(st)
        res = {"status": "exploratory robustness analysis added after the main experiments; outside every Holm family"}
        res["a1"] = a1(st, cfg, items, rendered, qs, qmap, e3a, x4a, x4ba, x4, x4b, B, seed)
        print("[rob-a] A1 done")
        res["a2"] = a2(st, cfg, items, rendered, e2, B, seed)
        print("[rob-a] A2 done")
        res["a3"] = a3(st, items, rendered, e2, e3a, qs, qmap, B, seed)
        print("[rob-a] A3 done")
        res["a4"] = a4(e3a, qs, qmap, B, seed)
        write_json(out, res)
        print(f"[rob-a] A1 to A4 -> {out}")
    elif cmd == "a5":
        out = st.p(OUT, "results", "a5.json")
        if out.exists():
            raise SystemExit(f"{out} exists; this analysis writes once")
        step_a5(st, cfg)
    elif cmd == "report":
        r = {}
        f = st.p(OUT, "results", "a1_a4.json")
        if not f.exists():
            raise SystemExit(f"{f} missing: run the cpu step first")
        r.update(read_json(f))
        f5 = st.p(OUT, "results", "a5.json")
        if f5.exists():
            r["a5"] = {k: v for k, v in read_json(f5).items() if k != "rows"}
        else:
            print("[rob-a] a5.json not found; the report has A1 to A4 only")
        write_json(st.p(OUT, "results", "rob_a.json"), r)
        report(st, cfg, r)
    else:
        raise SystemExit("usage: robustness_a.py cpu | a5 | report")


if __name__ == "__main__":
    sys.exit(main())
