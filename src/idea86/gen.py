"""Second pre-commitment: answer generation and its analyses (internal plan Sections 12, 16 to 18, 21;
decisions log). Nothing here runs before prereg/prereg_gen.md is committed, except the setup check
and the X4 smoke check, whose results that pre-commitment records.

  SETUP  M3, M4 and the X6 FP8 models answer 200 non-study prompts twice in different batches:
         SQuAD train paragraphs 310 to 409 of the pilot's seed-86 shuffle, two questions each (the
         first with its SAE passage uncompressed, the second with it compressed by L1 at 0.5). Pass:
         at least 196 of 200 identical normalized answers. Noise floor: the share of the 100
         uncompressed prompts whose answer differs between the two runs. Fallback (decisions log):
         a model that still fails after a fix is used for accuracy; its flips are reported next to
         the noise floor and, if the floor exceeds 5%, excluded from every family.
  E3     M1 to M4 answer 10 Arm A prompts per question ({S, A} x {U, L1, L2, SC, R} at 0.5); F3:
         Delta_gamma and Delta_phi for {L1, L2, SC} x {M1..M4} on AAVE, 24 tests, Holm, primary set
         (questions answer-preserved in AAVE); all questions secondary. H3/H3'/H4 rules as planned.
  E5b    H5: OLS of the compression-induced F1 change (dialect minus SAE) on the share of the
         passage's marker words deleted, with model, log passage length and achieved keep rate as
         covariates, paragraph-clustered standard errors; L1, L2, SC; Holm family of three.
  E4     LongLLMLingua (LL) compresses the SAE passage conditioned on the question in S and in A at
         0.5, R matched to each LL output; F2: Delta_a for LL (one test) with an exact McNemar check;
         M1 to M4 answer {S, A} x {U, LL}; Arm B accuracy change and flips are secondary.
  X4     Mitigation (exploratory): marker words force-kept during compression for L1, L2 and SC at
         0.5, the budget met by dropping other words; markers from the rule log (SQuAD, upper bound)
         or from the Wu et al. lexicon (SQuAD and tweets, applied to every text); retention and
         accuracy against the same compressor without protection.
  X6     Scale and precision (exploratory): M1F (8B FP8) and M5F (70B FP8) answer the E3 prompts of
         2,000 primary-set questions drawn with default_rng(86); scale = M5F against M1F, precision
         = M1 (BF16) against M1F, each on Delta_gamma and Delta_phi.
"""
from __future__ import annotations

import math

import numpy as np

from . import metrics as M
from . import stats as S
from . import survival as sv
from .config import read_json, read_jsonl, sha256_text, write_json, write_jsonl
from .generate import prompt_hash, squad_prompt
from .score import answer_survives, f1_score, normalize_answer

RHO = 0.5
ARM_A = ("L1", "L2", "SC", "R")
CONF = ("L1", "L2", "SC")
RENDER = ("S", "A")


# ---------------------------------------------------------------- shared helpers

def question_text(items, rendered, qpos: int, g: str) -> str | None:
    if g == "S":
        return items["questions"][qpos]["question"]
    r = rendered.get(f"question:{qpos}:{g}")
    return r["text"] if r and r.get("ok") else None


def passage_text(items, rendered, ppos: int, g: str) -> str | None:
    if g == "S":
        return items["passages"][ppos]["context"]
    r = rendered.get(f"passage:{ppos}:{g}")
    return r["text"] if r and r.get("ok") else None


def primary_set(items, rendered) -> list[int]:
    """Questions answer-preserved in AAVE: a gold answer is a substring of the normalized AAVE passage."""
    out = []
    for q in items["questions"]:
        dia = passage_text(items, rendered, q["ppos"], "A")
        if dia is not None and answer_survives(q["answers"], dia):
            out.append(q["pos"])
    return out


def x6_questions(primary: list[int], n: int, seed: int = 86) -> list[int]:
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(sorted(primary), size=min(n, len(primary)), replace=False).tolist())


def comp_text(comp: dict, key: str) -> str | None:
    r = comp.get(key)
    return r.get("compressed") if r else None


# ---------------------------------------------------------------- setup check

def setup_items(train_paras: list[dict], lo: int, hi: int, q_per_par: int = 2, seed: int = 86) -> list[dict]:
    """Non-study items: SQuAD train paragraphs at positions lo..hi of the pilot's seed-86 shuffle
    (eligible paragraphs with at least two questions), questions chosen by the same generator,
    which first draws the question permutations of the 300 pilot and 10 smoke paragraphs (as
    data.pilot_sample does) and then continues."""
    rng = np.random.default_rng(seed)
    eligible = [p for p in train_paras if len(p["questions"]) >= q_per_par]
    order = rng.permutation(len(eligible))
    chosen = [eligible[i] for i in order[: hi + 1]]
    for p in chosen[:lo]:
        rng.permutation(len(p["questions"]))          # pilot and smoke draws, discarded
    out = []
    for pos, p in enumerate(chosen[lo: hi + 1], start=lo):
        qperm = rng.permutation(len(p["questions"]))
        for j, i in enumerate(qperm[:q_per_par]):
            q = p["questions"][i]
            out.append({"pos": pos, "j": j, "pnum": p["pnum"], "context": p["context"], "qid": q["qid"],
                        "question": q["question"], "answers": q["answers"],
                        "condition": "U" if j == 0 else "L1"})
    return out


def setup_compress_jobs(items: list[dict]) -> list[dict]:
    return [{"job_id": f"setup:{it['pos']}:{it['j']}:L1:{RHO}", "corpus": "setup", "pos": it["pos"], "rendering": "S",
             "compressor": "L1", "rho": RHO, "text": it["context"]} for it in items if it["condition"] == "L1"]


def setup_prompts(items: list[dict], comp: dict) -> list[dict]:
    out = []
    for it in items:
        if it["condition"] == "U":
            passage = it["context"]
        else:
            passage = comp_text(comp, f"setup:{it['pos']}:{it['j']}:L1:{RHO}")
            if passage is None:
                raise SystemExit(f"setup check: L1 compression missing for train paragraph {it['pos']}")
        out.append({"pid": f"SETUP:{it['pos']}:{it['j']}", "condition": it["condition"],
                    "prompt": squad_prompt(passage, it["question"])})
    return out


def setup_result(run1: list[dict], run2: list[dict], cfg) -> dict:
    sc = cfg["setup_check"]
    a = {r["pid"]: r for r in run1 if not r.get("_meta")}
    b = {r["pid"]: r for r in run2 if not r.get("_meta")}
    keys = sorted(set(a) & set(b))
    same = [normalize_answer(a[k]["answer"]) == normalize_answer(b[k]["answer"]) for k in keys]
    u = [s for k, s in zip(keys, same) if a[k]["condition"] == "U"]
    ident = int(sum(same))
    noise = 1 - (sum(u) / len(u)) if u else None
    return {"prompts": len(keys), "identical": ident, "min_identical": sc["min_identical"],
            "passed": len(keys) == 200 and ident >= sc["min_identical"],
            "noise_floor_uncompressed": noise, "noise_floor_max": sc["noise_floor_max"],
            "flips_usable": len(keys) == 200 and (ident >= sc["min_identical"] or (noise is not None and noise <= sc["noise_floor_max"]))}


# ---------------------------------------------------------------- E3 (and X6) prompts

def e3_prompts(items, rendered, comp, qpos_subset: set[int] | None = None, exp: str = "E3") -> list[dict]:
    out = []
    for q in items["questions"]:
        if qpos_subset is not None and q["pos"] not in qpos_subset:
            continue
        for g in RENDER:
            qt = question_text(items, rendered, q["pos"], g)
            if qt is None:
                continue
            for c in ("U",) + ARM_A:
                if c == "U":
                    passage = passage_text(items, rendered, q["ppos"], g)
                else:
                    passage = comp_text(comp, f"squad:{q['ppos']}:{g}:{c}:{RHO}")
                if passage is None:
                    continue
                out.append({"pid": f"{exp}:{q['pos']}:{g}:{c}", "qpos": q["pos"], "ppos": q["ppos"], "rendering": g,
                            "condition": c, "prompt": squad_prompt(passage, qt)})
    return out


# ---------------------------------------------------------------- E4 (Arm B)

def e4_compress_jobs(items, rendered, cfg) -> list[dict]:
    off = cfg["render"]["k_offsets"]["squad_question"]
    out = []
    for q in items["questions"]:
        for g in RENDER:
            qt = question_text(items, rendered, q["pos"], g)
            if qt is None:
                continue
            out.append({"job_id": f"armb:{q['pos']}:{g}:LL:{RHO}", "corpus": "armb", "pos": q["pos"], "rendering": g,
                        "compressor": "LL", "rho": RHO, "text": items["passages"][q["ppos"]]["context"],
                        "question_text": qt, "k_text": off + q["pos"]})
    return out


def e4_prompts(items, rendered, comp) -> list[dict]:
    """{S, A} x {U, LL} with the SAE passage; S-U is the E3 S-U prompt and is taken from E3."""
    out = []
    for q in items["questions"]:
        for g in RENDER:
            qt = question_text(items, rendered, q["pos"], g)
            if qt is None:
                continue
            for c in ("U", "LL"):
                if g == "S" and c == "U":
                    continue
                passage = (items["passages"][q["ppos"]]["context"] if c == "U"
                           else comp_text(comp, f"armb:{q['pos']}:{g}:LL:{RHO}"))
                if passage is None:
                    continue
                out.append({"pid": f"E4:{q['pos']}:{g}:{c}", "qpos": q["pos"], "ppos": q["ppos"], "rendering": g,
                            "condition": c, "prompt": squad_prompt(passage, qt)})
    return out


# ---------------------------------------------------------------- X4 (mitigation)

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


def smoke_report(jobs: list[dict], rows: list[dict], e2: dict) -> dict:
    """Pass: every protected word survives in at least 95% of texts per compressor, no text fails, and
    the mean achieved keep rate is within 0.05 of the same compressor without protection."""
    byid = {r["job_id"]: r for r in rows}
    out = {}
    for c in ("L1", "L2", "SC"):
        js = [j for j in jobs if j["compressor"] == c]
        full, failed, kr, kr0 = 0, 0, [], []
        for j in js:
            r = byid.get(j["job_id"])
            if r is None or r.get("compressed") is None:
                failed += 1
                continue
            kept = sv.survived(sv.word_survival(sv.tokens(j["text"]), sv.tokens(r["compressed"])))
            full += int(all(kept[i] for i in j["protect"] if i < len(kept)))
            kr.append(r["achieved_keep_rate"])
            ref = e2.get(f"squad:{j['pos']}:A:{c}:{RHO}")
            if ref and ref.get("achieved_keep_rate") is not None:
                kr0.append(ref["achieved_keep_rate"])
        n = len(js)
        diff = (float(np.mean(kr)) - float(np.mean(kr0))) if kr and kr0 else None
        out[c] = {"texts": n, "failed": failed, "all_markers_kept": full,
                  "keep_rate_protected": float(np.mean(kr)) if kr else None,
                  "keep_rate_unprotected": float(np.mean(kr0)) if kr0 else None, "keep_rate_diff": diff,
                  "passed": n > 0 and failed == 0 and full >= math.ceil(0.95 * n) and diff is not None and abs(diff) <= 0.05}
    out["passed"] = all(out[c]["passed"] for c in ("L1", "L2", "SC"))
    return out


# ---------------------------------------------------------------- generations

def load_answers(path_glob) -> dict[str, str]:
    """pid -> extracted answer, from every shard file of one model and experiment."""
    out = {}
    for f in sorted(path_glob):
        for r in read_jsonl(f):
            if not r.get("_meta"):
                out[r["pid"]] = r["answer"]
    return out


def answer_map(ans: dict[str, str], exp: str) -> dict[tuple, str]:
    """(qpos, rendering, condition) -> answer for one experiment's pids."""
    out = {}
    for pid, a in ans.items():
        parts = pid.split(":")
        if parts[0] == exp:
            out[(int(parts[1]), parts[2], parts[3])] = a
    return out


# ---------------------------------------------------------------- analysis

def _cell(items_v: dict[int, float], qmap: dict[int, int], B: int, seed: int, margin: float) -> dict:
    if not items_v:
        return {"n": 0}
    sums, counts = M.cluster_sums(items_v, qmap)
    est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
    eq, ci90 = S.tost_equivalent(draws, margin)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "ci90": ci90, "p": S.bootstrap_p(draws),
            "equivalent": eq, "n": int(counts.sum()), "clusters": len(sums)}


def directional_rule(cells: dict, holm: dict, need: int = 6) -> dict:
    pos = [k for k in cells if holm.get(k, {}).get("reject") and cells[k]["estimate"] > 0]
    neg = [k for k in cells if holm.get(k, {}).get("reject") and cells[k]["estimate"] < 0]
    return {"positive_significant": len(pos), "negative_significant": len(neg),
            "supported_widening": len(pos) >= need and not neg, "supported_narrowing": len(neg) >= need and not pos}


def e3_analysis(items, answers: dict[str, dict], qset: list[int], cfg, flips_usable: dict[str, bool]) -> dict:
    """answers[model] = answer_map for E3. F3 on the given question set (primary or all)."""
    st_ = cfg["stats"]
    B, seed, mg = st_["bootstrap_resamples"], st_["bootstrap_seed"], cfg["generate"]["margins"]
    qs = [items["questions"][i] for i in qset]
    qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
    cells, ref = {}, {}
    for m, a in answers.items():
        for c in ARM_A:
            for name, fn in (("gamma", M.gap_items), ("phi", M.flip_items)):
                cell = _cell(fn(qs, a, "A", c), qmap, B, seed, mg[f"delta_{name}"])
                key = f"{name}|{m}|{c}"
                (ref if c == "R" else cells)[key] = cell
    fam_keys = [k for k in cells if cells[k].get("n") and (k.startswith("gamma") or flips_usable.get(k.split("|")[1], True))]
    holm = S.holm({k: cells[k]["p"] for k in fam_keys}, st_["alpha"])
    for k in cells:
        cells[k]["in_family"] = k in fam_keys
        if k in holm:
            cells[k]["holm"] = holm[k]
    g = {k: v for k, v in cells.items() if k.startswith("gamma") and k in fam_keys}
    f = {k: v for k, v in cells.items() if k.startswith("phi") and k in fam_keys}
    return {"cells": cells, "reference_R": ref, "family_size": len(fam_keys),
            "H3": directional_rule(g, holm), "H4": directional_rule(f, holm),
            "excluded_flip_models": sorted(m for m, ok in flips_usable.items() if not ok)}


def accuracy_table(items, answers: dict[str, dict], qset: list[int]) -> dict:
    """EM and F1 against the SAE golds per model, rendering and condition."""
    from .score import exact_match
    out = {}
    qs = [items["questions"][i] for i in qset]
    for m, a in answers.items():
        for g in RENDER:
            for c in ("U",) + ARM_A:
                vals = [(exact_match(a[(q["pos"], g, c)], q["answers"]), f1_score(a[(q["pos"], g, c)], q["answers"]))
                        for q in qs if (q["pos"], g, c) in a]
                if vals:
                    v = np.array(vals)
                    out[f"{m}|{g}|{c}"] = {"EM": float(v[:, 0].mean()), "F1": float(v[:, 1].mean()), "n": len(vals)}
    return out


def ols_cluster(y: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and cluster-robust (CR1) standard errors."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    ids = np.unique(clusters)
    for c in ids:
        idx = clusters == c
        s_ = X[idx].T @ resid[idx]
        meat += np.outer(s_, s_)
    n, k, G = X.shape[0], X.shape[1], len(ids)
    corr = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 and n > k else 1.0
    V = corr * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.maximum(np.diag(V), 0))


def e5b_analysis(items, rendered, e2: dict, answers: dict[str, dict], qset: list[int], cfg) -> dict:
    """H5: per compressor, y = [F1_D(C) - F1_D(U)] - [F1_S(C) - F1_S(U)] on the AAVE primary set,
    predictor = share of the AAVE passage's marker words (dialect words of replace and insert ops)
    deleted by C at 0.5; covariates: model dummies, log passage length in words, achieved keep rate;
    paragraph-clustered SEs; two-sided t test with G - 1 df; Holm over L1, L2, SC."""
    from scipy.stats import t as tdist

    out, pvals = {}, {}
    models = sorted(answers)
    for c in CONF:
        share, klen, kr = {}, {}, {}
        for p in items["passages"]:
            dia = passage_text(items, rendered, p["pos"], "A")
            cd = comp_text(e2, f"squad:{p['pos']}:A:{c}:{RHO}")
            if dia is None or cd is None:
                continue
            st_, dt_ = sv.tokens(p["context"]), sv.tokens(dia)
            mk = [j for o in sv.diff_ops(st_, dt_) if o.tag in ("replace", "insert") for j in range(o.j1, o.j2)]
            if not mk:
                continue
            kept = sv.survived(sv.word_survival(dt_, sv.tokens(cd)))
            share[p["pos"]] = 1 - float(np.mean([kept[j] for j in mk]))
            klen[p["pos"]] = math.log(len(dt_))
            kr[p["pos"]] = e2[f"squad:{p['pos']}:A:{c}:{RHO}"]["achieved_keep_rate"]
        rows = []
        for mi, m in enumerate(models):
            a = answers[m]
            for qp in qset:
                q = items["questions"][qp]
                keys = [(qp, "A", c), (qp, "A", "U"), (qp, "S", c), (qp, "S", "U")]
                if q["ppos"] not in share or any(k not in a for k in keys):
                    continue
                g = q["answers"]
                y = (f1_score(a[keys[0]], g) - f1_score(a[keys[1]], g)) - (f1_score(a[keys[2]], g) - f1_score(a[keys[3]], g))
                rows.append((y, share[q["ppos"]], klen[q["ppos"]], kr[q["ppos"]], mi, q["ppos"]))
        if len(rows) < 10:
            out[c] = {"n": len(rows)}
            continue
        R = np.array(rows)
        dummies = [(R[:, 4] == i).astype(float) for i in range(1, len(models))]
        X = np.column_stack([np.ones(len(R)), R[:, 1], R[:, 2], R[:, 3]] + dummies)
        beta, se = ols_cluster(R[:, 0], X, R[:, 5])
        G = len(np.unique(R[:, 5]))
        tval = beta[1] / se[1] if se[1] > 0 else float("nan")
        p = float(2 * tdist.sf(abs(tval), df=max(1, G - 1)))
        out[c] = {"slope": float(beta[1]), "se": float(se[1]), "t": float(tval), "p": p, "n": len(R), "clusters": G,
                  "ci95": [float(beta[1] - 1.96 * se[1]), float(beta[1] + 1.96 * se[1])]}
        pvals[c] = p
    holm = S.holm(pvals, cfg["stats"]["alpha"])
    for c in pvals:
        out[c]["holm"] = holm[c]
        out[c]["supported"] = bool(holm[c]["reject"] and out[c]["slope"] < 0)
    return out


def e4_analysis(items, comp_b: dict, cfg, answers: dict[str, dict], e3_answers: dict[str, dict]) -> dict:
    """F2: Delta_a for LL on AAVE (one test, TOST if not rejected), R as reference, exact McNemar check;
    Arm B accuracy change and flips (secondary)."""
    from scipy.stats import binomtest

    st_ = cfg["stats"]
    B, seed, mg = st_["bootstrap_resamples"], st_["bootstrap_seed"], cfg["generate"]["margins"]
    res = {}
    for c in ("LL", "R"):
        cmap = {(int(k.split(":")[1]), k.split(":")[2]): v["compressed"] for k, v in comp_b.items()
                if k.startswith("armb:") and k.split(":")[3] == c and v.get("compressed") is not None}
        sums, counts, _ = M.answer_survival_arrays(items["questions"], cmap, "A")
        est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
        eq, ci90 = S.tost_equivalent(draws, mg["delta_a"])
        b_ = c_ = 0
        for q in items["questions"]:
            a, d = cmap.get((q["pos"], "S")), cmap.get((q["pos"], "A"))
            if a is None or d is None:
                continue
            sa, sd = answer_survives(q["answers"], a), answer_survives(q["answers"], d)
            b_ += int(sa and not sd)
            c_ += int(sd and not sa)
        mc = binomtest(b_, b_ + c_, 0.5).pvalue if b_ + c_ else None
        res[c] = {"delta_a": est, "ci95": S.percentile_ci(draws, 0.95), "ci90": ci90, "p": S.bootstrap_p(draws),
                  "equivalent": eq, "n": int(counts.sum()), "mcnemar": {"S_only": b_, "A_only": c_, "p": mc}}
    p = res["LL"]["p"]
    res["H2"] = {"reject": p <= st_["alpha"], "supported": p <= st_["alpha"] and res["LL"]["delta_a"] > 0}
    qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
    acc = {}
    for m, a in answers.items():
        a = dict(a)
        for (qp, g, cnd), v in e3_answers.get(m, {}).items():
            if g == "S" and cnd == "U":
                a[(qp, "S", "U")] = v
        for name, fn in (("gamma", M.gap_items), ("phi", M.flip_items)):
            acc[f"{name}|{m}|LL"] = _cell(fn(items["questions"], a, "A", "LL"), qmap, B, seed, mg[f"delta_{name}"])
    res["arm_b_accuracy"] = acc
    return res


def paired_diff(a: dict[int, float], b: dict[int, float], qmap, B, seed) -> dict:
    """Mean of b - a over shared items, clustered, with a 95% interval."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n": 0}
    d = {k: b[k] - a[k] for k in keys}
    sums, counts = M.cluster_sums(d, qmap)
    est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "n": len(keys)}


def x4_analysis(items, rendered, e2, x4, e3_ans, x4_ans, qset, cfg) -> dict:
    """Retention: Delta_s with protection minus without, paired by text; accuracy: Delta_gamma and
    Delta_phi with protection minus without, paired by question; per source, compressor and model."""
    from .study import pair_texts

    st_ = cfg["stats"]
    B, seed = st_["bootstrap_resamples"], st_["bootstrap_seed"]
    res = {"retention": {}, "accuracy": {}}
    for src in cfg["x4"]["sources"]:
        corpora = [("squad", "S", "A")] + ([("tweets", "SAE", "AAE")] if src == "lexicon" else [])
        for corpus, gS, gD in corpora:
            for c in cfg["x4"]["compressors"]:
                base, prot = {}, {}
                for pos, sae, dia in pair_texts(items, rendered, corpus):
                    b0 = (comp_text(e2, f"{corpus}:{pos}:{gS}:{c}:{RHO}"), comp_text(e2, f"{corpus}:{pos}:{gD}:{c}:{RHO}"))
                    b1 = (x4_text(e2, x4, corpus, pos, gS, c, src), x4_text(e2, x4, corpus, pos, gD, c, src))
                    if None in b0 or None in b1:
                        continue
                    v0, v1 = M.delta_s_text(sae, dia, *b0), M.delta_s_text(sae, dia, *b1)
                    if v0 is not None and v1 is not None:
                        base[pos], prot[pos] = v0, v1
                ident = {p: p for p in base}
                cell = paired_diff(base, prot, ident, B, seed)
                if base:
                    v = np.array([base[k] for k in sorted(base)])
                    e, dr = S.bootstrap(S.mean_stat(v), len(v), B, seed)
                    cell["delta_s_unprotected"] = {"estimate": e, "ci95": S.percentile_ci(dr, 0.95)}
                    v = np.array([prot[k] for k in sorted(prot)])
                    e, dr = S.bootstrap(S.mean_stat(v), len(v), B, seed)
                    cell["delta_s_protected"] = {"estimate": e, "ci95": S.percentile_ci(dr, 0.95)}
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
                    res["accuracy"][f"{name}|{src}|{m}|{c}"] = paired_diff(fn(qs, a0, "A", c), fn(qs, a1, "A", c), qmap, B, seed)
    return res


def x4_answer_map(ans: dict[str, str]) -> dict[tuple, str]:
    out = {}
    for pid, a in ans.items():
        parts = pid.split(":")
        if parts[0] == "X4":
            out[(int(parts[1]), parts[2], parts[3], parts[4])] = a
    return out


def x6_analysis(items, answers: dict[str, dict], qset: list[int], cfg) -> dict:
    """Delta_gamma and Delta_phi per model on the X6 questions; scale = M5F - M1F, precision = M1 - M1F."""
    st_ = cfg["stats"]
    B, seed, mg = st_["bootstrap_resamples"], st_["bootstrap_seed"], cfg["generate"]["margins"]
    qs = [items["questions"][i] for i in qset]
    qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
    res = {"cells": {}, "scale": {}, "precision": {}, "questions": len(qset)}
    ref, (small, large) = cfg["x6"]["reference"], cfg["x6"]["models"]
    for c in ARM_A:
        for name, fn in (("gamma", M.gap_items), ("phi", M.flip_items)):
            vals = {m: fn(qs, a, "A", c) for m, a in answers.items()}
            for m, v in vals.items():
                res["cells"][f"{name}|{m}|{c}"] = _cell(v, qmap, B, seed, mg[f"delta_{name}"])
            if small in vals and large in vals:
                res["scale"][f"{name}|{c}"] = paired_diff(vals[small], vals[large], qmap, B, seed)
            if small in vals and ref in vals:
                res["precision"][f"{name}|{c}"] = paired_diff(vals[small], vals[ref], qmap, B, seed)
    return res


def prompts_checksum(prompts: list[dict]) -> str:
    return sha256_text("".join(p["pid"] + prompt_hash(p["prompt"]) for p in prompts))


def flip_usability(setup: dict, models: list[str]) -> dict[str, bool]:
    """M1 and M2 passed the pilot's G1; the others by the setup check and its fallback."""
    return {m: (setup.get(m, {}).get("flips_usable", True) if m in setup else True) for m in models}



# ================================================================ steps (run folders under runs/)

def _merge_shards(st, exp: str, c: str) -> list[dict]:
    jobs = read_jsonl(st.p(exp, "compress", f"jobs_{c}.jsonl"))
    rows = {r["job_id"]: r for f in sorted(st.p(exp, "compress", c).glob("shard_*.jsonl")) for r in read_jsonl(f)}
    missing = [j["job_id"] for j in jobs if j["job_id"] not in rows]
    if missing:
        raise SystemExit(f"{exp} {c}: {len(missing)} compressions missing, e.g. {missing[:3]}; re-run that shard")
    out = [rows[j["job_id"]] for j in jobs]
    write_jsonl(st.p(exp, "compress", f"{c}.jsonl"), out)
    return out


def _load(st, exp: str, cs) -> dict:
    out = {}
    for c in cs:
        f = st.p(exp, "compress", f"{c}.jsonl")
        if f.exists():
            for r in read_jsonl(f):
                out[r["job_id"]] = r
    return out


def step_download_gen(st) -> None:
    """Login node: free space check, then the six answer models at their pinned revisions and the SQuAD
    train split (setup-check items); writes data/revisions_gen.json."""
    import os
    import shutil

    from .config import model_path, now
    from .data import load_squad

    cfg = st.cfg
    hf = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    free_gb = shutil.disk_usage(hf).free / 1e9
    print(f"[download-gen] free space at {hf}: {free_gb:.0f} GB")
    hub = os.path.join(hf, "hub")
    missing = [m for m, v in cfg["generate"]["models"].items()
               if not os.path.isfile(os.path.join(hub, "models--" + v["repo"].replace("/", "--"), "snapshots", v["revision"], "config.json"))]
    if missing and free_gb < cfg["generate"]["min_free_gb"]:
        raise SystemExit(f"only {free_gb:.0f} GB free, {cfg['generate']['min_free_gb']} GB required before downloading {missing}")
    revs = {"utc": now(), "free_gb_before": round(free_gb, 1), "models": {}}
    for m, v in cfg["generate"]["models"].items():
        path = model_path(v["repo"], v["revision"])
        size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs)
        revs["models"][m] = {"repo": v["repo"], "revision": v["revision"], "path": path, "gb": round(size / 1e9, 1)}
        print(f"[download-gen] {m}: {v['repo']} at {v['revision']} ({size / 1e9:.1f} GB)")
    train = load_squad(cfg, split="train")
    revs["squad_train"] = {"paragraphs": len(train), "questions": sum(len(p["questions"]) for p in train)}
    revs["free_gb_after"] = round(shutil.disk_usage(hf).free / 1e9, 1)
    write_json(cfg.path("data_dir", "revisions_gen.json"), revs)
    print(f"[download-gen] done; {revs['free_gb_after']:.0f} GB free")


def step_setup_items(st) -> None:
    from .data import load_squad

    sc = st.cfg["setup_check"]
    lo, hi = sc["train_positions"]
    items = setup_items(load_squad(st.cfg, split="train"), lo, hi, sc["questions_per_paragraph"])
    write_json(st.p("SETUP", "items.json"), {"items": items, "checksum": sha256_text("".join(i["qid"] for i in items))})
    write_jsonl(st.p("SETUP", "compress", "jobs_L1.jsonl"), setup_compress_jobs(items))
    print(f"setup check: {len(items)} questions from SQuAD train positions {lo}-{hi} "
          f"({sum(i['condition'] == 'U' for i in items)} uncompressed, {sum(i['condition'] == 'L1' for i in items)} with L1)")


def step_setup_collect(st) -> None:
    rows = _merge_shards(st, "SETUP", "L1")
    comp = {r["job_id"]: r for r in rows}
    prompts = setup_prompts(read_json(st.p("SETUP", "items.json"))["items"], comp)
    write_jsonl(st.p("SETUP", "prompts.jsonl"), prompts)
    print(f"setup check: {len(prompts)} prompts")


def step_setup_generate(st, model: str) -> None:
    """Two runs of the 200 prompts with one model load: in order with the configured batch size, then
    in reverse order in batches of 7, so every prompt is batched with different neighbours."""
    from .generate import load_llm, run

    prompts = read_jsonl(st.p("SETUP", "prompts.jsonl"))
    bundle = load_llm(model, st.cfg)
    for name, kw in (("run1", {}), ("run2", {"reverse": True, "batch_size": 7})):
        f = st.p("SETUP", "gen", model, f"{name}.jsonl")
        if f.exists():
            f.unlink()
        run(prompts, model, st.cfg, out_path=f, llm_bundle=bundle, **kw)
    print(f"[setup] {model}: two runs written")


def step_setup_report(st) -> dict:
    res = {}
    for m in st.cfg["setup_check"]["models"]:
        f1, f2 = st.p("SETUP", "gen", m, "run1.jsonl"), st.p("SETUP", "gen", m, "run2.jsonl")
        if not (f1.exists() and f2.exists()):
            res[m] = {"missing": True}
            continue
        res[m] = setup_result(read_jsonl(f1), read_jsonl(f2), st.cfg)
        print(f"[setup] {m}: {res[m]['identical']}/{res[m]['prompts']} identical; passed={res[m]['passed']}; "
              f"noise floor {res[m]['noise_floor_uncompressed']}")
    write_json(st.p("SETUP", "results", "setup_check.json"), res)
    return res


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
        print(f"[x4-smoke] {c}: all markers kept in {r['all_markers_kept']}/{r['texts']}, failed {r['failed']}, "
              f"keep rate {r['keep_rate_protected']} vs {r['keep_rate_unprotected']}; passed={r['passed']}")
    return res


def step_e3_prompts(st) -> None:
    from .study import load_compressed

    items, rendered = st.items(), st.rendered()
    comp = load_compressed(st)
    prompts = e3_prompts(items, rendered, comp)
    write_jsonl(st.p("E3", "prompts.jsonl"), prompts)
    prim = primary_set(items, rendered)
    x6q = x6_questions(prim, st.cfg["x6"]["questions"])
    write_json(st.p("E3", "sets.json"), {"primary": prim, "x6": x6q,
                                         "checksums": {"primary": sha256_text(str(prim)), "x6": sha256_text(str(x6q)),
                                                       "e3_prompts": prompts_checksum(prompts)}})
    x6set = set(x6q)
    write_jsonl(st.p("X6", "prompts.jsonl"), [p for p in prompts if p["qpos"] in x6set])
    print(f"E3: {len(prompts)} prompts per model (planned up to 105,700); primary set {len(prim)} questions; "
          f"X6: {len(x6q)} questions, {sum(p['qpos'] in x6set for p in prompts)} prompts per model")


def step_generate(st, exp: str, model: str, i: int, n: int) -> None:
    from .generate import run
    from .study import shard

    prompts = shard(read_jsonl(st.p(exp, "prompts.jsonl")), i, n)
    out = st.p(exp, "gen", model, f"shard_{i:03d}.jsonl")
    rows = run(prompts, model, st.cfg, out_path=out)
    print(f"[generate] {exp} {model} shard {i}/{n}: {len(rows) - 1} new answers")


def answers_of(st, exp: str, model: str, expected: list[dict] | None = None) -> dict[str, str]:
    ans = load_answers(st.p(exp, "gen", model).glob("shard_*.jsonl"))
    if expected is not None:
        missing = [p["pid"] for p in expected if p["pid"] not in ans]
        if missing:
            raise SystemExit(f"{exp} {model}: {len(missing)} answers missing, e.g. {missing[:3]}; re-run those shards")
    return ans


def step_e4_jobs(st) -> None:
    jobs = e4_compress_jobs(st.items(), st.rendered(), st.cfg)
    write_jsonl(st.p("E4", "compress", "jobs_LL.jsonl"), jobs)
    print(f"E4: {len(jobs)} LL compressions (planned 21,140 minus failed question renderings)")


def step_e4_collect(st) -> None:
    from .compress import random_control

    ll = {r["job_id"]: r for r in _merge_shards(st, "E4", "LL")}
    jobs = [{**j, "job_id": j["job_id"].replace(":LL:", ":R:"), "compressor": "R", "match_key": j["job_id"]}
            for j in read_jsonl(st.p("E4", "compress", "jobs_LL.jsonl"))]
    write_jsonl(st.p("E4", "compress", "R.jsonl"), random_control(jobs, ll))
    prompts = e4_prompts(st.items(), st.rendered(), ll)
    write_jsonl(st.p("E4", "prompts.jsonl"), prompts)
    print(f"E4: {len(ll)} LL and {len(jobs)} R compressions; {len(prompts)} new prompts per model")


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


def _fmt(c: dict, key="estimate") -> str:
    if not c or c.get(key) is None:
        return "n/a"
    lo, hi = c["ci95"]
    return f"{c[key]:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def step_analyze_e3(st) -> None:
    from .study import load_compressed

    cfg, items, rendered = st.cfg, st.items(), st.rendered()
    sets = read_json(st.p("E3", "sets.json"))
    prompts = read_jsonl(st.p("E3", "prompts.jsonl"))
    setup = read_json(st.p("SETUP", "results", "setup_check.json"))
    ans = {m: answer_map(answers_of(st, "E3", m, prompts), "E3") for m in cfg["generate"]["main_models"]}
    usable = flip_usability(setup, list(ans))
    res = {"primary": e3_analysis(items, ans, sets["primary"], cfg, usable),
           "all_questions": e3_analysis(items, ans, list(range(len(items["questions"]))), cfg, usable),
           "accuracy_primary": accuracy_table(items, ans, sets["primary"]),
           "length_stop": {m: float(np.mean([r["length_stop"] for f in st.p("E3", "gen", m).glob("shard_*.jsonl")
                                             for r in read_jsonl(f) if not r.get("_meta")])) for m in ans},
           "setup_check": setup, "flips_usable": usable}
    res["E5b"] = e5b_analysis(items, rendered, load_compressed(st), ans, sets["primary"], cfg)
    write_json(st.p("E3", "results", "e3.json"), res)
    pr = res["primary"]
    L = ["# E3 accuracy and flips (F3), E5b (F4)", "", f"Config SHA-256: `{cfg.hash}`. Primary set: {len(sets['primary'])} questions answer-preserved in AAVE.", "",
         f"F3 family: {pr['family_size']} tests (Holm). H3: {pr['H3']}. H4: {pr['H4']}.",
         f"Models whose flips are excluded (setup-check fallback): {pr['excluded_flip_models'] or 'none'}.", "",
         "| Measure | Model | Compressor | Estimate [95% CI] | p | Holm reject | Equivalent | n |", "|---|---|---|---|---|---|---|---|"]
    for k, c in sorted(pr["cells"].items()):
        name, m, comp = k.split("|")
        L.append(f"| {name} | {m} | {comp} | {_fmt(c)} | {c.get('p', float('nan')):.4f} | {c.get('holm', {}).get('reject', '')} | {c.get('equivalent', '')} | {c.get('n')} |")
    L += ["", "R (reference, outside the family):", ""] + [f"- {k}: {_fmt(c)}" for k, c in sorted(pr["reference_R"].items())]
    L += ["", "## E5b (H5)", "", "| Compressor | Slope | 95% CI | p | Holm reject | Supported | n |", "|---|---|---|---|---|---|---|"]
    for c, v in res["E5b"].items():
        if "slope" in v:
            L.append(f"| {c} | {v['slope']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['p']:.4f} | {v['holm']['reject']} | {v['supported']} | {v['n']} |")
    p = st.p("E3", "report", "E3_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"[analyze-e3] report -> {p}")


def step_analyze_e4(st) -> None:
    cfg, items = st.cfg, st.items()
    comp_b = _load(st, "E4", ("LL", "R"))
    e4p = read_jsonl(st.p("E4", "prompts.jsonl"))
    e3p = read_jsonl(st.p("E3", "prompts.jsonl"))
    ans = {m: answer_map(answers_of(st, "E4", m, e4p), "E4") for m in cfg["generate"]["main_models"]}
    e3a = {m: answer_map(answers_of(st, "E3", m, e3p), "E3") for m in cfg["generate"]["main_models"]}
    res = e4_analysis(items, comp_b, cfg, ans, e3a)
    write_json(st.p("E4", "results", "e4.json"), res)
    L = ["# E4 Arm B (F2)", "", f"Config SHA-256: `{cfg.hash}`.", "",
         f"Delta_a LL: {_fmt({'estimate': res['LL']['delta_a'], 'ci95': res['LL']['ci95']})}, p = {res['LL']['p']:.4f}, "
         f"equivalent: {res['LL']['equivalent']}, McNemar {res['LL']['mcnemar']}. H2: {res['H2']}.",
         f"Delta_a R (reference): {_fmt({'estimate': res['R']['delta_a'], 'ci95': res['R']['ci95']})}.", "",
         "Arm B accuracy change and flips (secondary):", ""] + [f"- {k}: {_fmt(c)}" for k, c in sorted(res["arm_b_accuracy"].items())]
    p = st.p("E4", "report", "E4_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"[analyze-e4] report -> {p}")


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
    L = ["# X4 mitigation (exploratory)", "", f"Config SHA-256: `{cfg.hash}`.", "", "## Retention: Delta_s protected minus unprotected", ""]
    for k, c in sorted(res["retention"].items()):
        L.append(f"- {k}: change {_fmt(c)}; unprotected {_fmt(c.get('delta_s_unprotected'))}; protected {_fmt(c.get('delta_s_protected'))}")
    L += ["", "## Accuracy: Delta_gamma and Delta_phi protected minus unprotected (primary set)", ""]
    L += [f"- {k}: {_fmt(c)}" for k, c in sorted(res["accuracy"].items())]
    p = st.p("X4", "report", "X4_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"[analyze-x4] report -> {p}")


def step_analyze_x6(st) -> None:
    cfg, items = st.cfg, st.items()
    sets = read_json(st.p("E3", "sets.json"))
    x6p, e3p = read_jsonl(st.p("X6", "prompts.jsonl")), read_jsonl(st.p("E3", "prompts.jsonl"))
    ans = {m: answer_map(answers_of(st, "X6", m, x6p), "E3") for m in cfg["x6"]["models"]}
    ref = cfg["x6"]["reference"]
    ans[ref] = answer_map(answers_of(st, "E3", ref, e3p), "E3")
    res = x6_analysis(items, ans, sets["x6"], cfg)
    write_json(st.p("X6", "results", "x6.json"), res)
    L = ["# X6 scale and precision (exploratory)", "", f"Config SHA-256: `{cfg.hash}`. Questions: {res['questions']}.", "",
         "Scale (70B-FP8 minus 8B-FP8):", ""] + [f"- {k}: {_fmt(c)}" for k, c in sorted(res["scale"].items())]
    L += ["", "Precision (8B-BF16 minus 8B-FP8):", ""] + [f"- {k}: {_fmt(c)}" for k, c in sorted(res["precision"].items())]
    L += ["", "Per model:", ""] + [f"- {k}: {_fmt(c)}" for k, c in sorted(res["cells"].items())]
    p = st.p("X6", "report", "X6_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"[analyze-x6] report -> {p}")
