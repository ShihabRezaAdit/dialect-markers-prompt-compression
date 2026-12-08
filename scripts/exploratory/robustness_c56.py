"""Robustness analyses C5 and C6 (exploratory; decisions log, 8 December 2026) and the held-out article check.

Added after the main experiments; exploratory; outside every Holm family; keep rate 0.5. They were requested as "E1" and
"E2", which are already the names of two main experiments.

  C5  ReDial integrated reasoning ("comprehensive", 240 pairs of human-written AAVE): the uncompressed problem, L1, L2,
      SC, R (matched to L2), RL1 and RSC (matched to L1 and to SC), M1 to M4, with E6's template handling, prompt and
      token limit. Extraction and grading: ReDial's own (redial_time.py; no answer tags = wrong). A flip: the duration
      read from the answer changes (the answer's text where no duration can be read). Reported for the 240 pairs, the
      saved 662 math and logic pairs (must equal e6.json and rob_b.json) and the 902 pooled, pairs resampled as in E6.
      Every compression is saved (E6; RL1 and RSC from B1).
  C6  LongLLMLingua (LL) on the AAVE passage with the AAVE question, against the saved SAE passage with the SAE question
      (E4), primary set, M1 to M4, U from E3. Control: random deletion keeping as many words as LL kept for the same
      question and variety (RLL; SAE side: E4's saved R, new answers; AAVE side: new, the same seed rule). Flip
      difference, gap change, gold-answer survival, and LL minus RLL. Stops unless E4's reported cells are reproduced.
  heldout-check  Counts, on the pinned SQuAD train split, the articles with no paragraph used by any experiment. The used
      paragraphs are the first 410 of the seed-86 shuffle of the paragraphs with at least two questions (positions up
      to setup_check.train_positions' end), recomputed here; no output of any earlier run is read.

Reads: configs/main.yaml; runs/E1, E3, E4, E6, ROB_B (saved texts, prompts, answers, results).
Writes only under runs/ROB_C/.

Run from the repository root:
  python scripts/exploratory/robustness_c56.py prepare c5 | analyze c5 | jobs c6 | collect c6 | analyze c6   (env-stats)
  python scripts/exploratory/robustness_c56.py compress c6 <n>         (env-compress, one GPU; shard = SLURM_ARRAY_TASK_ID)
  python scripts/exploratory/robustness_c56.py generate <c5|c6> <M> <n>   (env-gen, one GPU)
  python scripts/exploratory/robustness_c56.py heldout-check           (env-gen)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import redial_time as RT  # noqa: E402
import robustness_a as RA  # noqa: E402
import robustness_b as RB  # noqa: E402
import robustness_c as RC  # noqa: E402

from idea86 import e6  # noqa: E402
from idea86 import gen as G  # noqa: E402
from idea86 import metrics as M  # noqa: E402
from idea86.config import Config, load, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from idea86.isolation import install_guard  # noqa: E402
from idea86.study import Study, shard  # noqa: E402

OUT = RC.OUT
TASK = "comprehensive"
PAIRS = 240
C5_C = ("U", "L1", "L2", "SC", "R", "RL1", "RSC")
C5_CMP = (("L1", "RL1"), ("L2", "R"), ("SC", "RSC"))
C6_C = ("LL", "RLL")
SHARDS = {"c5": {"M1": 2, "M2": 3, "M3": 2, "M4": 2}, "c6": {"M1": 1, "M2": 1, "M3": 1, "M4": 1}, "compress": {"LL": 8}}


# ---------------------------------------------------------------- C5

def integrated(pairs) -> list[dict]:
    ps = [p for p in pairs if p["task"] == TASK]
    if len(ps) != PAIRS:
        raise SystemExit(f"C5: {len(ps)} {TASK} pairs, expected {PAIRS}")
    for p in ps:
        RT.gold_range(p["answer"])      # stops on a gold answer the official grader would not read
    return ps


def c5_texts(st) -> dict:
    """E6's compressions at the answer rate, with RL1 and RSC of B1."""
    out = e6.load_comp(st)
    for c in ("RL1", "RSC"):
        for r in read_jsonl(st.p("ROB_B", "compress", f"redial_{c}.jsonl")):
            out[r["job_id"]] = r
    return out


def c5_prompts(ps, comp, cfg) -> list[dict]:
    out = []
    for p in ps:
        for g in e6.FORMS:
            for c in C5_C:
                q = p[g] if c == "U" else e6.compressed_question(p, g, c, cfg["e6"]["gen_rate"], comp)
                if q is not None:
                    out.append({"pid": f"ROBC5:{p['pos']}:{g}:{c}", "pos": p["pos"], "task": p["task"], "rendering": g,
                                "condition": c, "prompt": e6.prompt(q, cfg)})
    return out


def step_c5_prepare(st, cfg) -> None:
    RC.once(st, "prompts_c5.jsonl")
    ps, comp = integrated(e6.items(st)), c5_texts(st)
    tmpl = e6.check_split(ps)
    chk = {}
    for c, ref in (("RL1", "L1"), ("R", "L2"), ("RSC", "SC")):
        keys = [(e6.job_key(p["pos"], g, c, cfg["e6"]["gen_rate"], i), e6.job_key(p["pos"], g, ref, cfg["e6"]["gen_rate"], i))
                for p in ps for g in e6.FORMS for i in range(len(e6.problem_segments(p, g)))]
        miss = [k for kk in keys for k in kk if k not in comp]
        if miss:
            raise SystemExit(f"C5: {len(miss)} saved compressions missing, e.g. {miss[:3]}")
        chk[c] = RB.keep_check([{"compressed": comp[a]["compressed"], "match_key": b} for a, b in keys], comp)
        RC.require_equal_counts(f"C5 {c}", chk[c])
    pr = c5_prompts(ps, comp, cfg)
    write_jsonl(st.p(OUT, "prompts_c5.jsonl"), pr)
    info = {"pairs": len(ps), "prompts_per_model": len(pr), "full": len(ps) * 2 * len(C5_C), "templates": tmpl, "keep_checks": chk}
    write_json(st.p(OUT, "results", "prepare_c5.json"), info)
    print(f"[rob-c] C5: {info}")


def score_integrated(rows, by_pos) -> dict:
    """e6.scored's record for integrated-reasoning answers, with ReDial's extraction and grading."""
    out = {}
    for r in rows:
        a = RT.find_answer(r["output"])
        out[(r["pos"], r["rendering"], r["condition"])] = {
            "correct": float(RT.correct(a, RT.gold_range(by_pos[r["pos"]]["answer"]))), "answer": RT.flip_key(a),
            "how": "none" if not a else "tag" if RT.duration(a) else "unread", "length_stop": bool(r.get("length_stop"))}
    return out


def c5_part(ps, scored: dict, B, seed) -> dict:
    """Accuracy, flip rate, flip difference (phi), gap change (gamma), compressor minus own-length random; pairs resampled."""
    out = {"pairs": len(ps), "levels": {}, "phi": {}, "gamma": {}, "acc_minus_random": {}, "format": {}}
    for m, sc in scored.items():
        items = {"phi": {}, "gamma": {}}
        for c in C5_C:
            ph, ga = {}, {}
            for g in e6.FORMS:
                have = [sc[(p["pos"], g, c)] for p in ps if (p["pos"], g, c) in sc]
                n = len(have)
                lv = {"accuracy": RB.text_cell({p["pos"]: sc[(p["pos"], g, c)]["correct"] for p in ps if (p["pos"], g, c) in sc}, B, seed)}
                if c != "U":
                    lv["flip"] = RB.text_cell({p["pos"]: float(sc[(p["pos"], g, c)]["answer"] != sc[(p["pos"], g, "U")]["answer"]) for p in ps
                                               if (p["pos"], g, c) in sc and (p["pos"], g, "U") in sc}, B, seed)
                out["levels"][f"{m}|{g}|{c}"] = lv
                out["format"][f"{m}|{g}|{c}"] = {"answers": n, **{k: sum(v["how"] == k for v in have) / n if n else None for k in ("none", "unread")},
                                                 "length_stops": sum(v["length_stop"] for v in have) / n if n else None}
            if c == "U":
                continue
            for p in ps:
                k = {(g, x): (p["pos"], g, x) for g in e6.FORMS for x in ("U", c)}
                if any(v not in sc for v in k.values()):
                    continue
                s = {x: sc[v] for x, v in k.items()}
                fl = {g: float(s[(g, c)]["answer"] != s[(g, "U")]["answer"]) for g in e6.FORMS}
                ph[p["pos"]] = fl["A"] - fl["S"]
                ga[p["pos"]] = (s[("S", c)]["correct"] - s[("A", c)]["correct"]) - (s[("S", "U")]["correct"] - s[("A", "U")]["correct"])
            items["phi"][c], items["gamma"][c] = ph, ga
            out["phi"][f"{m}|{c}"], out["gamma"][f"{m}|{c}"] = RB.text_cell(ph, B, seed), RB.text_cell(ga, B, seed)
        for c, rc in C5_CMP:
            for k in ("phi", "gamma"):
                a, b = items[k][c], items[k][rc]
                out[k][f"{m}|{c}-{rc}"] = RB.text_cell({x: a[x] - b[x] for x in set(a) & set(b)}, B, seed)
            for g in e6.FORMS:
                out["acc_minus_random"][f"{m}|{g}|{c}-{rc}"] = RB.text_cell(
                    {p["pos"]: sc[(p["pos"], g, c)]["correct"] - sc[(p["pos"], g, rc)]["correct"] for p in ps
                     if (p["pos"], g, c) in sc and (p["pos"], g, rc) in sc}, B, seed)
    return out


def step_c5_analyze(st, cfg) -> None:
    B, seed = RC.bs(cfg)
    pairs = e6.items(st)
    by_pos, ps = {p["pos"]: p for p in pairs}, integrated(pairs)
    old = [p for p in pairs if p["task"] in cfg["e6"]["accuracy_tasks"]]
    want = {p["pid"] for p in read_jsonl(st.p(OUT, "prompts_c5.jsonl"))}
    scored = {}
    for m in cfg["e6"]["models"]:
        new = RB._rows(st, OUT, "gen", "c5", m)
        miss = sorted(want - {r["pid"] for r in new})
        if miss:
            raise SystemExit(f"C5 {m}: {len(miss)} answers missing, e.g. {miss[:3]}; re-run that shard")
        scored[m] = {**e6.scored(RB._rows(st, "E6", "gen", m) + RB._rows(st, "ROB_B", "gen", "redial", m), by_pos, cfg),
                     **score_integrated(new, by_pos)}
    res = {"status": "exploratory, added on 8 December 2026; outside every Holm family", "prepare": read_json(st.p(OUT, "results", "prepare_c5.json")),
           "parts": {n: c5_part(x, scored, B, seed) for n, x in (("integrated", ps), ("math_logic", old), ("pooled", old + ps))}}
    # the 662 pairs must reproduce the reported cells
    e6r, rb, ml = read_json(st.p("E6", "results", "e6.json")), read_json(st.p("ROB_B", "results", "rob_b.json"))["redial"], res["parts"]["math_logic"]
    for m in scored:
        for g in e6.FORMS:
            for c in C5_C[:5]:
                RA.check(f"C5 accuracy {m}|{g}|{c}", ml["levels"][f"{m}|{g}|{c}"]["accuracy"]["estimate"], e6r["accuracy"][f"{m}|all|{g}|{c}"]["estimate"])
        for c in C5_C[1:5]:
            RA.check(f"C5 phi {m}|{c}", ml["phi"][f"{m}|{c}"]["estimate"], e6r["flips"][f"{m}|all|{c}"]["estimate"])
            RA.check(f"C5 gamma {m}|{c}", ml["gamma"][f"{m}|{c}"]["estimate"], e6r["gap_change"][f"{m}|all|{c}"]["estimate"])
        for k in ("phi", "gamma"):
            for x in ("RL1", "RSC", *(f"{c}-{rc}" for c, rc in C5_CMP)):
                RA.check(f"C5 {k} {m}|{x}", ml[k][f"{m}|{x}"]["estimate"], rb[f"{k}|{m}|all|{x}"]["estimate"])
    res["retention_integrated"] = {c: e6r["retention"].get(f"{c}|{cfg['e6']['gen_rate']}|{TASK}") for c in ("L1", "L2", "SC", "R")}
    write_json(st.p(OUT, "results", "c5.json"), res)
    report_c5(st, cfg, res)


# ---------------------------------------------------------------- C6

def ll_key(qpos: int, g: str, c: str) -> str:
    """E4's key on the SAE side (SAE passage, SAE question); a new one for the AAVE passage with the AAVE question."""
    return f"armb:{qpos}:S:{'R' if c == 'RLL' else c}:0.5" if g == "S" else f"armb_aave:{qpos}:A:{c}:0.5"


def c6_jobs(st, cfg) -> list[dict]:
    items, rendered = st.items(), st.rendered()
    off, out = cfg["render"]["k_offsets"]["squad_question"], []
    for qi in read_json(st.p("E3", "sets.json"))["primary"]:
        q = items["questions"][qi]
        qt, text = G.question_text(items, rendered, q["pos"], "A"), G.passage_text(items, rendered, q["ppos"], "A")
        if qt is not None and text is not None:
            out.append({"job_id": ll_key(q["pos"], "A", "LL"), "corpus": "armb_aave", "pos": q["pos"], "rendering": "A", "compressor": "LL",
                        "rho": 0.5, "text": text, "question_text": qt, "k_text": off + q["pos"]})
    return out


def step_c6_jobs(st, cfg) -> None:
    jobs = c6_jobs(st, cfg)
    write_jsonl(st.p(OUT, "compress", "jobs_c6_LL.jsonl"), jobs)
    print(f"[rob-c] C6: {len(jobs)} LongLLMLingua compressions (AAVE passage, AAVE question)")


def step_c6_compress(st, cfg, n: int) -> None:
    """One row per job, appended as it finishes (a re-submitted task resumes); a failed job is recorded with its error and
    the collect step stops on it."""
    from idea86.compress import LLMLinguaFamily, _path, record

    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    f = st.p(OUT, "compress", "LL", f"shard_{i:03d}.jsonl")
    f.parent.mkdir(parents=True, exist_ok=True)
    done = {r["job_id"] for r in read_jsonl(f) if "error" not in r} if f.exists() else set()
    jobs = [j for j in shard(read_jsonl(st.p(OUT, "compress", "jobs_c6_LL.jsonl")), i, n) if j["job_id"] not in done]
    fam = LLMLinguaFamily(_path(cfg, "llama2"), None)
    bad = 0
    with f.open("a", encoding="utf-8") as h:
        for j in jobs:
            t0 = time.perf_counter()
            try:
                row = record(j, fam.ll(j["text"], j["question_text"], j["rho"]), time.perf_counter() - t0)
            except (AssertionError, RuntimeError, ValueError, IndexError) as e:
                bad += 1
                row = {"job_id": j["job_id"], "error": f"{type(e).__name__}: {str(e)[:200]}"}
            h.write(json.dumps(row, ensure_ascii=False) + "\n")
            h.flush()
    print(f"[rob-c] C6 LL shard {i}/{n}: {len(jobs)} compressions, {bad} failed, {len(done)} already done")


def e4_ll(st) -> dict:
    """E4's LL compressions (shards, as E4's own merge) and R."""
    out = {r["job_id"]: r for r in G._load(st, "E4", ("LL", "R")).values()}
    if not out:
        raise SystemExit("E4 compressions missing")
    return out


def step_c6_collect(st, cfg) -> None:
    from idea86.compress import random_control
    from idea86.generate import squad_prompt

    RC.once(st, "prompts_c6.jsonl")
    jobs = read_jsonl(st.p(OUT, "compress", "jobs_c6_LL.jsonl"))
    rows = {}
    for f in sorted(st.p(OUT, "compress", "LL").glob("shard_*.jsonl")):
        for r in read_jsonl(f):
            rows[r["job_id"]] = r                      # a later row (a retry) replaces an earlier failure
    miss = [j["job_id"] for j in jobs if j["job_id"] not in rows]
    bad = [r for r in rows.values() if "error" in r or r.get("compressed") is None]
    if miss or bad:
        raise SystemExit(f"C6: {len(miss)} compressions missing (re-run that shard) and {len(bad)} failed; e.g. {miss[:2]} "
                         f"{[(r['job_id'], r.get('error')) for r in bad[:3]]}")
    ll = {j["job_id"]: rows[j["job_id"]] for j in jobs}
    rnd = random_control([{**j, "job_id": ll_key(j["pos"], "A", "RLL"), "compressor": "RLL", "match_key": j["job_id"]} for j in jobs], ll)
    write_jsonl(st.p(OUT, "compress", "c6_LL.jsonl"), list(ll.values()))
    write_jsonl(st.p(OUT, "compress", "c6_RLL.jsonl"), rnd)
    e4 = e4_ll(st)
    qpos = [j["pos"] for j in jobs]
    absent = [ll_key(q, "S", c) for q in qpos for c in C6_C if ll_key(q, "S", c) not in e4]
    if absent:
        raise SystemExit(f"C6: {len(absent)} saved E4 compressions missing, e.g. {absent[:3]}")
    ref = {**e4, **ll}
    chk = {"AAVE": RB.keep_check(rnd, ll),
           "SAE": RB.keep_check([{"compressed": e4[ll_key(q, "S", "RLL")]["compressed"], "match_key": ll_key(q, "S", "LL")} for q in qpos], ref)}
    for k, v in chk.items():
        RC.require_equal_counts(f"C6 RLL {k}", v)
    items, rendered = st.items(), st.rendered()
    text = {**{k: v["compressed"] for k, v in ref.items()}, **{r["job_id"]: r["compressed"] for r in rnd}}
    ppos, pr = RC.qmap_of(items), []
    for q in qpos:
        for g, c in (("A", "LL"), ("S", "RLL"), ("A", "RLL")):
            if text.get(ll_key(q, g, c)) is not None:
                pr.append({"pid": f"ROBC6:{q}:{g}:{c}", "qpos": q, "ppos": ppos[q], "rendering": g, "condition": c,
                           "prompt": squad_prompt(text[ll_key(q, g, c)], G.question_text(items, rendered, q, g))})
    write_jsonl(st.p(OUT, "prompts_c6.jsonl"), pr)
    kr = lambda d, g: float(np.mean([d[ll_key(q, g, "LL")]["achieved_keep_rate"] for q in qpos]))   # noqa: E731
    info = {"questions": len(qpos), "prompts_per_model": len(pr), "keep_checks": chk, "words_kept_by_LL": {"SAE": kr(e4, "S"), "AAVE": kr(ll, "A")}}
    write_json(st.p(OUT, "results", "prepare_c6.json"), info)
    print(f"[rob-c] C6: {info}")


def c6_answers(st, models, drop: bool) -> dict:
    e3, out = RC.saved_answers(st, models, b1=False, drop=drop), {}
    e4p = None if drop else read_jsonl(st.p("E4", "prompts.jsonl"))
    for m in models:
        a = {k: v for k, v in e3[m].items() if k[2] == "U"}
        e4 = G.answer_map(G.answers_of(st, "E4", m, e4p, drop_length_stops=drop), "E4")
        a.update({k: v for k, v in e4.items() if k[1:] == ("S", "LL")})
        a.update(RC.new_answers(st, OUT, "c6", m, drop))
        out[m] = a
    return out


def check_e4(st, cfg, items, e4: dict, models) -> dict:
    """Recompute E4's analysis from the saved answers; stops unless it equals e4.json."""
    rep = read_json(st.p("E4", "results", "e4.json"))
    e4p = read_jsonl(st.p("E4", "prompts.jsonl"))
    got = G.e4_analysis(items, e4, cfg, {m: G.answer_map(G.answers_of(st, "E4", m, e4p), "E4") for m in models},
                        RC.saved_answers(st, models, b1=False))
    RA.check("C6: E4 delta_a LL", got["LL"]["delta_a"], rep["LL"]["delta_a"])
    for k, v in rep["arm_b_accuracy"].items():
        RA.check(f"C6: E4 {k}", got["arm_b_accuracy"][k]["estimate"], v["estimate"])
    return rep


def step_c6_analyze(st, cfg) -> None:
    B, seed = RC.bs(cfg)
    models, items = cfg["generate"]["main_models"], st.items()
    qmap = RC.qmap_of(items)
    qs = [items["questions"][i] for i in read_json(st.p("E3", "sets.json"))["primary"]]
    e4 = e4_ll(st)
    rep = check_e4(st, cfg, items, e4, models)
    res = {"status": "exploratory, added on 8 December 2026; outside every Holm family", "prepare": read_json(st.p(OUT, "results", "prepare_c6.json")),
           "e4_all_questions": {"delta_a": {c: {k: rep[c][k] for k in ("delta_a", "ci95", "n")} for c in ("LL", "R")}, "answers": rep["arm_b_accuracy"]}}
    for drop, part in ((False, "all_answers"), (True, "without_length_stops")):
        ans = c6_answers(st, models, drop)
        cells = {}
        for m in models:
            for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
                it = {c: fn(qs, ans[m], "A", c) for c in C6_C}
                for c in C6_C:
                    cells[f"{name}|{m}|{c}"] = RB.cell(it[c], qmap, B, seed)
                cells[f"{name}|{m}|LL-RLL"] = RC.diff_cell(it["LL"], it["RLL"], qmap, B, seed)
        res[part] = cells
        if not drop:
            full = ans
    text = {k: v["compressed"] for k, v in e4.items()}
    for c in C6_C:
        text.update({r["job_id"]: r["compressed"] for r in RA.stream(st.p(OUT, "compress", f"c6_{c}.jsonl"))})
    lv, raw = RC.level_cells(qs, full, [(g, c) for g in ("S", "A") for c in C6_C], lambda q, g, c: text[ll_key(q["pos"], g, c)], qmap, B, seed)
    gap = {c: {k: raw[("gold", "S", c)][k] - raw[("gold", "A", c)][k] for k in raw[("gold", "S", c)]} for c in C6_C}
    lv["gold_SAE_minus_AAVE"] = {**{c: RB.cell(gap[c], qmap, B, seed) for c in C6_C}, "LL-RLL": RC.diff_cell(gap["LL"], gap["RLL"], qmap, B, seed)}
    lv["minus_random"] = {f"{m}|{g}|{k}": RC.diff_cell(raw[(m, k, g, "LL")], raw[(m, k, g, "RLL")], qmap, B, seed)
                          for m in models for g in ("S", "A") for k in ("EM", "F1", "flip")}
    res["levels"] = lv
    write_json(st.p(OUT, "results", "c6.json"), res)
    report_c6(st, cfg, res)


# ---------------------------------------------------------------- generation, held-out check, reports

def step_generate(st, cfg, which: str, model: str, n: int) -> None:
    from idea86.generate import run

    if which == "c5":
        cfg = Config({**cfg, "generate": {**cfg["generate"], "max_tokens": cfg["e6"]["max_tokens"]}})
    elif which != "c6":
        raise SystemExit("set must be c5 or c6")
    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    rows = run(shard(read_jsonl(st.p(OUT, f"prompts_{which}.jsonl")), i, n), model, cfg, out_path=st.p(OUT, "gen", which, model, f"shard_{i:03d}.jsonl"))
    print(f"[rob-c] {which} {model} shard {i}/{n}: {len(rows) - 1} new answers")


def heldout(paras: list[dict], last_used: int) -> dict:
    """Articles of the train split with no paragraph at positions 0..last_used of the seed-86 shuffle of the paragraphs
    with at least two questions (data.pilot_sample's order)."""
    eligible = [p for p in paras if len(p["questions"]) >= 2]
    used = [eligible[i] for i in np.random.default_rng(86).permutation(len(eligible))[:last_used + 1]]
    nums, titles = {p["pnum"] for p in used}, {p["title"] for p in used}
    free = [p for p in paras if p["title"] not in titles]
    unused = [p for p in paras if p["pnum"] not in nums]
    return {"articles": len({p["title"] for p in paras}), "paragraphs": len(paras), "questions": sum(len(p["questions"]) for p in paras),
            "used_paragraphs": len(nums), "unused_paragraphs": len(unused), "unused_questions": sum(len(p["questions"]) for p in unused),
            "heldout_articles": len({p["title"] for p in free}), "heldout_paragraphs": len(free),
            "heldout_questions": sum(len(p["questions"]) for p in free), "heldout_titles": sorted({p["title"] for p in free})}


def step_heldout(st, cfg) -> None:
    from idea86.data import load_squad

    train, val = load_squad(cfg, split="train"), load_squad(cfg, split="validation")
    r = heldout(train, cfg["setup_check"]["train_positions"][1])
    r["heldout_titles_also_in_validation"] = sorted(set(r["heldout_titles"]) & {p["title"] for p in val})
    ctx = {p["context"] for p in val}
    r["heldout_paragraphs_also_in_validation"] = sum(p["context"] in ctx for p in train if p["title"] in set(r["heldout_titles"]))
    r["revision"] = cfg["data"]["squad"]["revision"]
    write_json(st.p(OUT, "results", "heldout_articles.json"), r)
    print("[rob-c] held-out SQuAD train: " + json.dumps({k: v for k, v in r.items() if k != "heldout_titles"}))


def report_c5(st, cfg, res: dict) -> None:
    cm = [f"{c}-{rc}" for c, rc in C5_CMP]
    L = [f"Prepare: {res['prepare']}", "", "Pairs resampled. Integrated reasoning: ReDial's own extraction and grading; math and logic: the saved E6 scoring.", "",
         "Marker survival on the integrated problems (saved E6): " + "; ".join(f"{c} {RB.fmt((v or {}).get('delta_s'))}" for c, v in res["retention_integrated"].items()), ""]
    for n, r in res["parts"].items():
        L += [f"## {n.replace('_', ' ')} ({r['pairs']} pairs)", "", "Flip difference (phi, AAVE minus original) and gap change (gamma, original minus AAVE):", ""]
        L += RC.table(["Measure", "Model", *C5_C[1:], *cm], [[k, m] + [RB.fmt(r[k][f"{m}|{x}"]) for x in [*C5_C[1:], *cm]]
                                                          for k in ("phi", "gamma") for m in cfg["e6"]["models"]])
        L += ["Accuracy / flip rate:", ""]
        L += RC.table(["Model", "Form", *C5_C], [[m, e6.FORM_NAME[g]] + [" / ".join(RC.f3(r["levels"][f"{m}|{g}|{c}"].get(k)) for k in (("accuracy",) if c == "U" else ("accuracy", "flip")))
                      for c in C5_C] for m in cfg["e6"]["models"] for g in e6.FORMS])
        L += ["Accuracy, compressor minus own-length random:", ""]
        L += RC.table(["Model", "Form", *cm], [[m, e6.FORM_NAME[g]] + [RB.fmt(r["acc_minus_random"][f"{m}|{g}|{x}"]) for x in cm] for m in cfg["e6"]["models"] for g in e6.FORMS])
    pc = lambda x: "n/a" if x is None else f"{x:.1%}"   # noqa: E731
    f = res["parts"]["integrated"]["format"]
    L += ["## Integrated reasoning: no answer tags / answer not readable as a duration / stopped by the token limit", ""]
    L += RC.table(["Model", "Form", *C5_C], [[m, e6.FORM_NAME[g]] + [" / ".join(pc(f[f"{m}|{g}|{c}"][k]) for k in ("none", "unread", "length_stops")) for c in C5_C]
                                          for m in cfg["e6"]["models"] for g in e6.FORMS])
    RC.save_report(st, cfg, "ROB_C5_report.md", "Robustness C5: ReDial integrated reasoning", L)


def report_c6(st, cfg, res: dict) -> None:
    models = cfg["generate"]["main_models"]
    xs = (*C6_C, "LL-RLL")
    L = [f"Prepare: {res['prepare']}", "", "SAE side: SAE passage and question (saved E4 LL). AAVE side: AAVE passage and question. RLL: random deletion of LL's own length.", ""]
    for part in ("all_answers", "without_length_stops"):
        L += [f"## Flip difference (phi) and gap change (gamma), {part.replace('_', ' ')}", ""]
        L += RC.table(["Measure", "Model", *xs], [[k, m] + [RB.fmt(res[part][f"{k}|{m}|{x}"]) for x in xs] for k in ("phi", "gamma") for m in models])
    lv = res["levels"]
    cols = [(g, c) for g in ("S", "A") for c in C6_C]
    L += [f"## EM / F1 / flip rate on {lv['questions']} common questions", ""]
    L += RC.table(["Model", *(f"{RC.VN[g]} {c}" for g, c in cols)], [[m] + [" / ".join(RC.f3(lv["cells"][f"{m}|{g}|{c}"][k]) for k in ("EM", "F1", "flip")) for g, c in cols] for m in models])
    L += ["LL minus RLL:", ""]
    L += RC.table(["Model", "Variety", "EM", "F1", "flip rate"], [[m, RC.VN[g]] + [RB.fmt(lv["minus_random"][f"{m}|{g}|{k}"]) for k in ("EM", "F1", "flip")] for m in models for g in ("S", "A")])
    L += ["Gold-answer survival: " + "; ".join(f"{RC.VN[g]} {c} {RC.f3(lv['gold_survival'][f'{g}|{c}'])}" for g, c in cols) + ".", "",
          "Gold-answer survival, SAE minus AAVE: " + "; ".join(f"{k} {RB.fmt(v)}" for k, v in lv["gold_SAE_minus_AAVE"].items()) + ".", "",
          "For reference, E4 (SAE passage in both, AAVE question only; all questions): " +
          "; ".join(f"{k} {RB.fmt(v)}" for k, v in sorted(res["e4_all_questions"]["answers"].items())) + ".", ""]
    RC.save_report(st, cfg, "ROB_C6_report.md", "Robustness C6: LongLLMLingua with AAVE passages and AAVE questions", L)


def main() -> None:
    a = sys.argv[1:]
    if a[:1] == ["nshards"] and len(a) == 3:
        print(SHARDS[a[1]][a[2]])
        return
    cfg = load("configs/main.yaml")
    install_guard(cfg)
    st = Study(cfg)
    steps = {("prepare", "c5"): step_c5_prepare, ("analyze", "c5"): step_c5_analyze, ("jobs", "c6"): step_c6_jobs, ("collect", "c6"): step_c6_collect,
             ("analyze", "c6"): step_c6_analyze, ("heldout-check",): step_heldout}
    if tuple(a) in steps:
        steps[tuple(a)](st, cfg)
    elif a[:2] == ["compress", "c6"] and len(a) == 3:
        step_c6_compress(st, cfg, int(a[2]))
    elif a[:1] == ["generate"] and len(a) == 4:
        step_generate(st, cfg, a[1], a[2], int(a[3]))
    else:
        raise SystemExit("usage: robustness_c56.py prepare c5 | analyze c5 | jobs c6 | compress c6 <n> | collect c6 | analyze c6 | "
                         "generate <c5|c6> <model> <n> | nshards <set> <model> | heldout-check")


if __name__ == "__main__":
    sys.exit(main())
