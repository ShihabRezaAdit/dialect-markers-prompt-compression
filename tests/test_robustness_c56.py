"""Tests for scripts/exploratory/robustness_c56.py (C5, C6, held-out check) and redial_time.py."""
import importlib.util
import sys
import tempfile
import zlib
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402

import fake_study  # noqa: E402
from idea86 import config as C  # noqa: E402
from idea86 import e6  # noqa: E402
from idea86 import gen as G  # noqa: E402
from idea86 import survival as sv  # noqa: E402
from idea86.compress import random_control, record  # noqa: E402
from idea86.data import pilot_sample  # noqa: E402

spec = importlib.util.spec_from_file_location("robustness_c56", ROOT / "scripts" / "exploratory" / "robustness_c56.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
import test_robustness_c as T  # noqa: E402

RT, RB = R.RT, R.RB
stops, spoil = T.stops, T.spoil
GOLD = "[datetime.timedelta(seconds=4800), datetime.timedelta(seconds=4800)]"


# ---------------------------------------------------------------- grading

def test_official_grading_of_durations():
    g = RT.gold_range(GOLD)
    assert g == (timedelta(minutes=80),) * 2
    ok = lambda s: RT.correct(RT.find_answer(f"So <answer>1 min</answer>, no: <answer>{s}</answer>"), g)   # noqa: E731
    assert ok("80 min") and ok("80 Minutes") and ok("1 hour 20 minutes") and ok("1 hour and 20 min") and ok("60 + 20 = 80 minutes")
    assert ok("70 min or 80 min") and ok("80 minutes (in parallel)")
    assert not ok("80") and not ok("70 to 80 min") and not ok("1 hr 20 min") and not ok("81 min")     # the official quirks stay
    assert RT.correct("an hour and a half", (timedelta(minutes=90),) * 2)
    month = RT.gold_range("[datetime.timedelta(days=28), datetime.timedelta(days=31)]")
    assert RT.correct("1 month", month) and RT.correct("4 weeks", month) and not RT.correct("32 days", month)
    assert RT.find_answer("80 min") == "" and not RT.correct("", g)


def test_flip_key_compares_durations():
    assert RT.flip_key("80 min") == RT.flip_key("1 hour 20 minutes") != RT.flip_key("81 min")
    assert RT.flip_key("unknown") == "unknown" and RT.flip_key("") is None


def test_bad_gold_stops():
    for bad in ("80 min", "[1, 2]", "[datetime.timedelta(seconds=5)]", "[datetime.timedelta(0), datetime.timedelta(0)]", "__import__('os')"):
        stops(RT.gold_range, bad)


# ---------------------------------------------------------------- C5

def redial(st, cfg):
    """240 integrated and 12 math pairs, E6's compressions and answers, and B1's RL1, RL1W and RSC."""
    tail = {"S": " Question: Assume that you need to execute all the steps to complete the task and that infinite resources are available. X.\nAnswer:",
            "A": " Question: Assumin' you outta do all 'em steps to finish up the task, X.\nAnswer:"}
    mh = {"S": "Given a mathematics problem, determine the answer. Simplify your answer as much as possible and encode the final "
               "answer in <answer></answer> (e.g., <answer>1</answer>).\nQuestion: ", "A": "Bet, so here's whatsup. Youn finna get a math problem, ok.\nQuestion: "}
    tx = {"S": fake_study.SAE, "A": fake_study.AAE}
    pairs = [{"task": "math", "row": i, "answer": "1", **{g: f"{mh[g]}{tx[g][i % 2]} {i}\nAnswer:" for g in "SA"}} for i in range(12)]
    pairs += [{"task": "comprehensive", "row": i, "answer": GOLD, **{g: f"{tx[g][i % 2]} {i}.{tail[g]}" for g in "SA"}} for i in range(240)]
    for k, p in enumerate(pairs):
        p["pos"] = k
    C.write_json(st.p("E6", "items.json"), {"pairs": pairs})
    jobs = [j for j in e6.compress_jobs(pairs, cfg)]
    comp = {}
    for c in ("L1", "L2", "SC"):
        rows = [record(j, {"compressed_prompt": fake_study.fake_compress(j["text"], c, j["rho"])}, 0.0) for j in jobs if j["compressor"] == c]
        C.write_jsonl(st.p("E6", "compress", f"{c}.jsonl"), rows)
        comp.update({r["job_id"]: r for r in rows})
    l2 = [j for j in jobs if j["compressor"] == "L2"]
    sub = lambda js, c, ref: [{**j, "job_id": j["job_id"].replace(":L2:", f":{c}:"), "compressor": c, "match_key": j["job_id"].replace(":L2:", f":{ref}:")} for j in js]   # noqa: E731
    C.write_jsonl(st.p("E6", "compress", "R.jsonl"), random_control(sub(l2, "R", "L2"), comp))
    half = [j for j in l2 if j["rho"] == cfg["e6"]["gen_rate"]]
    b1 = {}
    for c, ref in RB.MATCHED.items():
        rows = RB.matched_random(sub(half, c, ref), comp, c in RB.WHOLE)
        C.write_jsonl(st.p("ROB_B", "compress", f"redial_{c}.jsonl"), rows)
        b1.update({r["job_id"]: r for r in rows})
    pr = e6.prompts(pairs, e6.load_comp(st), cfg)
    prb = [{"pid": f"B:{p['pos']}:{g}:{c}", "pos": p["pos"], "task": p["task"], "rendering": g, "condition": c, "prompt": "x"}
           for p in pairs if p["task"] == "math" for g in "SA" for c in RB.MATCHED]
    ans = ("1", "2", "3")
    for m in cfg["e6"]["models"]:
        answers(st.p("E6", "gen", m), pr, m, ans)
        answers(st.p("ROB_B", "gen", "redial", m), prb, m, ans)
    by = {p["pos"]: p for p in pairs}
    sc = {m: e6.scored(RB._rows(st, "E6", "gen", m), by, cfg) for m in cfg["e6"]["models"]}
    C.write_json(st.p("E6", "results", "e6.json"), {"retention": e6.retention(pairs, e6.load_comp(st), cfg), **e6.accuracy(pairs[:12], sc, cfg)})
    full = {m: e6.scored(RB._rows(st, "E6", "gen", m) + RB._rows(st, "ROB_B", "gen", "redial", m), by, cfg) for m in sc}
    part = R.c5_part(pairs[:12], full, 50, 86)
    rd = {f"{k}|{mx.split('|')[0]}|all|{mx.split('|')[1]}": v for k in ("phi", "gamma") for mx, v in part[k].items()}
    C.write_json(st.p("ROB_B", "results", "rob_b.json"), {"redial": rd})
    return pairs


def answers(folder, prompts, m, words):
    pick = lambda p: words[zlib.crc32(f"{p['pid']}{m}".encode()) % len(words)]   # noqa: E731
    rows = []
    for p in prompts:
        a = pick(p)
        out = a if a.startswith("raw ") else f"so <answer>{a}</answer>"
        rows.append({**{k: v for k, v in p.items() if k != "prompt"}, "output": out, "answer": a, "length_stop": False})
    C.write_jsonl(folder / "shard_000.jsonl", rows + [{"_meta": True, "prompts": len(rows), "seconds": 1.0}])


def small(t):
    from idea86.study import Study

    cfg = fake_study.make(t)
    cfg = C.Config({**cfg, "e6": {**cfg["e6"], "models": ["M1", "M2"]}, "generate": {**cfg["generate"], "main_models": ["M1", "M2"]},
                    "stats": {**cfg["stats"], "bootstrap_resamples": 50}})
    return cfg, Study(cfg)


def test_c5_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        cfg, st = small(t)
        pairs = redial(st, cfg)
        R.step_c5_prepare(st, cfg)
        stops(R.step_c5_prepare, st, cfg)
        pr = C.read_jsonl(st.p("ROB_C", "prompts_c5.jsonl"))
        assert len(pr) == len({p["pid"] for p in pr}) == 240 * 2 * 7
        one = {(p["rendering"], p["condition"]): p["prompt"] for p in pr if p["pos"] == 12}
        assert one[("S", "U")] == e6.prompt(pairs[12]["S"], cfg) and "Assumin' you outta do" in one[("A", "RSC")]
        for m in ("M1", "M2"):
            answers(st.p("ROB_C", "gen", "c5", m), pr, m, ("80 min", "1 hour 20 minutes", "90 min", "raw none", "80"))
        R.step_c5_analyze(st, cfg)
        r = C.read_json(st.p("ROB_C", "results", "c5.json"))
        assert [r["parts"][k]["pairs"] for k in ("integrated", "math_logic", "pooled")] == [240, 12, 252]
        i, o, p = (r["parts"][k]["phi"]["M1|SC-RSC"] for k in ("integrated", "math_logic", "pooled"))
        assert abs(p["estimate"] - (240 * i["estimate"] + 12 * o["estimate"]) / 252) < 1e-12
        acc = r["parts"]["integrated"]["levels"]["M1|S|U"]["accuracy"]["estimate"]
        rows = [x for x in RB._rows(st, "ROB_C", "gen", "c5", "M1") if (x["rendering"], x["condition"]) == ("S", "U")]
        assert abs(acc - np.mean([x["answer"] in ("80 min", "1 hour 20 minutes") for x in rows])) < 1e-12
        f = r["parts"]["integrated"]["format"]["M1|S|U"]
        assert abs(f["none"] - np.mean([x["answer"] == "raw none" for x in rows])) < 1e-12 and f["unread"] > 0
        up = lambda c: c.update(estimate=c["estimate"] + 0.001)   # noqa: E731
        spoil(st, ("E6", "results", "e6.json"), lambda d: up(d["flips"]["M1|all|L1"]), R.step_c5_analyze, st, cfg)
        spoil(st, ("ROB_B", "results", "rob_b.json"), lambda d: up(d["redial"]["gamma|M2|all|SC-RSC"]), R.step_c5_analyze, st, cfg)
        f = st.p("ROB_C", "gen", "c5", "M2", "shard_000.jsonl")
        C.write_jsonl(f, C.read_jsonl(f)[1:])
        stops(R.step_c5_analyze, st, cfg)
        pairs[20]["answer"] = "80 min"
        stops(R.integrated, pairs)
        stops(R.integrated, pairs[:-1])


# ---------------------------------------------------------------- C6

def test_c6_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        cfg, st = small(t)
        G.step_e3_prompts(st)
        items, rendered = st.items(), st.rendered()
        for m in ("M1", "M2"):
            T.fake_answers(st, "E3", None, m, C.read_jsonl(st.p("E3", "prompts.jsonl")))
        # E4: the saved SAE side
        jobs = G.e4_compress_jobs(items, rendered, cfg)
        ll = [record(j, {"compressed_prompt": fake_study.fake_compress(j["text"], "L1", 0.5)}, 0.0) for j in jobs]
        C.write_jsonl(st.p("E4", "compress", "jobs_LL.jsonl"), jobs)
        C.write_jsonl(st.p("E4", "compress", "LL", "shard_000.jsonl"), ll)
        G.step_e4_collect(st)
        e4p = C.read_jsonl(st.p("E4", "prompts.jsonl"))
        for m in ("M1", "M2"):
            T.fake_answers(st, "E4", None, m, e4p)
        ans = {m: G.answer_map(G.answers_of(st, "E4", m, e4p), "E4") for m in ("M1", "M2")}
        C.write_json(st.p("E4", "results", "e4.json"), G.e4_analysis(items, R.e4_ll(st), cfg, ans, R.RC.saved_answers(st, ["M1", "M2"], b1=False)))
        # the AAVE side
        R.step_c6_jobs(st, cfg)
        js = C.read_jsonl(st.p("ROB_C", "compress", "jobs_c6_LL.jsonl"))
        q0 = js[0]
        assert q0["text"] == G.passage_text(items, rendered, R.RC.qmap_of(items)[q0["pos"]], "A")
        assert q0["question_text"] == G.question_text(items, rendered, q0["pos"], "A") != items["questions"][q0["pos"]]["question"]
        new = [record(j, {"compressed_prompt": fake_study.fake_compress(j["text"], "L1", 0.5)}, 0.0) for j in js]
        f = st.p("ROB_C", "compress", "LL", "shard_000.jsonl")
        C.write_jsonl(f, new[:-1] + [{"job_id": new[-1]["job_id"], "error": "AssertionError: "}])
        stops(R.step_c6_collect, st, cfg)                       # a failed compression
        C.write_jsonl(f, new[:-1])
        stops(R.step_c6_collect, st, cfg)                       # a missing one
        C.write_jsonl(f, [{"job_id": new[-1]["job_id"], "error": "x"}] + new)     # failed first, then done on the retry
        R.step_c6_collect(st, cfg)
        pr = C.read_jsonl(st.p("ROB_C", "prompts_c6.jsonl"))
        assert {(p["rendering"], p["condition"]) for p in pr} == {("A", "LL"), ("S", "RLL"), ("A", "RLL")} and len(pr) == 3 * len(js)
        rll = {r["job_id"]: r for r in C.read_jsonl(st.p("ROB_C", "compress", "c6_RLL.jsonl"))}
        for r in new:
            assert len(sv.tokens(rll[R.ll_key(r["pos"], "A", "RLL")]["compressed"])) == len(sv.tokens(r["compressed"]))
        for m in ("M1", "M2"):
            T.fake_answers(st, "ROB_C", "c6", m, pr)
        R.step_c6_analyze(st, cfg)
        r = C.read_json(st.p("ROB_C", "results", "c6.json"))
        assert set(r["all_answers"]) == {f"{k}|{m}|{x}" for k in ("phi", "gamma") for m in ("M1", "M2") for x in ("LL", "RLL", "LL-RLL")}
        a = R.c6_answers(st, ["M1"], False)["M1"]
        assert a[(q0["pos"], "S", "LL")] == ans["M1"][(q0["pos"], "S", "LL")] and (q0["pos"], "A", "U") in a
        assert a[(q0["pos"], "A", "LL")] == next(x["answer"] for x in RB._rows(st, "ROB_C", "gen", "c6", "M1") if x["pid"] == f"ROBC6:{q0['pos']}:A:LL")
        spoil(st, ("E4", "results", "e4.json"), lambda d: d["arm_b_accuracy"]["phi|M2|LL"].update(estimate=9), R.step_c6_analyze, st, cfg)


# ---------------------------------------------------------------- held-out check

def test_heldout_articles_exclude_every_used_paragraph():
    paras = [{"pnum": i, "title": f"T{i // 6}", "context": f"c{i}", "questions": [{"qid": f"{i}_{k}", "question": "?", "answers": []} for k in range(1 + i % 4)]}
             for i in range(600)]
    r = R.heldout(paras, 49)
    s = pilot_sample(paras, n_paragraphs=40, n_smoke=10)
    used = {p["title"] for p in s["passages"] + s["smoke_passages"]}
    assert r["used_paragraphs"] == 50 and not used & set(r["heldout_titles"])
    assert set(r["heldout_titles"]) | used == {p["title"] for p in paras} and r["unused_paragraphs"] == 550
