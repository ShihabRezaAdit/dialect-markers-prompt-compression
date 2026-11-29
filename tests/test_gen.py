"""Second pre-commitment: setup-check items and result, E3/E4/X4/X6 prompts and analyses, E5b, the X4
protection helpers and smoke report, and the generation pre-commitment. Synthetic data only."""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402

import fake_study  # noqa: E402
from idea86 import protect as CP  # noqa: E402
from idea86 import config as C  # noqa: E402
from idea86 import gen as G  # noqa: E402
from idea86 import study as E  # noqa: E402
from idea86.data import pilot_sample  # noqa: E402
from idea86.score import answer_survives  # noqa: E402


def _train(n=500):
    rng = np.random.default_rng(5)
    return [{"pnum": i, "title": "t", "context": f"Para {i} text.",
             "questions": [{"qid": f"t{i}_{j}", "question": f"q{j}?", "answers": ["text"]} for j in range(2 + int(rng.integers(0, 4)))]}
            for i in range(n)]


def test_setup_items_are_non_study_and_continue_the_pilot_draw():
    paras = _train()
    items = G.setup_items(paras, 310, 409, 2)
    assert len(items) == 200 and sum(i["condition"] == "U" for i in items) == 100
    ps = pilot_sample(paras)
    pilot_q = {q["qid"] for q in ps["questions"]} | {q["qid"] for q in ps["smoke_questions"]}
    pilot_p = {p["pnum"] for p in ps["passages"]} | {p["pnum"] for p in ps["smoke_passages"]}
    assert not pilot_q & {i["qid"] for i in items}
    assert not pilot_p & {i["pnum"] for i in items}
    # same generator: positions 0-309 of this draw are exactly the pilot and smoke paragraphs
    rng = np.random.default_rng(86)
    elig = [p for p in paras if len(p["questions"]) >= 2]
    order = rng.permutation(len(elig))
    assert [elig[i]["pnum"] for i in order[:300]] == [p["pnum"] for p in ps["passages"]]
    assert [elig[i]["pnum"] for i in order[310:410]] == sorted({i["pnum"] for i in items}, key=[elig[k]["pnum"] for k in order[310:410]].index)


def test_setup_result_rule_and_fallback():
    cfg = C.load(HERE.parent / "configs" / "main.yaml")
    r1 = [{"pid": f"p{i}", "condition": "U" if i < 100 else "L1", "answer": "a"} for i in range(200)]
    r2 = [dict(r) for r in r1]
    for i in range(3):
        r2[150 + i]["answer"] = "b"
    res = G.setup_result(r1, r2, cfg)
    assert res["identical"] == 197 and res["passed"] and res["flips_usable"]
    for i in range(10):
        r2[i]["answer"] = "b"          # 10 of 100 uncompressed differ: noise floor 0.10 > 0.05
    res = G.setup_result(r1, r2, cfg)
    assert not res["passed"] and abs(res["noise_floor_uncompressed"] - 0.10) < 1e-9 and not res["flips_usable"]


def test_protection_helpers():
    t = "She always be studying at the library, and he ain't there."
    spans = CP.protect_spans(t, [2, 9])
    assert [t[a:b] for a, b in spans] == ["be", "ain't"]
    r = CP.other_rate(t, [2, 9], 0.5)
    assert abs(r * (11 - 2) + 2 - 0.5 * 11) < 1e-9
    s = CP.structured_text(t, spans, r)
    import re
    pat = r"<llmlingua\s*(?:,\s*rate\s*=\s*([\d\.]+))?\s*(?:,\s*compress\s*=\s*(True|False))?\s*(?:,\s*rate\s*=\s*([\d\.]+))?\s*(?:,\s*compress\s*=\s*(True|False))?\s*>([^<]+)</llmlingua>"
    m = re.findall(pat, s)       # the package's own segment pattern (llmlingua 0.2.2)
    assert "".join(x[4] for x in m) == t and [x[4] for x in m if x[1] == "False"] == ["be", "ain't"]
    assert all(float(x[0]) > 0 for x in m if x[0])
    st = {"text": t, "spans": spans, "cursor": 0, "misaligned": 0, "forced": 0}
    words = ["▁She", "▁always", "▁be", "▁studying", "▁at", "▁the", "▁library", ",",
             "▁and", "▁he", "▁ain't", "▁there", "."]
    probs = [[0.2] for _ in words]
    CP.force_words(words, probs, st)
    assert [w for w, p in zip(words, probs) if p[0] == 1.0] == ["▁be", "▁ain't"] and st["misaligned"] == 0
    assert CP.unit_spans("ab cd", ["ab", " �", " cd"]) == [(0, 2), None, (3, 5)]


def _fake_answer(prompt: str, golds: list[str]) -> str:
    passage = prompt.split("Passage: ", 1)[1].split("\n\nQuestion:", 1)[0]
    return golds[0] if answer_survives(golds, passage) else "unknown"


def _answers(prompts, items, tweak=None):
    out = {}
    for p in prompts:
        golds = items["questions"][p["qpos"]]["answers"]
        a = _fake_answer(p["prompt"], golds)
        if tweak:
            a = tweak(p, a)
        out[p["pid"]] = a
    return out


def test_e3_e4_x4_x6_pipeline_on_fake_study():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        fake_study.run_all(cfg)          # adds R
        st = E.Study(cfg)
        items, rendered = st.items(), st.rendered()
        e2 = E.load_compressed(st)
        prompts = G.e3_prompts(items, rendered, e2)
        assert len({p["pid"] for p in prompts}) == len(prompts)
        q_ok = sum(1 for q in items["questions"] if G.question_text(items, rendered, q["pos"], "A") is not None
                   and G.passage_text(items, rendered, q["ppos"], "A") is not None)
        assert sum(p["rendering"] == "A" for p in prompts) == 5 * q_ok
        prim = G.primary_set(items, rendered)
        assert prim and all(G.passage_text(items, rendered, items["questions"][i]["ppos"], "A") for i in prim)
        ans = {m: G.answer_map(_answers(prompts, items, (lambda p, a: "x" if (m == "M2" and p["condition"] == "L2" and p["rendering"] == "A") else a)), "E3")
               for m in ("M1", "M2", "M3", "M4")}
        res = G.e3_analysis(items, ans, prim, cfg, {"M1": True, "M2": True, "M3": True, "M4": False})
        assert res["family_size"] == 12 + 9            # flips of M4 excluded by the fallback
        assert res["excluded_flip_models"] == ["M4"] and "H3" in res and "H4" in res
        assert res["cells"]["gamma|M2|L2"]["estimate"] >= 0
        b = G.e5b_analysis(items, rendered, e2, ans, prim, cfg)
        assert set(b) == {"L1", "L2", "SC"}
        # E4
        jobs = G.e4_compress_jobs(items, rendered, cfg)
        assert len({j["job_id"] for j in jobs}) == len(jobs)
        comp_b = {j["job_id"]: {"compressed": j["text"]} for j in jobs}
        comp_b.update({j["job_id"].replace(":LL:", ":R:"): {"compressed": j["text"][: len(j["text"]) // 2]} for j in jobs})
        e4p = G.e4_prompts(items, rendered, comp_b)
        assert not any(p["rendering"] == "S" and p["condition"] == "U" for p in e4p)
        e4a = {m: G.answer_map(_answers(e4p, items), "E4") for m in ("M1", "M2")}
        r4 = G.e4_analysis(items, comp_b, cfg, e4a, {m: ans[m] for m in ("M1", "M2")})
        assert abs(r4["LL"]["delta_a"]) < 1e-12 and "H2" in r4 and "gamma|M1|LL" in r4["arm_b_accuracy"]
        # X4
        xj = G.x4_jobs(items, rendered, cfg)
        assert {j["source"] for j in xj} >= {"rule"} and all(j["protect"] for j in xj)
        x4 = {j["job_id"]: {"compressed": j["text"], "source": j["source"], "compressor": j["compressor"],
                            "corpus": j["corpus"], "achieved_keep_rate": 1.0} for j in xj}
        xp = G.x4_prompts(items, rendered, e2, x4, cfg)
        x4a = {m: G.x4_answer_map(_answers(xp, items)) for m in ("M1",)}
        r = G.x4_analysis(items, rendered, e2, x4, {"M1": ans["M1"]}, x4a, prim, cfg)
        cell = r["retention"]["rule|squad|L1"]
        assert cell["n"] > 0 and "delta_s_protected" in cell
        assert "gamma|rule|M1|L1" in r["accuracy"]
        # X6
        x6q = G.x6_questions(prim, 50)
        assert len(x6q) == min(50, len(prim)) and x6q == G.x6_questions(prim, 50)
        r6 = G.x6_analysis(items, {"M1": ans["M1"], "M1F": ans["M3"], "M5F": ans["M2"]}, x6q, cfg)
        assert "gamma|L2" in r6["scale"] and "gamma|L2" in r6["precision"]


def test_smoke_report_rules():
    t = "she be working at the library today"
    jobs = [{"job_id": f"squad:1:A:{c}:0.5:smoke", "compressor": c, "pos": 1, "text": t, "protect": [1]} for c in ("L1", "L2", "SC")]
    rows = [{"job_id": j["job_id"], "compressed": "be library today", "achieved_keep_rate": 3 / 7} for j in jobs]
    e2 = {f"squad:1:A:{c}:0.5": {"achieved_keep_rate": 0.45} for c in ("L1", "L2", "SC")}
    assert G.smoke_report(jobs, rows, e2)["passed"]
    rows[0] = {**rows[0], "compressed": "working library today"}
    assert not G.smoke_report(jobs, rows, e2)["L1"]["passed"]


def test_ols_cluster_recovers_slope():
    rng = np.random.default_rng(1)
    x = rng.random(400)
    cl = np.repeat(np.arange(100), 4)
    y = 2 - 3 * x + rng.normal(0, 0.1, 400)
    beta, se = G.ols_cluster(y, np.column_stack([np.ones(400), x]), cl)
    assert abs(beta[1] + 3) < 0.1 and se[1] > 0


def test_generation_precommitment():
    from idea86 import prereg as P

    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        cfg = C.Config({**cfg, "plan_sources": {k: "0" * 64 for k in cfg["plan_sources"]}})
        st = E.Study(cfg)
        fake_study.freeze(cfg)
        try:
            P.write_gen(cfg)
        except P.PreregError as e:
            assert "missing" in str(e)
        else:
            raise AssertionError("generation pre-commitment written without its inputs")
        C.write_json(cfg.path("data_dir", "revisions_gen.json"),
                     {"models": {m: {**v, "path": "/x", "gb": 1} for m, v in cfg["generate"]["models"].items()}})
        C.write_json(st.p("SETUP", "items.json"), {"items": [], "checksum": "c"})
        C.write_json(st.p("SETUP", "results", "setup_check.json"),
                     {m: {"prompts": 200, "identical": 200, "passed": True, "noise_floor_uncompressed": 0.0, "flips_usable": True}
                      for m in cfg["setup_check"]["models"]})
        C.write_json(st.p("X4SMOKE", "results", "smoke.json"), {"passed": False, "L1": {}, "L2": {}, "SC": {}})
        fake_study.run_all(cfg)
        G.step_e3_prompts(st)
        C.write_json(P.unit_tests_file(cfg), {"passed": True, "code_hash": C.code_hash()})
        try:
            P.write_gen(cfg)
        except P.PreregError as e:
            assert "smoke" in str(e)
        else:
            raise AssertionError("written although the X4 smoke check failed")
        C.write_json(st.p("X4SMOKE", "results", "smoke.json"), {"passed": True, "L1": {}, "L2": {}, "SC": {}})
        P.write_gen(cfg)
        P.verify_gen(cfg)
        fc = P._gen_state(cfg)["frozen_check"]
        assert fc["prereg_main_code_hash"] == C.code_hash() and all(m["status"] == "identical" for m in fc["modules"].values())
        assert "cli.py" not in fc["modules"] and "compress.py" in fc["modules"]
        C.write_json(st.p("SETUP", "results", "setup_check.json"),
                     {m: {"prompts": 200, "identical": 190, "passed": False, "noise_floor_uncompressed": 0.1, "flips_usable": False}
                      for m in cfg["setup_check"]["models"]})
        try:
            P.verify_gen(cfg)
        except P.PreregError as e:
            assert "setup_check" in str(e)
        else:
            raise AssertionError("a changed setup-check result passed verification")
