"""Tests for scripts/exploratory/robustness_c.py (C1 to C4), on the synthetic study."""
import importlib.util
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import fake_study  # noqa: E402
from idea86 import config as C  # noqa: E402
from idea86 import gen as G  # noqa: E402
from idea86 import metrics as M  # noqa: E402
from idea86 import survival as sv  # noqa: E402
from idea86.compress import random_delete  # noqa: E402
from idea86.score import exact_match  # noqa: E402

spec = importlib.util.spec_from_file_location("robustness_c", ROOT / "scripts" / "exploratory" / "robustness_c.py")
RC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RC)
RA, RB = RC.RA, RC.RB


def stops(fn, *args):
    try:
        fn(*args)
    except SystemExit:
        return
    raise AssertionError("expected SystemExit")


def words(text, idx):
    t = sv.tokens(text)
    return [t[i].text for i in sorted(idx)]


# ---------------------------------------------------------------- C1

def test_flip_categories():
    g = ["the library", "city library"]
    f = lambda u, c: RC.flip_category(u, c, g, exact_match)   # noqa: E731
    assert f("library", "The library!") is None               # same after normalisation
    assert f("library", "park") == "right_to_wrong"
    assert f("park", "library") == "wrong_to_right"
    assert f("park", "home") == "wrong_to_other_wrong"
    assert f("library", "city library") == "right_reworded"


def test_v1b_moves_a_flip_between_categories_not_out_of_the_flips():
    em = RA.make_scorer(RA.make_norm(frozenset({"that", "one"}) - RA.KEEP_IN_V1B))[0]
    assert RC.flip_category("library", "that library", ["library"], exact_match) == "right_to_wrong"
    assert RC.flip_category("library", "that library", ["library"], em) == "right_reworded"


def test_split_adds_up_to_the_flip_difference_and_stops_otherwise():
    qs = [{"pos": i, "ppos": i // 2, "answers": ["library"]} for i in range(20)]
    qmap = {q["pos"]: q["ppos"] for q in qs}
    w = ["library", "the library", "park", "home"]
    a = {(i, g, c): w[zlib.crc32(f"{i}{g}{c}".encode()) % 4] for i in range(20) for g in "SA" for c in ("U", "L1", "R")}
    del a[(3, "A", "L1")]
    phi = {c: M.flip_items(qs, a, "A", c) for c in ("L1", "R")}
    rep = lambda m, c: sum(phi[c].values()) / len(phi[c])   # noqa: E731
    r = RC.c1_part(qs, {"M1": a}, ("L1", "R"), (("L1", "R"),), exact_match, rep, qmap, 20, 86)
    assert r["cells"]["M1|L1"]["right_to_wrong"]["S"]["n"] == 19 and r["cells"]["M1|R"]["right_to_wrong"]["S"]["n"] == 20
    assert r["minus_random"]["M1|L1-R"]["wrong_to_right"]["n"] == 19
    stops(RC.c1_part, qs, {"M1": a}, ("L1",), (), exact_match, lambda m, c: rep(m, c) + 0.01, qmap, 20, 86)


# ---------------------------------------------------------------- C4 projection

def test_delete_words_matches_random_delete():
    text = "She's at the (old) library, not home; see p. 12."
    n = len(sv.tokens(text))
    for k in range(n + 1):
        import numpy as np
        keep = set(np.random.default_rng(86 + 7 + 1_000_000).choice(n, size=k, replace=False).tolist())
        assert RC.delete_words(text, keep) == random_delete(text, k, 7, "A")


def test_projection_of_identical_texts_is_the_sae_choice():
    t = fake_study.SAE[0]
    kept = RC.kept_words(t, "She studying library today")
    assert words(t, kept) == ["She", "studying", "library", "today"]
    assert RC.project(t, t, kept)[0] == kept
    assert [x.text for x in sv.tokens(RC.delete_words(t, kept))] == words(t, kept)


def test_replaced_words_follow_their_sae_words_and_a_tie_keeps():
    sae, dia = "they were not ready now", "they wasn't ready now"      # were not -> wasn't
    p = lambda ks: words(dia, RC.project(sae, dia, ks)[0])   # noqa: E731
    assert p({0, 1, 2, 3}) == ["they", "wasn't", "ready"]
    assert p({0, 3}) == ["they", "ready"]
    assert p({0, 2, 3}) == ["they", "wasn't", "ready"]                  # one of two SAE words kept: a tie keeps
    assert RC.project(sae, dia, {0, 2, 3})[1] == {"equal": 3, "replace": 1, "insert": 0, "tie": 1}


def test_inserted_words_follow_the_sae_words_around_them():
    sae, dia = "he gone home today", "he done gone home today"          # insert done between he and gone
    p = lambda ks: words(dia, RC.project(sae, dia, ks)[0])   # noqa: E731
    assert p({0, 1}) == ["he", "done", "gone"]
    assert p({0}) == ["he", "done"]                                     # one neighbour kept: a tie keeps
    assert p({2, 3}) == ["home", "today"]
    assert words("so he gone", RC.project("he gone", "so he gone", {0})[0]) == ["so", "he"]   # at the start: one neighbour
    assert RC.project("he gone home", "he gone", {0, 2})[0] == {0}      # a deleted SAE word leaves nothing behind


def test_broken_sae_words_are_not_kept():
    assert words("the unbelievable library", RC.kept_words("the unbelievable library", "the un able library")) == ["the", "library"]


# ---------------------------------------------------------------- end to end on the synthetic study

WORDS = ["the library", "library", "park", "that library"]


def fake_answers(st, exp, which, m, prompts):
    rows = [{**{k: v for k, v in p.items() if k != "prompt"}, "model": m, "answer": WORDS[zlib.crc32(f"{p['pid']}{m}".encode()) % 4],
             "length_stop": zlib.crc32(p["pid"].encode()) % 50 == 0} for p in prompts]
    folder = st.p(exp, "gen", m) if which is None else st.p(exp, "gen", which, m)
    C.write_jsonl(folder / "shard_000.jsonl", rows + [{"_meta": True, "prompts": len(rows), "seconds": 10.0}])


def make_study(t):
    """E1 to E3, B1's SQuAD part and the cells of ROB_A that C1 and C2 check, with two answer models."""
    from idea86.compress import record
    from idea86.study import Study, load_compressed, pair_texts, step_analyze_e2, step_random_control, text_units

    cfg = fake_study.make(t)
    cfg = C.Config({**cfg, "generate": {**cfg["generate"], "main_models": ["M1", "M2"]}})
    st = Study(cfg)
    step_random_control(st)
    step_analyze_e2(st)
    la = C.read_jsonl(st.p("E1", "audit", "labels_e1_audit.jsonl"))
    C.write_jsonl(st.p("E1", "audit", "annotator_B", "labels_e1_audit_B.jsonl"),
                  [{**r, "CONTENT_PRESERVED": "NO" if i < 25 else r["CONTENT_PRESERVED"]} for i, r in enumerate(la)])
    items, rendered = st.items(), st.rendered()
    G.step_e3_prompts(st)
    e3p, sets = C.read_jsonl(st.p("E3", "prompts.jsonl")), C.read_json(st.p("E3", "sets.json"))
    for m in ("M1", "M2"):
        fake_answers(st, "E3", None, m, e3p)
    ans = {m: G.answer_map(G.answers_of(st, "E3", m, e3p), "E3") for m in ("M1", "M2")}
    ok = {"M1": True, "M2": True}
    C.write_json(st.p("E3", "results", "e3.json"), {"primary": G.e3_analysis(items, ans, sets["primary"], cfg, ok),
                                                   "all_questions": G.e3_analysis(items, ans, list(range(len(items["questions"]))), cfg, ok)})
    # B1: own-length random deletion at 0.5
    e2 = load_compressed(st)
    units = [u for u in text_units(items, rendered, cfg) if u["corpus"] == "squad"]
    texts = []
    for cond, ref in RB.MATCHED.items():
        jobs = [{**u, "job_id": f"squad:{u['pos']}:{u['rendering']}:{cond}:0.5", "compressor": cond, "rho": 0.5,
                 "match_key": f"squad:{u['pos']}:{u['rendering']}:{ref}:0.5"} for u in units]
        rows = {r["job_id"]: r["compressed"] for r in RB.matched_random(jobs, e2, cond in RB.WHOLE)}
        texts += [(g, cond, lambda p, g=g, cond=cond, rows=rows: rows.get(f"squad:{p}:{g}:{cond}:0.5")) for g in "SA"]
    pb = RC.prompt_rows("ROBB1SQ", items, rendered, sets["primary"], texts)
    C.write_jsonl(st.p("ROB_B", "prompts_squad.jsonl"), pb)
    for m in ("M1", "M2"):
        fake_answers(st, "ROB_B", "squad", m, pb)
    qs, qmap = [items["questions"][i] for i in sets["primary"]], RC.qmap_of(items)
    full, cells = RC.saved_answers(st, ["M1", "M2"]), {}
    for m, a in full.items():
        for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
            it = {c: fn(qs, a, "A", c) for c in RB.CONDS[1:]}
            cells.update({f"{name}|{m}|{c}": RB.cell(v, qmap, 50, 86) for c, v in it.items()})
            cells.update({f"{name}|{m}|{c}-{r}": RC.diff_cell(it[c], it[r], qmap, 50, 86) for c, r in RB.PAIRS_CMP})
    C.write_json(st.p("ROB_B", "results", "rob_b.json"), {"squad": {"all_answers": cells}})
    subs, info = RA.determiner_substitutes(list(pair_texts(items, rendered, "squad")), rendered, RA.MIN_SUB_OPS)
    a3 = RA.a3(st, items, rendered, e2, full, qs, qmap, 50, 86)
    C.write_json(st.p("ROB_A", "results", "rob_a.json"), {"a1": {"substitutes": info}, "a3": a3})
    return cfg, st


def spoil(st, parts, change, fn, *args):
    good, bad = C.read_json(st.p(*parts)), C.read_json(st.p(*parts))
    change(bad)
    C.write_json(st.p(*parts), bad)
    stops(fn, *args)
    C.write_json(st.p(*parts), good)


def test_c1_to_c4_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        cfg, st = make_study(t)
        before = {p: p.read_bytes() for p in st.root.rglob("*") if p.is_file()}
        every, both = RC.content_yes_both(st)
        assert len(every) == 150 and len(both) == sum(1 for i in range(25, 150) if i % 10)
        saved = RC.BOTH_YES
        stops(RC.step_cpu, st, cfg)                            # 112 pairs here, not 123: C2 must stop
        RC.BOTH_YES = len(both)
        try:
            RC.step_cpu(st, cfg)
            # every check stops the run
            up = lambda c: c.update(estimate=c["estimate"] + 0.001)   # noqa: E731
            spoil(st, ("E3", "results", "e3.json"), lambda d: up(d["all_questions"]["cells"]["phi|M1|SC"]), RC.step_cpu, st, cfg)
            spoil(st, ("E3", "results", "e3.json"), lambda d: up(d["all_questions"]["cells"]["gamma|M2|L1"]), RC.step_cpu, st, cfg)
            spoil(st, ("ROB_B", "results", "rob_b.json"), lambda d: up(d["squad"]["all_answers"]["phi|M1|RSC"]), RC.step_cpu, st, cfg)
            spoil(st, ("ROB_A", "results", "rob_a.json"), lambda d: up(d["a3"]["cells"]["all_audited"]["delta_s"]["L2"]), RC.step_cpu, st, cfg)
            spoil(st, ("ROB_A", "results", "rob_a.json"), lambda d: d["a1"]["substitutes"]["substitutes"].append("zzz"), RC.step_cpu, st, cfg)
        finally:
            RC.BOTH_YES = saved
        r = C.read_json(st.p("ROB_C", "results", "c1_c2.json"))
        assert set(r["c1"]["EM"]["primary"]["minus_random"]) == {f"{m}|{c}-{x}" for m in ("M1", "M2") for c, x in RB.F1_CMP}
        assert r["c2"]["both_content_preserved"]["pairs"] == len(both) and r["c2"]["all_audited"]["pairs"] == 150
        rep = st.p("ROB_C", "report", "ROB_C1_C2_report.md").read_text(encoding="utf-8")
        assert "right_to_wrong" in rep and "both content preserved" in rep
        # C3
        RC.step_prepare_c3(st, cfg)
        stops(RC.step_prepare_c3, st, cfg)                     # runs once
        info = C.read_json(st.p("ROB_C", "results", "prepare_c3.json"))
        assert all(v["mismatched"] == 0 for v in info["keep_checks"].values()) and set(info["keep_checks"]) == {f"{c}|{x}" for c in ("RL1", "RSC", "R") for x in RC.RATES}
        for rho in RC.RATES:
            pr = C.read_jsonl(st.p("ROB_C", f"prompts_c3_{rho}.jsonl"))
            assert {p["condition"] for p in pr} == set(RC.C3_C) and len({p["pid"] for p in pr}) == len(pr) == info["prompts_per_model"][str(rho)]
            for m in ("M1", "M2"):
                fake_answers(st, "ROB_C", f"c3_{rho}", m, pr)
        RC.step_analyze_c3(st, cfg)
        c3 = C.read_json(st.p("ROB_C", "results", "c3.json"))
        assert set(c3["rates"]) == {"0.75", "0.33"} and c3["rates"]["0.33"]["all_answers"]["phi|M2|SC-RSC"]["n"] > 0
        spoil(st, ("ROB_B", "results", "rob_b.json"), lambda d: up(d["squad"]["all_answers"]["gamma|M2|L2-R"]), RC.step_analyze_c3, st, cfg)
        # C4
        RC.step_prepare_c4(st, cfg, "SC")
        stops(RC.step_prepare_c4, st, cfg, "SC")
        pr = C.read_jsonl(st.p("ROB_C", "prompts_c4_SC.jsonl"))
        assert {(p["rendering"], p["condition"]) for p in pr} == {("A", "P-SC"), ("A", "RP-SC"), ("A", "W-SC"), ("S", "W-SC")}
        q = next(p for p in pr if p["rendering"] == "A")
        assert "she be" in q["prompt"].split("Question: ")[1]   # the AAVE question
        for x in C.read_jsonl(st.p("ROB_C", "compress", "c4_SC.jsonl")):
            assert len(sv.tokens(x["P"])) == len(sv.tokens(x["RP"]))
        for m in ("M1", "M2"):
            fake_answers(st, "ROB_C", "c4_SC", m, pr)
        RC.step_analyze_c4(st, cfg, "SC")
        c4 = C.read_json(st.p("ROB_C", "results", "c4_SC.json"))
        assert set(c4["differences"]) == {f"{n}|{m}|{x}-{y}" for n in ("phi", "gamma") for m in ("M1", "M2") for x, y in RC.C4_DIFFS}
        assert c4["primary"] == "projected_rebuilt-rebuilt" and set(C.read_json(st.p("ROB_C", "results", "prepare_c4_SC.json"))["words_kept"]) >= {"projected AAVE", "rebuilt AAVE"}
        # the primary comparison is the AAVE side alone: P against W, with the same SAE side
        ans = RC.saved_answers(st, ["M1"])["M1"]
        ans.update(RC.new_answers(st, "ROB_C", "c4_SC", "M1"))
        qs = [st.items()["questions"][i] for i in C.read_json(st.p("E3", "sets.json"))["primary"]]
        d = [float(RC.is_flip(ans[(x["pos"], "A", "P-SC")], ans[(x["pos"], "A", "U")])) - float(RC.is_flip(ans[(x["pos"], "A", "W-SC")], ans[(x["pos"], "A", "U")]))
             for x in qs if (x["pos"], "A", "P-SC") in ans]
        assert abs(sum(d) / len(d) - c4["differences"]["phi|M1|projected_rebuilt-rebuilt"]["estimate"]) < 1e-12
        spoil(st, ("E3", "results", "e3.json"), lambda d: up(d["primary"]["cells"]["phi|M1|SC"]), RC.step_analyze_c4, st, cfg, "SC")
        f = st.p("ROB_C", "gen", "c4_SC", "M2", "shard_000.jsonl")
        C.write_jsonl(f, C.read_jsonl(f)[1:])                    # one answer missing
        stops(RC.step_analyze_c4, st, cfg, "SC")
        RC.step_speed(st, cfg)
        # nothing outside runs/ROB_C was changed
        assert all(p.read_bytes() == b for p, b in before.items())
        assert all("ROB_C" in p.parts for p in st.root.rglob("*") if p.is_file() and p not in before)


def test_sets_and_shards():
    assert RC.SETS == ("c3_0.75", "c3_0.33", "c4_SC", "c4_L2")
    assert all(set(RC.SHARDS[s[:2]]) == {"M1", "M2", "M3", "M4"} for s in RC.SETS)
    assert set(RC.c4_variants("L2")) == {v for d in RC.C4_DIFFS for v in d}
    a = {(0, "S", "U"): "u", (0, "A", "U"): "v", (0, "S", "SC"): "s", (0, "A", "SC"): "n", (0, "A", "P-SC"): "p"}
    assert RC.variant_map(a, "SC", "P-SC") == {(0, "S", "U"): "u", (0, "A", "U"): "v", (0, "S", "X"): "s", (0, "A", "X"): "p"}
