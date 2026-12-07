"""Tests for the robustness scripts (scripts/exploratory/robustness_a.py and robustness_b.py)."""
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import fake_study  # noqa: E402
from idea86 import config as C  # noqa: E402
from idea86 import survival as sv  # noqa: E402
from idea86.compress import random_control  # noqa: E402
from idea86.score import f1_score, normalize_answer  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "exploratory" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RA = _load("robustness_a")
RB = _load("robustness_b")


def test_original_norm_equals_squad_normalisation():
    norm = RA.make_norm(frozenset())
    for s in ["The Broncos!", "a  cat, an apple", "That city", "U.S. Army"]:
        assert norm(s) == normalize_answer(s)
    _, f1 = RA.make_scorer(norm)
    assert abs(f1("the Denver Broncos", ["Broncos"]) - f1_score("the Denver Broncos", ["Broncos"])) < 1e-12


def test_v1_drops_substitutes_on_both_sides():
    norm = RA.make_norm(frozenset({"that"}))
    em, f1 = RA.make_scorer(norm)
    assert norm("That Broncos") == "broncos"
    assert em("that Broncos", ["the Broncos"]) == 1.0
    assert em("Broncos", ["Broncos"]) == 1.0
    assert f1("that city hall", ["the city hall"]) == 1.0


def test_aligned_gold_maps_replaced_article():
    sae = "In 2015 the Broncos won the game easily."
    dia = "In 2015 that Broncos win that game easily."
    out = RA.aligned_golds(sae, dia, ["the Broncos"])
    assert out == ["that Broncos"]
    assert RA.aligned_golds(sae, dia, ["2015"]) == []          # same after normalisation: not added
    assert RA.aligned_golds(sae, dia, ["Cowboys"]) == []        # not in the passage


def test_determiner_substitutes_counts_logged_ops_only():
    sae = "the man saw the dog"
    dia = "that man saw that dog"
    rendered = {"passage:0:A": {"rules": [{"start": 0, "end_incl": 2, "type": "demo", "value": ""},
                                          {"start": 12, "end_incl": 14, "type": "demo", "value": ""}]},
                "passage:1:A": {"rules": []}}
    subs, info = RA.determiner_substitutes([(0, sae, dia), (1, sae, dia)], rendered, min_ops=2)
    assert subs == frozenset({"that"})
    assert info["ops_by_word"] == {"that": 2}                 # passage 1 has no rule log: unlogged, not counted
    subs3, _ = RA.determiner_substitutes([(0, sae, dia)], rendered, min_ops=3)
    assert subs3 == frozenset()


def test_gap_items_with_matches_metrics_gap_items():
    from idea86 import metrics as M
    qs = [{"pos": i, "ppos": i // 2, "answers": ["the library", "library"]} for i in range(6)]
    rng = np.random.default_rng(0)
    words = ["the library", "library", "a park", "that library", "home"]
    ans = {(q["pos"], g, c): words[rng.integers(len(words))] for q in qs for g in "SA" for c in ("U", "L1")}
    _, f1 = RA.make_scorer(RA.make_norm(frozenset()))
    assert RA.gap_items_with(qs, ans, "L1", f1, lambda q: q["answers"]) == M.gap_items(qs, ans, "A", "L1")


def test_ratio_diff_cell():
    r = RA.ratio_diff_cell([1, 0, 1], [2, 2, 2], [0, 0, 1], [2, 2, 2], 50, 86)
    assert abs(r["estimate"] - (2 / 6 - 1 / 6)) < 1e-12
    assert r["n_a"] == 6 and r["n_b"] == 6


def test_per_feature_without_dominant_and_by_feature():
    sae = "the man saw the dog and he is happy"
    dia = "that man saw that dog and he be happy"
    rules = [{"start": 0, "end_incl": 2, "type": RA.DOMINANT}, {"start": 12, "end_incl": 14, "type": RA.DOMINANT},
             {"start": 27, "end_incl": 28, "type": "habitual_be"}]
    comp = {("S", "L1"): "the man saw dog he is happy", ("D", "L1"): "man saw that dog he be happy"}
    groups = [(0, sae, dia), (1, sae, dia)]
    out = RA.per_feature(groups, lambda p: rules, lambda p, side, c: comp.get((side, c)), 50, 86)
    assert out["top_features"][0] == RA.DOMINANT
    cl = out["cells"]["L1"]
    # ops: the->that (S kept, D dropped: -1), the->that (S dropped, D kept: +1), is->be (both kept: 0)
    assert abs(cl["all_ops"]["estimate"] - 0.0) < 1e-12
    assert abs(cl["without_dominant"]["estimate"] - 0.0) < 1e-12
    assert abs(cl["by_feature"][RA.DOMINANT]["estimate"] - 0.0) < 1e-12
    assert "R" in out["cells"] and out["cells"]["R"]["all_ops"]["n"] == 0


def test_a3_subsets_and_label_check():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        from idea86.study import Study
        st = Study(cfg)
        la = C.read_jsonl(st.p("E1", "audit", "labels_e1_audit.jsonl"))
        lb = [{**r, "FLUENCY": "SEVERE" if i < 10 else ("MINOR" if i < 100 else "NONE")} for i, r in enumerate(la)]
        C.write_jsonl(st.p("E1", "audit", "annotator_B", "labels_e1_audit_B.jsonl"), lb)
        from idea86.study import load_compressed, step_random_control
        step_random_control(st)
        items, rendered = st.items(), st.rendered()
        qs = items["questions"]
        qmap = {q["pos"]: q["ppos"] for q in qs}
        e3a = {"M1": {(q["pos"], g, c): ("the library" if (q["pos"] + len(g) + len(c)) % 3 else "park")
                      for q in qs for g in "SA" for c in ("U",) + RA.COMP}}
        res = RA.a3(st, items, rendered, load_compressed(st), e3a, qs, qmap, 50, 86)
        assert res["pairs"] == {"all_audited": 150, "neither_severe": 140, "both_none": 50}
        assert "delta_s" in res["cells"]["neither_severe"]
        bad = [{**r, "FLUENCY": "OK"} if i == 0 else r for i, r in enumerate(lb)]
        C.write_jsonl(st.p("E1", "audit", "annotator_B", "labels_e1_audit_B.jsonl"), bad)
        try:
            RA.a3(st, items, rendered, load_compressed(st), e3a, qs, qmap, 50, 86)
            raise AssertionError("an unknown FLUENCY label must stop the analysis")
        except SystemExit:
            pass


def test_matched_random_keeps_reference_word_count():
    text = "She is always studying at the library and he is not there today."
    ref = {"squad:0:S:L1:0.5": {"compressed": "She studying library not today."}}
    jobs = [{"job_id": "squad:0:S:RL1:0.5", "match_key": "squad:0:S:L1:0.5", "text": text, "k_text": 0,
             "rendering": "S", "corpus": "squad", "pos": 0, "compressor": "RL1", "rho": 0.5}]
    rows = random_control(jobs, ref)
    assert len(sv.tokens(rows[0]["compressed"])) == 5
    chk = RB.keep_check(rows, ref)
    assert chk == {"texts": 1, "without_reference": 0, "mismatched": 0, "max_abs_word_difference": 0}


# ---------------------------------------------------------------- A1 empty-string rule and v1b, A4 sensitivity

def test_v1_keeps_original_normalisation_when_removal_empties_a_string():
    v1 = RA.make_norm(frozenset({"that", "one"}))
    em, f1 = RA.make_scorer(v1)
    assert v1("One") == "one" and v1("that one") == "that one"     # nothing would be left: kept as they are
    assert v1("the") == ""                                         # already empty in the original normalisation
    assert em("one", ["One"]) == 1.0 and f1("one", ["One"]) == 1.0
    assert em("that", ["one"]) == 0.0                              # two emptied strings no longer match each other
    assert v1("one million") == "million"                          # v1 still removes it when something is left


def test_v1b_never_removes_one():
    v1b = RA.make_norm(frozenset({"that", "one"}) - RA.KEEP_IN_V1B)
    assert v1b("one million") == "one million"
    assert v1b("that city") == "city"


def test_emptied_counts_strings_and_questions():
    qs = [{"pos": 0, "answers": ["one", "One", "the one"]}, {"pos": 1, "answers": ["park"]}, {"pos": 2, "answers": ["city"]}]
    ans = {"E3": {"M1": {(0, "S", "U"): "one", (1, "S", "U"): "that", (2, "S", "U"): "the", (9, "S", "U"): "one"}}}
    c = RA.emptied_counts(qs, ans, frozenset({"that", "one"}))
    assert c["gold_strings"] == 3 and c["questions_with_affected_gold"] == 1
    assert c["answers"] == {"E3": {"affected": 2, "answers": 3}}   # question 9 is outside the set; "the" was empty already
    assert c["questions_affected"] == 2
    b = RA.emptied_counts(qs, ans, frozenset({"that"}))
    assert b["gold_strings"] == 0 and b["questions_affected"] == 1


def test_a4_correctness_rule_can_be_changed():
    qs = [{"pos": i, "ppos": i, "answers": ["the library"]} for i in range(4)]
    qmap = {i: i for i in range(4)}
    a = {(i, g, c): ("that library" if g == "A" else "library") for i in range(4) for g in "SA" for c in ("U",) + RA.COMP}
    base = RA.a4({"M1": a}, qs, qmap, 20, 86)["M1|L1"]["paired"]
    sens = RA.a4({"M1": a}, qs, qmap, 20, 86, RA.make_scorer(RA.make_norm(frozenset({"that"})))[0])["M1|L1"]["paired"]
    assert base["only_sae_correct"]["n"] == 4 and base["both_correct"]["n"] == 0
    assert sens["both_correct"]["n"] == 4 and sens["only_sae_correct"]["n"] == 0


# ---------------------------------------------------------------- A5 split, A6 broken words

def test_a5_summary_splits_by_length():
    v = lambda k: {"keep_rate": k, "answer_survives": True}   # noqa: E731
    rows = [{"llama_tokens": 199, "variants": {"ours": v(0.4)}}, {"llama_tokens": 200, "variants": {"ours": v(0.6)}},
            {"llama_tokens": 300, "variants": {"ours": {"error": "x"}}}]
    s = RA.a5_summary(rows, ["ours"])["ours"]
    assert s["lt_200"]["passages"] == 1 and abs(s["lt_200"]["keep_rate"] - 0.4) < 1e-12
    assert s["ge_200"]["passages"] == 1 and s["ge_200"]["errors"] == 1 and abs(s["ge_200"]["keep_rate"] - 0.6) < 1e-12
    assert s["all"]["passages"] == 2 and s["all"]["jaccard_with_ours"] is None


def test_a6_one_split_word_and_one_glued_word():
    text = "the unbelievable library closed early"
    b = RA.broken_words(text, "the un able library closedearly")   # split: un, able; glued: closedearly
    assert abs(b["output_words"] - 5 / 5) < 1e-12                  # as many output tokens as original words ...
    assert abs(b["whole_words_kept"] - 2 / 5) < 1e-12              # ... but only "the" and "library" are whole
    assert abs(b["output_unmatched"] - 3 / 5) < 1e-12
    r = RA.broken_words(text, "the library early")                 # whole-word deletion, as R
    assert abs(r["whole_words_kept"] - r["output_words"]) < 1e-12 and r["output_unmatched"] == 0
    assert RA.broken_words(text, "")["output_unmatched"] is None
    assert RA.broken_words("!!", "!!") is None


# ---------------------------------------------------------------- RL1W

def test_rl1w_matches_whole_words_with_the_same_seed_rule():
    from idea86.compress import random_delete
    text = "She is always studying at the library and he is not there today."
    cp = "She stud ying library notthere today."               # 6 output words, 3 whole: She, library, today
    ref = {"squad:7:A:L1:0.5": {"compressed": cp}, "squad:8:A:L1:0.5": {"compressed": None}}
    job = lambda p: {"job_id": f"squad:{p}:A:RL1W:0.5", "match_key": f"squad:{p}:A:L1:0.5", "text": text, "k_text": p,   # noqa: E731
                     "rendering": "A", "corpus": "squad", "pos": p, "compressor": "RL1W", "rho": 0.5}
    assert RB.whole_words(text, cp) == 3
    rows = RB.matched_random([job(7), job(8)], ref, whole=True)
    assert rows[0]["k_match"] == 3 and len(sv.tokens(rows[0]["compressed"])) == 3
    assert rows[0]["compressed"] == random_delete(text, 3, 7, "A")
    assert rows[1]["compressed"] is None and rows[1]["excluded"] == "reference_missing"
    assert RB.keep_check(rows, ref) == {"texts": 1, "without_reference": 1, "mismatched": 0, "max_abs_word_difference": 0}
    rl1 = RB.matched_random([job(7)], ref, whole=False)
    assert len(sv.tokens(rl1[0]["compressed"])) == 6            # RL1 is unchanged: the output word tokens
    assert RB.MATCHED["RL1W"] == "L1" and ("L1", "RL1W") in RB.PAIRS_CMP


def test_squad_levels_use_the_common_question_set():
    qs = [{"pos": i, "ppos": i, "answers": ["library"]} for i in range(3)]
    a = {(i, g, c): ("library" if c != "L1" else "park") for i in range(3) for g in "SA" for c in RB.CONDS}
    del a[(2, "A", "RL1W")]
    common = RB.common_questions(qs, {"M1": a})
    assert [q["pos"] for q in common] == [0, 1]
    lv = RB.squad_levels(common, {"M1": a}, lambda p, g, c: "the library" if c != "L1" else "lib rary", {0: 0, 1: 1}, 20, 86)
    assert lv["questions"] == 2 and lv["cells"]["M1|S|L1"]["flip"]["estimate"] == 1.0 and "flip" not in lv["cells"]["M1|S|U"]
    assert lv["cells"]["M1|A|RL1W"]["F1"]["estimate"] == 1.0
    assert lv["f1_minus_random"]["M1|A|L1-RL1W"]["estimate"] == -1.0
    assert lv["gold_survival"]["A|L1"]["estimate"] == 0.0 and lv["gold_survival"]["S|U"]["estimate"] == 1.0
