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
