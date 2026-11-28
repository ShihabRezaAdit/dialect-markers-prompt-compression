"""X5 (exploratory): matched-feature typing, rendering jobs, and the rendered-versus-natural analysis
on the synthetic study."""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import fake_study  # noqa: E402
from idea86 import config as C  # noqa: E402
from idea86 import study as E  # noqa: E402
from idea86 import survival as sv  # noqa: E402
from idea86 import x5  # noqa: E402


def _types(sae, aae):
    s, d = sv.tokens(sae), sv.tokens(aae)
    return [x5.matched_type(s[o.i1:o.i2], d[o.j1:o.j2]) for o in sv.diff_ops(s, d) if o.tag == "replace"]


def test_matched_types_same_rule_everywhere():
    assert _types("he is not here", "he ain't here") == ["aint"]
    assert _types("he is not here", "he ain’t here") == ["aint"]          # curly apostrophe
    assert _types("she is always working", "she be working") == ["invariant_be"]
    assert _types("they have finished", "they done finished") == ["completive_done"]
    assert _types("we were late", "we was late") == ["was_for_were"]
    assert _types("he doesn't care", "he don't care") == ["dont_for_doesnt"]
    assert _types("she walks home", "she walk home") == ["verb_s_absence"]
    assert _types("the car is red", "the whip is red") == [None]
    s, d = sv.tokens("he is tall"), sv.tokens("he tall")
    assert x5.zero_copula_ops(s, d) == 1


def test_render_jobs_seeds_disjoint_from_e1():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        st = E.Study(cfg)
        jobs = x5.build_render_jobs(st.items(), cfg)
        assert len(jobs) == len(st.items()["tweets"]) and all(j["kind"] == "tweet" for j in jobs)
        e1 = {j["k"] for j in E.build_render_jobs(st.items(), cfg)}
        assert not e1 & {j["k"] for j in jobs}
        assert all(j["k"] >= cfg["x5"]["k_offset"] for j in jobs)


def test_x5_analysis_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        fake_study.run_all(cfg)
        fake_study.make_x5(cfg)
        st = E.Study(cfg)
        res = x5.analyze(st)
        cell = res["cells"]["L1|0.5"]
        assert cell["n"] > 0 and "rendered_minus_natural" in cell
        mf = res["matched_features"]
        assert "was_for_were" in mf["types"] or "aint" in mf["types"]
        assert set(mf["zero_copula_deletions"]) == {"squad_rendered", "tweets_natural", "tweets_rendered"}
        assert st.p("X5", "report", "X5_report.md").exists()
