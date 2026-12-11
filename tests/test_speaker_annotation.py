"""Tests for scripts/exploratory/speaker_annotation.py (AAE speaker workbooks), on synthetic data only."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts/exploratory"):
    sys.path.insert(0, str(ROOT / p))

import speaker_annotation as A  # noqa: E402

SMALL = {"write": 8, "q_per": 2, "audited": 4, "validation": 5, "heldout": 3, "redial": 3}


def corpus(n: int, tag: str, unusable: int = 7):
    passages, questions, rendered = [], [], {}
    for i in range(n):
        qpos = []
        for j in range(1 + (i % 3 != 2)):          # every third passage has one question
            qpos.append(len(questions))
            questions.append({"pos": len(questions), "ppos": i, "qid": f"{tag}{i}_{j}", "question": f"Where is the cat {i} {j}?",
                              "answers": [f"box {i}", f"the box {i}"]})
        passages.append({"pos": i, "context": f"Text {tag} {i}. The cat is in box {i}.", "qpos": qpos})
        ok = i % unusable != 3
        rendered[f"passage:{i}:A"] = {"ok": ok, "text": f"Text {tag} {i}. The cat in box {i}." if ok else None}
    return {"passages": passages, "questions": questions}, rendered


def inputs():
    items, rendered = corpus(40, "v")
    primary = [q["pos"] for q in items["questions"] if q["pos"] % 4 != 1]
    audited = []
    for p in items["passages"]:
        if A.usable(rendered, p["pos"]) is not None and len(audited) < 10:
            audited.append({"ppos": p["pos"], "qpos": p["qpos"][-1]})
    ho_items, ho_rendered = corpus(15, "h")
    redial = [{"pos": k, "task": ("math", "logic")[k % 2], "row": k, "S": f"Problem {k} is hard.", "A": f"Problem {k} be hard.",
               "answer": str(k)} for k in range(9)]
    val = {"items": items, "rendered": rendered, "primary": primary, "audited": audited}
    return val, {"items": ho_items, "rendered": ho_rendered}, redial


def with_plain_redial(fn):
    def run():
        old = A.e6.problem_text
        A.e6.problem_text = lambda p, g: p[g]
        try:
            fn()
        finally:
            A.e6.problem_text = old
    run.__name__ = fn.__name__
    return run


def build(tmp):
    val, ho, redial = inputs()
    writing, checking = A.choose(val, ho, redial, SMALL)
    wrows, wkey = A.writing_rows(val["items"], writing)
    crows, ckey = A.checking_rows(checking)
    tmp = Path(tmp)
    A.write_workbook(tmp / "AAE_writing.xlsx", "writing", wrows, "Line one.\nLine two.")
    A.write_workbook(tmp / "AAE_checking.xlsx", "checking", crows, A.PLACEHOLDER)
    return val, writing, checking, wkey, ckey


def fill(path, values: dict):
    """values: column -> function(row index, row dict) giving the value to write (None leaves the cell)."""
    from openpyxl import load_workbook

    wb = load_workbook(path)
    ws = wb["Annotation"]
    header = [c.value for c in ws[1]]
    for ri in range(2, ws.max_row + 1):
        row = {h: ws.cell(row=ri, column=ci + 1).value for ci, h in enumerate(header)}
        for col, f in values.items():
            v = f(ri, row)
            if v is not None:
                ws.cell(row=ri, column=header.index(col) + 1, value=v)
    wb.save(path)


def good_writing(path):
    fill(path, {"AAE_PASSAGE": lambda i, r: "The cat in the box." if r["ITEM_ID"].endswith("-1") else None,
                "AAE_QUESTION": lambda i, r: "Where the cat at?", "ANSWER_KEPT": lambda i, r: "yes" if i % 2 else "NO"})


def good_checking(path):
    fill(path, {"CONTENT_SAME": lambda i, r: "YES", "ANSWER_FOUND": lambda i, r: "YES" if r["QUESTION"] else "NA",
                "FLUENCY": lambda i, r: "minor", "SOUNDS_AAE": lambda i, r: 1 + i % 5})


# ---------------------------------------------------------------- selection

@with_plain_redial
def test_choose_draws_the_planned_sets():
    val, ho, redial = inputs()
    writing, checking = A.choose(val, ho, redial, SMALL)
    aud = {a["ppos"]: a["qpos"] for a in val["audited"]}
    prim = set(val["primary"])
    assert len(writing) == 8 and len({w["ppos"] for w in writing}) == 8
    for w in writing:
        assert w["ppos"] not in aud
        assert 1 <= len(w["qpos"]) <= 2 and set(w["qpos"]) <= prim
        n_prim = sum(q in prim for q in val["items"]["passages"][w["ppos"]]["qpos"])
        assert len(w["qpos"]) == min(2, n_prim)
        assert all(val["items"]["questions"][q]["ppos"] == w["ppos"] for q in w["qpos"])
    src = [c["source"] for c in checking]
    assert len(checking) == 15
    assert src.count("squad_validation_audited") == 4 and src.count("squad_validation") == 5
    assert src.count("squad_train_heldout") == 3 and sum(s.startswith("redial_") for s in src) == 3
    wset = {w["ppos"] for w in writing}
    for c in checking:
        if c["source"] == "squad_validation_audited":
            assert aud[c["key"]["ppos"]] == c["key"]["qpos"]            # the audit's own question
        if c["source"] == "squad_validation":
            assert c["key"]["ppos"] not in aud and c["key"]["ppos"] not in wset
        if c["source"].startswith("squad"):
            assert c["question"] and c["answer"] and c["b"]
        else:
            assert c["question"] == "" and c["answer"] == ""
    assert src != sorted(src)                                          # one random order, not grouped by source
    again = A.choose(val, ho, redial, SMALL)
    assert again == (writing, checking)                                # default_rng(86): reproducible


@with_plain_redial
def test_choose_stops_when_a_pool_is_too_small():
    val, ho, redial = inputs()
    for k, v in (("write", 99), ("audited", 11), ("heldout", 99), ("redial", 10)):
        try:
            A.choose(val, ho, redial, {**SMALL, k: v})
        except SystemExit as e:
            assert "needed" in str(e)
        else:
            raise AssertionError(f"{k}: no stop")


# ---------------------------------------------------------------- workbooks

@with_plain_redial
def test_workbooks_are_blinded_locked_and_validated():
    from openpyxl import load_workbook

    with tempfile.TemporaryDirectory() as tmp:
        build(tmp)
        for kind in ("writing", "checking"):
            wb = load_workbook(Path(tmp) / f"AAE_{kind}.xlsx")
            assert wb.sheetnames == ["Instructions", "Annotation"]
            ws = wb["Annotation"]
            assert [c.value for c in ws[1]] == A.COLUMNS[kind]
            assert ws.protection.sheet and ws.freeze_panes == "B2"
            assert not wb["Instructions"].protection.sheet
            inputs_ = set(A.COLUMNS[kind]) - set(A.SHOWN[kind])
            for ri in range(2, ws.max_row + 1):
                for ci, col in enumerate(A.COLUMNS[kind], start=1):
                    c = ws.cell(row=ri, column=ci)
                    pointer = kind == "writing" and col == "AAE_PASSAGE" and c.value
                    assert c.protection.locked == (col not in inputs_ or bool(pointer)), (kind, ri, col)
                    assert c.alignment.wrap_text
            lists = {dv.formula1 for dv in ws.data_validations.dataValidation}
            assert lists == {'"' + ",".join(v) + '"' for v in A.ALLOWED[kind].values()}
            text = " ".join(str(c.value) for row in ws.iter_rows() for c in row if c.value is not None).lower()
            for leak in ("redial", "heldout", "held-out", "audit", "squad", "validation", "multi-value", "rule"):
                assert leak not in text, (kind, leak)
        ids = [r[0].value for r in load_workbook(Path(tmp) / "AAE_checking.xlsx")["Annotation"].iter_rows(min_row=2)]
        assert ids == [f"C{n:03d}" for n in range(1, 16)]
        assert load_workbook(Path(tmp) / "AAE_writing.xlsx")["Instructions"]["A2"].value == "Line two."


@with_plain_redial
def test_writing_rows_show_each_passage_once():
    val, ho, redial = inputs()
    writing, _ = A.choose(val, ho, redial, SMALL)
    rows, key = A.writing_rows(val["items"], writing)
    assert len(rows) == sum(len(w["qpos"]) for w in writing)
    for r in rows:
        first = r["ITEM_ID"].endswith("-1")
        assert key[r["ITEM_ID"]]["passage_row"] == first
        assert (r["AAE_PASSAGE"] is None) == first
        assert r["SAE_PASSAGE"].startswith("Text") == first


# ---------------------------------------------------------------- import

@with_plain_redial
def test_import_accepts_complete_workbooks():
    with tempfile.TemporaryDirectory() as tmp:
        _, writing, _, wkey, ckey = build(tmp)
        good_writing(Path(tmp) / "AAE_writing.xlsx")
        good_checking(Path(tmp) / "AAE_checking.xlsx")
        w, errs = A.import_rows(Path(tmp) / "AAE_writing.xlsx", wkey, "writing")
        assert errs == [] and len(w) == len(wkey)
        assert {r["ANSWER_KEPT"] for r in w} == {"YES", "NO"}
        assert all(r["AAE_PASSAGE"] == ("The cat in the box." if r["passage_row"] else "") for r in w)
        c, errs = A.import_rows(Path(tmp) / "AAE_checking.xlsx", ckey, "checking")
        assert errs == [] and len(c) == 15
        assert {r["FLUENCY"] for r in c} == {"MINOR"} and {type(r["SOUNDS_AAE"]) for r in c} == {int}
        assert all((r["ANSWER_FOUND"] == "NA") == r["source"].startswith("redial_") for r in c)


def errors_after(tmp, kind, key, change: dict):
    p = Path(tmp) / f"AAE_{kind}.xlsx"
    (good_writing if kind == "writing" else good_checking)(p)
    fill(p, change)
    rows, errs = A.import_rows(p, key, kind)
    assert rows == [] and errs, change
    return errs


@with_plain_redial
def test_import_stops_on_unknown_missing_and_inconsistent_values():
    cases = [
        ("checking", {"FLUENCY": lambda i, r: "MAYBE" if i == 3 else None}, "is not one of"),
        ("checking", {"SOUNDS_AAE": lambda i, r: 6 if i == 4 else None}, "is not one of"),
        ("checking", {"CONTENT_SAME": lambda i, r: " " if i == 2 else None}, "is blank"),
        ("checking", {"ANSWER_FOUND": lambda i, r: "NA" if r["QUESTION"] else None}, "has a question"),
        ("checking", {"ANSWER_FOUND": lambda i, r: "YES" if not r["QUESTION"] else None}, "has no question"),
        ("checking", {"VERSION_B": lambda i, r: "edited" if i == 5 else None}, "locked text differs"),
        ("checking", {"ITEM_ID": lambda i, r: "C999" if i == 2 else None}, "unknown ITEM_ID"),
        ("writing", {"ANSWER_KEPT": lambda i, r: "Y" if i == 2 else None}, "is not one of"),
        ("writing", {"AAE_QUESTION": lambda i, r: "" if i == 3 else None}, "AAE_QUESTION is blank"),
        ("writing", {"AAE_PASSAGE": lambda i, r: "" if r["ITEM_ID"] == "W001-1" else None}, "AAE_PASSAGE is blank"),
        ("writing", {"AAE_PASSAGE": lambda i, r: "changed" if not r["ITEM_ID"].endswith("-1") else None}, "locked text differs"),
    ]
    for kind, change, msg in cases:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, wkey, ckey = build(tmp)
            errs = errors_after(tmp, kind, wkey if kind == "writing" else ckey, change)
            assert any(msg in e for e in errs), (kind, msg, errs)


@with_plain_redial
def test_import_stops_on_a_deleted_row_and_a_changed_header():
    from openpyxl import load_workbook

    with tempfile.TemporaryDirectory() as tmp:
        _, _, _, _, ckey = build(tmp)
        p = Path(tmp) / "AAE_checking.xlsx"
        good_checking(p)
        wb = load_workbook(p)
        wb["Annotation"].delete_rows(3)
        wb.save(p)
        _, errs = A.import_rows(p, ckey, "checking")
        assert any("rows missing: ['C002']" in e for e in errs), errs
        wb = load_workbook(p)
        wb["Annotation"]["F1"] = "SAME"
        wb.save(p)
        try:
            A.import_rows(p, ckey, "checking")
        except SystemExit as e:
            assert "does not match" in str(e)
        else:
            raise AssertionError("header change accepted")
