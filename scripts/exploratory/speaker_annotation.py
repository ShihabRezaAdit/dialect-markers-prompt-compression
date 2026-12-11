"""AAE speaker annotation workbooks (exploratory, added after the main experiments; decisions log, 11 December 2026).

Two blinded workbooks for speakers of African American English (the advisor's items 1 and 4), and the import of the
returned workbooks with checks that stop on any unknown, missing or altered value.

  AAE_writing.xlsx (item 1). 100 SQuAD validation passages drawn with default_rng(86) from the passages that have at
      least one primary-set question, leaving out the 150 passages of the main rendering audit; per passage one or two
      of its primary-set questions (two where it has two or more, drawn by the same generator). One row per question,
      passages in draw order. Shown: ITEM_ID (W001-1, W001-2, ...), SAE_PASSAGE, SAE_QUESTION, ANSWER (the first gold
      span). Input: AAE_PASSAGE (first row of a passage only; later rows of the same passage are locked and point to
      it), AAE_QUESTION, ANSWER_KEPT (YES/NO), NOTE. The Multi-VALUE rendering is never shown.
  AAE_checking.xlsx (item 4). 200 rows in one random order, IDs C001 to C200:
      120 rendered SQuAD validation passages: 50 drawn from the 150 audited pairs (with the audit's question, for
          agreement with that audit) and 70 drawn from the other passages with a usable rendering, none of them a
          writing passage (one question each, drawn);
      40 held-out rendered passages (SQuAD train, runs/HELDOUT; one question each, drawn);
      40 ReDial pairs (human-written AAVE; problem text only, template removed as in E6; drawn from all four tasks).
      Shown: ITEM_ID, VERSION_A (SAE), VERSION_B (AAE), QUESTION and ANSWER (SQuAD rows only). Input: CONTENT_SAME
      (YES/NO), ANSWER_FOUND (YES/NO/NA; NA exactly on rows without a question), FLUENCY (NONE/MINOR/SEVERE),
      SOUNDS_AAE (1 to 5), NOTE.

One default_rng(86) makes every draw, in this order: writing passages, their questions, the 50 audited pairs, the 70
validation passages, their questions, the 40 held-out passages, their questions, the 40 ReDial pairs, the row order.
Neither workbook shows a source, a rule name or an automatic answer flag. The secret key (ITEM_ID -> source, item key,
hash of the locked cells) is written to runs/ANNOT/keys/ and is never shared with annotators. REAL-AAE is not read.

  build   [--instructions-writing FILE] [--instructions-checking FILE]
          -> runs/ANNOT/export/AAE_writing.xlsx, runs/ANNOT/export/AAE_checking.xlsx, runs/ANNOT/keys/annotation_key.json
  import  <writing|checking> <returned .xlsx>
          -> runs/ANNOT/labels_<writing|checking>.jsonl, or stops listing every problem

Run through run_main.sh (annot-build, annot-import).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from idea86 import e6
from idea86.config import load, read_json, write_json, write_jsonl
from idea86.isolation import install_guard
from idea86.study import Study, audit_pairs, usable

EXP = "ANNOT"
SEED = 86
COUNTS = {"write": 100, "q_per": 2, "audited": 50, "validation": 70, "heldout": 40, "redial": 40}
XL_MAX = 32767          # characters in one Excel cell
YELLOW = "FFF59D"
GREY = "EEEEEE"
PLACEHOLDER = "PASTE THE INSTRUCTIONS HERE (replace this cell)."

W_SHOWN = ["ITEM_ID", "SAE_PASSAGE", "SAE_QUESTION", "ANSWER"]
W_INPUT = ["AAE_PASSAGE", "AAE_QUESTION", "ANSWER_KEPT", "NOTE"]
C_SHOWN = ["ITEM_ID", "VERSION_A", "VERSION_B", "QUESTION", "ANSWER"]
C_INPUT = ["CONTENT_SAME", "ANSWER_FOUND", "FLUENCY", "SOUNDS_AAE", "NOTE"]
ALLOWED = {
    "writing": {"ANSWER_KEPT": ["YES", "NO"]},
    "checking": {"CONTENT_SAME": ["YES", "NO"], "ANSWER_FOUND": ["YES", "NO", "NA"],
                 "FLUENCY": ["NONE", "MINOR", "SEVERE"], "SOUNDS_AAE": ["1", "2", "3", "4", "5"]},
}
COLUMNS = {"writing": W_SHOWN + W_INPUT, "checking": C_SHOWN + C_INPUT}
SHOWN = {"writing": W_SHOWN, "checking": C_SHOWN}
WIDTH = {"ITEM_ID": 10, "SAE_PASSAGE": 60, "SAE_QUESTION": 30, "ANSWER": 20, "AAE_PASSAGE": 60, "AAE_QUESTION": 30,
         "ANSWER_KEPT": 14, "NOTE": 40, "VERSION_A": 55, "VERSION_B": 55, "QUESTION": 28, "CONTENT_SAME": 15,
         "ANSWER_FOUND": 15, "FLUENCY": 12, "SOUNDS_AAE": 13}
SAME_PASSAGE = "(same passage as {})"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm(v) -> str:
    """A cell value as the importer compares it: text with Windows line ends folded; 3.0 read as "3"."""
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).replace("\r\n", "\n").replace("\r", "\n").strip()


# ---------------------------------------------------------------- selection (pure; tested on synthetic data)

def choose(val: dict, ho: dict, redial: list[dict], counts: dict = COUNTS, seed: int = SEED) -> tuple[list, list]:
    """val: E1 items, rendered, primary (question positions) and audited ([{ppos, qpos}], the 150 audit pairs);
    ho: held-out items and rendered; redial: E6 pairs. Returns the writing passages and the checking rows (final order)."""
    rng = np.random.default_rng(seed)
    items, rendered = val["items"], val["rendered"]
    qs = items["questions"]
    audited = val["audited"]
    aud = {a["ppos"] for a in audited}

    prim = {}
    for qpos in sorted(val["primary"]):
        prim.setdefault(qs[qpos]["ppos"], []).append(qpos)
    pool = sorted(p for p in prim if p not in aud)
    if len(pool) < counts["write"]:
        raise SystemExit(f"writing: {len(pool)} eligible passages, {counts['write']} needed")
    wp = [int(x) for x in rng.choice(pool, size=counts["write"], replace=False)]
    writing = []
    for p in wp:
        k = min(counts["q_per"], len(prim[p]))
        writing.append({"ppos": p, "qpos": sorted(int(x) for x in rng.choice(prim[p], size=k, replace=False))})
    wset = set(wp)

    rows = []
    if len(audited) < counts["audited"]:
        raise SystemExit(f"checking: {len(audited)} audited pairs, {counts['audited']} needed")
    for i in rng.choice(len(audited), size=counts["audited"], replace=False):
        a = audited[int(i)]
        rows.append(squad_row("squad_validation_audited", items, rendered, a["ppos"], a["qpos"]))
    vpool = sorted(p["pos"] for p in items["passages"]
                   if p["pos"] not in aud and p["pos"] not in wset and usable(rendered, p["pos"]) is not None)
    if len(vpool) < counts["validation"]:
        raise SystemExit(f"checking: {len(vpool)} unused validation passages with a usable rendering, {counts['validation']} needed")
    vp = [int(x) for x in rng.choice(vpool, size=counts["validation"], replace=False)]
    for p in vp:
        qpos = items["passages"][p]["qpos"]
        rows.append(squad_row("squad_validation", items, rendered, p, int(qpos[int(rng.integers(len(qpos)))])))
    hpool = sorted(p["pos"] for p in ho["items"]["passages"] if usable(ho["rendered"], p["pos"]) is not None)
    if len(hpool) < counts["heldout"]:
        raise SystemExit(f"checking: {len(hpool)} held-out passages with a usable rendering, {counts['heldout']} needed")
    hp = [int(x) for x in rng.choice(hpool, size=counts["heldout"], replace=False)]
    for p in hp:
        qpos = ho["items"]["passages"][p]["qpos"]
        rows.append(squad_row("squad_train_heldout", ho["items"], ho["rendered"], p, int(qpos[int(rng.integers(len(qpos)))])))
    if len(redial) < counts["redial"]:
        raise SystemExit(f"checking: {len(redial)} ReDial pairs, {counts['redial']} needed")
    for i in rng.choice(len(redial), size=counts["redial"], replace=False):
        r = redial[int(i)]
        rows.append({"source": f"redial_{r['task']}", "key": {"pos": r["pos"], "task": r["task"], "row": r["row"]},
                     "a": e6.problem_text(r, "S"), "b": e6.problem_text(r, "A"), "question": "", "answer": ""})
    order = rng.permutation(len(rows))
    return writing, [rows[int(i)] for i in order]


def squad_row(source: str, items: dict, rendered: dict, ppos: int, qpos: int) -> dict:
    p, q = items["passages"][ppos], items["questions"][qpos]
    if q["ppos"] != ppos:
        raise SystemExit(f"{source}: question {qpos} is not from passage {ppos}")
    dia = usable(rendered, ppos)
    if dia is None:
        raise SystemExit(f"{source}: passage {ppos} has no usable rendering")
    return {"source": source, "key": {"item_key": f"passage:{ppos}:A", "ppos": ppos, "qpos": qpos, "qid": q["qid"]},
            "a": p["context"], "b": dia, "question": q["question"], "answer": q["answers"][0]}


# ---------------------------------------------------------------- rows

def writing_rows(items: dict, writing: list[dict]) -> tuple[list[dict], dict]:
    rows, key = [], {}
    for n, w in enumerate(writing, start=1):
        p = items["passages"][w["ppos"]]
        first = f"W{n:03d}-1"
        for j, qpos in enumerate(w["qpos"], start=1):
            q = items["questions"][qpos]
            iid = f"W{n:03d}-{j}"
            r = {"ITEM_ID": iid, "SAE_PASSAGE": p["context"] if j == 1 else SAME_PASSAGE.format(first),
                 "SAE_QUESTION": q["question"], "ANSWER": q["answers"][0],
                 "AAE_PASSAGE": None if j == 1 else SAME_PASSAGE.format(first)}
            rows.append(r)
            key[iid] = {"source": "squad_validation", "item_key": f"passage:{w['ppos']}:A", "ppos": w["ppos"], "qpos": qpos,
                        "qid": q["qid"], "passage_row": j == 1, "shown_sha256": shown_hash(r, "writing", j == 1)}
    return rows, key


def checking_rows(rows_in: list[dict]) -> tuple[list[dict], dict]:
    rows, key = [], {}
    for n, c in enumerate(rows_in, start=1):
        iid = f"C{n:03d}"
        r = {"ITEM_ID": iid, "VERSION_A": c["a"], "VERSION_B": c["b"], "QUESTION": c["question"], "ANSWER": c["answer"]}
        rows.append(r)
        key[iid] = {"source": c["source"], **c["key"], "has_question": bool(c["question"]), "shown_sha256": shown_hash(r, "checking")}
    return rows, key


def shown_hash(r: dict, kind: str, passage_row: bool = True) -> str:
    """Hash of the locked cells of a row (in the writing workbook also the locked pointer in AAE_PASSAGE)."""
    cols = SHOWN[kind] + (["AAE_PASSAGE"] if kind == "writing" and not passage_row else [])
    return sha(json.dumps([norm(r.get(c)) for c in cols], ensure_ascii=False))


# ---------------------------------------------------------------- workbook

def instructions_text(path) -> str:
    if path is None:
        return PLACEHOLDER
    f = Path(path)
    if not f.exists():
        raise SystemExit(f"{f} not found")
    return f.read_text(encoding="utf-8").strip() or PLACEHOLDER


def write_workbook(path: Path, kind: str, rows: list[dict], instructions: str) -> None:
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font, PatternFill, Protection
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    cols, allowed = COLUMNS[kind], ALLOWED[kind]
    inputs = set(cols) - set(SHOWN[kind])
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    ins.column_dimensions["A"].width = 120
    for i, para in enumerate(instructions.split("\n"), start=1):
        c = ins.cell(row=i, column=1, value=para)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    # left unprotected so that the instruction text can be pasted in

    ws = wb.create_sheet("Annotation")
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor=YELLOW if c.value in inputs else GREY)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    yellow = PatternFill("solid", fgColor=YELLOW)
    for ri, r in enumerate(rows, start=2):
        for ci, col in enumerate(cols, start=1):
            v = r.get(col)
            if isinstance(v, str):
                if len(v) > XL_MAX:
                    raise SystemExit(f"{r['ITEM_ID']} {col}: {len(v)} characters, more than an Excel cell holds")
                if ILLEGAL_CHARACTERS_RE.search(v):
                    raise SystemExit(f"{r['ITEM_ID']} {col}: contains characters Excel cannot store")
            c = ws.cell(row=ri, column=ci, value=v)
            if isinstance(v, str) and v.startswith("="):
                c.data_type = "s"           # text, never a formula
            c.alignment = Alignment(wrap_text=True, vertical="top")
            editable = col in inputs and not (kind == "writing" and col == "AAE_PASSAGE" and v)
            c.protection = Protection(locked=not editable)
            if editable:
                c.fill = yellow
    n = len(rows) + 1
    for ci, col in enumerate(cols, start=1):
        letter = get_column_letter(ci)
        ws.column_dimensions[letter].width = WIDTH[col]
        if col in allowed:
            dv = DataValidation(type="list", formula1='"' + ",".join(allowed[col]) + '"', allow_blank=True,
                                showErrorMessage=True, errorTitle="Not allowed",
                                error="Choose one of: " + ", ".join(allowed[col]))
            dv.add(f"{letter}2:{letter}{n}")
            ws.add_data_validation(dv)
    ws.freeze_panes = "B2"
    ws.protection.sheet = True
    ws.protection.formatColumns = False     # widths and heights may still be changed
    ws.protection.formatRows = False
    ws.protection.selectLockedCells = False
    ws.protection.selectUnlockedCells = False
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


# ---------------------------------------------------------------- import

def read_rows(xlsx: Path, kind: str) -> list[dict]:
    from openpyxl import load_workbook

    wb = load_workbook(xlsx, data_only=True)
    if "Annotation" not in wb.sheetnames:
        raise SystemExit(f"{xlsx}: no sheet named Annotation")
    ws = wb["Annotation"]
    cols = COLUMNS[kind]
    header = [norm(c.value) for c in ws[1]]
    if header[: len(cols)] != cols or any(header[len(cols):]):
        raise SystemExit(f"{xlsx}: header {header} does not match {cols}")
    out = []
    for row in ws.iter_rows(min_row=2, max_col=len(cols), values_only=True):
        if all(v is None or norm(v) == "" for v in row):
            continue
        out.append({c: norm(v) for c, v in zip(cols, row)})
    return out


def validate(rows: list[dict], key: dict, kind: str) -> list[str]:
    """Every problem in a returned workbook; an empty list means it is accepted."""
    errs, allowed = [], ALLOWED[kind]
    ids = [r["ITEM_ID"] for r in rows]
    missing, extra = sorted(set(key) - set(ids)), sorted(set(ids) - set(key))
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if missing:
        errs.append(f"rows missing: {missing}")
    if extra:
        errs.append(f"unknown ITEM_ID: {extra}")
    if dup:
        errs.append(f"duplicate ITEM_ID: {dup}")
    for r in rows:
        iid = r["ITEM_ID"]
        k = key.get(iid)
        if k is None:
            continue
        if shown_hash(r, kind, k.get("passage_row", True)) != k["shown_sha256"]:
            errs.append(f"{iid}: the locked text differs from what was sent (row moved or edited)")
        for col, ok in allowed.items():
            v = r[col].upper()
            if v == "":
                errs.append(f"{iid}: {col} is blank")
            elif v not in ok:
                errs.append(f"{iid}: {col} = {r[col]!r} is not one of {ok}")
        if kind == "writing":
            if k["passage_row"] and not r["AAE_PASSAGE"]:
                errs.append(f"{iid}: AAE_PASSAGE is blank")
            if not r["AAE_QUESTION"]:
                errs.append(f"{iid}: AAE_QUESTION is blank")
        else:
            v = r["ANSWER_FOUND"].upper()
            if k["has_question"] and v == "NA":
                errs.append(f"{iid}: ANSWER_FOUND = NA, but the row has a question (YES or NO)")
            if not k["has_question"] and v in ("YES", "NO"):
                errs.append(f"{iid}: ANSWER_FOUND = {v}, but the row has no question (NA)")
    return errs


def import_rows(xlsx: Path, key: dict, kind: str) -> tuple[list[dict], list[str]]:
    rows = read_rows(xlsx, kind)
    errs = validate(rows, key, kind)
    if errs:
        return [], errs
    merged = []
    for r in rows:
        lab = {"ITEM_ID": r["ITEM_ID"], **{c: r[c].upper() for c in ALLOWED[kind]}, "NOTE": r["NOTE"]}
        if kind == "writing":
            lab.update(AAE_PASSAGE=r["AAE_PASSAGE"] if key[r["ITEM_ID"]]["passage_row"] else "", AAE_QUESTION=r["AAE_QUESTION"])
        else:
            lab["SOUNDS_AAE"] = int(lab["SOUNDS_AAE"])
        merged.append({**lab, **{x: y for x, y in key[r["ITEM_ID"]].items() if x != "shown_sha256"}})
    return merged, []


# ---------------------------------------------------------------- steps

def step_build(st, cfg, args) -> None:
    opts = dict(zip(args[::2], args[1::2]))
    unknown = set(opts) - {"--instructions-writing", "--instructions-checking"}
    if unknown or len(args) % 2:
        raise SystemExit(f"build: unknown options {sorted(unknown) or args}")
    out, keyf = st.p(EXP, "export"), st.p(EXP, "keys", "annotation_key.json")
    if keyf.exists():
        raise SystemExit(f"{keyf} exists; the workbooks are built once (move the old export and key away to rebuild)")
    items = st.items()
    items.pop("tweets", None)                               # REAL-AAE is never used here
    rendered = st.rendered()
    primary = read_json(st.p("E3", "sets.json"))["primary"]
    audited = [{"ppos": p["ppos"], "qpos": p["qpos"]} for p in audit_pairs(items, rendered, cfg)["pairs"]]
    ho = {"items": read_json(st.p("HELDOUT", "items.json")), "rendered": read_json(st.p("HELDOUT", "render", "rendered.json"))}
    redial = e6.items(st)
    e6.check_split(redial)
    writing, checking = choose({"items": items, "rendered": rendered, "primary": primary, "audited": audited}, ho, redial)
    wrows, wkey = writing_rows(items, writing)
    crows, ckey = checking_rows(checking)
    write_workbook(out / "AAE_writing.xlsx", "writing", wrows, instructions_text(opts.get("--instructions-writing")))
    write_workbook(out / "AAE_checking.xlsx", "checking", crows, instructions_text(opts.get("--instructions-checking")))
    by = {}
    for v in ckey.values():
        by[v["source"]] = by.get(v["source"], 0) + 1
    write_json(keyf, {"note": "SECRET: maps neutral IDs to sources. Never give this file to annotators.",
                      "config_sha256": cfg.hash, "seed": SEED, "counts": COUNTS,
                      "writing": wkey, "checking": ckey, "checking_sources": by})
    print(f"[annot] AAE_writing.xlsx: {len(writing)} passages, {len(wrows)} rows; AAE_checking.xlsx: {len(crows)} rows {by}")
    print(f"[annot] workbooks in {out}; secret key {keyf}")


def step_import(st, cfg, args) -> None:
    if len(args) != 2 or args[0] not in COLUMNS:
        raise SystemExit("usage: import <writing|checking> <returned .xlsx>")
    kind, xlsx = args[0], Path(args[1])
    keyf = st.p(EXP, "keys", "annotation_key.json")
    if not keyf.exists():
        raise SystemExit(f"{keyf} not found: run ./run_main.sh annot-build first")
    if not xlsx.exists():
        raise SystemExit(f"{xlsx} not found")
    merged, errs = import_rows(xlsx, read_json(keyf)[kind], kind)
    if errs:
        print("\n".join(errs))
        raise SystemExit(f"[annot] {len(errs)} problem(s) in {xlsx}; nothing imported")
    dest = st.p(EXP, f"labels_{kind}.jsonl")
    write_jsonl(dest, merged)
    write_json(st.p(EXP, f"labels_{kind}_import.json"), {"rows": len(merged), "file": str(xlsx), "sha256": hashlib.sha256(xlsx.read_bytes()).hexdigest()})
    print(f"[annot] imported {len(merged)} rows -> {dest}")


def main() -> None:
    a = sys.argv[1:]
    cfg = load("configs/main.yaml")
    install_guard(cfg)
    st = Study(cfg)
    if a[:1] == ["build"]:
        step_build(st, cfg, a[1:])
    elif a[:1] == ["import"]:
        step_import(st, cfg, a[1:])
    else:
        raise SystemExit("usage: speaker_annotation.py build [--instructions-writing FILE] [--instructions-checking FILE] | "
                         "import <writing|checking> <returned .xlsx>")


if __name__ == "__main__":
    sys.exit(main())
