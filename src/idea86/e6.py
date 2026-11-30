"""E6: the human-written dialect check on ReDial (internal plan Section E6; should-have 8; not confirmatory).

Items. The four vanilla tasks of fangrulin/redial at the pinned revision, original and AAVE splits
(math 300, logic 362, comprehensive 240, algorithm 314 = 1,216 pairs; the loader stops on other sizes).
Row i of an original split and row i of the matching AAVE split form a pair; the loader stops if their
answers differ. Internally the original form is rendering "S" and the AAVE form rendering "A".

Retention. The whole question field of every pair, in both forms, is compressed with L1, L2 and SC at
0.75, 0.5 and 0.33, and R matched to L2 (compress.random_control). Delta_s and r are computed by the word
diff exactly as in E2 (ReDial rewrites are written by people, so a diff op may contain a paraphrase),
clustered by pair, per compressor, rate and task.

Accuracy. The 662 math and logic pairs, both forms, uncompressed and compressed at 0.5 by L1, L2, SC and
R, answered by M1 to M4 with the E6 prompt: the (possibly compressed) question field, a blank line, and
the never-compressed instruction; temperature 0, max_tokens 1024, seed 86. The answer is the text inside
the last <answer> tags, else the last number (math) or the last of the three labels (logic), flagged;
an item with no answer is wrong (score.extract_redial, score.redial_correct).

Reported with 95% intervals, clustered by pair, outside every Holm family: accuracy per model, form and
condition; the gap change [Acc_O(C) - Acc_V(C)] - [Acc_O(U) - Acc_V(U)]; flips (the extracted answer
under C differs from that under U), AAVE minus original; format failures (no tags; no answer) and
length stops per model, form and condition.
"""
from __future__ import annotations

import numpy as np

from . import metrics as M
from . import score as SC
from . import stats as S
from . import survival as sv
from .config import read_json, read_jsonl, sha256_text, write_json, write_jsonl

FORMS = ("S", "A")                 # S: original form, A: AAVE form
FORM_NAME = {"S": "original", "A": "AAVE"}


# ---------------------------------------------------------------- items

def load_redial(cfg) -> list[dict]:
    from datasets import load_dataset   # login node, env-gen

    c = cfg["e6"]
    pairs = []
    for task, size in c["tasks"].items():
        o = load_dataset(c["repo"], revision=c["revision"], split=f"{task}_vanilla_original")
        v = load_dataset(c["repo"], revision=c["revision"], split=f"{task}_vanilla_aave")
        if len(o) != size or len(v) != size:
            raise SystemExit(f"ReDial {task}: {len(o)} original and {len(v)} AAVE rows, expected {size} each")
        for i in range(size):
            if str(o[i]["answer"]).strip() != str(v[i]["answer"]).strip():
                raise SystemExit(f"ReDial {task} row {i}: answers differ between the original and AAVE splits")
            pairs.append({"task": task, "row": i, "S": o[i]["question"], "A": v[i]["question"],
                          "answer": str(o[i]["answer"]).strip()})
    for k, p in enumerate(pairs):
        p["pos"] = k
    return pairs


def items_checksum(pairs: list[dict]) -> str:
    return sha256_text("\n".join(f"{p['task']}|{p['row']}|{p['S']}|{p['A']}|{p['answer']}" for p in pairs))


def step_items(st) -> None:
    pairs = load_redial(st.cfg)
    by = {t: sum(p["task"] == t for p in pairs) for t in st.cfg["e6"]["tasks"]}
    write_json(st.p("E6", "items.json"), {"pairs": pairs, "checksum": items_checksum(pairs),
                                          "repo": st.cfg["e6"]["repo"], "revision": st.cfg["e6"]["revision"]})
    acc = sum(p["task"] in st.cfg["e6"]["accuracy_tasks"] for p in pairs)
    print(f"E6: {len(pairs)} ReDial pairs {by}; {acc} for accuracy")


def items(st) -> list[dict]:
    f = st.p("E6", "items.json")
    if not f.exists():
        raise SystemExit("runs/E6/items.json missing: run ./run_main.sh e6-items")
    return read_json(f)["pairs"]


# ---------------------------------------------------------------- compression

def compress_jobs(pairs: list[dict], cfg) -> list[dict]:
    c = cfg["e6"]
    out = []
    for p in pairs:
        for g in FORMS:
            for comp in c["compressors"]:
                for rho in c["rates"]:
                    out.append({"job_id": f"redial:{p['pos']}:{g}:{comp}:{rho}", "corpus": "redial", "pos": p["pos"],
                                "rendering": g, "compressor": comp, "rho": rho, "text": p[g],
                                "k_text": c["k_text_offset"] + p["pos"], "task": p["task"]})
    return out


def step_jobs(st) -> None:
    jobs = compress_jobs(items(st), st.cfg)
    for comp in st.cfg["e6"]["compressors"]:
        js = [j for j in jobs if j["compressor"] == comp]
        write_jsonl(st.p("E6", "compress", f"jobs_{comp}.jsonl"), js)
        print(f"E6 {comp}: {len(js)} compressions")


def prompt(question: str, cfg) -> str:
    return f"{question}\n\n{cfg['e6']['instruction']}"


def prompts(pairs: list[dict], comp: dict, cfg) -> list[dict]:
    c = cfg["e6"]
    out = []
    for p in pairs:
        if p["task"] not in c["accuracy_tasks"]:
            continue
        for g in FORMS:
            for cond in ("U",) + tuple(c["compressors"]) + ("R",):
                if cond == "U":
                    q = p[g]
                else:
                    r = comp.get(f"redial:{p['pos']}:{g}:{cond}:{c['gen_rate']}")
                    q = r.get("compressed") if r else None
                if q is None:
                    continue
                out.append({"pid": f"E6:{p['pos']}:{g}:{cond}", "pos": p["pos"], "task": p["task"], "rendering": g,
                            "condition": cond, "prompt": prompt(q, cfg)})
    return out


def load_comp(st) -> dict:
    out = {}
    for comp in tuple(st.cfg["e6"]["compressors"]) + ("R",):
        for r in read_jsonl(st.p("E6", "compress", f"{comp}.jsonl")):
            out[r["job_id"]] = r
    return out


def step_collect(st) -> None:
    from .compress import random_control
    from .gen import _merge_shards

    rows = {comp: _merge_shards(st, "E6", comp) for comp in st.cfg["e6"]["compressors"]}
    l2 = {r["job_id"]: r for r in rows["L2"]}
    jobs = [{**j, "job_id": j["job_id"].replace(":L2:", ":R:"), "compressor": "R", "match_key": j["job_id"]}
            for j in read_jsonl(st.p("E6", "compress", "jobs_L2.jsonl"))]
    write_jsonl(st.p("E6", "compress", "R.jsonl"), random_control(jobs, l2))
    pr = prompts(items(st), load_comp(st), st.cfg)
    write_jsonl(st.p("E6", "prompts.jsonl"), pr)
    failed = {comp: sum(r.get("compressed") is None for r in rs) for comp, rs in rows.items()}
    print(f"E6: {sum(len(v) for v in rows.values())} compressions (failed: {failed}), {len(jobs)} R; "
          f"{len(pr)} prompts per model")


# ---------------------------------------------------------------- generation

def step_generate(st, model: str, i: int, n: int) -> None:
    """As gen.step_generate, with E6's own token budget (max_tokens 1024, internal plan)."""
    from .config import Config
    from .generate import run
    from .study import shard

    cfg = Config({**st.cfg, "generate": {**st.cfg["generate"], "max_tokens": st.cfg["e6"]["max_tokens"]}})
    pr = shard(read_jsonl(st.p("E6", "prompts.jsonl")), i, n)
    rows = run(pr, model, cfg, out_path=st.p("E6", "gen", model, f"shard_{i:03d}.jsonl"))
    print(f"[generate] E6 {model} shard {i}/{n}: {len(rows) - 1} new answers")


# ---------------------------------------------------------------- analysis

def _ci(values, B: int, seed: int) -> dict:
    v = np.asarray(list(values), dtype=float)
    if len(v) < 2:
        return {"estimate": float(v.mean()) if len(v) else None, "ci95": None, "n": int(len(v))}
    est, draws = S.bootstrap(S.mean_stat(v), len(v), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "n": int(len(v))}


def retention(pairs, comp, cfg) -> dict:
    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    fs = sv.FreqStrata([p["S"] for p in pairs])
    out = {}
    for c in tuple(cfg["e6"]["compressors"]) + ("R",):
        for rho in cfg["e6"]["rates"]:
            for task in ("all",) + tuple(cfg["e6"]["tasks"]):
                vals, cnts = [], []
                for p in pairs:
                    if task != "all" and p["task"] != task:
                        continue
                    rs, rd = comp.get(f"redial:{p['pos']}:S:{c}:{rho}"), comp.get(f"redial:{p['pos']}:A:{c}:{rho}")
                    cs, cd = (rs or {}).get("compressed"), (rd or {}).get("compressed")
                    if cs is None or cd is None:
                        continue
                    v = M.delta_s_text(p["S"], p["A"], cs, cd)
                    if v is not None:
                        vals.append(v)
                    cnts.append(M.ratio_counts_text(p["S"], p["A"], cd, fs))
                cell = {"delta_s": _ci(vals, B, seed)}
                if cnts:
                    est, draws = S.bootstrap(M.ratio_stat(np.array(cnts)), len(cnts), B, seed)
                    cell["r"] = {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "n": len(cnts)}
                kr = [r["achieved_keep_rate"] for p in pairs if task in ("all", p["task"])
                      for g in FORMS for r in [comp.get(f"redial:{p['pos']}:{g}:{c}:{rho}")]
                      if r and r.get("achieved_keep_rate") is not None]
                cell["keep_rate"] = float(np.mean(kr)) if kr else None
                out[f"{c}|{rho}|{task}"] = cell
    return out


def norm_answer(a: str | None, task: str) -> str | None:
    """Comparable form of an extracted answer (flips): math as a number, logic as a lower-case label."""
    if a is None:
        return None
    if task == "math":
        m = SC._NUM.findall(a)
        return f"{float(m[-1].replace(',', '')):g}" if m else None
    return a.strip().lower()


def scored(rows: list[dict], pairs: dict, cfg) -> dict:
    """(pos, rendering, condition) -> {correct, answer, how, length_stop}."""
    labels = cfg["e6"]["logic_labels"]
    out = {}
    for r in rows:
        if r.get("_meta"):
            continue
        p = pairs[r["pos"]]
        a, how = SC.extract_redial(r["output"], p["task"], labels if p["task"] == "logic" else None)
        out[(r["pos"], r["rendering"], r["condition"])] = {
            "correct": float(SC.redial_correct(a, p["answer"], p["task"])), "answer": norm_answer(a, p["task"]),
            "how": how, "length_stop": bool(r.get("length_stop"))}
    return out


def accuracy(pairs_acc: list[dict], sc_by_model: dict, cfg) -> dict:
    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    conds = ("U",) + tuple(cfg["e6"]["compressors"]) + ("R",)
    res = {"accuracy": {}, "gap_change": {}, "flips": {}, "format": {}}
    for m, sc in sc_by_model.items():
        for task in ("all",) + tuple(cfg["e6"]["accuracy_tasks"]):
            ps = [p for p in pairs_acc if task in ("all", p["task"])]
            for g in FORMS:
                for c in conds:
                    v = [sc[(p["pos"], g, c)]["correct"] for p in ps if (p["pos"], g, c) in sc]
                    res["accuracy"][f"{m}|{task}|{g}|{c}"] = _ci(v, B, seed)
            for c in conds[1:]:
                d, f = [], []
                for p in ps:
                    k = {(g, x): (p["pos"], g, x) for g in FORMS for x in ("U", c)}
                    if any(v not in sc for v in k.values()):
                        continue
                    a = {gx: sc[v] for gx, v in k.items()}
                    d.append((a[("S", c)]["correct"] - a[("A", c)]["correct"]) - (a[("S", "U")]["correct"] - a[("A", "U")]["correct"]))
                    flip = {g: float(a[(g, c)]["answer"] != a[(g, "U")]["answer"]) for g in FORMS}
                    f.append(flip["A"] - flip["S"])
                res["gap_change"][f"{m}|{task}|{c}"] = _ci(d, B, seed)
                res["flips"][f"{m}|{task}|{c}"] = _ci(f, B, seed)
        for g in FORMS:
            for c in conds:
                vs = [v for (pos, gg, cc), v in sc.items() if gg == g and cc == c]
                n = len(vs)
                res["format"][f"{m}|{g}|{c}"] = {
                    "answers": n, "no_tags": sum(v["how"] != "tag" for v in vs) / n if n else None,
                    "no_answer": sum(v["how"] == "none" for v in vs) / n if n else None,
                    "length_stops": sum(v["length_stop"] for v in vs) / n if n else None}
    return res


def step_analyze(st) -> None:
    cfg = st.cfg
    pairs = items(st)
    comp = load_comp(st)
    res = {"pairs": len(pairs), "retention": retention(pairs, comp, cfg)}
    by_pos = {p["pos"]: p for p in pairs}
    acc_pairs = [p for p in pairs if p["task"] in cfg["e6"]["accuracy_tasks"]]
    sc_by_model = {}
    for m in cfg["e6"]["models"]:
        rows = [r for f in sorted(st.p("E6", "gen", m).glob("shard_*.jsonl")) for r in read_jsonl(f)]
        if rows:
            sc_by_model[m] = scored(rows, by_pos, cfg)
    res.update(accuracy(acc_pairs, sc_by_model, cfg))
    res["accuracy_pairs"] = len(acc_pairs)
    write_json(st.p("E6", "results", "e6.json"), res)
    write_report(st, res, cfg)
    print(f"[analyze-e6] report -> {st.p('E6', 'report', 'E6_report.md')}")


def _f(c: dict | None) -> str:
    if not c or c.get("estimate") is None:
        return "n/a"
    if not c.get("ci95"):
        return f"{c['estimate']:+.4f} (n={c.get('n')})"
    lo, hi = c["ci95"]
    return f"{c['estimate']:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={c.get('n')})"


def write_report(st, res: dict, cfg) -> None:
    L = ["# E6 ReDial: human-written AAVE (check, not confirmatory)", "",
         f"Config SHA-256: `{cfg.hash}`. Pairs: {res['pairs']} for retention, {res['accuracy_pairs']} (math and logic) "
         "for accuracy. 95% intervals clustered by pair; outside every Holm family.", "",
         "## Retention (Delta_s and r by word diff; a diff op may contain a paraphrase)", "",
         "| Compressor | Rate | Task | Delta_s | r | Keep rate |", "|---|---|---|---|---|---|"]
    for k, c in res["retention"].items():
        comp, rho, task = k.split("|")
        kr = "n/a" if c["keep_rate"] is None else f"{c['keep_rate']:.3f}"
        L.append(f"| {comp} | {rho} | {task} | {_f(c['delta_s'])} | {_f(c.get('r'))} | {kr} |")
    L += ["", "## Accuracy gap change, original minus AAVE, compressed minus uncompressed (positive: the gap widens)", "",
          "| Model | Task | Condition | Gap change | Flips, AAVE minus original |", "|---|---|---|---|---|"]
    for k, c in res["gap_change"].items():
        m, task, cond = k.split("|")
        L.append(f"| {m} | {task} | {cond} | {_f(c)} | {_f(res['flips'][k])} |")
    L += ["", "## Accuracy by model, form and condition (all accuracy tasks)", "",
          "| Model | Form | " + " | ".join(("U",) + tuple(cfg["e6"]["compressors"]) + ("R",)) + " |",
          "|---|---|" + "---|" * (2 + len(cfg["e6"]["compressors"]) + 1)]
    for m in cfg["e6"]["models"]:
        for g in FORMS:
            cells = [res["accuracy"].get(f"{m}|all|{g}|{c}", {}) for c in ("U",) + tuple(cfg["e6"]["compressors"]) + ("R",)]
            L.append(f"| {m} | {FORM_NAME[g]} | " + " | ".join("n/a" if not c or c.get("estimate") is None
                                                                else f"{c['estimate']:.3f}" for c in cells) + " |")
    L += ["", "## Format failures and length stops (share of answers)", "",
          "| Model | Form | Condition | Answers | No tags | No answer | Length stops |", "|---|---|---|---|---|---|---|"]
    for k, v in res["format"].items():
        m, g, c = k.split("|")
        fm = (lambda x: "n/a" if x is None else f"{x:.2%}")
        L.append(f"| {m} | {FORM_NAME[g]} | {c} | {v['answers']} | {fm(v['no_tags'])} | {fm(v['no_answer'])} | {fm(v['length_stops'])} |")
    p = st.p("E6", "report", "E6_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
