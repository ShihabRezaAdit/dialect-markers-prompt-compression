"""Robustness analyses, part B (exploratory; decisions log, 7 December 2026): random deletion matched to L1 and to SC.

Added after the main experiments, for robustness; exploratory; outside every Holm family.

B1  R is matched to LLMLingua-2 (L2). Here random deletion is matched per text to the words kept by LLMLingua (RL1)
    and by Selective Context (RSC) on the same text, with R's seed rule (compress.random_delete:
    default_rng(86 + k_text + 1,000,000 * rendering index), k_text as in E2 and E6), both varieties, keep rate 0.5:
      SQuAD: every usable SAE and AAVE passage (E2's k_text); Delta_s; the four answer models answer the
             primary-set questions with the passage compressed by RL1 and RSC (E3's prompt, max_tokens 64);
      ReDial: the problem segments of every math and logic pair (E6's k_text and template handling); the four
             models answer (E6's prompt, max_tokens 1024).
    Then each compressor minus its matched random deletion: L1 - RL1, SC - RSC (and L2 - R, L1 - R, SC - R from
    the saved answers for reference), for the flip difference and the gap change, with the bootstrap of the
    passage-only comparison (e3_vs_random.py: paired cluster bootstrap, 2,000 resamples, seed 86, clusters =
    paragraphs); on ReDial resampling pairs (as E6); and for Delta_s, compressor minus matched random paired
    by passage (texts resampled, as E2).

Reads: configs/main.yaml; runs/E1/items.json, runs/E1/render/rendered.json; runs/E2/compress/{L1,L2,SC,R}.jsonl;
       runs/E3/sets.json, runs/E3/prompts.jsonl, runs/E3/gen/<M>/; runs/E6/items.json, runs/E6/compress/*.jsonl,
       runs/E6/gen/<M>/.
Writes only under runs/ROB_B/: compress/{squad,redial}_{RL1,RSC}.jsonl, prompts_{squad,redial}.jsonl,
       gen/<set>/<M>/shard_*.jsonl, results/rob_b.json, report/ROB_B_report.md.

Run from the repository root:
  python scripts/exploratory/robustness_b.py prepare                          (env-stats)
  python scripts/exploratory/robustness_b.py generate <squad|redial> <M> <n>  (env-gen, one GPU; shard = SLURM_ARRAY_TASK_ID)
  python scripts/exploratory/robustness_b.py analyze                          (env-stats)
"""
import os
import sys

import numpy as np

from idea86 import metrics as M
from idea86 import stats as S
from idea86 import survival as sv
from idea86.config import Config, load, read_json, read_jsonl, write_json, write_jsonl
from idea86.isolation import install_guard
from idea86.study import Study

OUT = "ROB_B"
RHO = 0.5
MATCHED = {"RL1": "L1", "RSC": "SC"}
SETS = ("squad", "redial")
SHARDS = {"squad": {"M1": 4, "M2": 6, "M3": 4, "M4": 4}, "redial": {"M1": 1, "M2": 2, "M3": 1, "M4": 1}}
PID = {"squad": "ROBB1SQ", "redial": "ROBB1RD"}


def keep_check(rows: list[dict], ref: dict) -> dict:
    """Word tokens kept by the random output against the reference compressor's output (should be equal)."""
    diff, n, missing = [], 0, 0
    for r in rows:
        if r.get("compressed") is None:
            missing += 1
            continue
        k_ref = len(sv.tokens(ref[r["match_key"]]["compressed"]))
        diff.append(len(sv.tokens(r["compressed"])) - k_ref)
        n += 1
    d = np.array(diff) if diff else np.zeros(0)
    return {"texts": n, "without_reference": missing, "mismatched": int((d != 0).sum()),
            "max_abs_word_difference": int(np.abs(d).max()) if len(d) else 0}


def step_prepare(st, cfg) -> None:
    from idea86 import e6
    from idea86.compress import random_control
    from idea86.gen import question_text
    from idea86.generate import squad_prompt
    from idea86.study import text_units

    if st.p(OUT, "prompts_squad.jsonl").exists():
        raise SystemExit(f"{st.p(OUT, 'prompts_squad.jsonl')} exists; prepare runs once")
    items, rendered = st.items(), st.rendered()
    checks = {}
    # SQuAD passages (E2 units, rho 0.5)
    e2 = {}
    for c in ("L1", "SC"):
        for r in read_jsonl(st.p("E2", "compress", f"{c}.jsonl")):
            if r["corpus"] == "squad" and r["rho"] == RHO:
                e2[r["job_id"]] = r
    units = [u for u in text_units(items, rendered, cfg) if u["corpus"] == "squad"]
    comp_sq = {}
    for cond, ref in MATCHED.items():
        jobs = [{**u, "job_id": f"squad:{u['pos']}:{u['rendering']}:{cond}:{RHO}", "compressor": cond, "rho": RHO,
                 "match_key": f"squad:{u['pos']}:{u['rendering']}:{ref}:{RHO}"} for u in units]
        missing = [j["match_key"] for j in jobs if j["match_key"] not in e2]
        if missing:
            raise SystemExit(f"{len(missing)} E2 {ref} records missing, e.g. {missing[:3]}")
        rows = random_control(jobs, e2)
        write_jsonl(st.p(OUT, "compress", f"squad_{cond}.jsonl"), rows)
        checks[f"squad|{cond}"] = keep_check(rows, e2)
        comp_sq.update({r["job_id"]: r for r in rows})
    sets = read_json(st.p("E3", "sets.json"))
    prompts = []
    for qi in sets["primary"]:
        q = items["questions"][qi]
        for g in ("S", "A"):
            qt = question_text(items, rendered, q["pos"], g)
            if qt is None:
                continue
            for cond in MATCHED:
                r = comp_sq.get(f"squad:{q['ppos']}:{g}:{cond}:{RHO}")
                if r is None or r.get("compressed") is None:
                    continue
                prompts.append({"pid": f"{PID['squad']}:{q['pos']}:{g}:{cond}", "qpos": q["pos"], "ppos": q["ppos"],
                                "rendering": g, "condition": cond, "prompt": squad_prompt(r["compressed"], qt)})
    write_jsonl(st.p(OUT, "prompts_squad.jsonl"), prompts)
    # ReDial problem segments (E6 jobs at gen_rate; k_text as E6)
    pairs = e6.items(st)
    ref6 = {}
    for c in ("L1", "SC"):
        for r in read_jsonl(st.p("E6", "compress", f"{c}.jsonl")):
            ref6[r["job_id"]] = r
    base = [j for j in e6.compress_jobs(pairs, cfg) if j["compressor"] == "L2" and j["rho"] == cfg["e6"]["gen_rate"]]
    comp_rd = {}
    for cond, ref in MATCHED.items():
        jobs = [{**j, "job_id": j["job_id"].replace(":L2:", f":{cond}:"), "compressor": cond,
                 "match_key": j["job_id"].replace(":L2:", f":{ref}:")} for j in base]
        missing = [j["match_key"] for j in jobs if j["match_key"] not in ref6]
        if missing:
            raise SystemExit(f"{len(missing)} E6 {ref} records missing, e.g. {missing[:3]}")
        rows = random_control(jobs, ref6)
        write_jsonl(st.p(OUT, "compress", f"redial_{cond}.jsonl"), rows)
        checks[f"redial|{cond}"] = keep_check(rows, ref6)
        comp_rd.update({r["job_id"]: r for r in rows})
    rp = []
    for p in pairs:
        if p["task"] not in cfg["e6"]["accuracy_tasks"]:
            continue
        for g in e6.FORMS:
            for cond in MATCHED:
                qtext = e6.compressed_question(p, g, cond, cfg["e6"]["gen_rate"], comp_rd)
                if qtext is None:
                    continue
                rp.append({"pid": f"{PID['redial']}:{p['pos']}:{g}:{cond}", "pos": p["pos"], "task": p["task"],
                           "rendering": g, "condition": cond, "prompt": e6.prompt(qtext, cfg)})
    write_jsonl(st.p(OUT, "prompts_redial.jsonl"), rp)
    write_json(st.p(OUT, "results", "prepare_checks.json"), checks)
    print(f"[rob-b] SQuAD: {len(prompts)} prompts per model; ReDial: {len(rp)} prompts per model; keep checks: {checks}")


def step_generate(st, cfg, which: str, model: str, n: int) -> None:
    from idea86.generate import run
    from idea86.study import shard

    if which not in SETS:
        raise SystemExit(f"set must be one of {SETS}")
    i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    if which == "redial":
        cfg = Config({**cfg, "generate": {**cfg["generate"], "max_tokens": cfg["e6"]["max_tokens"]}})
    pr = shard(read_jsonl(st.p(OUT, f"prompts_{which}.jsonl")), i, n)
    rows = run(pr, model, cfg, out_path=st.p(OUT, "gen", which, model, f"shard_{i:03d}.jsonl"))
    print(f"[rob-b] {which} {model} shard {i}/{n}: {len(rows) - 1} new answers")


def _rows(st, *parts) -> list[dict]:
    return [r for f in sorted(st.p(*parts).glob("shard_*.jsonl")) for r in read_jsonl(f) if not r.get("_meta")]


def cell(values: dict, qmap: dict, B: int, seed: int) -> dict:
    if not values:
        return {"n": 0}
    sums, counts = M.cluster_sums(values, qmap)
    est, draws = S.bootstrap(S.item_mean_stat(sums, counts), len(sums), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "p": S.bootstrap_p(draws),
            "n": int(counts.sum()), "clusters": len(sums)}


def text_cell(values: dict, B: int, seed: int) -> dict:
    if len(values) < 2:
        return {"n": len(values)}
    v = np.array([values[k] for k in sorted(values)], float)
    est, draws = S.bootstrap(S.mean_stat(v), len(v), B, seed)
    return {"estimate": est, "ci95": S.percentile_ci(draws, 0.95), "p": S.bootstrap_p(draws), "n": len(v)}


PAIRS_CMP = (("L1", "RL1"), ("SC", "RSC"), ("L2", "R"), ("L1", "R"), ("SC", "R"))


def step_analyze(st, cfg) -> None:
    from idea86 import e6
    from idea86.gen import answer_map, answers_of
    from idea86.study import load_compressed, pair_texts

    B, seed = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["bootstrap_seed"]
    items, rendered = st.items(), st.rendered()
    models = cfg["generate"]["main_models"]
    res = {"status": "exploratory robustness analysis added after the main experiments; outside every Holm family",
           "prepare_checks": read_json(st.p(OUT, "results", "prepare_checks.json")), "squad": {}, "redial": {}}
    # ---- SQuAD answers
    sets = read_json(st.p("E3", "sets.json"))
    qs = [items["questions"][i] for i in sets["primary"]]
    qmap = {q["pos"]: q["ppos"] for q in items["questions"]}
    e3p = read_jsonl(st.p("E3", "prompts.jsonl"))
    e3r = read_json(st.p("E3_vsR", "results", "e3_vs_random.json")) if st.p("E3_vsR", "results", "e3_vs_random.json").exists() else None
    pq = read_jsonl(st.p(OUT, "prompts_squad.jsonl"))
    for drop, part in ((False, "all_answers"), (True, "without_length_stops")):
        out = {}
        for m in models:
            a = answer_map(answers_of(st, "E3", m, None if drop else e3p, drop_length_stops=drop), "E3")
            new = {}
            for r in _rows(st, OUT, "gen", "squad", m):
                if drop and r.get("length_stop"):
                    continue
                new[(r["qpos"], r["rendering"], r["condition"])] = r["answer"]
            if not drop:
                miss = [p["pid"] for p in pq if (p["qpos"], p["rendering"], p["condition"]) not in new]
                if miss:
                    raise SystemExit(f"SQuAD {m}: {len(miss)} answers missing, e.g. {miss[:3]}; re-run those shards")
            a.update(new)
            for name, fn in (("phi", M.flip_items), ("gamma", M.gap_items)):
                items_ = {c: fn(qs, a, "A", c) for c in ("L1", "L2", "SC", "R", "RL1", "RSC")}
                for c in ("RL1", "RSC"):
                    out[f"{name}|{m}|{c}"] = cell(items_[c], qmap, B, seed)
                for c, rc in PAIRS_CMP:
                    shared = sorted(set(items_[c]) & set(items_[rc]))
                    d = cell({q: items_[c][q] - items_[rc][q] for q in shared}, qmap, B, seed)
                    out[f"{name}|{m}|{c}-{rc}"] = d
                    if e3r and rc == "R" and c in ("L1", "L2", "SC"):
                        rep = e3r[part].get(f"{name}|{m}|{c}", {}).get("compressor_minus_random", {}).get("estimate")
                        if rep is None or abs(d["estimate"] - rep) > 1e-12:
                            raise SystemExit(f"{part} {name}|{m}|{c}-R: {d['estimate']} != e3_vs_random.json {rep}")
        res["squad"][part] = out
    # ---- SQuAD survival (Delta_s), compressor minus matched random, paired by passage
    e2 = load_compressed(st)
    for cond in MATCHED:
        for r in read_jsonl(st.p(OUT, "compress", f"squad_{cond}.jsonl")):
            e2[r["job_id"]] = r
    ds = {c: {} for c in ("L1", "L2", "SC", "R", "RL1", "RSC")}
    kr = {c: [] for c in ds}
    for pos, sae, dia in pair_texts(items, rendered, "squad"):
        for c in ds:
            cs, cd = e2.get(f"squad:{pos}:S:{c}:{RHO}"), e2.get(f"squad:{pos}:A:{c}:{RHO}")
            if not cs or not cd or cs.get("compressed") is None or cd.get("compressed") is None:
                continue
            v = M.delta_s_text(sae, dia, cs["compressed"], cd["compressed"])
            if v is not None:
                ds[c][pos] = v
            kr[c] += [x for x in (cs.get("achieved_keep_rate"), cd.get("achieved_keep_rate")) if x is not None and x == x]
    surv = {"delta_s": {c: text_cell(v, B, seed) for c, v in ds.items()},
            "keep_rate": {c: float(np.mean(v)) if v else None for c, v in kr.items()}}
    ret = read_json(st.p("E2", "results", "retention.json"))["cells"]
    for c in ("L1", "L2", "SC", "R"):
        rep = ret.get(f"squad|{c}|{RHO}", {}).get("estimate")
        if rep is None or abs(surv["delta_s"][c]["estimate"] - rep) > 1e-9:
            raise SystemExit(f"Delta_s {c}: {surv['delta_s'][c]['estimate']} != E2 {rep}")
    for c, rc in PAIRS_CMP:
        shared = sorted(set(ds[c]) & set(ds[rc]))
        surv[f"{c}-{rc}"] = text_cell({k: ds[c][k] - ds[rc][k] for k in shared}, B, seed)
    res["squad"]["survival"] = surv
    # ---- ReDial answers (E6 scoring), compressor minus matched random, paired by pair
    pairs = e6.items(st)
    by_pos = {p["pos"]: p for p in pairs}
    acc = [p for p in pairs if p["task"] in cfg["e6"]["accuracy_tasks"]]
    pr = read_jsonl(st.p(OUT, "prompts_redial.jsonl"))
    rd = {}
    for m in cfg["e6"]["models"]:
        rows = [r for f in sorted(st.p("E6", "gen", m).glob("shard_*.jsonl")) for r in read_jsonl(f)]
        new = _rows(st, OUT, "gen", "redial", m)
        have = {(r["pos"], r["rendering"], r["condition"]) for r in new}
        miss = [p["pid"] for p in pr if (p["pos"], p["rendering"], p["condition"]) not in have]
        if miss:
            raise SystemExit(f"ReDial {m}: {len(miss)} answers missing, e.g. {miss[:3]}; re-run that shard")
        sc = e6.scored(rows + new, by_pos, cfg)
        for task in ("all",) + tuple(cfg["e6"]["accuracy_tasks"]):
            ps = [p for p in acc if task in ("all", p["task"])]
            per = {}
            for c in ("L1", "L2", "SC", "R", "RL1", "RSC"):
                f, d = {}, {}
                for p in ps:
                    k = {(g, x): (p["pos"], g, x) for g in e6.FORMS for x in ("U", c)}
                    if any(v not in sc for v in k.values()):
                        continue
                    s = {gx: sc[v] for gx, v in k.items()}
                    fl = {g: float(s[(g, c)]["answer"] != s[(g, "U")]["answer"]) for g in e6.FORMS}
                    f[p["pos"]] = fl["A"] - fl["S"]
                    d[p["pos"]] = (s[("S", c)]["correct"] - s[("A", c)]["correct"]) - (s[("S", "U")]["correct"] - s[("A", "U")]["correct"])
                per[c] = {"phi": f, "gamma": d}
            for name in ("phi", "gamma"):
                for c in ("RL1", "RSC"):
                    rd[f"{name}|{m}|{task}|{c}"] = text_cell(per[c][name], B, seed)
                for c, rc in PAIRS_CMP:
                    shared = sorted(set(per[c][name]) & set(per[rc][name]))
                    rd[f"{name}|{m}|{task}|{c}-{rc}"] = text_cell({k: per[c][name][k] - per[rc][name][k] for k in shared}, B, seed)
    res["redial"] = rd
    write_json(st.p(OUT, "results", "rob_b.json"), res)
    report(st, cfg, res, models)


def fmt(c) -> str:
    if not c or c.get("estimate") is None:
        return f"n/a (n={c.get('n') if c else 0})"
    lo, hi = c["ci95"]
    return f"{c['estimate']:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={c['n']})"


def report(st, cfg, res: dict, models) -> None:
    L = ["# Robustness analyses, part B: random deletion matched to LLMLingua and to Selective Context (exploratory)", "",
         f"Config SHA-256: `{cfg.hash}`. Keep rate 0.5. RL1 and RSC keep, per text, as many words as L1 and SC kept on the "
         "same text, chosen with R's seed rule. SQuAD: primary-set questions, paired cluster bootstrap (2,000 resamples, seed 86, "
         "clusters = paragraphs), as the passage-only comparison with R. ReDial (math and logic): pairs resampled. Delta_s: "
         "passages resampled. Estimates on the 0-1 scale.", "",
         f"Keep check (words kept by the random output minus the reference output): {res['prepare_checks']}", "",
         "The compressor minus R cells recomputed here equal runs/E3_vsR/results/e3_vs_random.json (checked).", ""]
    for part in ("all_answers", "without_length_stops"):
        o = res["squad"][part]
        L += [f"## SQuAD answers, {part.replace('_', ' ')}", "",
              "| Measure | Model | RL1 | RSC | L1 - RL1 | SC - RSC | L2 - R | L1 - R | SC - R |", "|---|---|---|---|---|---|---|---|---|"]
        for name in ("phi", "gamma"):
            for m in models:
                L.append(f"| {name} | {m} | {fmt(o[f'{name}|{m}|RL1'])} | {fmt(o[f'{name}|{m}|RSC'])} | " +
                         " | ".join(fmt(o[f"{name}|{m}|{c}-{rc}"]) for c, rc in PAIRS_CMP) + " |")
        L.append("")
    s = res["squad"]["survival"]
    L += ["## SQuAD marker survival (Delta_s)", "", "| Condition | Delta_s | Mean keep rate |", "|---|---|---|"]
    for c in ("L1", "L2", "SC", "R", "RL1", "RSC"):
        kr = s["keep_rate"][c]
        L.append(f"| {c} | {fmt(s['delta_s'][c])} | {'n/a' if kr is None else f'{kr:.3f}'} |")
    L += ["", "| Comparison | Delta_s difference |", "|---|---|"]
    for c, rc in PAIRS_CMP:
        L.append(f"| {c} - {rc} | {fmt(s[f'{c}-{rc}'])} |")
    L += ["", "## ReDial answers (math and logic)", "",
          "| Measure | Model | Task | RL1 | RSC | L1 - RL1 | SC - RSC | L2 - R | L1 - R | SC - R |", "|---|---|---|---|---|---|---|---|---|---|"]
    rd = res["redial"]
    for name in ("phi", "gamma"):
        for m in cfg["e6"]["models"]:
            for task in ("all",) + tuple(cfg["e6"]["accuracy_tasks"]):
                k = f"{name}|{m}|{task}"
                L.append(f"| {name} | {m} | {task} | {fmt(rd[k + '|RL1'])} | {fmt(rd[k + '|RSC'])} | " +
                         " | ".join(fmt(rd[f"{k}|{c}-{rc}"]) for c, rc in PAIRS_CMP) + " |")
    p = st.p(OUT, "report", "ROB_B_report.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[rob-b] report -> {p}")


def main() -> None:
    a = sys.argv[1:]
    cfg = load("configs/main.yaml")
    install_guard(cfg)
    st = Study(cfg)
    if a[:1] == ["prepare"]:
        step_prepare(st, cfg)
    elif a[:1] == ["generate"] and len(a) == 4:
        step_generate(st, cfg, a[1], a[2], int(a[3]))
    elif a[:1] == ["nshards"] and len(a) == 3:
        print(SHARDS[a[1]][a[2]])
    elif a[:1] == ["analyze"]:
        step_analyze(st, cfg)
    else:
        raise SystemExit("usage: robustness_b.py prepare | generate <squad|redial> <model> <nshards> | nshards <set> <model> | analyze")


if __name__ == "__main__":
    sys.exit(main())
