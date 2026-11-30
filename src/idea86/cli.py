"""Main-study command line: python -m idea86 <command> [--config configs/main.yaml]

Order (README.md; run through ./run_main.sh):
  download -> warmup-render / warmup-compress -> test -> items -> precommit (commit it)
  E1: render-jobs -> render (CPU array) -> render-collect -> audit-export --sheet e1_audit
      -> (you label) -> audit-import --sheet e1_audit -> after >= 7 days: audit-export / audit-import
      --sheet e1_relabel -> audit-report
  E2: compress-jobs -> compress --compressor C --shard i --nshards n (GPU) -> compress-collect
      -> random-control -> analyze-e2
  E5: mech-score --scorer S --shard i --nshards n (GPU) -> mech-meetingbank -> mech-analyze

The pilot is archived separately (git tag pilot-final). Before any step this command installs the
isolation guard: no file in a pilot location can be opened by the main study.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from . import config as C
from .isolation import _inside, check_config, forbidden_roots, install_guard

COMMANDS = ["download", "warmup-render", "warmup-compress", "test", "items", "precommit", "render-jobs", "render",
            "render-collect", "audit-export", "audit-import", "audit-report", "compress-jobs", "compress",
            "compress-collect", "random-control", "analyze-e2", "mech-score", "mech-meetingbank", "mech-analyze",
            "x5-render-jobs", "x5-render-collect", "x5-compress-jobs", "x5-compress-collect", "x5-analyze",
            # second pre-commitment (generation)
            "download-gen", "setup-items", "setup-collect", "setup-generate", "setup-report", "x4-smoke-jobs",
            "x4-smoke-report", "e3-prompts", "precommit-gen", "generate", "e4-jobs", "e4-collect", "x4-jobs",
            "x4-collect", "analyze-e3", "analyze-e4", "analyze-x4", "analyze-x6", "precommit-x4", "addendum-gen", "addendum-x4", "e6-items", "e6-jobs", "e6-collect",
            "analyze-e6", "x4b-jobs", "x4b-collect", "analyze-x4b", "l1-tail", "nshards",
            "x1-render-jobs", "x1-render-collect", "x1-compress-jobs", "x1-compress-collect", "analyze-x1",
            "status"]

GEN_EXPS = ("E3", "E4", "X4", "X6", "E6", "X4B")
COMPRESS_EXPS = ("E2", "X5", "SETUP", "X4SMOKE", "E4", "X4", "E6", "X4B", "X1")
E6_FROZEN = ("module:e6.py", "config:e6")          # recorded by prereg_gen addendum 2 (decisions log: E6)
X4B_FROZEN = ("module:x4b.py", "config:x4b")       # recorded by prereg_x4 addendum 1 (decisions log: X4b)
X1_FROZEN = ("module:x1.py", "config:x1")          # recorded by prereg_gen addendum 3 (decisions log: X1)


def _gen_shards(cfg, exp: str, m: str) -> int:
    if exp == "E6":
        return cfg["e6"]["gen_shards"][m]
    if exp == "X4B":
        return cfg["x4b"]["gen_shards"][m]
    return cfg["generate"]["shards"][exp][m]


def _compress_shards(cfg, exp: str, c: str) -> int:
    return {"E2": lambda: cfg["compress"]["shards"][c], "X5": lambda: cfg["x5"]["shards"][c],
            "SETUP": lambda: 1, "X4SMOKE": lambda: 1, "E4": lambda: cfg["e4"]["shards"][c],
            "X4": lambda: cfg["x4"]["shards"][c], "E6": lambda: cfg["e6"]["shards"][c],
            "X4B": lambda: cfg["x4b"]["shards"][c], "X1": lambda: cfg["x1"]["shards"][c]}[exp]()


def _cmd_test(cfg) -> None:
    r = subprocess.run([sys.executable, str(C.ROOT / "tests" / "run_tests.py")], cwd=C.ROOT)
    from .prereg import unit_tests_file
    C.write_json(unit_tests_file(cfg), {"passed": r.returncode == 0, "code_hash": C.code_hash(),
                                        "git_commit": C.git_commit(), "utc": C.now()})
    if r.returncode:
        raise SystemExit("unit tests failed")


def _status(st) -> None:
    cfg = st.cfg
    from .prereg import path as prereg_path, unit_tests_file
    checks = [("data/revisions_main.json", cfg.path("data_dir", "revisions_main.json")),
              ("setup/unit_tests.json", unit_tests_file(cfg)), ("E1/items.json", st.p("E1", "items.json")),
              ("prereg/prereg_main.md", prereg_path(cfg)),
              ("E1/render/jobs.jsonl", st.p("E1", "render", "jobs.jsonl")),
              ("E1/render/rendered.json", st.p("E1", "render", "rendered.json")),
              ("E1/audit/labels_e1_audit.jsonl", st.p("E1", "audit", "labels_e1_audit.jsonl")),
              ("E1/audit/labels_e1_relabel.jsonl", st.p("E1", "audit", "labels_e1_relabel.jsonl")),
              ("E1/results/audit.json", st.p("E1", "results", "audit.json"))]
    for c in cfg["compress"]["compressors"]:
        n = cfg["compress"]["shards"][c]
        done = len(list(st.p("E2", "compress", c).glob("shard_*.jsonl")))
        checks.append((f"E2/compress/{c} shards {done}/{n}", st.p("E2", "compress", f"{c}.jsonl")))
    checks += [("E2/compress/R.jsonl", st.p("E2", "compress", "R.jsonl")),
               ("E2/report/E2_report.md", st.p("E2", "report", "E2_report.md"))]
    for s in cfg["mechanism"]["scorers"]:
        n = cfg["mechanism"]["shards"][s]
        done = len(list(st.p("E5", "scores", s).glob("shard_*.jsonl")))
        checks.append((f"E5/scores/{s} shards {done}/{n}", st.p("E5", "scores", s, f"shard_{n - 1:03d}.jsonl")))
    checks += [("E5/meetingbank_counts.json", st.p("E5", "meetingbank_counts.json")),
               ("E5/report/E5_report.md", st.p("E5", "report", "E5_report.md"))]
    for name, p in checks:
        print(f"  [{'x' if p.exists() else ' '}] {name}")


def _shard_args(a, ap, n_default: int) -> tuple[int, int]:
    i = a.shard if a.shard is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    n = a.nshards or n_default
    if not 0 <= i < n:
        ap.error(f"--shard must be in 0..{n - 1}")
    return i, n


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="idea86", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--task", type=int, help="render: array task index (default SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--ntasks", type=int, help="render: number of array tasks (default from config)")
    ap.add_argument("--compressor", choices=["L1", "L2", "SC", "LL"])
    ap.add_argument("--model", help="generate / setup-generate: answer model id from configs/main.yaml")
    ap.add_argument("--scorer", choices=["L1", "L2", "SC"])
    ap.add_argument("--shard", type=int, help="compress / mech-score: shard index (default SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--nshards", type=int, help="compress / mech-score: number of shards (default from config)")
    ap.add_argument("--sheet", choices=["e1_audit", "e1_relabel"])
    ap.add_argument("--experiment", choices=["E1", "E2", "X5", "SETUP", "X4SMOKE", "E3", "E4", "X4", "X6", "E6", "X4B", "X1"],
                    help="render: E1, X5 or X1; compress: E2, X5, SETUP, X4SMOKE, E4, X4, E6, X4B, X1; "
                         "generate: E3, E4, X4, X6, E6, X4B")
    ap.add_argument("--decision", help="addendum-gen / addendum-x4: the decisions-log entry the addendum records")
    ap.add_argument("--force", action="store_true", help="precommit-gen / precommit-x4: overwrite before it is committed (must be logged)")
    a = ap.parse_args(argv)
    cfg = C.load(a.config)
    if cfg.get("study") != "main":
        raise SystemExit(f"{a.config} is not the main-study configuration")
    if _inside(C.Path(cfg["_config_file"]), forbidden_roots(cfg)):
        raise SystemExit("isolation: the configuration file lies in a pilot location")
    check_config(cfg)
    install_guard(cfg)          # from here on no file in a pilot location can be opened

    from .prereg import frozen_check, frozen_summary, path as main_prereg
    if a.command not in ("test", "nshards") and main_prereg(cfg).exists():
        # every step: the code and settings of E1, E2, E5a and X5 are as prereg_main.md froze them
        print(frozen_summary(frozen_check(cfg)), file=sys.stderr)

    if a.command == "nshards":      # used by run_main.sh: number of array tasks for --experiment and --model/--compressor
        if a.model:
            print(_gen_shards(cfg, a.experiment, a.model))
        else:
            print(_compress_shards(cfg, a.experiment, a.compressor))
        return
    if a.command == "download":
        from .data import download_main
        download_main(cfg)
        return
    if a.command == "test":
        _cmd_test(cfg)
        return
    if a.command == "warmup-render":
        from .render import warmup
        warmup(cfg)
        return
    if a.command == "warmup-compress":
        import nltk
        for pkg in ("punkt", "punkt_tab"):
            nltk.download(pkg, download_dir=os.environ.get("NLTK_DATA"), quiet=True)
        print("[warmup] NLTK punkt data ready")
        return

    from . import mechanism as E5
    from . import study as E
    from .prereg import verify
    st = E.Study(cfg)

    if a.command == "items":
        E.step_items(st)
    elif a.command == "precommit":
        if a.force:
            ap.error("prereg_main.md is frozen and never re-written; later code is recorded in prereg_gen.md")
        from .prereg import write
        write(cfg)
        print("pre-commitment written to prereg/prereg_main.md; commit and push it before rendering")
    elif a.command == "render-jobs":
        verify(cfg)
        E.step_render_jobs(st)
    elif a.command == "render":
        verify(cfg)
        from .render import run_shard
        task = a.task if a.task is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
        ntasks = a.ntasks or cfg["render"]["array_tasks"]
        exp = a.experiment or "E1"
        if exp not in ("E1", "X5", "X1"):
            ap.error("render: --experiment E1, X5 or X1")
        if exp == "X1":
            from .prereg import verify_gen
            verify_gen(cfg, require=X1_FROZEN)
        rows = run_shard(C.read_jsonl(st.p(exp, "render", "jobs.jsonl")), task, ntasks, cfg["render"])
        C.write_jsonl(st.p(exp, "render", "shards", f"shard_{task:03d}.jsonl"), rows)
        print(f"[render] task {task}/{ntasks}: {len(rows)} texts, {sum(not r['ok'] for r in rows)} failed")
    elif a.command == "render-collect":
        E.step_render_collect(st)
    elif a.command == "audit-export":
        if not a.sheet:
            ap.error("--sheet e1_audit or e1_relabel is required")
        E.step_audit_export(st, a.sheet)
    elif a.command == "audit-import":
        if not a.sheet:
            ap.error("--sheet e1_audit or e1_relabel is required")
        E.step_audit_import(st, a.sheet)
    elif a.command == "audit-report":
        E.step_audit_report(st)
    elif a.command == "compress-jobs":
        verify(cfg)
        E.step_compress_jobs(st)
    elif a.command == "compress":
        verify(cfg)
        if not a.compressor:
            ap.error("--compressor is required")
        from .compress import run_jobs
        exp = a.experiment or "E2"
        if exp not in COMPRESS_EXPS:
            ap.error(f"compress: --experiment one of {COMPRESS_EXPS}")
        if exp == "E4":
            from .prereg import verify_gen
            verify_gen(cfg)
        elif exp == "X4":
            from .prereg import verify_x4
            verify_x4(cfg)
        elif exp == "E6":
            from .prereg import verify_gen
            verify_gen(cfg, require=E6_FROZEN)
        elif exp == "X4B":
            from .prereg import verify_x4
            verify_x4(cfg, require=X4B_FROZEN)
        elif exp == "X1":
            from .prereg import verify_gen
            verify_gen(cfg, require=X1_FROZEN)
        i, n = _shard_args(a, ap, _compress_shards(cfg, exp, a.compressor))
        jobs = E.shard(C.read_jsonl(st.p(exp, "compress", f"jobs_{a.compressor}.jsonl")), i, n)
        if exp in ("X4SMOKE", "X4", "X4B"):    # force-kept words: protect.py wraps the frozen compress.py
            from .protect import run_protected_jobs
            rows = run_protected_jobs(jobs, a.compressor, cfg)
        else:
            rows = run_jobs(jobs, a.compressor, cfg)
        C.write_jsonl(st.p(exp, "compress", a.compressor, f"shard_{i:03d}.jsonl"), rows)
        C.write_json(st.p(exp, "provenance", f"compress_{a.compressor}_{i:03d}.json"),
                     C.provenance(cfg, "compress", {"compressor": a.compressor, "shard": i, "nshards": n, "n": len(rows)}))
        print(f"[compress] {a.compressor} shard {i}/{n}: {len(rows)} texts")
    elif a.command == "compress-collect":
        E.step_compress_collect(st)
    elif a.command == "random-control":
        E.step_random_control(st)
    elif a.command == "analyze-e2":
        E.step_analyze_e2(st)
    elif a.command == "mech-score":
        verify(cfg)
        if not a.scorer:
            ap.error("--scorer is required")
        i, n = _shard_args(a, ap, cfg["mechanism"]["shards"][a.scorer])
        E5.step_score(st, a.scorer, i, n)
        C.write_json(st.p("E5", "provenance", f"score_{a.scorer}_{i:03d}.json"),
                     C.provenance(cfg, "mech-score", {"scorer": a.scorer, "shard": i, "nshards": n}))
    elif a.command == "mech-meetingbank":
        E5.step_meetingbank(st)
    elif a.command == "mech-analyze":
        E5.step_analyze(st)
    elif a.command == "x5-render-jobs":
        verify(cfg)
        from . import x5
        x5.step_render_jobs(st)
    elif a.command == "x5-render-collect":
        from . import x5
        x5.step_render_collect(st)
    elif a.command == "x5-compress-jobs":
        verify(cfg)
        from . import x5
        x5.step_compress_jobs(st)
    elif a.command == "x5-compress-collect":
        from . import x5
        x5.step_compress_collect(st)
    elif a.command == "x5-analyze":
        from . import x5
        x5.analyze(st)
        print(f"[x5-analyze] report -> {st.p('X5', 'report', 'X5_report.md')}")
    elif a.command in ("x1-render-jobs", "x1-render-collect", "x1-compress-jobs", "x1-compress-collect", "analyze-x1"):
        from . import x1 as X1      # exploratory Indian English retention (decisions log: X1)
        from .prereg import verify_gen
        verify_gen(cfg, require=X1_FROZEN)
        {"x1-render-jobs": X1.step_render_jobs, "x1-render-collect": X1.step_render_collect,
         "x1-compress-jobs": X1.step_compress_jobs, "x1-compress-collect": X1.step_compress_collect,
         "analyze-x1": X1.analyze}[a.command](st)
        if a.command == "analyze-x1":
            print(f"[analyze-x1] report -> {st.p('X1', 'report', 'X1_report.md')}")
    elif a.command == "l1-tail":      # analysis of E2's L1 outputs only; E2 is not changed (decisions log)
        from .l1tail import step_l1_tail
        step_l1_tail(st)
    elif a.command in ("download-gen", "setup-items", "setup-collect", "setup-generate", "setup-report", "x4-smoke-jobs",
                       "x4-smoke-report", "e3-prompts", "precommit-gen", "generate", "e4-jobs", "e4-collect", "x4-jobs",
                       "x4-collect", "analyze-e3", "analyze-e4", "analyze-x4", "analyze-x6", "precommit-x4", "addendum-gen",
                       "addendum-x4", "e6-items", "e6-jobs", "e6-collect", "analyze-e6", "x4b-jobs", "x4b-collect",
                       "analyze-x4b"):
        from . import gen as G
        from . import x4 as X4
        from . import e6 as E6
        from . import x4b as X4B
        from .prereg import verify_gen, verify_x4, write_gen, write_gen_addendum, write_x4, write_x4_addendum
        cmd = a.command
        if cmd in ("setup-generate", "generate") and a.model not in cfg["generate"]["models"]:
            ap.error(f"--model one of {list(cfg['generate']['models'])}")
        if cmd == "download-gen":
            G.step_download_gen(st)
        elif cmd == "setup-items":
            verify(cfg)
            G.step_setup_items(st)
        elif cmd == "setup-collect":
            G.step_setup_collect(st)
        elif cmd == "setup-generate":
            verify(cfg)
            G.step_setup_generate(st, a.model)
        elif cmd == "setup-report":
            G.step_setup_report(st)
        elif cmd == "x4-smoke-jobs":
            verify(cfg)
            X4.step_smoke_jobs(st)
        elif cmd == "x4-smoke-report":
            X4.step_smoke_report(st)
        elif cmd == "e3-prompts":
            verify(cfg)
            G.step_e3_prompts(st)
        elif cmd == "precommit-gen":
            write_gen(cfg, force=a.force)
            print("generation pre-commitment written to prereg/prereg_gen.md; commit and push it before any generation")
        elif cmd == "generate":
            exp = a.experiment
            if exp not in GEN_EXPS:
                ap.error(f"generate: --experiment one of {GEN_EXPS}")
            if exp == "X4":
                verify_x4(cfg)
            elif exp == "X4B":
                verify_x4(cfg, require=X4B_FROZEN)
            elif exp == "E6":
                verify_gen(cfg, require=E6_FROZEN)
            else:
                verify_gen(cfg)
            i, n = _shard_args(a, ap, _gen_shards(cfg, exp, a.model))
            if exp == "E6":
                E6.step_generate(st, a.model, i, n)     # E6's own token budget
            else:
                G.step_generate(st, exp, a.model, i, n)
        elif cmd == "e4-jobs":
            verify_gen(cfg)
            G.step_e4_jobs(st)
        elif cmd == "e4-collect":
            G.step_e4_collect(st)
        elif cmd == "addendum-gen":
            rec = write_gen_addendum(cfg, a.decision or "")
            print(f"addendum {rec['addendum']} appended to prereg/prereg_gen.md (changed: {', '.join(rec['changed'])}); "
                  "commit and push it before any run that uses the changed values")
        elif cmd == "addendum-x4":
            rec = write_x4_addendum(cfg, a.decision or "")
            print(f"addendum {rec['addendum']} appended to prereg/prereg_x4.md (changed: {', '.join(rec['changed'])}); "
                  "commit and push it before any run that uses the changed values")
        elif cmd == "e6-items":
            verify(cfg)
            E6.step_items(st)
        elif cmd == "e6-jobs":
            verify_gen(cfg, require=E6_FROZEN)
            E6.step_jobs(st)
        elif cmd == "e6-collect":
            verify_gen(cfg, require=E6_FROZEN)
            E6.step_collect(st)
        elif cmd == "analyze-e6":
            verify_gen(cfg, require=E6_FROZEN)
            E6.step_analyze(st)
        elif cmd == "x4b-jobs":
            verify_x4(cfg, require=X4B_FROZEN)
            X4B.step_jobs(st)
        elif cmd == "x4b-collect":
            verify_x4(cfg, require=X4B_FROZEN)
            X4B.step_collect(st)
        elif cmd == "analyze-x4b":
            verify_x4(cfg, require=X4B_FROZEN)
            X4B.step_analyze(st)
        elif cmd == "precommit-x4":
            write_x4(cfg, force=a.force)
            print("X4 pre-commitment written to prereg/prereg_x4.md; commit and push it before any X4 run")
        elif cmd == "x4-jobs":
            verify_x4(cfg)
            X4.step_x4_jobs(st)
        elif cmd == "x4-collect":
            X4.step_x4_collect(st)
        elif cmd == "analyze-e3":
            verify_gen(cfg)
            G.step_analyze_e3(st)
        elif cmd == "analyze-e4":
            verify_gen(cfg)
            G.step_analyze_e4(st)
        elif cmd == "analyze-x4":
            verify_x4(cfg)
            X4.step_analyze_x4(st)
        elif cmd == "analyze-x6":
            verify_gen(cfg)
            G.step_analyze_x6(st)
    elif a.command == "status":
        _status(st)


if __name__ == "__main__":
    main()
