"""Main-study pre-commitment (internal plan Section 22; advisor's decisions after the pilot).

prereg/prereg_main.md is written and committed to git before any main-study text is rendered,
compressed or scored. It records the configuration hash, the plan sources and the frozen annotation
guide (SHA-256), the item lists with checksums, the data revisions (SQuAD, REAL-AAE file SHA-256,
MeetingBank-LLMCompressed), the pinned model revisions, the environment lock files, the code hash
with its passing unit-test log, the hypotheses, the confirmatory families and the priorities.
Rendering, compression and mechanism scoring verify it and refuse to start if anything differs.
Nothing from the pilot is recorded or read here.

prereg_main.md is frozen at its committed version (decisions log: prereg_main frozen). It is never
re-written: code written after it is recorded only in prereg_gen.md. Its single code hash covers the
whole package, so frozen_check() splits it into one SHA-256 per module, taken from the files at the
git commit prereg_main.md records and checked to reproduce its code hash (and the configuration at
that commit to reproduce its config hash). Every step then checks that the modules used by E1, E2,
E5a and X5, and the configuration sections at that commit, are byte-identical; a difference stops the
run unless configs/main.yaml lists it under frozen_changes with its decisions-log entry, which makes
it a reported change to finished experiments.
"""
from __future__ import annotations

import json
import os
import re
import subprocess

from .config import (PKG_DIR, ROOT, Config, code_hash, git_commit, now, read_json, sha256_bytes, sha256_file,
                     sha256_text, stable_hash)

LOCKS = ("env-render", "env-compress", "env-sc", "env-gen", "env-stats")
FILE = "prereg_main.md"


class PreregError(RuntimeError):
    pass


def path(cfg: Config):
    return cfg.path("prereg_dir", FILE)


def unit_tests_file(cfg: Config):
    return cfg.run_dir("setup") / "unit_tests.json"


def _state(cfg: Config) -> dict:
    items_file = cfg.path("runs_dir", "E1", "items.json")
    if not items_file.exists():
        raise PreregError("runs/E1/items.json not found: run ./run_main.sh items first")
    revs_file = cfg.path("data_dir", "revisions_main.json")
    if not revs_file.exists():
        raise PreregError("data/revisions_main.json not found: run ./run_main.sh download first")
    revs = read_json(revs_file)
    bad = [k for k, v in cfg["plan_sources"].items() if not v or str(v).startswith("PLACEHOLDER")]
    if bad:
        raise PreregError(f"plan_sources {bad} are not filled in configs/main.yaml")
    locks = {}
    for name in LOCKS:
        p = ROOT / "envs" / "lock" / f"{name}.lock.txt"
        if not p.exists():
            raise PreregError(f"{p} missing: run ./run_main.sh setup and commit envs/lock/")
        locks[name] = sha256_file(p)
    return {
        "study": cfg["study"],
        "seed": cfg["seed"],
        "config_hash": cfg.hash,
        "plan_sources_sha256": cfg["plan_sources"],
        "item_lists_sha256": read_json(items_file)["checksums"],
        "data": {"squad": {k: revs["squad"][k] for k in ("repo", "config", "revision", "split", "paragraphs", "questions")},
                 "real_aae": revs["real_aae"],
                 "meetingbank": {k: revs["meetingbank"][k] for k in ("repo", "revision", "file", "rows", "sha256")}},
        "model_revisions": {k: {"repo": v["repo"], "revision": v["revision"]} for k, v in revs["models"].items()},
        "env_locks_sha256": locks,
        "hypotheses": cfg["hypotheses"],
        "priorities": cfg["priorities"],
        "code_hash": code_hash(),
    }


def _unit_tests_ok(cfg: Config) -> dict:
    p = unit_tests_file(cfg)
    if not p.exists():
        raise PreregError("unit tests have not been run: ./run_main.sh test")
    t = read_json(p)
    if not t.get("passed") or t.get("code_hash") != code_hash():
        raise PreregError("unit tests did not pass for the current code: ./run_main.sh test")
    return t


def write(cfg: Config) -> dict:
    p = path(cfg)
    if p.exists():
        raise PreregError(f"{p} is frozen at its committed version and is never re-written; code written after it is "
                          "recorded in prereg_gen.md, and a change to a frozen module is logged under frozen_changes")
    state = _state(cfg)
    meta = {"written_utc": now(), "git_commit": git_commit(), "unit_tests": _unit_tests_ok(cfg)}
    body = [
        "# Main-study pre-commitment 1 of 2: must-have experiments (Idea 86)",
        "",
        f"Written {meta['written_utc']} at git commit `{meta['git_commit']}`, before any main-study text was "
        "rendered, compressed or scored. The configuration, prompts, item lists, hypotheses, families and the "
        "pipeline below are frozen; any change is logged with its reason in the decisions log and reported.",
        "",
        "This is the first of two main-study pre-commitments (decisions log: Gate 1 change). It records the "
        "SHA-256 of the internal execution plan's source (plan_sources_sha256 below), so the E3 hypotheses, "
        "the H3 rule, the four answer models and their pinned revisions, the prompt templates and every "
        "threshold are frozen by the plan text from this commit on. The second, generation pre-commitment "
        "freezes the E3 code and the result of the Mistral-7B-Instruct-v0.3 and Gemma-2-9B-it setup check; it "
        "is committed before any E3 answer is generated, and no accuracy or flip analysis of main-study data "
        "takes place before it.",
        "",
        "Confirmatory dialect: AAVE. Families: F1 (three Delta_s tests, Holm) on SQuAD at keep rate 0.5, with "
        "REAL-AAE as the replication family; F2 to F4 are confirmatory only if their experiment is run. H3 is "
        "supported if at least 6 of the 12 AAVE accuracy cells widen the gap significantly and none narrows it "
        "significantly; accuracy is measured on answer-preserved questions, with all questions as a secondary analysis.",
        "",
        "```json",
        json.dumps({"state": state, "meta": meta}, indent=1, sort_keys=True),
        "```",
        "",
    ]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(body), encoding="utf-8")
    return state


def saved(cfg: Config) -> dict:
    p = path(cfg)
    if not p.exists():
        raise PreregError(f"{p} not found: run ./run_main.sh precommit and commit it before rendering, "
                          "compressing or scoring main-study texts")
    m = re.search(r"```json\n(.*?)\n```", p.read_text(encoding="utf-8"), re.S)
    return json.loads(m.group(1))["state"]


def _saved_full(cfg: Config) -> dict:
    p = path(cfg)
    if not p.exists():
        raise PreregError(f"{p} not found")
    m = re.search(r"```json\n(.*?)\n```", p.read_text(encoding="utf-8"), re.S)
    return json.loads(m.group(1))


# State fields checked by frozen_check() instead (per module and per configuration section), or allowed to
# change after prereg_main.md: the plan hashes (later plan text is recorded in prereg_gen.md) and the priorities.
NOT_COMPARED = ("code_hash", "config_hash", "plan_sources_sha256", "priorities")


def verify(cfg: Config) -> None:
    old, cur = saved(cfg), _state(cfg)
    diffs = sorted(k for k in set(old) | set(cur) if k not in NOT_COMPARED and old.get(k) != cur.get(k))
    if diffs:
        raise PreregError(f"pre-commitment mismatch in {diffs}; refusing to run")
    frozen_check(cfg)


# ---------------------------------------------------------------- frozen modules and configuration

# Modules at the prereg_main commit that are not frozen: the command dispatcher, the pre-commitment code
# itself, the package markers, and generate.py (answer generation, used by no experiment that has run).
# None of them computes an E1, E2, E5a or X5 number.
NOT_FROZEN_MODULES = ("__init__.py", "__main__.py", "cli.py", "generate.py", "prereg.py")
NOT_FROZEN_CONFIG = ("frozen_changes", "plan_sources", "priorities")
PKG_REL, CFG_REL = "src/idea86", "configs/main.yaml"


def baseline_file(cfg: Config):
    return cfg.path("runs_dir", "setup", "frozen_baseline.json")


def _git(repo, *args) -> bytes:
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, timeout=60)
    if out.returncode != 0:
        raise PreregError(f"git {' '.join(args)} failed: {out.stderr.decode(errors='replace').strip()}")
    return out.stdout


def baseline_from_git(repo, commit: str) -> dict:
    """Per-module SHA-256 of src/idea86/*.py and the parsed configs/main.yaml at `commit`."""
    import yaml

    names = [n for n in _git(repo, "ls-tree", "--name-only", f"{commit}:{PKG_REL}").decode().split("\n") if n.endswith(".py")]
    modules = {n: sha256_bytes(_git(repo, "show", f"{commit}:{PKG_REL}/{n}")) for n in names}
    config = yaml.safe_load(_git(repo, "show", f"{commit}:{CFG_REL}").decode("utf-8"))
    return {"commit": commit, "modules": modules, "config": config}


def combined_code_hash(modules: dict) -> str:
    """The package code hash (config.code_hash) from per-module hashes."""
    return sha256_text("".join(n + modules[n] for n in sorted(modules)))


def _check_baseline(base: dict, state: dict, commit: str) -> None:
    if base.get("commit") != commit:
        raise PreregError(f"frozen baseline is for commit {base.get('commit')}, prereg_main.md records {commit}")
    if combined_code_hash(base["modules"]) != state["code_hash"]:
        raise PreregError("the per-module hashes do not reproduce the code hash in prereg_main.md")
    if stable_hash(base["config"]) != state["config_hash"]:
        raise PreregError("the configuration at the prereg_main commit does not reproduce its config hash")


def baseline(cfg: Config, repo=ROOT) -> dict:
    """Per-module hashes of the code prereg_main.md froze. Read from runs/setup/frozen_baseline.json if present
    (compute nodes need no git), else derived from git and saved there; either way checked to reproduce the
    code hash and config hash recorded in prereg_main.md, so the file needs no trust."""
    full = _saved_full(cfg)
    state, commit = full["state"], full["meta"]["git_commit"]
    f = baseline_file(cfg)
    if f.exists():
        base = read_json(f)
    else:
        base = baseline_from_git(repo, commit)
        _check_baseline(base, state, commit)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(base, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, f)
    _check_baseline(base, state, commit)
    return base


def frozen_check(cfg: Config, repo=ROOT) -> dict:
    """Compare every frozen module and configuration section with the prereg_main commit. Returns the record
    kept in prereg_gen.md; raises if anything differs without a frozen_changes entry."""
    base = baseline(cfg, repo)
    changes = cfg.get("frozen_changes") or {}
    bad_entries = [k for k, v in changes.items() if not (isinstance(v, dict) and v.get("sha256") and str(v.get("decision", "")).strip())]
    if bad_entries:
        raise PreregError(f"frozen_changes entries {bad_entries} need sha256 and decision (the decisions-log entry)")
    modules, sections, unlogged, logged = {}, {}, [], []

    def judge(key: str, frozen: str, cur: str | None) -> dict:
        rec = {"sha256": frozen}
        if cur == frozen:
            rec["status"] = "identical"
        elif cur is not None and changes.get(key, {}).get("sha256") == cur:
            rec.update(status="logged_change", now=cur, decision=changes[key]["decision"])
            logged.append(key)
        else:
            rec.update(status="unlogged_change", now=cur)
            unlogged.append(key)
        return rec

    for n, h in sorted(base["modules"].items()):
        if n in NOT_FROZEN_MODULES:
            continue
        p = PKG_DIR / n
        modules[n] = judge(f"module:{n}", h, sha256_file(p) if p.exists() else None)
    for k, v in sorted(base["config"].items()):
        if k in NOT_FROZEN_CONFIG:
            continue
        sections[k] = judge(f"config:{k}", stable_hash(v), stable_hash(cfg[k]) if k in cfg else None)
    stale = sorted(k for k in set(changes) - set(logged) if k.startswith(("module:", "config:")))
    if unlogged or stale:
        raise PreregError(f"frozen by prereg_main.md (commit {base['commit'][:7]}) but changed without a frozen_changes "
                          f"entry: {unlogged}; frozen_changes entries that do not match the current files: {stale}. "
                          "A change to a module or setting used by E1, E2, E5a or X5 is a change to finished "
                          "experiments: log it in the decisions log and list it under frozen_changes.")
    return {"prereg_main_commit": base["commit"], "prereg_main_sha256": sha256_file(path(cfg)),
            "prereg_main_code_hash": combined_code_hash(base["modules"]), "prereg_main_config_hash": stable_hash(base["config"]),
            "modules": modules, "config_sections": sections,
            "not_frozen_modules": sorted(n for n in base["modules"] if n in NOT_FROZEN_MODULES),
            "not_frozen_config": sorted(k for k in base["config"] if k in NOT_FROZEN_CONFIG),
            "logged_changes": sorted(logged)}


def frozen_summary(rec: dict) -> str:
    return (f"[frozen] {len(rec['modules'])} modules and {len(rec['config_sections'])} config sections match prereg_main.md "
            f"(commit {rec['prereg_main_commit'][:7]}); logged changes: {rec['logged_changes'] or 'none'}")


# ---------------------------------------------------------------- per-module freezing for prereg_gen and prereg_x4

def module_hashes(names) -> dict:
    return {n: sha256_file(PKG_DIR / n) for n in sorted(names) if (PKG_DIR / n).exists()}


def section_hashes(cfg: Config, names) -> dict:
    return {k: stable_hash(cfg[k]) for k in sorted(names) if k in cfg}


def compare_frozen(label: str, prefix: str, frozen: dict, current: dict, cfg: Config) -> list[str]:
    """Keys of `frozen` ({"module:x.py": sha, "config:sec": sha}) whose current hash differs, unless
    frozen_changes lists "<prefix>:<key>" with the current hash and a decisions-log entry."""
    changes = cfg.get("frozen_changes") or {}
    bad = []
    for k, h in frozen.items():
        cur = current.get(k)
        if cur == h:
            continue
        ch = changes.get(f"{prefix}:{k}", {})
        if cur is not None and isinstance(ch, dict) and ch.get("sha256") == cur and str(ch.get("decision", "")).strip():
            continue
        bad.append(k)
    return bad


def _frozen_items(cfg: Config, modules, sections) -> dict:
    return {**{f"module:{n}": h for n, h in module_hashes(modules).items()},
            **{f"config:{k}": h for k, h in section_hashes(cfg, sections).items()}}


def _read_state(p) -> dict:
    m = re.search(r"```json\n(.*?)\n```", p.read_text(encoding="utf-8"), re.S)
    return json.loads(m.group(1))["state"]


def _write_doc(p, title: str, intro: list[str], state: dict, cfg: Config) -> None:
    meta = {"written_utc": now(), "git_commit": git_commit(), "unit_tests": _unit_tests_ok(cfg)}
    body = [f"# {title}", "", f"Written {meta['written_utc']} at git commit `{meta['git_commit']}`. " + intro[0], *intro[1:],
            "", "```json", json.dumps({"state": state, "meta": meta}, indent=1, sort_keys=True), "```", ""]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(body), encoding="utf-8")


# ---------------------------------------------------------------- second pre-commitment (E3, E4, X6)

GEN_FILE = "prereg_gen.md"
X4_FILE = "prereg_x4.md"
# Not frozen by prereg_gen.md: the dispatcher and the pre-commitment code (as for prereg_main.md), X4's own
# modules (frozen by prereg_x4.md) and the E2 L1 window diagnostic (analysis only, decisions log).
GEN_NOT_FROZEN_MODULES = NOT_FROZEN_MODULES[:2] + ("cli.py", "prereg.py", "x4.py", "x4b.py", "protect.py", "l1tail.py")
GEN_NOT_FROZEN_CONFIG = NOT_FROZEN_CONFIG + ("x4", "x4b")
X4_MODULES = ("x4.py", "protect.py", "x4b.py")      # x4b.py: added by X4 addendum 1 (decisions log: X4b)
X4_CONFIG = ("x4", "x4b")
# X4 and X4b depend on prereg_gen.md as it stood with its first two addenda (max_tokens; E6). The X4 check hashes
# that part of the file only, so later generation addenda (3 on: E6 correction, X1) do not lock X4 and X4b
# (decisions log: X4 check of prereg_gen.md; recorded in addendum 3). The hash equals the one prereg_x4.md
# addendum 1 recorded for the whole file at that time.
X4_GEN_ADDENDA = 2


def gen_prefix(text: str, k: int) -> str:
    """prereg_gen.md through its addendum k: everything before the heading of addendum k + 1."""
    i = text.find(f"\n## Addendum {k + 1}\n")
    return text if i < 0 else text[:i]


def gen_prefix_sha256(cfg: Config, k: int = X4_GEN_ADDENDA) -> str:
    import hashlib
    data = gen_path(cfg).read_bytes()
    i = data.find(f"\n## Addendum {k + 1}\n".encode())
    return hashlib.sha256(data if i < 0 else data[:i]).hexdigest()


def gen_path(cfg: Config):
    return cfg.path("prereg_dir", GEN_FILE)


def x4_path(cfg: Config):
    return cfg.path("prereg_dir", X4_FILE)


def _gen_frozen(cfg: Config) -> dict:
    mods = [p.name for p in PKG_DIR.glob("*.py") if p.name not in GEN_NOT_FROZEN_MODULES]
    return _frozen_items(cfg, mods, [k for k in cfg if not k.startswith("_") and k not in GEN_NOT_FROZEN_CONFIG])


def _gen_state(cfg: Config) -> dict:
    runs = cfg.path("runs_dir")
    need = {"data/revisions_gen.json": cfg.path("data_dir", "revisions_gen.json"),
            "runs/SETUP/results/setup_check.json": runs / "SETUP" / "results" / "setup_check.json",
            "runs/E3/sets.json": runs / "E3" / "sets.json",
            "runs/SETUP/items.json": runs / "SETUP" / "items.json"}
    miss = [k for k, p in need.items() if not p.exists()]
    if miss:
        raise PreregError(f"missing before the generation pre-commitment: {miss}")
    revs = read_json(need["data/revisions_gen.json"])
    setup = read_json(need["runs/SETUP/results/setup_check.json"])
    absent = [m for m in cfg["setup_check"]["models"] if setup.get(m, {}).get("missing", m not in setup)]
    if absent:
        raise PreregError(f"setup check not run for {absent}")
    mt = cfg["generate"]["max_tokens"]
    stale = [m for m in cfg["setup_check"]["models"] if setup[m].get("max_tokens") != mt]
    if stale:
        raise PreregError(f"the setup check of {stale} was not run with max_tokens = {mt}: re-run setup-gen and setup-report")
    return {
        "study": cfg["study"],
        "experiments": ["E3", "E5b", "E4", "X6"],
        "prereg_main_sha256": sha256_file(path(cfg)),
        "answer_models": {m: {"repo": v["repo"], "revision": v["revision"]} for m, v in revs["models"].items()},
        "setup_check": {m: {k: setup[m][k] for k in ("prompts", "identical", "passed", "noise_floor_uncompressed", "flips_usable",
                                                     "max_tokens")}
                        for m in cfg["setup_check"]["models"]},
        "setup_items_sha256": read_json(need["runs/SETUP/items.json"])["checksum"],
        "sets_and_prompts_sha256": read_json(need["runs/E3/sets.json"])["checksums"],
        # E6 (ReDial) items, recorded by addendum 2 before any E6 run (decisions log: E6)
        "e6_items_sha256": read_json(runs / "E6" / "items.json")["checksum"] if (runs / "E6" / "items.json").exists() else None,
        "generation": {k: cfg["generate"][k] for k in ("main_models", "dtype", "max_model_len", "tensor_parallel_size",
                                                      "temperature", "max_tokens", "seed", "batch_invariant", "margins")},
        "frozen_sha256": _gen_frozen(cfg),
        # recorded, not compared: the code and configuration as a whole, the plan text and the result of the
        # prereg_main check at writing time (every step repeats that check)
        "frozen_check": frozen_check(cfg),
        "config_hash": cfg.hash,
        "plan_sources_sha256": cfg["plan_sources"],
        "code_hash": code_hash(),
    }


GEN_NOT_COMPARED = ("frozen_check", "config_hash", "plan_sources_sha256", "code_hash", "frozen_sha256")


def write_gen(cfg: Config, force: bool = False) -> dict:
    p = gen_path(cfg)
    if p.exists() and not force:
        raise PreregError(f"{p} already exists; a change after the pre-commitment must be logged in the decisions log")
    state = _gen_state(cfg)
    _write_doc(p, "Main-study pre-commitment 2: generation experiments E3, E4 and X6 (Idea 86)", [
        "Committed before any E3, E4 or X6 answer is generated and before any accuracy or flip analysis of "
        "main-study data. It freezes the code and settings of E3 (with E5b), E4 and X6 module by module "
        "(frozen_sha256: one SHA-256 per module and per configuration section; X4's modules and its "
        "configuration section are frozen separately by prereg_x4.md, decisions log: generation pre-commitment "
        "split) and records the result of the setup check of Mistral-7B-Instruct-v0.3, Gemma-2-9B-it and the two "
        "FP8 Llama models (200 non-study prompts twice; pass at least 196 identical; fallback as in the decisions "
        "log). The hypotheses, the H3 rule, the models, prompts and thresholds were frozen by the plan hash in "
        "pre-commitment 1. Any change after this point is logged in the decisions log and reported.",
        "",
        "Pre-commitment 1 (prereg_main.md) is not re-written; its SHA-256 is recorded below. code_hash is the "
        "whole package at this commit. frozen_check records that the code and settings used by E1, E2, E5a and X5 "
        "are byte-identical to the commit pre-commitment 1 records; every step repeats this check and stops on "
        "an unlogged difference."], state, cfg)
    return state


def _json_blocks(p) -> list[dict]:
    return [json.loads(b) for b in re.findall(r"```json\n(.*?)\n```", p.read_text(encoding="utf-8"), re.S)]


def _frozen_state(p) -> dict:
    """A pre-commitment's state with its addenda applied in order: each addendum replaces the top-level values
    it lists (a logged change recorded before it takes effect); the original block is never edited."""
    blocks = _json_blocks(p)
    state = dict(blocks[0]["state"])
    for b in blocks[1:]:
        if "addendum" in b:
            state.update(b["state_changes"])
    return state


def gen_frozen_state(cfg: Config) -> dict:
    return _frozen_state(gen_path(cfg))


def x4_frozen_state(cfg: Config) -> dict:
    return _frozen_state(x4_path(cfg))


def write_gen_addendum(cfg: Config, decision: str) -> dict:
    return _write_addendum(cfg, gen_path(cfg), gen_frozen_state, _gen_state, decision, "E3, E4, X6 and E6")


def write_x4_addendum(cfg: Config, decision: str) -> dict:
    return _write_addendum(cfg, x4_path(cfg), x4_frozen_state, _x4_state, decision, "X4 and X4b")


def _write_addendum(cfg: Config, p, frozen_fn, state_fn, decision: str, exps: str) -> dict:
    """Append an addendum to a pre-commitment, recording every pre-committed value that now differs (the new
    values in full), the decisions-log entry and the git commit. Refuses if nothing differs."""
    if not p.exists():
        raise PreregError(f"{p} not found")
    if not decision.strip():
        raise PreregError("an addendum needs --decision: the decisions-log entry it records")
    old, cur = frozen_fn(cfg), state_fn(cfg)
    changed = {k: cur[k] for k in sorted(set(old) | set(cur))
               if k not in GEN_NOT_COMPARED and k != "frozen_sha256" and old.get(k) != cur.get(k)}
    if old["frozen_sha256"] != cur["frozen_sha256"]:
        changed["frozen_sha256"] = cur["frozen_sha256"]
    if not changed:
        raise PreregError("nothing differs from prereg_gen.md and its addenda; no addendum written")
    n = 1 + sum(1 for b in _json_blocks(p)[1:] if "addendum" in b)
    diff_keys = sorted(changed) if "frozen_sha256" not in changed else sorted(
        [k for k in changed if k != "frozen_sha256"] + [k for k in cur["frozen_sha256"] if old["frozen_sha256"].get(k) != cur["frozen_sha256"][k]])
    rec = {"addendum": n, "written_utc": now(), "git_commit": git_commit(), "unit_tests": _unit_tests_ok(cfg),
           "decision": decision, "changed": diff_keys, "state_changes": changed,
           "plan_sources_sha256": cfg["plan_sources"], "code_hash": code_hash()}
    text = ["", f"## Addendum {n}", "",
            f"Written {rec['written_utc']} at git commit `{rec['git_commit']}`, before any run that uses the changed values. "
            f"Decisions log: {decision} Changed: {', '.join(diff_keys)}. The pre-commitment above is unchanged; every "
            f"{exps} step checks the current code and settings against it with this addendum applied.", "",
            "```json", json.dumps(rec, indent=1, sort_keys=True), "```", ""]
    with p.open("a", encoding="utf-8") as f:
        f.write("\n".join(text))
    return rec


def _require(old: dict, require, doc: str, step: str) -> None:
    miss = [k for k in require if k not in old.get("frozen_sha256", {})]
    if miss:
        raise PreregError(f"{doc} does not freeze {miss} yet: write and commit the addendum ({step}) before this run")


def verify_gen(cfg: Config, require=()) -> None:
    p = gen_path(cfg)
    if not p.exists():
        raise PreregError(f"{p} not found: run ./run_main.sh precommit-gen and commit it before any generation")
    old, cur = gen_frozen_state(cfg), _gen_state(cfg)
    _require(old, require, "prereg_gen.md", "addendum-gen")
    diffs = sorted(k for k in set(old) | set(cur) if k not in GEN_NOT_COMPARED and old.get(k) != cur.get(k))
    bad = compare_frozen("prereg_gen.md", "gen", old["frozen_sha256"], cur["frozen_sha256"], cfg)
    if diffs or bad:
        raise PreregError(f"generation pre-commitment mismatch in {diffs + bad}; refusing to run. A change to a module "
                          "or setting it froze is logged in the decisions log and listed under frozen_changes as "
                          "'gen:<module or config key>'.")


# ---------------------------------------------------------------- third pre-commitment (X4)

def _x4_state(cfg: Config) -> dict:
    if not gen_path(cfg).exists():
        raise PreregError("prereg_gen.md must be written and committed before prereg_x4.md")
    verify_gen(cfg)
    f = cfg.path("runs_dir", "X4SMOKE", "results", "smoke.json")
    if not f.exists():
        raise PreregError("runs/X4SMOKE/results/smoke.json missing: run ./run_main.sh x4-smoke and x4-smoke-report")
    smoke = read_json(f)
    if not smoke.get("passed"):
        raise PreregError("the X4 smoke check did not pass; fix X4 before its pre-commitment")
    return {
        "study": cfg["study"],
        "experiments": ["X4"],
        "prereg_main_sha256": sha256_file(path(cfg)),
        "prereg_gen_sha256": gen_prefix_sha256(cfg),      # the original and addenda 1-2 only (X4_GEN_ADDENDA)
        "x4_smoke": {c: smoke[c] for c in ("L1", "L2", "SC")},
        "frozen_sha256": _frozen_items(cfg, X4_MODULES, X4_CONFIG),
        "frozen_check": frozen_check(cfg),
        "config_hash": cfg.hash,
        "plan_sources_sha256": cfg["plan_sources"],
        "code_hash": code_hash(),
    }


def write_x4(cfg: Config, force: bool = False) -> dict:
    p = x4_path(cfg)
    if p.exists() and not force:
        raise PreregError(f"{p} already exists; a change after the pre-commitment must be logged in the decisions log")
    state = _x4_state(cfg)
    _write_doc(p, "Main-study pre-commitment 3: the X4 mitigation (Idea 86)", [
        "Committed after the X4 smoke check passed and before any X4 text is compressed for the study or any X4 "
        "answer is generated. It freezes X4's own modules (x4.py, protect.py) and its configuration section, "
        "records the smoke-check result and the SHA-256 of pre-commitments 1 and 2, whose frozen code X4 also "
        "uses (decisions log: generation pre-commitment split). X4 is exploratory. Any change after this point "
        "is logged in the decisions log and reported."], state, cfg)
    return state


def verify_x4(cfg: Config, require=()) -> None:
    p = x4_path(cfg)
    if not p.exists():
        raise PreregError(f"{p} not found: run ./run_main.sh precommit-x4 and commit it before any X4 run")
    old, cur = x4_frozen_state(cfg), _x4_state(cfg)
    _require(old, require, "prereg_x4.md", "addendum-x4")
    diffs = sorted(k for k in set(old) | set(cur) if k not in GEN_NOT_COMPARED and old.get(k) != cur.get(k))
    bad = compare_frozen("prereg_x4.md", "x4", old["frozen_sha256"], cur["frozen_sha256"], cfg)
    if diffs or bad:
        raise PreregError(f"X4 pre-commitment mismatch in {diffs + bad}; refusing to run. A change to a module or "
                          "setting it froze is logged in the decisions log and listed under frozen_changes as "
                          "'x4:<module or config key>'.")
