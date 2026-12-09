# Does Prompt Compression Remove Dialect Markers? Main study (Idea 86)

Code for the main study defined in `Research Proposals/Internal_Execution_Plan` (binding) and
`Professor_Proposal`. Every value the plans fix lives in `configs/main.yaml`; nothing is chosen at
run time. The pilot P0 is complete and archived: its exact state is the git tag `pilot-final`, its
pilot-only files are in `pilot/`, and its outputs on the cluster are in `runs/pilot_archive/`. The
main study never reads any of them: `src/idea86/isolation.py` refuses every such file access, and
`tests/test_isolation.py` fails if any main-study step opens one.

## What runs now (must-have tier)

| Experiment | What | Where | Outputs |
|---|---|---|---|
| E1 | SQuAD v1.1 validation (2,067 paragraphs, 10,570 questions) rendered into AAVE with the meaning-preserving feature subset; 150-pair audit, 20 pairs re-labeled at least 7 days later | CPU array (64 tasks), you | `runs/E1/` |
| E2 | Retention: SQuAD AAVE and the 17,279 non-pilot REAL-AAE pairs, keep rates 0.75, 0.5, 0.33, compressors L1, L2, SC and R (matched to L2) | GPU arrays (L1 24, L2 8, SC 16 shards) | `runs/E2/` |
| E5a | Mechanism (exploratory): each compressor's own token scores and LLMLingua-2's training data (MeetingBank-LLMCompressed), related to survival | GPU arrays (L1 8, L2 2, SC 8 shards), CPU | `runs/E5/` |

Confirmatory family F1: Delta_s for L1, L2 and SC on SQuAD AAVE at keep rate 0.5 (Holm); REAL-AAE
is the replication family; H1c: the 90% interval of R lies inside +-0.03. The should-have tier
(E3 accuracy and flips, CoQA, E4, E6) is added after the must-have runs.

## Order

All steps go through `./run_main.sh <step>` on the ARCC2 login node (see the step list at the top
of the script): `setup` (once), `download`, `warmup`, `test`, `items`, `precommit` (commit and push
`prereg/prereg_main.md`), then `render`, `render-collect`, `audit-export --sheet e1_audit`, your
labels, `audit-import --sheet e1_audit`, `compress`, `compress-collect`, `analyze-e2`, `mech`,
`mech-analyze`, and after at least 7 days `audit-export --sheet e1_relabel`, `audit-import --sheet
e1_relabel`, `audit-report`. `./run_main.sh status` shows which outputs exist. Rendering, compression
and scoring verify the pre-commitment first and refuse to start if anything differs.

`prereg/prereg_main.md` is written once and never re-written. Every step (except `test`) splits its
code hash into one SHA-256 per module, taken from the git commit it records, and checks that the
modules and configuration sections used by E1, E2, E5a and X5 are byte-identical to that commit. A
difference stops the run unless `frozen_changes` in `configs/main.yaml` lists it with its
decisions-log entry; it is then reported as a change to finished experiments. The baseline is saved
to `runs/setup/frozen_baseline.json` (so compute nodes need no git) and re-checked against
prereg_main.md each time. Code written later is recorded only in `prereg/prereg_gen.md`.

## Second and third pre-commitments (generation)

E3 (accuracy and flips, with E5b), E4 (the realistic arm) and X6 (scale and precision) are frozen by
`prereg/prereg_gen.md`, written after the setup check and committed before any answer is generated. It
records one SHA-256 per module and per configuration section, and every E3, E4 and X6 step checks them.
X4 (marker protection) has its own pre-commitment, `prereg/prereg_x4.md`, written after the X4 smoke
check passes, so X4 does not hold up E3. Order: `download-gen`, `setup-check`, `setup-collect`,
`setup-gen`, `setup-report`, `e3-prompts`, `test`, `precommit-gen`; then `gen E3`, `e4` / `e4-collect` /
`gen E4`, `gen X6`. X4: `x4-smoke`, `x4-smoke-report`, `test`, `precommit-x4`, then `x4` / `x4-collect` /
`gen X4`. Then the `analyze-*` steps. A generation task appends its answers as it goes; a task stopped by
the time limit is re-submitted with `gen-shard` and resumes.

A change to a value `prereg_gen.md` froze is recorded first as an addendum (`addendum-gen <decisions-log entry>`),
appended to the file and committed before any run that uses the new value; the original text is never edited.

E6 (ReDial) is added to `prereg_gen.md` by addendum 2 and X4b (random words protected instead of markers)
to `prereg_x4.md` by its addendum 1, each committed before the run: `e6-items`, `addendum-gen`, then `e6`,
`e6-collect`, `gen E6`, `analyze-e6`; `addendum-x4`, then `x4b`, `x4b-collect`, `gen X4B`, `analyze-x4b`.

Addendum 3 freezes the E6 correction (only ReDial's problem text is compressed, its template kept; the logic
fallback uses each item's own answer set) and X1 (Indian English retention) before either runs. The first E6
run is moved to `runs/E6_v1` and kept; the re-run uses `e6`, `e6-collect`, `gen E6`, `analyze-e6` as before.
X1: `x1-render`, `x1-render-collect`, `x1`, `x1-compress-collect`, `analyze-x1` (SAE twins are read from `runs/E2`).
If the CPU array is held by the CPU quota, `x1-render-gpu` (or `x1-render-gpu nogpu`) runs the same rendering tasks in
one job on the GPU partition. The X4 and X4b checks hash `prereg_gen.md` only through addendum 2, so later generation
addenda do not stop them.

`l1-tail` is an analysis of E2's L1 outputs only (which words fall in llmlingua's compressed windows and
which in the uncompressed tail); it writes to `runs/L1TAIL` and changes nothing in E2.

Source texts, rendered texts and annotation sheets are never committed; they move by scp.

## Exploratory read-only analyses (decisions log, December 2026)

Run from the repository root with env-stats active, after `git pull`. Each reads only saved outputs,
writes to a new folder and refuses to run if that folder is not empty.

- `python scripts/exploratory/e3_vs_random.py`: passage-only compression, each compressor (L1, L2, SC)
  minus random deletion for Delta_phi and Delta_gamma per model, from the saved E3 answers; R's own values
  beside each difference -> `runs/E3_vsR/`.
- `python scripts/exploratory/answer_survival.py`: gold-answer survival in the saved compressed SAE and
  AAVE passages (L1, L2, SC, R at 0.5), and the corrected E6 run's share of math problems with every number
  kept -> `runs/E3_survival/`.

## Exploratory scorer analysis on the X5 rendered tweets (decisions log, 5 December 2026)

`scripts/exploratory/x5_mechanism.py` runs the E5a scorer analysis on the X5 rendered tweets, with natural
AAE on the same 14,980 tweets beside it, and adds the tie-averaged Spearman correlation next to E5a's
(also for the original E5a results, read-only; `runs/E5/` is not changed). It needs GPU scoring:
`./run_main.sh x5m` (arrays L1 4, L2 1, SC 4; `x5m-shard <S> <i>` re-runs one), then
`./run_main.sh x5m-analyze` -> `runs/X5_E5a/`.

## Robustness analyses (decisions log, 7 December 2026; exploratory, added after the main experiments)

`scripts/exploratory/robustness_a.py` and `scripts/exploratory/robustness_b.py`, with `tests/test_robustness.py`. They read saved
outputs, write only under `runs/ROB_A/` and `runs/ROB_B/`, and stop unless they reproduce the reported results they build on. Each
analysis writes once. No frozen module or setting is changed; parameters live in the scripts.

Part A (saved outputs; only A5 needs a GPU):

- `./run_main.sh rob-a`: A1 alternative scoring, A2 marker survival by feature, A3 audited pairs, A4 flips by whether the uncompressed
  answer was correct, A6 broken words (login node, one core, a few minutes; `rob-a-slurm` runs it as one CPU job).
- `./run_main.sh rob-a5`: A5, the LLMLingua call against the package and README defaults on 100 passages (one GPU task).
- `./run_main.sh rob-a-report`: merges A1 to A6 into `runs/ROB_A/results/rob_a.json` and `runs/ROB_A/report/ROB_A_report.md`.
- `./run_main.sh rob-a7`: A7, marker survival with partial words counted as kept (needs the X5, E6 and E2 results) ->
  `runs/ROB_A/results/a7.json`, `runs/ROB_A/report/ROB_A7_report.md`.

Part B (B1: random deletion matched to L1's output length, to the whole words L1 kept, and to SC's output length; RL1, RL1W, RSC):

- `./run_main.sh rob-b-prepare`: the matched texts and prompts, with a keep-count check.
- `./run_main.sh rob-b-gen [squad|redial] [models]`: the answers (GPU arrays); `rob-b-gen-shard <set> <model> <i>` re-submits one task,
  which resumes where it stopped.
- `./run_main.sh rob-b-analyze`: each compressor minus its matched random deletion -> `runs/ROB_B/results/rob_b.json`,
  `runs/ROB_B/report/ROB_B_report.md`.

Part C (decisions log, 8 December 2026): `scripts/exploratory/robustness_c.py`, with `tests/test_robustness_c.py`; SQuAD; writes only
under `runs/ROB_C/`.

- `./run_main.sh rob-c`: C1 (all-questions results, flips by kind) and C2 (audited pairs both annotators labelled content-preserving),
  from saved outputs -> `runs/ROB_C/results/c1_c2.json`, `runs/ROB_C/report/ROB_C1_C2_report.md`.
- `./run_main.sh rob-c-prepare c3`, `rob-c-gen c3_0.75`, `rob-c-gen c3_0.33`, `rob-c-analyze c3`: C3, answers at keep rates 0.75 and
  0.33 with random deletion of each compressor's own length.
- `./run_main.sh rob-c-prepare c4 SC`, `rob-c-gen c4_SC`, `rob-c-analyze c4 SC` (then L2): C4, the SAE choice of words projected
  onto the AAVE passage at 0.5 (an oracle), with random deletion of the same length and a format control.
- `scripts/exploratory/robustness_c56.py`, with `tests/test_robustness_c56.py`: `rob-c5-prepare`, `rob-c5-gen`, `rob-c5-analyze` (C5,
  ReDial integrated reasoning, graded with ReDial's own code, ported in `redial_time.py`); `rob-c6-compress`, `rob-c6-collect`,
  `rob-c6-gen`, `rob-c6-analyze` (C6, LongLLMLingua on AAVE passages with AAVE questions); `heldout-check` (SQuAD train articles with
  no used paragraph).
- `scripts/exploratory/robustness_c789.py`, with `tests/test_robustness_c789.py`: `rob-c9` (C9, broken words and gold answers under
  LongLLMLingua); `rob-c7 <step>` (C7, RECOMP's extractive compressor, `fangyuan/nq_extractive_compressor` at a pinned revision); `rob-c8
  <step>` (C8, SC's words chosen on a model's SAE rewrite and projected onto the original text).

## Held-out confirmatory test

`prereg/prereg_heldout.md` is the plan; `scripts/heldout.py` runs it on SQuAD train articles no experiment used and writes only under
`runs/HELDOUT/`. Every step stops if the code or settings differ from the plan. `./run_main.sh heldout <step>`: `cost`, `items`, `render`
(or `render-gpu`), `render-collect`, `compress`, `prepare`, `gen`, `analyze`.
Outputs: `runs/HELDOUT/results/heldout.json` and `runs/HELDOUT/report/HELDOUT_report.md`; C7 to C9 write `c7.json`, `c8.json`, `c9.json` and their
reports under `runs/ROB_C/`. The C8 step `analyze` can be repeated at no cost (no new answers).

## E1 audit agreement (decisions log, 4 December 2026)

`python scripts/e1_agreement.py [--out FOLDER]` (env-stats, after the re-label import): annotator 1's original labels
against annotator 1's re-label (20 pairs) and against annotator 2 (150 pairs), both independent volunteer annotators; per label agreement, Cohen's kappa, Gwet's AC1,
linear-weighted kappa for FLUENCY, YES rates with Wilson intervals -> `runs/E1_agreement/`. Read-only; the original
labels stay the primary audit.
