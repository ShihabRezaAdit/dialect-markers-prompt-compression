#!/usr/bin/env bash
# Main-study driver (Idea 86). Usage: ./run_main.sh <step> [options]
# CPU steps run in the current shell (login node); rendering goes to a Slurm CPU array, compression
# and mechanism scoring to one-GPU Slurm arrays (one task per shard), using cluster.env.
# The pilot is archived separately (git tag pilot-final); nothing here reads it.
# Steps, in order (README.md says who does what):
#   setup            create the five environments and lock their versions (login node, internet)
#   download         SQuAD validation, REAL-AAE (SHA-256 checked), MeetingBank-LLMCompressed, the three compressor models
#   warmup           fill the spaCy/NLTK/Stanza caches and render one sentence
#   test             run the unit tests (required by the pre-commitment)
#   items            freeze the E1 item lists (SQuAD validation, REAL-AAE study pairs, audit draw)
#   precommit        write prereg/prereg_main.md (then commit and push it)
#   render           write render jobs and submit the rendering array
#   render-collect   merge the rendering shards
#   audit-export     --sheet e1_audit, or --sheet e1_relabel (at least 7 days after the e1_audit import)
#   audit-import     --sheet e1_audit | e1_relabel (stops on any unknown or missing label)
#   audit-report     audit shares, strict D5 counts, re-label agreement
#   compress         write compression jobs and submit L1, L2 and SC as GPU arrays
#   compress-shard   re-submit one shard: ./run_main.sh compress-shard <L1|L2|SC> <index>
#   compress-collect merge the compression shards
#   analyze-e2       random control R, then retention, families and the E2 report
#   mech             submit the mechanism scorers L1, L2, SC as GPU arrays
#   mech-shard       re-submit one shard: ./run_main.sh mech-shard <L1|L2|SC> <index>
#   mech-analyze     MeetingBank counts, then the E5 tables and report
#   x5-render        X5 (exploratory): render the SAE side of the REAL-AAE tweets into AAVE (CPU array)
#   x5-render-collect  merge the X5 rendering shards
#   x5-compress      compress the rendered tweets with L1, L2, SC (GPU arrays)
#   x5-compress-collect  merge them and build R (matched to L2)
#   x5-analyze       rendered versus natural AAE, and the matched-feature check
#   --- second pre-commitment (generation; RUNBOOK in README.md) ---
#   download-gen     free-space check, the six answer models, SQuAD train (login node, internet)
#   setup-check      setup-check items and their L1 compression (1 GPU task)
#   setup-gen        setup check: each of M3, M4, M1F, M5F answers the 200 prompts twice (1 GPU task each)
#   setup-report     identical answers per model, pass flag, noise floor
#   e3-prompts       E3 and X6 prompts, primary set, checksums
#   precommit-gen    write prereg/prereg_gen.md for E3, E4, X6 (then commit and push it)
#   addendum-gen <text>  append a logged deviation to prereg_gen.md before it takes effect (then commit it)
#   x4-smoke         X4 smoke check: 20 passages x L1, L2, SC with markers protected (3 GPU tasks)
#   x4-smoke-report  all markers kept at their own position? keep rate within 0.05?
#   precommit-x4     write prereg/prereg_x4.md after the smoke check passes (then commit and push it)
#   gen <EXP> [MODEL...]  answer arrays: EXP = E3, E4, X4 or X6 (default models: E3/E4/X4 M1-M4, X6 M1F M5F)
#   gen-shard <EXP> <MODEL> <i>  re-submit one generation task (it resumes where it stopped)
#   e4               LL compression of the SAE passage per question (GPU arrays; e4-shard <i> re-runs one); then e4-collect
#   x4               protected compressions (GPU arrays); then x4-collect
#   addendum-x4 <text>  append a logged change to prereg_x4.md before it takes effect (then commit it)
#   x4b              X4b: random non-marker words protected (GPU arrays; x4b-shard <c> <i>); then x4b-collect
#   e6-items         ReDial vanilla pairs at the pinned revision (login node, internet)
#   e6               E6 compression (GPU arrays; e6-shard <c> <i>); then e6-collect; gen E6
#   analyze-e3 | analyze-e4 | analyze-x4 | analyze-x6 | analyze-e6 | analyze-x4b
#   l1-tail          analysis of E2's L1 outputs: compressed windows versus the uncompressed tail (1 GPU task)
#   x1-render        X1 (exploratory): render the SQuAD validation passages into Indian English (CPU array)
#   x1-render-gpu [nogpu]  fallback if the CPU array is held by the CPU quota: the same 32 render tasks in one job on
#                    the GPU partition (one GPU and 32 CPUs, 16 tasks at a time; 'nogpu': no GPU requested)
#   x1-render-collect  merge the X1 rendering shards (rendering methods, markers)
#   x1               compress the Indian English passages with L1, L2, SC (GPU arrays; x1-shard <c> <i>)
#   x1-compress-collect  merge them and build R (matched to L2); then analyze-x1
#   x5m              X5_E5a (exploratory): E5a scorers on the X5 rendered tweets (GPU arrays L1 4, L2 1, SC 4;
#                    x5m-shard <S> <i> re-runs one); then x5m-analyze (also the tie-averaged E5a Spearman)
#   --- robustness analyses (exploratory, added after the main experiments; decisions log 7 Dec 2026) ---
#   rob-a            A1-A4 and A6 from saved outputs on the login node (one core, low priority; env-stats); rob-a-slurm: one CPU job
#   rob-a5           A5: LLMLingua configuration check on 100 SAE passages (1 GPU task, env-compress)
#   rob-a-report     merge A1-A4, A6 and A5 into runs/ROB_A/results/rob_a.json and the report
#   rob-a7           A7: Delta_s with partial words counted as kept, same tweets and ReDial (login node, one core; env-stats)
#   rob-b-prepare    B1: random deletion matched to L1 (words, whole words) and SC (SQuAD, ReDial) and the prompts (env-stats)
#   rob-b-gen [SET] [MODEL...]  B1 answers (GPU arrays; SET squad|redial, default both; models M1-M4)
#   rob-b-gen-shard <SET> <MODEL> <i>  re-submit one B1 generation task (it resumes where it stopped)
#   rob-b-analyze    B1: each compressor minus its matched random deletion
#   rob-c            C1 and C2 from saved outputs (login node, one core; env-stats), and B1's saved generation speed
#   rob-c-prepare c3 | c4 [SC|L2]  C3 / C4 texts and prompts, with keep-count checks (login node, one core; C4 default SC)
#   rob-c-gen <SET> [MODEL...]  C3 / C4 answers (GPU arrays; SET c3_0.75, c3_0.33, c4_SC or c4_L2; models M1-M4)
#   rob-c-gen-shard <SET> <MODEL> <i>  re-submit one C3 / C4 generation task (it resumes where it stopped)
#   rob-c-analyze c3 | c4 [SC|L2]  C3: the two keep rates; C4: the projected choice of words
#   rob-c-speed      B1's saved generation speed (login node)
#   rob-c5-prepare | rob-c5-gen [MODEL...] | rob-c5-analyze   C5: ReDial integrated reasoning (gen: GPU arrays)
#   rob-c6-compress  C6: LongLLMLingua on AAVE passages with AAVE questions (GPU array); then rob-c6-collect,
#                    rob-c6-gen [MODEL...] (GPU arrays), rob-c6-analyze
#   rob-c56-shard <c5|c6> <MODEL> <i>   re-submit one C5 / C6 answer task; rob-c56-shard c6 LL <i>: one compression task
#   heldout-check    SQuAD train articles with no used paragraph, on the pinned copy (login node, env-gen)
#   rob-c9           C9: LongLLMLingua's broken words and gold answers (login node, one core)
#   rob-c7 <download|jobs|score|prepare|gen|analyze>   C7: RECOMP extractive, in this order (download: internet; score, gen: GPU)
#   rob-c8 <jobs|rewrite|collect|sc|prepare|gen|analyze>   C8: practical remedy for SC, in this order (rewrite, sc, gen: GPU)
#   rob-c789-gen <c7|c8|c8rd> <MODEL>   re-submit one answer task
#   --- held-out confirmatory test (prereg/prereg_heldout.md must be committed first) ---
#   heldout <cost|items|render|render-collect|compress|prepare|gen|analyze>   in this order (render: CPU array; heldout render-gpu
#                    runs the same tasks on the GPU partition's cores; compress, gen: GPU); re-run a step to resume it
#   --- AAE speaker annotation (exploratory; workbooks and key never go to GitHub) ---
#   annot-build [--instructions-writing F] [--instructions-checking F]   AAE_writing.xlsx, AAE_checking.xlsx and the secret key (runs/ANNOT/)
#   annot-import <writing|checking> <returned .xlsx>   import with checks (stops on any unknown, missing or altered value)
#   status           which outputs exist
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
[ -f cluster.env ] || { echo "cluster.env not found"; exit 1; }
# shellcheck disable=SC1091
source cluster.env
for v in PARTITION GPU_GRES ENV_ROOT HF_HOME NLP_DATA; do
  [ -n "${!v:-}" ] || { echo "cluster.env: $v is required"; exit 1; }
done
export HF_HOME HF_HUB_OFFLINE NLTK_DATA="$NLP_DATA/nltk" STANZA_RESOURCES_DIR="$NLP_DATA/stanza"
export PYTHONUNBUFFERED=1
export IDEA86_CONFIG="configs/main.yaml"
mkdir -p "$NLTK_DATA" "$STANZA_RESOURCES_DIR" logs
CFG="$IDEA86_CONFIG"

step="${1:-}"; shift || true
SHEET=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --sheet) SHEET="$2"; shift ;;
    *) ARGS+=("$1") ;;
  esac
  shift
done

act() {  # act <short env name>
  local v="MODULES_$1"; local m="${!v:-${MODULES:-}}"
  [ -z "$m" ] || module load $m
  source "$ENV_ROOT/env-$1/bin/activate"
}
ix() { python -m idea86 "$@" --config "$CFG"; }
qos() { local e=(); [ -n "${ACCOUNT:-}" ] && e+=(--account "$ACCOUNT"); [ -n "${QOS:-}" ] && e+=(--qos "$QOS"); echo "${e[@]}"; }

shards() {  # shards <section> <name>: number of shards in the config (the "shards: {...}" line of that section)
  awk -v sec="$1:" -v key="$2" '
    /^[^ #]/ { insec = ($1 == sec) }
    insec && /^  shards:/ { if (match($0, key ": *[0-9]+")) { s = substr($0, RSTART, RLENGTH); sub(/.*: */, "", s); print s; exit } }
  ' "$CFG"
}

gpu_array() {  # gpu_array <job-name> <array spec> <env> <idea86 args...>
  local name="$1" arr="$2" env="$3"; shift 3
  sbatch --parsable --job-name "$name" --partition "$PARTITION" --gres "$GPU_GRES" --array "$arr" \
    --cpus-per-task "$CPUS_PER_TASK" --mem "$MEM" --time "$TIME_GPU" $(qos) \
    --output "logs/%x_%A_%a.out" slurm/gpu_job.sbatch "$env" "$@"
}

cpu_array() {  # cpu_array <job-name> <ntasks>
  local name="$1" n="$2"; shift 2
  [ -n "${CPU_PARTITION:-}" ] || { echo "cluster.env: CPU_PARTITION is required for rendering"; exit 1; }
  sbatch --parsable --job-name "$name" --partition "$CPU_PARTITION" --array "0-$((n - 1))" \
    --cpus-per-task "$RENDER_CPUS" --mem "$RENDER_MEM" --time "$TIME_RENDER" $(qos) \
    --output "logs/%x_%A_%a.out" slurm/render_array.sbatch "$n" "$@"
}

script_gpu_array() {  # script_gpu_array <job-name> <array spec> <env> <script> <script args...>
  local name="$1" arr="$2" env="$3"; shift 3
  sbatch --parsable --job-name "$name" --partition "$PARTITION" --gres "$GPU_GRES" --array "$arr" \
    --cpus-per-task "$CPUS_PER_TASK" --mem "$MEM" --time "$TIME_GPU" $(qos) \
    --output "logs/%x_%A_%a.out" slurm/script_gpu_job.sbatch "$env" "$@"
}

envof() { [ "$1" = SC ] && echo sc || echo compress; }

case "$step" in
  setup)    bash scripts/setup_envs.sh ;;
  download) ( export HF_HUB_OFFLINE=0; act gen; ix download ) ;;
  warmup)   ( export HF_HUB_OFFLINE=0; act render; ix warmup-render )
            ( export HF_HUB_OFFLINE=0; act compress; ix warmup-compress ) ;;
  test)     ( act stats; ix test ) ;;
  items)    ( act gen; ix items ) ;;
  precommit) ( act stats; ix precommit ) ;;   # once only: prereg_main.md is frozen and never re-written
  render)   ( act stats; ix render-jobs )
            n=$(grep -E '^\s+array_tasks:' "$CFG" | awk '{print $2}')
            j=$(cpu_array ix_E1_render "$n")
            echo "submitted rendering array $j ($n tasks); when all finish: ./run_main.sh render-collect" ;;
  render-collect) ( act stats; ix render-collect ) ;;
  audit-export|audit-import)
            [ -n "$SHEET" ] || { echo "--sheet e1_audit or e1_relabel is required"; exit 1; }
            ( act stats; ix "$step" --sheet "$SHEET" ) ;;
  audit-report) ( act stats; ix audit-report ) ;;
  compress) ( act stats; ix compress-jobs )
            for c in L1 L2 SC; do
              n=$(shards compress $c)
              j=$(gpu_array "ix_E2_$c" "0-$((n - 1))" "$(envof $c)" compress --compressor $c --nshards "$n")
              echo "submitted $c: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh compress-collect" ;;
  compress-shard) c="${ARGS[0]:?compressor}"; i="${ARGS[1]:?shard index}"; n=$(shards compress "$c")
            j=$(gpu_array "ix_E2_$c" "$i" "$(envof "$c")" compress --compressor "$c" --nshards "$n")
            echo "submitted $c shard $i: job $j" ;;
  compress-collect) ( act stats; ix compress-collect ) ;;
  analyze-e2) ( act stats; ix random-control; ix analyze-e2 ) ;;
  mech)     for s in L1 L2 SC; do
              n=$(shards mechanism $s)
              j=$(gpu_array "ix_E5_$s" "0-$((n - 1))" "$(envof $s)" mech-score --scorer $s --nshards "$n")
              echo "submitted scorer $s: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh mech-analyze" ;;
  mech-shard) s="${ARGS[0]:?scorer}"; i="${ARGS[1]:?shard index}"; n=$(shards mechanism "$s")
            j=$(gpu_array "ix_E5_$s" "$i" "$(envof "$s")" mech-score --scorer "$s" --nshards "$n")
            echo "submitted scorer $s shard $i: job $j" ;;
  mech-analyze) ( act gen; ix mech-meetingbank ) && ( act stats; ix mech-analyze ) ;;
  x5-render) ( act stats; ix x5-render-jobs )
            n=$(grep -E '^\s+array_tasks:' "$CFG" | awk '{print $2}')
            j=$(cpu_array ix_X5_render "$n" --experiment X5)
            echo "submitted X5 rendering array $j ($n tasks); when all finish: ./run_main.sh x5-render-collect" ;;
  x5-render-collect) ( act stats; ix x5-render-collect ) ;;
  x5-compress) ( act stats; ix x5-compress-jobs )
            for c in L1 L2 SC; do
              n=$(shards x5 $c)
              j=$(gpu_array "ix_X5_$c" "0-$((n - 1))" "$(envof $c)" compress --compressor $c --nshards "$n" --experiment X5)
              echo "submitted X5 $c: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh x5-compress-collect" ;;
  x5-compress-collect) ( act stats; ix x5-compress-collect ) ;;
  x5-analyze) ( act stats; ix x5-analyze ) ;;
  download-gen) ( export HF_HUB_OFFLINE=0; act gen; ix download-gen ) ;;
  setup-check) ( export HF_HUB_OFFLINE=0; act gen; ix setup-items )
            j=$(gpu_array ix_SETUP_L1 0 compress compress --compressor L1 --nshards 1 --experiment SETUP)
            echo "submitted setup-check L1 compression: job $j; when done: ./run_main.sh setup-collect, then ./run_main.sh setup-gen" ;;
  setup-collect) ( act stats; ix setup-collect ) ;;
  setup-gen) models="${ARGS[*]:-M3 M4 M1F M5F}"
            for m in $models; do
              j=$(gpu_array "ix_SETUP_$m" 0 gen setup-generate --model "$m")
              echo "submitted setup check $m: job $j"
            done
            echo "when all finish: ./run_main.sh setup-report" ;;
  setup-report) ( act stats; ix setup-report ) ;;
  x4-smoke) ( act stats; ix x4-smoke-jobs )
            for c in L1 L2 SC; do
              j=$(gpu_array "ix_X4SMOKE_$c" 0 "$(envof $c)" compress --compressor $c --nshards 1 --experiment X4SMOKE)
              echo "submitted X4 smoke $c: job $j"
            done
            echo "when all finish: ./run_main.sh x4-smoke-report" ;;
  x4-smoke-report) ( act stats; ix x4-smoke-report ) ;;
  e3-prompts) ( act stats; ix e3-prompts ) ;;
  precommit-gen) ( act stats; ix precommit-gen ${ARGS[@]+"${ARGS[@]}"} ) ;;
  precommit-x4) ( act stats; ix precommit-x4 ${ARGS[@]+"${ARGS[@]}"} ) ;;
  addendum-gen) ( act stats; ix addendum-gen --decision "${ARGS[*]:?the decisions-log entry, in words}" ) ;;
  l1-tail)  j=$(gpu_array ix_L1TAIL 0 compress l1-tail)
            echo "submitted the L1 window analysis: job $j; report in runs/L1TAIL/report/L1_tail_report.md" ;;
  gen)      exp="${ARGS[0]:?experiment E3, E4, X4 or X6}"
            models="${ARGS[*]:1}"
            [ -n "$models" ] || { [ "$exp" = X6 ] && models="M1F M5F" || models="M1 M2 M3 M4"; }
            for m in $models; do
              n=$( (act stats; ix nshards --experiment "$exp" --model "$m") 2>/dev/null | tail -1)
              j=$(gpu_array "ix_${exp}_$m" "0-$((n - 1))" gen generate --experiment "$exp" --model "$m" --nshards "$n")
              echo "submitted $exp $m: array $j ($n shards)"
            done ;;
  gen-shard) exp="${ARGS[0]:?experiment}"; m="${ARGS[1]:?model}"; i="${ARGS[2]:?shard index}"
            n=$( (act stats; ix nshards --experiment "$exp" --model "$m") 2>/dev/null | tail -1)
            j=$(gpu_array "ix_${exp}_$m" "$i" gen generate --experiment "$exp" --model "$m" --nshards "$n")
            echo "submitted $exp $m shard $i: job $j" ;;
  e4)       ( act stats; ix e4-jobs )
            n=$( (act stats; ix nshards --experiment E4 --compressor LL) 2>/dev/null | tail -1)
            j=$(gpu_array ix_E4_LL "0-$((n - 1))" compress compress --compressor LL --nshards "$n" --experiment E4)
            echo "submitted E4 LL: array $j ($n shards); when done: ./run_main.sh e4-collect, then ./run_main.sh gen E4" ;;
  e4-shard) i="${ARGS[0]:?shard index}"   # re-run one E4 LL shard (for example after a node failure)
            n=$( (act stats; ix nshards --experiment E4 --compressor LL) 2>/dev/null | tail -1)
            j=$(gpu_array ix_E4_LL "$i" compress compress --compressor LL --nshards "$n" --experiment E4)
            echo "submitted E4 LL shard $i: job $j" ;;
  e4-collect) ( act stats; ix e4-collect ) ;;
  x4)       ( act stats; ix x4-jobs )
            for c in L1 L2 SC; do
              n=$( (act stats; ix nshards --experiment X4 --compressor $c) 2>/dev/null | tail -1)
              j=$(gpu_array "ix_X4_$c" "0-$((n - 1))" "$(envof $c)" compress --compressor $c --nshards "$n" --experiment X4)
              echo "submitted X4 $c: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh x4-collect, then ./run_main.sh gen X4" ;;
  x4-collect) ( act stats; ix x4-collect ) ;;
  addendum-x4) ( act stats; ix addendum-x4 --decision "${ARGS[*]:?the decisions-log entry, in words}" ) ;;
  e6-items) ( export HF_HUB_OFFLINE=0; act gen; ix e6-items ) ;;
  e6|x4b)   E=$( [ "$step" = e6 ] && echo E6 || echo X4B )
            ( act stats; ix "$step-jobs" )
            for c in L1 L2 SC; do
              n=$( (act stats; ix nshards --experiment "$E" --compressor $c) 2>/dev/null | tail -1)
              j=$(gpu_array "ix_${E}_$c" "0-$((n - 1))" "$(envof $c)" compress --compressor $c --nshards "$n" --experiment "$E")
              echo "submitted $E $c: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh $step-collect, then ./run_main.sh gen $E" ;;
  e6-shard|x4b-shard) E=$( [ "$step" = e6-shard ] && echo E6 || echo X4B )
            c="${ARGS[0]:?compressor}"; i="${ARGS[1]:?shard index}"
            n=$( (act stats; ix nshards --experiment "$E" --compressor "$c") 2>/dev/null | tail -1)
            j=$(gpu_array "ix_${E}_$c" "$i" "$(envof "$c")" compress --compressor "$c" --nshards "$n" --experiment "$E")
            echo "submitted $E $c shard $i: job $j" ;;
  e6-collect|x4b-collect) ( act stats; ix "$step" ) ;;
  analyze-e3|analyze-e4|analyze-x4|analyze-x6|analyze-e6|analyze-x4b) ( act stats; ix "$step" ) ;;
  status)   ( act stats; ix status ) ;;
  x1-render) ( act stats; ix x1-render-jobs )
            n=$(awk '/^x1:/{f=1} f && /^  render_tasks:/{print $2; exit}' "$CFG")
            j=$(cpu_array ix_X1_render "$n" --experiment X1)
            echo "submitted X1 rendering array $j ($n tasks); when all finish: ./run_main.sh x1-render-collect" ;;
  x1-render-gpu) ( act stats; ix x1-render-jobs )
            n=$(awk '/^x1:/{f=1} f && /^  render_tasks:/{print $2; exit}' "$CFG")
            g=(--gres "$GPU_GRES"); [ "${ARGS[0]:-}" = nogpu ] && g=()
            j=$(sbatch --parsable --job-name ix_X1_render_gpu --partition "$PARTITION" ${g[@]+"${g[@]}"} --cpus-per-task 32 \
                  --mem 128G --time 04:00:00 $(qos) --output "logs/%x_%j.out" slurm/render_multi.sbatch "$n" 16 --experiment X1)
            echo "submitted X1 rendering as one job $j on $PARTITION ($n tasks, 16 at a time); when done: ./run_main.sh x1-render-collect" ;;
  x1-render-collect|x1-compress-collect|analyze-x1) ( act stats; ix "$step" ) ;;
  x1)       ( act stats; ix x1-compress-jobs )
            for c in L1 L2 SC; do
              n=$( (act stats; ix nshards --experiment X1 --compressor $c) 2>/dev/null | tail -1)
              j=$(gpu_array "ix_X1_$c" "0-$((n - 1))" "$(envof $c)" compress --compressor $c --nshards "$n" --experiment X1)
              echo "submitted X1 $c: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh x1-compress-collect, then ./run_main.sh analyze-x1" ;;
  x1-shard) c="${ARGS[0]:?compressor}"; i="${ARGS[1]:?shard index}"
            n=$( (act stats; ix nshards --experiment X1 --compressor "$c") 2>/dev/null | tail -1)
            j=$(gpu_array "ix_X1_$c" "$i" "$(envof "$c")" compress --compressor "$c" --nshards "$n" --experiment X1)
            echo "submitted X1 $c shard $i: job $j" ;;
  x5m)      X5M=scripts/exploratory/x5_mechanism.py
            for s in L1 L2 SC; do
              n=$(case $s in L1) echo 4 ;; L2) echo 1 ;; SC) echo 4 ;; esac)
              j=$(script_gpu_array "ix_X5E5a_$s" "0-$((n - 1))" "$(envof $s)" "$X5M" score --scorer $s --nshards "$n")
              echo "submitted X5_E5a $s: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh x5m-analyze" ;;
  x5m-shard) s="${ARGS[0]:?scorer}"; i="${ARGS[1]:?shard index}"
            n=$(case $s in L1) echo 4 ;; L2) echo 1 ;; SC) echo 4 ;; esac)
            j=$(script_gpu_array "ix_X5E5a_$s" "$i" "$(envof "$s")" scripts/exploratory/x5_mechanism.py score --scorer "$s" --nshards "$n")
            echo "submitted X5_E5a $s shard $i: job $j" ;;
  x5m-analyze) ( act stats; python scripts/exploratory/x5_mechanism.py analyze ) ;;
  rob-a)    ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python scripts/exploratory/robustness_a.py cpu ) ;;
  rob-a-slurm) [ -n "${CPU_PARTITION:-}" ] || { echo "cluster.env: CPU_PARTITION is required"; exit 1; }
            m="${MODULES_stats:-${MODULES:-}}"
            j=$(sbatch --parsable --job-name ix_ROBA --partition "$CPU_PARTITION" --cpus-per-task 1 --mem 8G --time 01:00:00 $(qos) \
                  --output "logs/%x_%j.out" --wrap "cd '$HERE' && source cluster.env && ${m:+module load $m &&} source '$ENV_ROOT/env-stats/bin/activate' && export IDEA86_CONFIG=configs/main.yaml && python scripts/exploratory/robustness_a.py cpu")
            echo "submitted A1-A4 and A6 as CPU job $j; when done: ./run_main.sh rob-a5 (if not yet), then ./run_main.sh rob-a-report" ;;
  rob-a5)   j=$(script_gpu_array ix_ROBA5 0 compress scripts/exploratory/robustness_a.py a5)
            echo "submitted A5: job $j; when done: ./run_main.sh rob-a-report" ;;
  rob-a-report) ( act stats; python scripts/exploratory/robustness_a.py report ) ;;
  rob-a7)   ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python scripts/exploratory/robustness_a.py a7 ) ;;
  rob-b-prepare) ( act stats; python scripts/exploratory/robustness_b.py prepare ) ;;
  rob-b-gen) if [ "${ARGS[0]:-}" = squad ] || [ "${ARGS[0]:-}" = redial ]; then sets="${ARGS[0]}"; models="${ARGS[*]:1}"
            else sets="squad redial"; models="${ARGS[*]:-}"; fi
            [ -n "$models" ] || models="M1 M2 M3 M4"
            for set in $sets; do
              for m in $models; do
                n=$( (act stats; python scripts/exploratory/robustness_b.py nshards "$set" "$m") 2>/dev/null | tail -1)
                j=$(script_gpu_array "ix_ROBB_${set}_$m" "0-$((n - 1))" gen scripts/exploratory/robustness_b.py generate "$set" "$m" "$n")
                echo "submitted B1 $set $m: array $j ($n shards)"
              done
            done
            echo "when all finish: ./run_main.sh rob-b-analyze" ;;
  rob-b-gen-shard) set="${ARGS[0]:?set squad or redial}"; m="${ARGS[1]:?model}"; i="${ARGS[2]:?shard index}"
            n=$( (act stats; python scripts/exploratory/robustness_b.py nshards "$set" "$m") 2>/dev/null | tail -1)
            j=$(script_gpu_array "ix_ROBB_${set}_$m" "$i" gen scripts/exploratory/robustness_b.py generate "$set" "$m" "$n")
            echo "submitted B1 $set $m shard $i: job $j" ;;
  rob-b-analyze) ( act stats; python scripts/exploratory/robustness_b.py analyze ) ;;
  rob-c)    ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
              nice -n 10 python scripts/exploratory/robustness_c.py speed; nice -n 10 python scripts/exploratory/robustness_c.py cpu ) ;;
  rob-c-prepare|rob-c-analyze) w="${ARGS[0]:?c3 or c4}"; c=""; [ "$w" = c3 ] || c="${ARGS[1]:-SC}"
            ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
              nice -n 10 python scripts/exploratory/robustness_c.py "${step#rob-c-}" "$w" $c ) ;;
  rob-c-gen) set="${ARGS[0]:?set, e.g. c4_SC}"; models="${ARGS[*]:1}"; [ -n "$models" ] || models="M1 M2 M3 M4"
            [ -f "runs/ROB_C/prompts_$set.jsonl" ] || { echo "runs/ROB_C/prompts_$set.jsonl not found: run rob-c-prepare first"; exit 1; }
            for m in $models; do
              n=$( (act stats; python scripts/exploratory/robustness_c.py nshards "$set" "$m") 2>/dev/null | tail -1)
              j=$(script_gpu_array "ix_ROBC_${set}_$m" "0-$((n - 1))" gen scripts/exploratory/robustness_c.py generate "$set" "$m" "$n")
              echo "submitted $set $m: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh rob-c-analyze (c3 needs both rates)" ;;
  rob-c-gen-shard) set="${ARGS[0]:?set}"; m="${ARGS[1]:?model}"; i="${ARGS[2]:?shard index}"
            n=$( (act stats; python scripts/exploratory/robustness_c.py nshards "$set" "$m") 2>/dev/null | tail -1)
            j=$(script_gpu_array "ix_ROBC_${set}_$m" "$i" gen scripts/exploratory/robustness_c.py generate "$set" "$m" "$n")
            echo "submitted $set $m shard $i: job $j" ;;
  rob-c-speed) ( act stats; python scripts/exploratory/robustness_c.py speed ) ;;
  rob-c5-prepare|rob-c5-analyze|rob-c6-collect|rob-c6-analyze) w="${step#rob-}"
            ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
              nice -n 10 python scripts/exploratory/robustness_c56.py "${w#*-}" "${w%%-*}" ) ;;
  rob-c6-compress) ( act stats; python scripts/exploratory/robustness_c56.py jobs c6 )
            n=$( (act stats; python scripts/exploratory/robustness_c56.py nshards compress LL) 2>/dev/null | tail -1)
            j=$(script_gpu_array ix_ROBC_c6_LL "0-$((n - 1))" compress scripts/exploratory/robustness_c56.py compress c6 "$n")
            echo "submitted C6 LongLLMLingua: array $j ($n shards); when done: ./run_main.sh rob-c6-collect" ;;
  rob-c5-gen|rob-c6-gen) set="${step#rob-}"; set="${set%-gen}"; models="${ARGS[*]:-}"; [ -n "$models" ] || models="M1 M2 M3 M4"
            [ -f "runs/ROB_C/prompts_$set.jsonl" ] || { echo "runs/ROB_C/prompts_$set.jsonl not found: prepare it first"; exit 1; }
            for m in $models; do
              n=$( (act stats; python scripts/exploratory/robustness_c56.py nshards "$set" "$m") 2>/dev/null | tail -1)
              j=$(script_gpu_array "ix_ROBC_${set}_$m" "0-$((n - 1))" gen scripts/exploratory/robustness_c56.py generate "$set" "$m" "$n")
              echo "submitted $set $m: array $j ($n shards)"
            done
            echo "when all finish: ./run_main.sh rob-$set-analyze" ;;
  rob-c56-shard) set="${ARGS[0]:?c5 or c6}"; m="${ARGS[1]:?model or LL}"; i="${ARGS[2]:?shard index}"
            if [ "$m" = LL ]; then
              n=$( (act stats; python scripts/exploratory/robustness_c56.py nshards compress LL) 2>/dev/null | tail -1)
              j=$(script_gpu_array ix_ROBC_c6_LL "$i" compress scripts/exploratory/robustness_c56.py compress c6 "$n")
            else
              n=$( (act stats; python scripts/exploratory/robustness_c56.py nshards "$set" "$m") 2>/dev/null | tail -1)
              j=$(script_gpu_array "ix_ROBC_${set}_$m" "$i" gen scripts/exploratory/robustness_c56.py generate "$set" "$m" "$n")
            fi
            echo "submitted $set $m shard $i: job $j" ;;
  heldout-check) ( act gen; python scripts/exploratory/robustness_c56.py heldout-check ) ;;
  rob-c9)   ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
              nice -n 10 python scripts/exploratory/robustness_c789.py c9 ) ;;
  rob-c7|rob-c8) w="${step#rob-}"; sub="${ARGS[0]:?step, e.g. jobs}"; S=scripts/exploratory/robustness_c789.py
            case "$w-$sub" in
              c7-download) ( export HF_HUB_OFFLINE=0; act compress; python $S c7-download ) ;;
              c7-jobs) ( act compress; export OMP_NUM_THREADS=1; nice -n 10 python $S c7-jobs ) ;;
              c7-score) echo "submitted C7 scoring: job $(script_gpu_array ix_ROBC_c7_score 0 compress $S c7-score)" ;;
              c8-rewrite) echo "submitted C8 rewriting (M2): job $(script_gpu_array ix_ROBC_c8_rewrite 0 gen $S c8-rewrite)" ;;
              c8-sc) echo "submitted C8 SC on the rewrites: job $(script_gpu_array ix_ROBC_c8_SC 0 sc $S c8-sc)" ;;
              c7-prepare|c7-analyze|c8-jobs|c8-collect|c8-prepare|c8-analyze)
                ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python $S "$w-$sub" ) ;;
              c7-gen|c8-gen) sets=c7; [ "$w" = c7 ] || sets="c8 c8rd"
                for set in $sets; do
                  [ -f "runs/ROB_C/prompts_$set.jsonl" ] || { echo "runs/ROB_C/prompts_$set.jsonl not found: run $step prepare first"; exit 1; }
                  for m in M1 M2 M3 M4; do
                    echo "submitted $set $m: job $(script_gpu_array "ix_ROBC_${set}_$m" 0 gen $S generate "$set" "$m" 1)"
                  done
                done
                echo "when all finish: ./run_main.sh $step analyze" ;;
              *) echo "unknown step $step $sub"; exit 1 ;;
            esac ;;
  rob-c789-gen) set="${ARGS[0]:?set}"; m="${ARGS[1]:?model}"
            echo "submitted $set $m: job $(script_gpu_array "ix_ROBC_${set}_$m" 0 gen scripts/exploratory/robustness_c789.py generate "$set" "$m" 1)" ;;
  annot-build) ( act stats; python scripts/exploratory/speaker_annotation.py build ${ARGS[@]+"${ARGS[@]}"} ) ;;
  annot-import) ( act stats; python scripts/exploratory/speaker_annotation.py import ${ARGS[@]+"${ARGS[@]}"} ) ;;
  heldout)  sub="${ARGS[0]:?step, e.g. cost}"; S=scripts/heldout.py; N=64
            case "$sub" in
              items) ( act gen; python $S items ) ;;
              cost|render-collect|prepare|analyze) ( act stats; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python $S "$sub" ) ;;
              render|render-gpu) [ -f runs/HELDOUT/render/jobs.jsonl ] || { echo "run ./run_main.sh heldout items first"; exit 1; }
                if [ "$sub" = render ]; then
                  j=$(sbatch --parsable --job-name ix_HELDOUT_render --partition "$CPU_PARTITION" --array "0-$((N - 1))" --cpus-per-task 1 --mem "$RENDER_MEM" \
                        --time "$TIME_RENDER" $(qos) --output "logs/%x_%A_%a.out" slurm/heldout_render.sbatch "$N" 1)
                else
                  j=$(sbatch --parsable --job-name ix_HELDOUT_render --partition "$PARTITION" --gres "$GPU_GRES" --cpus-per-task 16 --mem 128G \
                        --time "$TIME_RENDER" $(qos) --output "logs/%x_%j.out" slurm/heldout_render.sbatch "$N" 16)
                fi
                echo "submitted held-out rendering: job $j; when done: ./run_main.sh heldout render-collect" ;;
              compress) echo "submitted held-out SC: job $(script_gpu_array ix_HELDOUT_SC 0 sc $S compress)" ;;
              gen) models="${ARGS[*]:1}"; [ -n "$models" ] || models="M1 M2 M3 M4"
                for m in $models; do echo "submitted held-out answers $m: job $(script_gpu_array "ix_HELDOUT_$m" 0 gen $S generate "$m" 1)"; done
                echo "when all finish: ./run_main.sh heldout analyze" ;;
              *) echo "unknown step heldout $sub"; exit 1 ;;
            esac ;;
  *) sed -n '2,89p' "$0"; exit 1 ;;
esac
