#!/usr/bin/env bash
# Rendering in one Slurm job instead of a CPU array: runs the same N render tasks as render_array.sbatch
# (task t of N writes shard t), P at a time on the job's CPU cores. Used for X1 on the GPU partition when the
# CPU partition's quota holds the CPU array (decisions log: X1 rendering fallback). Shards are the same as
# the array's, so render-collect is unchanged.
# Usage (via run_main.sh x1-render-gpu): sbatch ... slurm/render_multi.sbatch <N> <P> <idea86 render args...>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source cluster.env
export HF_HOME HF_HUB_OFFLINE NLTK_DATA="$NLP_DATA/nltk" STANZA_RESOURCES_DIR="$NLP_DATA/stanza"
export OMP_NUM_THREADS=2
NTASKS="$1"; PAR="$2"; shift 2
[ -z "${MODULES_render:-}" ] || module load $MODULES_render
source "$ENV_ROOT/env-render/bin/activate"
echo "job ${SLURM_JOB_ID:-local}: $NTASKS render tasks, $PAR at a time, on $(hostname) args=$*"
start=$(date +%s)
tag="logs/${SLURM_JOB_NAME:-render}_${SLURM_JOB_ID:-local}"
for t in $(seq 0 $((NTASKS - 1))); do
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 5; done
  ( python -m idea86 render --task "$t" --ntasks "$NTASKS" "$@" --config "${IDEA86_CONFIG:-configs/main.yaml}" \
      > "${tag}_task${t}.out" 2>&1 && touch "${tag}_task${t}.ok" ) &
done
wait
ok=$(ls "${tag}"_task*.ok 2>/dev/null | wc -l)
echo "runtime_seconds=$(( $(date +%s) - start )); tasks finished: $ok of $NTASKS (logs: ${tag}_task*.out)"
[ "$ok" -eq "$NTASKS" ]
