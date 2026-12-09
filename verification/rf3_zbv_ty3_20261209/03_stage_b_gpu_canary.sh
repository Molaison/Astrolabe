#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" != "--confirm-gpu" ]]; then
  cat >&2 <<'EOF'
Refusing to start GPU work without --confirm-gpu.
Usage: 03_stage_b_gpu_canary.sh --confirm-gpu SOURCE_ROOT GPU_INDEX
EOF
  exit 2
fi
SOURCE="${2:?candidate Astrolabe source root required}"
GPU_INDEX="${3:?idle GPU index required}"
ROOT="${TY3_TEST_ROOT:-/mnt/sfs/zengzhengpeng/project_run_staging/biliverdin_20261119_ty3/astrolabe_zbv_ty3_preflight_20261209}"
case "$ROOT" in
  */astrolabe_zbv_ty3_preflight_20261209) ;;
  *)
    echo "refusing non-preflight TY3 root: $ROOT" >&2
    exit 2
    ;;
esac
STARTUP_DEPS="${STARTUP_DEPS:-/mnt/sfs/zengzhengpeng/scientific-tool-runtimes/uplift-astrolabe-20261120/startup-deps}"
CLI_PY="${CLI_PY:-/mnt/sfs/zengzhengpeng/project_run_staging/biliverdin_20261119_ty3/project/closed-loop-t03/runtime-venv/bin/python}"
CONFIG="${CONFIG:-$ROOT/config/stage_b_b60454c7.json}"
RUN_DIR="$ROOT/runs/stage-b-gpu${GPU_INDEX}-$(date +%Y%m%dT%H%M%S)"
EVIDENCE="$RUN_DIR/evidence"

free_mib=$(nvidia-smi --id="$GPU_INDEX" --query-gpu=memory.free --format=csv,noheader,nounits)
used_mib=$(nvidia-smi --id="$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits)
if [[ "$free_mib" -lt 40000 ]]; then
  echo "GPU $GPU_INDEX has only ${free_mib} MiB free; refusing to start" >&2
  exit 2
fi

if [[ -e "$RUN_DIR" ]]; then
  echo "run directory already exists: $RUN_DIR" >&2
  exit 2
fi
mkdir -p "$EVIDENCE"
cp "$CONFIG" "$EVIDENCE/effective_request_config.json"
source_commit=$(cat "$SOURCE/SOURCE_COMMIT" 2>/dev/null || git -C "$SOURCE" rev-parse HEAD)
{
  echo "source=$SOURCE"
  echo "source_commit=$source_commit"
  echo "gpu_index=$GPU_INDEX"
  echo "gpu_free_mib_at_start=$free_mib"
  echo "gpu_used_mib_at_start=$used_mib"
  nvidia-smi --id="$GPU_INDEX" --query-gpu=index,name,uuid,memory.total,memory.used,memory.free --format=csv,noheader
  echo "config=$CONFIG"
  echo "started_at=$(date -Is)"
} > "$EVIDENCE/environment.txt" 2>&1

cat > "$EVIDENCE/command.txt" <<EOF
CUDA_VISIBLE_DEVICES=$GPU_INDEX PYTHONPATH=$SOURCE:$STARTUP_DEPS $CLI_PY -P -m astrolabe run --standalone $CONFIG --no-chdir --overrides 'steps=2 out_dir=$RUN_DIR/output raw_model_results_dir=$RUN_DIR/raw'
EOF

(
  while true; do
    nvidia-smi --id="$GPU_INDEX" --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits \
      >> "$EVIDENCE/gpu_samples.csv" 2>/dev/null || true
    sleep 2
  done
) &
monitor_pid=$!

set +e
start_epoch=$(date +%s)
timeout 900s env \
  CUDA_VISIBLE_DEVICES="$GPU_INDEX" \
  PYTHONPATH="$SOURCE:$STARTUP_DEPS" \
  "$CLI_PY" -P -m astrolabe run \
    --standalone "$CONFIG" \
    --no-chdir \
    --overrides "steps=2 out_dir=$RUN_DIR/output raw_model_results_dir=$RUN_DIR/raw" \
    > "$EVIDENCE/stdout.log" 2> "$EVIDENCE/stderr.log"
rc=$?
end_epoch=$(date +%s)
set -e
kill "$monitor_pid" 2>/dev/null || true
wait "$monitor_pid" 2>/dev/null || true
printf '%s\n' "$rc" > "$EVIDENCE/exit_code.txt"
printf '%s\n' "$((end_epoch - start_epoch))" > "$EVIDENCE/wall_seconds.txt"
printf 'finished_at=%s\n' "$(date -Is)" >> "$EVIDENCE/environment.txt"
nvidia-smi --id="$GPU_INDEX" --query-gpu=index,name,uuid,memory.total,memory.used,memory.free --format=csv,noheader \
  >> "$EVIDENCE/environment.txt" 2>&1

exit "$rc"

