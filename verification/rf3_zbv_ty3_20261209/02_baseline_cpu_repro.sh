#!/usr/bin/env bash
set -euo pipefail

ROOT="${TY3_TEST_ROOT:-/mnt/sfs/zengzhengpeng/project_run_staging/biliverdin_20261119_ty3/astrolabe_zbv_ty3_preflight_20261209}"
case "$ROOT" in
  */astrolabe_zbv_ty3_preflight_20261209) ;;
  *)
    echo "refusing non-preflight TY3 root: $ROOT" >&2
    exit 2
    ;;
esac
SOURCE="$ROOT/source"
STARTUP_DEPS="${STARTUP_DEPS:-/mnt/sfs/zengzhengpeng/scientific-tool-runtimes/uplift-astrolabe-20261120/startup-deps}"
CLI_PY="${CLI_PY:-/mnt/sfs/zengzhengpeng/project_run_staging/biliverdin_20261119_ty3/project/closed-loop-t03/runtime-venv/bin/python}"
CONFIG="$ROOT/config/baseline_cpu_repro.json"
EVIDENCE="$ROOT/evidence/baseline"
RUN_DIR="$ROOT/runs/baseline-cpu-repro"
RAW_DIR="$ROOT/runs/baseline-cpu-repro-raw"

mkdir -p "$EVIDENCE"
rm -rf "$RUN_DIR" "$RAW_DIR"

cat > "$EVIDENCE/command.txt" <<EOF
cd $SOURCE
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu PYTHONPATH=$SOURCE:$STARTUP_DEPS $CLI_PY -P -m astrolabe run --standalone $CONFIG --no-chdir
EOF

set +e
start_epoch=$(date +%s)
timeout 180s env \
  CUDA_VISIBLE_DEVICES= \
  JAX_PLATFORMS=cpu \
  PYTHONPATH="$SOURCE:$STARTUP_DEPS" \
  "$CLI_PY" -P -m astrolabe run --standalone "$CONFIG" --no-chdir \
  > "$EVIDENCE/stdout.log" 2> "$EVIDENCE/stderr.log"
rc=$?
end_epoch=$(date +%s)
set -e
printf '%s\n' "$rc" > "$EVIDENCE/exit_code.txt"
printf '%s\n' "$((end_epoch - start_epoch))" > "$EVIDENCE/wall_seconds.txt"
printf '%s\n' "$(cat "$SOURCE/SOURCE_COMMIT")" > "$EVIDENCE/source_commit.txt"

printf 'baseline_rc=%s\n' "$rc"
sed -n '1,140p' "$EVIDENCE/stderr.log"

if [[ "$rc" -ne 2 ]]; then
  echo 'expected baseline CLI exit 2' >&2
  exit 1
fi
if ! grep -Fq 'pipeline_init.py' "$EVIDENCE/stderr.log"; then
  echo 'expected pipeline_init.py traceback' >&2
  exit 1
fi
if ! grep -Fq 'nonstandard_residues is not supported by these stage evaluators: RF3=rf3' "$EVIDENCE/stderr.log"; then
  echo 'expected exact nonstandard RF3 rejection' >&2
  exit 1
fi

