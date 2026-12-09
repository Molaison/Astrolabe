#!/usr/bin/env bash
set -euo pipefail

ROOT="${TY3_TEST_ROOT:-/mnt/sfs/zengzhengpeng/project_run_staging/biliverdin_20261119_ty3/astrolabe_zbv_ty3_preflight_20261209}"
RF3_REPO="${RF3_REPO:-/mnt/sfs/zengzhengpeng/gitrepo/foundry}"
STARTUP_DEPS="${STARTUP_DEPS:-/mnt/sfs/zengzhengpeng/scientific-tool-runtimes/uplift-astrolabe-20261120/startup-deps}"
CLI_PY="${CLI_PY:-/mnt/sfs/zengzhengpeng/project_run_staging/biliverdin_20261119_ty3/project/closed-loop-t03/runtime-venv/bin/python}"
RF3_PY="${RF3_PY:-$RF3_REPO/.venv/bin/python}"
RF3_CHECKPOINT="${RF3_CHECKPOINT:-/mnt/sfs/zengzhengpeng/.foundry/checkpoints/rf3_foundry_01_24_latest_remapped.ckpt}"
AF3_SIF="${AF3_SIF:-/mnt/sfs/zengzhengpeng/astrolabe_controlled_af3/runtime/GuidedHallucination_af3_licensed_a13_20260722.sif}"
APPTAINER="${APPTAINER:-/mnt/sfs/zengzhengpeng/.local/bin/apptainer}"

EVIDENCE="$ROOT/evidence"
mkdir -p "$EVIDENCE"

{
  echo "hostname=$(hostname)"
  echo "user=$(id -un)"
  echo "timestamp=$(date -Is)"
  echo "kernel=$(uname -srmo)"
  echo "source_commit=$(cat "$ROOT/source/SOURCE_COMMIT")"
  echo "source_tree=$ROOT/source"
  echo "cli_python=$CLI_PY"
  "$CLI_PY" -c 'import sys; print("cli_python_version=" + ".".join(map(str, sys.version_info[:3])))'
  echo "startup_deps=$STARTUP_DEPS"
  env PYTHONPATH="$STARTUP_DEPS" "$CLI_PY" -c 'import jsonschema, omegaconf, hydra, yaml, numpy, pandas, scipy; print("cli_deps=jsonschema,omegaconf,hydra,yaml,numpy,pandas,scipy OK")'
  echo "rf3_python=$RF3_PY"
  "$RF3_PY" -c 'import sys; print("rf3_python_version=" + ".".join(map(str, sys.version_info[:3])))'
  echo "rf3_repo=$RF3_REPO"
  rf3_version=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$RF3_REPO/models/rf3/src/rf3/__init__.py")
  echo "rf3_package_version=$rf3_version"
  stat -c 'rf3_package_init=%F bytes=%s mtime=%y path=%n' "$RF3_REPO/models/rf3/src/rf3/__init__.py"
  stat -c 'rf3_engine=%F bytes=%s mtime=%y path=%n' "$RF3_REPO/models/rf3/src/rf3/inference_engines/rf3.py"
  echo "rf3_checkpoint=$RF3_CHECKPOINT"
  stat -c 'rf3_checkpoint=%F bytes=%s mode=%A mtime=%y path=%n' "$RF3_CHECKPOINT"
  if [[ -r "$RF3_CHECKPOINT" ]]; then echo 'rf3_checkpoint_readable=yes'; else echo 'rf3_checkpoint_readable=no'; fi
  echo "apptainer=$APPTAINER"
  "$APPTAINER" --version
  echo "af3_sif=$AF3_SIF"
  stat -c 'af3_sif=%F bytes=%s mode=%A mtime=%y path=%n' "$AF3_SIF"
  timeout 30s "$APPTAINER" inspect --labels "$AF3_SIF" 2>&1 || echo "apptainer_inspect_exit=$?"
  echo
  echo '== staged inputs =='
  for path in \
    "$ROOT/inputs/ZBV.cif" \
    "$ROOT/inputs/ZBV_conformer.cif" \
    "$ROOT/inputs/no_opi_step80__12_Zaligned_40A_noH.pdb"; do
    stat -c '%F bytes=%s mode=%A path=%n' "$path"
  done
  echo
  echo '== ZBV custom CCD =='
  grep -m1 '_chem_comp.id' "$ROOT/inputs/ZBV.cif"
  awk '$1 == "CAB" && $3 == "ZBV" {print "atom_id=" $1, "comp_id=" $3, "element=" $8; found=1; exit} END {if (!found) exit 1}' "$ROOT/inputs/ZBV.cif"
  awk '$1 == "CAB" && $3 == "ZBV" {print "conformer_atom_id=" $1, "comp_id=" $3, "element=" $8; found=1; exit} END {if (!found) exit 1}' "$ROOT/inputs/ZBV_conformer.cif"
  echo
  echo '== GPU inventory (read-only) =='
  nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
  echo
  echo '== GPU compute processes (read-only) =='
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader
} > "$EVIDENCE/environment.txt" 2>&1

set +e
timeout 120s env \
  CUDA_VISIBLE_DEVICES= \
  JAX_PLATFORMS=cpu \
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$RF3_REPO/models/rf3/src:$RF3_REPO/src" \
  "$RF3_PY" -P -c '
from rf3.inference_engines.rf3 import RF3InferenceEngine
import rf3
print("rf3_import_ok=true")
print("rf3_version=" + rf3.__version__)
print("engine_module=" + RF3InferenceEngine.__module__)
' > "$EVIDENCE/rf3.import.log" 2>&1
rf3_import_rc=$?
set -e
printf '%s\n' "$rf3_import_rc" > "$EVIDENCE/rf3.import.exit"

sed -n '1,120p' "$EVIDENCE/environment.txt"
printf '\n== RF3 import (exit %s) ==\n' "$rf3_import_rc"
sed -n '1,80p' "$EVIDENCE/rf3.import.log"

