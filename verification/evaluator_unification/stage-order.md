# 核对轨迹切换 Evaluator 时的调用、评估和提交顺序

**结论边界：** 普通 `astrolabe run` 的一个 stage 只使用一个 Evaluator alias。不同 stage 可用不同 Evaluator；调用的复合物按各 stage 显式配置的顺序传递，stage 重评估有独立的调用和 assessment，不是一次额外突变。不能把同一个 stage 的两个 alias 当成隐式融合。这不要求不同后端的原生数组排列一致，也不验证 GPU 并发。

## 在即时 CPU 上运行

从仓库根目录，用已准备好的 CPU 解释器在一次性 shell 运行。当前样例不启动模型、不构造 Pose、不安装软件。输出与回执都在新目录，保留用于复核。

```bash
set -euo pipefail
PY="$(command -v "${ASTROLABE_VERIFY_PYTHON:-python}")"
EVIDENCE="$(mktemp -d /tmp/astrolabe-evaluator-stage-order.XXXXXX)"
printf 'evidence=%s\n' "$EVIDENCE"
git rev-parse HEAD > "$EVIDENCE/baseline"
export ASTROLABE_RUNTIME_ACTIVE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CASE=tests/fixtures/daily_task_config/valid_protein.yaml
cat > "$EVIDENCE/stages.yaml" <<'YAML'
seqs:
  B: "KLMG"
  C: "YVST"
types:
  B: p
  C: p
evaluator:
  evaluator_terms:
    DummyCPU:
      _type: Dummy
      plddt: 0.625
      write_structure: false
loss:
  loss_terms:
    dummy_confidence:
      _type: plddt
stages:
  default:
    oligo: [AC, AB]
    active_loss_terms: []
  next:
    _entrance: '1 < 2'
    oligo: [AB, AC]
    evaluator: DummyCPU
    active_loss_terms: [dummy_confidence]
    weighted_score_expression: dummy_confidence
YAML
"$PY" -m astrolabe run --standalone "$CASE" --no-chdir --overlay "$EVIDENCE/stages.yaml" -- \
    "out_dir=$EVIDENCE/out" "raw_model_results_dir=$EVIDENCE/raw" ananas_path=null \
    > "$EVIDENCE/run.stdout" 2> "$EVIDENCE/run.stderr"
AUDIT="$EVIDENCE/out/daily_task_control/001_run/execution_audit.json"
jq -e '
  [.invocations[] |
     [.backend_alias, .execution_stage, .step, [.records[].input.oligomer]]] ==
     [["Sequence", "default", 0, ["AC","AB"]],
      ["DummyCPU", "next", 0, ["AB","AC"]],
      ["DummyCPU", "next", 1, ["AB","AC"]]]
  and ([.invocations[].invocation_id] | length == (unique | length))
  and ([.assessments[] |
        [.stage, .step, .kind, .accepted, .accepted_revision, .weighted_score]] ==
       [["default",0,"initial",true,0,0],
        ["next",0,"stage_reassessment",true,0,0.625],
        ["next",1,"mutation",false,0,0.625]])
' "$AUDIT"

rc=0
"$PY" -m astrolabe run --standalone "$CASE" --no-chdir --overlay "$EVIDENCE/stages.yaml" --dry-run -- \
    "out_dir=$EVIDENCE/invalid-out" 'stages.default.evaluator=[Sequence,DummyCPU]' \
    > "$EVIDENCE/invalid.stdout" 2> "$EVIDENCE/invalid.stderr" || rc=$?
printf '%s\n' "$rc" > "$EVIDENCE/invalid.exit"
test "$rc" -eq 2
grep -F 'stages.default.evaluator: expected a non-empty evaluator alias string' "$EVIDENCE/invalid.stderr"
test ! -e "$EVIDENCE/invalid-out"
```

## 实际结果

在 f102 的 `61a3f23` 上，Sequence 先评估 `AC → AB`；进入 `next` 时 DummyCPU 以 `AB → AC` 重评估，然后继续保持该 stage 的顺序。step 0 有两份独立 assessment，但仍是 accepted revision 0；step 1 的突变在同分时拒绝。两个配置 alias 在不同调用记录中可核对。把两个 alias 配到同一 stage 的预演以退出码 2 拒绝。日志、审计和生效配置在 `/tmp/astrolabe-evaluator-order-main.qfReL6/`。
