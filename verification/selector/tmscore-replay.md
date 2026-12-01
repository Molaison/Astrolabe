# TM-score 双侧 Selector：LossEngine + 原生 USalign 回放

基线 `aa91b35`。以下分数来自 f102 现有 **USalign 20241108**，使用 `LossEngine.compute_loss` 调用注册 Loss；没有模拟对齐或发出预测。旧 YAML 来自 `config/paper/pseudo_c3.yaml` 和 `config/paper/dual_target_af3.yaml`，两侧坐标来自仓库登记的 C3 CIF。只取所列 Loss 项，不启动配置中的完整设计任务。两模板旧对照仅把其参考文件改为一份非自身加一份自身。

| 对照 | 基线 → 候选 | 输入口径 |
| --- | --- | --- |
| 旧 `pseudo_c3` 模板项 | 0.35023 → 0.35023 | 只在 `ABC` 出分；两侧都是物理 A，72 对 72 位 |
| 旧两模板 | 0.675115 → 0.675115 | reference 分数 0.35023 和 1.00000 等权 |
| 旧 `dual_target_af3` binder pair | 0.35023 → 0.35023 | 仍输出给 AB、AC、ABC；相同顺序的原生调用由两次减为一次 |
| 新双侧、query-only、reference-only | 各 0.73333 | B 序列位 2–12 与 Target 位 2–16：11 位零 RMSD，reference 分母为 15，不是 query 分母 11 |
| 新双侧各选两链 | 0.82609 | 在上述输入的每侧再保留 A 的 8 位；19 位零 RMSD，reference 分母为 23 |
| 新两具名模板 | 0.43436 | 两份 reference 分数 0.73333 和 0.13539 等权 |
| 新 binder pair | 0.866665 | 同一次对齐得到 1.00000 和 0.73333，平均后对 AB、AC、ABC 出相同值 |

回放命令记录 USalign 的实际参数和物理位点，检查新裁剪位点与独立构造的对照一致，包含作者插入码（例如序列位 5 对应 B 的 105A 和 Target 的 205A）。也验证实际输入为 PDB 的单侧选区，以及每侧选两条链。所有入口仍用 `-mm 1`。第二模板缺链、表达式局部缺链（并集仍有其他位点）、缺复合物/设计链、空选区、非支持来源、同侧冲突、空模板、未登记参考别名和 pair 局部缺项均不产生分数。去掉参考 15 位之一的 Cα，仍有 15 位聚合物坐标标签，但 USalign 的分母是 14；此时拒绝，不返回按 14 偷换分母的分数。

本次 f102 回执：`/tmp/astrolabe-tmscore-replay.lazzvVrf/{baseline,candidate}.log`。

## 启动和安装计划

同一合并树上，独立任务同时启用双侧 `tmscore` 和 `binder_pair_tmscore`，另定义未启用的 CDR Loss。`astrolabe run --dry-run --print-config` 保留四个 Selector；固定模板侧显式声明 `source: evaluation` 时退出 2。安装计划列出 USalign、四处 Gemmi 裁剪依赖以及只在模板侧用到的 Biotite，不列未启用的 ANARCII。只启用旧 `binder_chain` 的计划列出 USalign，不增加 Selector/Gemmi。任务、有效配置和回执：f102 的 `/tmp/astrolabe-goal-acceptance.NKZl7c/tm-*`。

## 重跑

在 f102 的候选工作树根目录运行。仅使用现有容器、Python 和 USalign；在 `/tmp` 留存夹具与 stdout 日志。日志中的 query/reference 来自评分回放绑定，不是重新预测或生产轨迹。

```bash
set -eo pipefail
CANDIDATE=$PWD
E=$(mktemp -d /tmp/astrolabe-tmscore-replay.XXXXXXXX)
B=$HOME/.gh_container
U=$(command -v USalign)
EXT="$B/envs/astrolabe-startup-deps-20261106"
git worktree add --detach "$E/baseline" aa91b35
sed -n '/^```python$/,/^```$/{ /^```/d; p; }' verification/selector/tmscore-replay.md >"$E/replay.py"
for MODE in baseline candidate; do
  SOURCE=$CANDIDATE
  if [ "$MODE" = baseline ]; then SOURCE=$E/baseline; fi
  "$B/envs/_gh_apptainer/bin/apptainer" exec --cleanenv --no-home \
    --bind "$SOURCE:$SOURCE:ro,$E:$E,$EXT:$EXT:ro,$U:$U:ro" --pwd "$SOURCE" \
    --env "PYTHONPATH=$SOURCE:$EXT,CUDA_VISIBLE_DEVICES=-1,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,PYTHONDONTWRITEBYTECODE=1" \
    "$B/images/GuidedHallucination_af3_licensed_a13_20260722.sif" \
    /alphafold3_venv/bin/python -u "$E/replay.py" "$U" "$E/$MODE-fixtures" "$MODE" 2>&1 | tee "$E/$MODE.log"
done
printf '%s\n' "$E"
```

```python
"""CPU acceptance replay: active YAML -> LossEngine -> installed USalign."""
import logging
import math
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import gemmi
from omegaconf import OmegaConf

from astrolabe.core import global_config
from astrolabe.evaluators.utils import StandardScores
from astrolabe.losses.base import LossEngine

usalign, scratch, mode = sys.argv[1:]
scratch = Path(scratch)
scratch.mkdir(exist_ok=True)
global_config.init_const("usalign_path", usalign)
logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(message)s", stream=sys.stdout, force=True)
logging.getLogger("astrolabe.losses.base").setLevel(logging.CRITICAL)

assembly = Path("examples/paper/inputs/assemblies")
registered = [
    assembly / "01_C3_seed2503_step024_reference.cif",
    assembly / "02_C3_seed2505_step022_reference.cif",
    assembly / "03_C3_seed2507_step024_reference.cif",
]

def chains(path):
    return gemmi.read_structure(str(path))[0]

original, decoy = chains(registered[0])["A"], chains(registered[1])["A"]

def make(file, *parts, drop_ca=None):
    """Materialize inputs independently of Astrolabe's Selector and crop."""
    structure, model = gemmi.Structure(), gemmi.Model(1)
    structure.name = file
    for output_id, source, start, stop, offset in parts:
        chain = gemmi.Chain(output_id)
        for index in range(start, stop + 1):
            residue = source[index - 1].clone()
            # 105A and 205A are sequence position 5, not author position 5.
            residue.seqid = gemmi.SeqId(index + offset, "A" if index == 5 else " ")
            if (output_id, index) == drop_ca:
                residue.remove_atom("CA", "\0", gemmi.Element("C"))
            chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    path = scratch / file
    if path.suffix == ".pdb":
        structure.write_minimal_pdb(str(path))
    else:
        structure.make_mmcif_document().write_file(str(path))
    return path

query = make("query.cif", ("A", decoy, 1, 21, 0), ("B", original, 1, 16, 100))
query_pdb = make("query.pdb", ("A", decoy, 1, 21, 0), ("B", original, 1, 16, 100))
reference = make("reference.cif", ("A", decoy, 1, 21, 0), ("Target", original, 1, 18, 200))
missing_chain = make("missing-chain.cif", ("A", decoy, 1, 21, 0))
missing_ca = make("missing-ca.cif", ("Target", original, 1, 18, 200), drop_ca=("Target", 7))
native_query = make("oracle-query.cif", ("B", original, 2, 12, 100))
native_reference = make("oracle-reference.cif", ("Target", original, 2, 16, 200))
native_second_reference = make("oracle-reference-2.cif", ("Target", decoy, 2, 16, 200))
second_reference = make("reference-2.cif", ("Target", decoy, 1, 18, 200))
multi_query = make("oracle-multichain-query.cif", ("A", decoy, 2, 9, 0), ("B", original, 2, 12, 100))
multi_reference = make("oracle-multichain-reference.cif", ("A", decoy, 2, 9, 0), ("Target", original, 2, 16, 200))

capture = []
observing = False
def audit(event, args):
    if event != "subprocess.Popen" or not observing or str(args[0]) != usalign:
        return
    argv = args[1]
    if argv[1:3] != ["-mm", "1"] or len(argv) != 5:
        raise SystemExit(f"unexpected USalign argv: {argv}")
    selected = []
    for file in argv[3:]:
        selected.append(tuple((c.name, tuple(str(r.seqid) for r in c)) for c in chains(file)))
    capture.append(tuple(selected))
    # Temporary basenames vary across commits; log actual labels, length and native flags instead.
    print("  exec -mm 1 " + " -> ".join(
        ",".join(f"{chain}:{ids[0]}..{ids[-1]}({len(ids)})" for chain, ids in structure)
        for structure in selected
    ))
sys.addaudithook(audit)

def equal(observed, expected):
    if not math.isclose(observed, expected, rel_tol=0, abs_tol=1e-10):
        raise SystemExit(f"expected {expected}, got {observed}")

def run(label, term, paths, *, reject=None, starts=0):
    global observing
    print(label)
    receipt = OmegaConf.create({"align": OmegaConf.to_container(term, resolve=True)})
    scores = StandardScores(names=list(paths), plddt={}, complex_paths=paths)
    engine = LossEngine({"loss_terms": receipt})
    capture.clear()
    observing = True
    try:
        engine.setup("align", None, None)
        value, terms = engine.compute_loss(scores, None)
    except ValueError as exc:
        if reject is None or reject not in str(exc) or len(capture) != starts:
            raise
        print(f"  rejected after {len(capture)} native calls: {exc}")
        return
    finally:
        observing = False
    if reject is not None:
        raise SystemExit(f"{label}: invalid term returned {value}")
    result = {name: terms[name]["align"] for name in paths if name in terms and "align" in terms[name]}
    print(f"  score {value:.6f} {result!r} ({len(capture)} native calls)")
    return value, result, tuple(capture)

staged = OmegaConf.load("config/paper/pseudo_c3.yaml")
initial = OmegaConf.load(assembly / "01_C3_seed2503_step024_input.yaml")
staged.paper_protocol.reference_structure = str(assembly / initial.paper_protocol.reference_structure)
old_template = staged.loss.loss_terms.ABC_reference_tmscore
old_pair = OmegaConf.load("config/paper/dual_target_af3.yaml").loss.loss_terms.binder_pair_tmscore
old_paths = {"ABC": registered[1], "AB": registered[0], "AC": registered[1]}
single_old, old_scopes, _ = run("legacy paper/pseudo_c3", old_template, old_paths)
if set(old_scopes) != {"ABC"}:
    raise SystemExit(f"legacy _for unexpectedly scored {old_scopes!r}")
legacy_multi = OmegaConf.create(OmegaConf.to_container(old_template, resolve=True))
legacy_multi.template_files = [str(registered[0]), str(registered[1])]
multi_old, _, _ = run("legacy two reference files", legacy_multi, old_paths)
equal(multi_old, (single_old + 1.0) / 2.0)
pair_old, pair_scopes, _ = run("legacy paper/dual_target_af3", old_pair, old_paths)
equal(pair_old, single_old)
if set(pair_scopes) != set(old_paths):
    raise SystemExit(f"legacy pair outputs changed: {pair_scopes!r}")
if mode == "baseline":
    raise SystemExit(0)

def oracle(first, second):
    stdout = subprocess.run([usalign, "-mm", "1", str(first), str(second)],
                            check=True, capture_output=True, text=True).stdout
    lines = [line for line in stdout.splitlines()
             if line.startswith(("Length of Structure_", "Aligned length", "TM-score="))]
    print("native oracle " + first.name + " -> " + second.name)
    print("\n".join(f"  {line}" for line in lines))
    return [float(match) for match in re.findall(r"TM-score= ([0-9.]+) ", stdout)]

expected_query, expected_reference = oracle(native_query, native_reference)
equal(expected_query, 1.0)
equal(expected_reference, round(11 / 15, 5))
_, expected_second = oracle(native_query, native_second_reference)
primary = OmegaConf.create(f"""
_type: tmscore
template_files: [{reference}]
query_selector:
  identity: complex
  source: evaluation
  expression: positions("1-12", chain="B") - positions(1, chain="B")
reference_selector:
  identity: complex
  expression: positions("2-16", chain="Target")
""")

def options(term, **changes):
    updated = OmegaConf.create(OmegaConf.to_container(term, resolve=True))
    updated.update(changes)
    return updated

def scored(label, term, paths, expected, *, n=1):
    score, result, invocations = run(label, term, paths)
    equal(score, expected)
    if len(invocations) != n:
        raise SystemExit(f"{label}: expected {n} native calls, got {len(invocations)}")
    return result, invocations

paths = {"AB": query, "AC": reference, "ABC": registered[2]}
_, calls = scored("two independent Selector specs", primary, {"AB": query}, expected_reference)
actual = calls[0]
expected = tuple(tuple((c.name, tuple(str(r.seqid) for r in c)) for c in chains(path))
                 for path in (native_query, native_reference))
if actual != expected:
    raise SystemExit(f"physical residue labels differ from oracle: {actual!r}")
scored("query-only selector", options(primary, reference_selector=None, template_files=[str(native_reference)]),
       {"AB": query_pdb}, expected_reference)
scored("reference-only selector", options(primary, query_selector=None), {"AB": native_query}, expected_reference)
_, multichain_expected = oracle(multi_query, multi_reference)
scored("two selected chains on each side", options(primary, query_selector={
    "identity": "complex", "expression": "positions('2-9', chain='A') | positions('2-12', chain='B')"
}, reference_selector={
    "identity": "complex", "expression": "positions('2-9', chain='A') | positions('2-16', chain='Target')"
}), {"AB": query}, multichain_expected)
global_config.init_const("named_files", {"first": SimpleNamespace(file_path=reference),
                                         "second": SimpleNamespace(file_path=second_reference)})
scored("two named references, equal weights",
       options(primary, template_files=None, template_file_alias=["first", "second"]),
       {"AB": query}, (expected_reference + expected_second) / 2, n=2)
pair = OmegaConf.create("""
_type: binder_pair_tmscore
oligo_a: AB
oligo_b: AC
""")
pair.query_selector = primary.query_selector
pair.reference_selector = primary.reference_selector
pair_expected = (expected_query + expected_reference) / 2
pair_scopes, calls = scored("pair: both norms from the same alignment", pair, paths, pair_expected)
if calls[0] != expected or set(pair_scopes) != set(paths) or set(pair_scopes.values()) != {pair_expected}:
    raise SystemExit(f"incorrect pair inputs or scope: {pair_scopes!r}")

for label, term, failure, starts in [
    ("late template missing chain", options(primary, template_files=[str(reference), str(missing_chain)]),
     f"{missing_chain}): positions(): no matching occurrence for chain=['Target']", 0),
    ("locally missing chain hidden in nonempty union", options(primary, reference_selector={
        "identity": "complex", "expression": "positions(2, chain='A') | positions(2, chain='Z')"}),
     "no matching occurrence for chain=['Z']", 0),
    ("locally missing complex", options(primary, reference_selector={
        "identity": "complex", "expression": "positions(None, complex='wrong')"}),
     "no matching occurrence for complex=['wrong']", 0),
    ("locally missing protomer", options(primary, reference_selector={
        "identity": "complex", "expression": "positions(None, protomer='wrong')"}),
     "no matching occurrence for protomer=['wrong']", 0),
    ("missing CA changes native length", options(primary, template_files=[str(missing_ca)]),
     "selected 15 residues but USalign reported 14 for Structure_2", 1),
    ("empty region", options(primary, query_selector={"identity": "complex", "expression": "False"}),
     "Selector selected no residues", 0),
    ("sample source unsupported", options(primary, query_selector={
        "identity": "complex", "source": "sample", "expression": "positions(None, chain='B')"}),
     "source 'sample' is not supported", 0),
    ("same-side old/new conflict", options(primary, query_chain="A"), "either query_chain or query_selector", 0),
    ("reference sources conflict", options(primary, template_file_alias="first"), "exactly one of", 0),
    ("missing named reference", options(primary, template_files=None, template_file_alias=["first", "unknown"]),
     "template_file_alias 'unknown' not found", 0),
    ("empty reference list", options(primary, template_files=[]), "nonempty list", 0),
    ("pair has only one selector", options(pair, reference_selector=None), "or both query_selector", 0),
]:
    run(label, term, paths, reject=failure, starts=starts)
run("pair evidence missing", pair, {"AB": query}, reject="reference 'AC': missing evaluation coordinates")
```
