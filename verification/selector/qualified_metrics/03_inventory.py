"""List registry owners and repo benchmark selections; no model or backend dispatch."""
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

from astrolabe.config.configuration import load_composed_config
from astrolabe.config.loss_metadata import PYROSETTA_LOSS_TYPES
from astrolabe.evaluators.per_residue_scores import PerResidueScoreRegistry
from astrolabe.losses.base import loss_registry
from astrolabe.runtime.runtime_requirements import task_requirements
from astrolabe.selectors.registry import SelectorRegistry


def emit(**row):
    print(json.dumps(row, sort_keys=True))


for name in sorted(loss_registry.valid_losses):
    func = loss_registry.get_function(name)
    emit(family="loss", name=name, owner=f"{func.__module__}.{func.__name__}",
         in_pose_preflight=name in PYROSETTA_LOSS_TYPES)
for name in SelectorRegistry.list_available():
    record = SelectorRegistry.get(name)
    backend = record.backend
    emit(family="selector", name=name, owner=f"{record.module}.{record.class_name}",
         backend=backend.__name__ if callable(backend) else backend.name)
for name in PerResidueScoreRegistry.list_available():
    emit(family="per_residue", name=name, owner=PerResidueScoreRegistry.get(name).__name__)
root = Path(sys.argv[1])
for path in sorted([*root.glob("*.yaml"), *root.glob("paper/*.yaml")]):
    if path.name.startswith(("third_party_", "env", "test", "container_", "profiling")) or path.name.endswith(".overlay.yaml"):
        continue
    try:
        cfg = OmegaConf.to_container(load_composed_config(path), resolve=False)
        req = task_requirements(cfg, inspect_installation=False)
        emit(family="config", name=str(path.relative_to(root)), flag=req["enable_pyrosetta"],
             requires_pyrosetta="pyrosetta" in req["required_imports"],
             physical_loss=sorted(PYROSETTA_LOSS_TYPES.intersection(req["loss_types"])),
             selector=[(s["consumer"], s["selector"], s["backend"]) for s in req["selector_backends"]],
             evaluator=req["evaluator_types"], mutator=req["mutator_types"], predocker=req["predocker_types"])
    except Exception as exc:
        emit(family="config", name=str(path.relative_to(root)), error=f"{type(exc).__name__}: {exc}")
