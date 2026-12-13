from __future__ import annotations

import json
from pathlib import Path

from astrolabe.losses.base import loss_registry, resolve_loss_runtime_context


def _autodock_penalty_metadata_path(*, out_dir: Path, step: int, oligo_name: str) -> Path:
    return out_dir / "predocker" / f"autodock_penalty_step_{int(step):03d}_{oligo_name}.json"


@loss_registry.register(
    result_scope="object",
    optional_params=["penalty_value"],
    description="Fixed penalty when AutoDock predocker recorded a soft docking failure for the current step.",
)
def autodock_penalty(eval_result, penalty_value: float = 100.0):
    runtime_context = resolve_loss_runtime_context()
    out_dir = Path(runtime_context.runtime_resources.out_dir)
    step_value = int(runtime_context.current_run_state.step or 0)

    result = {}
    for oligo_name in eval_result.names:
        metadata_path = _autodock_penalty_metadata_path(
            out_dir=out_dir, step=step_value, oligo_name=str(oligo_name)
        )
        if not metadata_path.exists():
            result[oligo_name] = 0.0
            continue
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (not isinstance(payload, dict) or type(payload.get("penalty_active")) is not bool
                or payload.get("step", step_value) != step_value
                or payload.get("oligo_name", oligo_name) != oligo_name):
            raise ValueError(f"Invalid or mismatched penalty receipt: {metadata_path}")
        result[oligo_name] = (
            float(penalty_value) if bool(payload.get("penalty_active")) else 0.0
        )
    return result
