from __future__ import annotations

import pathlib
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import CoreExecution, CoreInputField, EvaluatorContract
from astrolabe.evaluators.scores import (
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifacts,
    Scores,
)


class OutputDirectoryExistsAsFile(FileExistsError):
    """The control could not create its output directory."""


class OutputAncestorIsNotADirectory(NotADirectoryError):
    """The control could not create the directory for this proposal slot."""


class DummyEvaluator(Evaluator):
    """A lightweight evaluator for smoke tests.

    This does not run any structure prediction. It produces deterministic,
    minimal `Scores` so the pipeline can exercise mutator/stage logic.
    """

    core_contract = EvaluatorContract(
        frozenset(), CoreExecution.CONTROL, frozenset({CoreInputField.PROTEIN}),
    )

    def __init__(
        self,
        plddt: float = 0.9,
        *,
        write_structure: bool = False,
        structure_dir: str | pathlib.Path | None = None,
    ):
        self._plddt = float(plddt)
        self._write_structure = bool(write_structure)
        self._structure_dir = (
            pathlib.Path(structure_dir) if structure_dir is not None else None
        )

    @property
    def supports_candidate_input_preparation(self):
        return True

    @staticmethod
    def _ensure_pyrosetta_initialized():
        import os
        from contextlib import redirect_stderr, redirect_stdout

        import pyrosetta  # type: ignore

        opts = "-ignore_zero_occupancy false -mute all -beta"
        dalpha = (
            pathlib.Path(__file__).resolve().parents[1]
            / "assets"
            / "DAlphaBall.gcc"
        )
        if dalpha.exists():
            opts = f"{opts} -holes:dalphaball {dalpha}"
        with open(os.devnull, "w") as fnull:
            with redirect_stdout(fnull), redirect_stderr(fnull):
                from astrolabe.utils.pyrosetta_init import ensure_pyrosetta_initialized

                ensure_pyrosetta_initialized(pyrosetta, opts)
        return pyrosetta

    def _write_input_structure(
        self,
        name: str,
        input_obj: Any,
        runtime_config: Dict[str, Any],
    ) -> pathlib.Path:
        structure_dir = self._structure_dir
        if structure_dir is None:
            raw_dir = (
                runtime_config.get("raw_model_results_dir")
                if isinstance(runtime_config, dict)
                else None
            )
            structure_dir = (
                pathlib.Path(raw_dir)
                / "dummy"
                if raw_dir
                else pathlib.Path("dummy_structures")
            )
        if slot := runtime_config.get("_trajectory_coordinate_slot"):
            # The durable owner retains each invocation's original coordinates.
            structure_dir = pathlib.Path(slot)
        elif proposal_slot := runtime_config.get("proposal_supply_slot"):
            # Keep each published Evaluator result immutable. A later rejected
            # candidate must not overwrite the accepted parent's input file.
            structure_dir = structure_dir / "proposal_slots" / str(proposal_slot["slot_id"])
        try:
            structure_dir.mkdir(parents=True, exist_ok=True)
        except FileExistsError as exc:
            raise OutputDirectoryExistsAsFile(exc.errno, exc.strerror, exc.filename) from exc
        except NotADirectoryError as exc:
            raise OutputAncestorIsNotADirectory(exc.errno, exc.strerror, exc.filename) from exc

        protein_chains = list(getattr(input_obj, "protein_chains", []) or [])
        if not protein_chains:
            raise ValueError("DummyEvaluator(write_structure=True) requires protein chains.")

        pyrosetta = self._ensure_pyrosetta_initialized()
        pose = None
        for chain in protein_chains:
            chain_pose = pyrosetta.pose_from_sequence(str(chain.sequence))
            if pose is None:
                pose = chain_pose
            else:
                pyrosetta.rosetta.core.pose.append_pose_to_pose(pose, chain_pose, True)
        out_path = structure_dir / f"{name}_dummy.pdb"
        pose.dump_pdb(str(out_path))
        return out_path

    @staticmethod
    def _protomers_from_global_or_inputs(inputs: Dict[str, Any]) -> dict[str, Any]:
        try:
            protomers = resolve_runtime_context().design_state.protomers or {}
        except RuntimeError:
            protomers = {}
        if protomers:
            return protomers

        inferred: dict[str, Any] = {}
        for input_obj in (inputs or {}).values():
            for chain in getattr(input_obj, "protein_chains", []) or []:
                inferred[str(chain.id)] = SimpleNamespace(
                    length=len(str(chain.sequence)),
                    sequence=str(chain.sequence),
                    type=ProtomerTypes.PROTEIN,
                )
        return inferred

    def prepare_input(
        self, inputs: Dict[str, Any], runtime_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        return inputs

    def run_function(self, input_feat: Dict[str, Any]) -> Dict[str, Any]:
        return input_feat

    def prepare_output(
        self,
        output: Dict[str, Any],
        inputs: Dict[str, Any],
        runtime_config: Dict[str, Any],
    ) -> Scores:
        names = list(inputs.keys())
        protomers = self._protomers_from_global_or_inputs(inputs)
        per_proto_scores = {}
        for proto_name, protomer in protomers.items():
            try:
                length = int(protomer.length)
            except Exception:
                length = len(getattr(protomer, "sequence", "")) or 1
            per_proto_scores[proto_name] = Scores._maybe_scale_unit_interval_list(
                [np.full((length,), self._plddt, dtype=float)]
            )

        plddt = {
            name: Scores._maybe_scale_unit_interval_list([self._plddt])
            for name in names
        }
        complex_paths = {}
        for name in names:
            if self._write_structure:
                complex_paths[name] = self._write_input_structure(
                    name,
                    inputs[name],
                    runtime_config or {},
                )
        # A score-only smoke result has no structure artifact. Path("") is the
        # current directory and cannot be persisted as a prediction sidecar.
        # DummyEvaluator only synthesizes its configured pLDDT; pTM/ipTM/PAE/PDE
        # are explicitly marked unsupported rather than fabricated as 0.0.
        return Scores(
            names=names,
            overall=OverallScores(
                metrics={"plddt": plddt},
                units={"plddt": "fraction"} if plddt else {},
            ),
            per_residue=PerResidueScores(
                protomer_plddt=per_proto_scores,
                units={"plddt": "fraction"} if per_proto_scores else {},
            ),
            residue_pair=ResiduePairScores(),
            artifacts=ScoreArtifacts(structures=complex_paths),
            availability={
                (metric, name): "unsupported"
                for name in names
                for metric in ("ptm", "iptm", "pae", "pde")
            },
        )
