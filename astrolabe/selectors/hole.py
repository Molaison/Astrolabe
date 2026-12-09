from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping, Sequence

import numpy as np
from Bio.PDB import PDBParser

from astrolabe.evaluators.utils import ComplexPoses
from astrolabe.losses.channel_hole import (
    DEFAULT_RADIUS_GATE_PATH_LEN_THRESHOLD,
    _channel_hole_output_dir,
    _load_reference_spheres,
    _polymer_residues,
    channel_hole_metrics_from_scan_rows,
    load_channel_scan_summary,
)
from astrolabe.selectors.base import PositionSelector
from astrolabe.structure_processors.hole_scan import bound_selector_scan
from astrolabe.selectors.selection import SelectionContext
from astrolabe.selectors.spec import SAMPLE
from astrolabe.selectors.utils import (
    SelectorRuntimeContext,
    bind_selector_runtime_context,
    resolve_selector_runtime,
    unwrap_selector_runtime_context,
)

_VDW_BY_ELEMENT = {
    "C": 1.85,
    "O": 1.65,
    "S": 2.00,
    "N": 1.75,
    "H": 1.00,
    "P": 2.10,
}


def _vdw_radius_for_atom(atom) -> float:
    element = str(getattr(atom, "element", "") or "").strip().upper()
    if element:
        return _VDW_BY_ELEMENT.get(element, 1.85)
    atom_name = str(atom.get_name()).strip().upper()
    return _VDW_BY_ELEMENT.get(atom_name[:1], 1.85)


class _HolePositionSelector(PositionSelector):
    def __init__(
        self, complex_poses, reference_structure_path, reference_spheres_path,
        alignment_chains, scan_kind, radius_gate_path_len_threshold,
        hole_executable, hole_radius_file, merge, *, runtime_context=None,
    ):
        self.reference_structure_path = str(reference_structure_path)
        self.reference_spheres_path = str(reference_spheres_path)
        self.alignment_chains = alignment_chains
        self.scan_kind = str(scan_kind).strip() or "best_channel"
        if self.scan_kind not in {"best_channel", "max_geometric"}:
            raise ValueError(
                f"scan_kind must be 'best_channel' or 'max_geometric', got {self.scan_kind!r}"
            )
        self.radius_gate_path_len_threshold = float(radius_gate_path_len_threshold)
        self.hole_executable = hole_executable
        self.hole_radius_file = hole_radius_file
        self.merge = merge
        self.runtime_context = runtime_context
        if complex_poses is None:
            self.complex_poses = None
            self.set_merge_func(merge)
        else:
            super().__init__(complex_poses, merge=merge, runtime_context=runtime_context)

    def select_positions(self, **_) -> Mapping[str, np.ndarray]:
        # Direct PositionSelector callers still receive one mask per protomer.
        paths = getattr(self.complex_poses, "complex_paths", {})
        view = SimpleNamespace(
            names=list(dict.fromkeys((*paths, *self.complex_poses.poses))),
            complex_paths=paths,
            complex_poses=self.complex_poses,
        )
        protomers = resolve_selector_runtime(self.runtime_context).protomers
        context = SelectionContext.from_evaluation(
            view, protomers, runtime_context=self.runtime_context,
        )
        masks = self._merge_occurrence_masks(context, self._occurrence_masks(context))
        self.sites = {
            proto: masks[proto] if proto in masks else np.zeros(protomer.length, dtype=bool)
            for proto, protomer in protomers.items()
        }
        return self.sites

    def occurrence_sites(self, context, identity):
        if self.merge == "all" and identity != "chain":
            raise ValueError("HOLE merge='all' is only supported for legacy chain identity")
        masks = self._occurrence_masks(context)
        if self.merge == "all":
            by_protomer = self._merge_occurrence_masks(context, masks)
            masks = {key: by_protomer[context.by_chain[key].protomer] for key in masks}
        return {
            context.by_chain[key].site(int(index) + 1)
            for key, mask in masks.items()
            for index in np.flatnonzero(mask)
        }

    def _merge_occurrence_masks(self, context, masks):
        # Legacy masks union repeated copies within a complex, then merge
        # across complexes. Native leaves keep copies local until projection.
        per_complex = {}
        for key, mask in masks.items():
            group = key[0], context.by_chain[key].protomer
            per_complex.setdefault(group, np.zeros_like(mask))[:] |= mask
        by_protomer = defaultdict(list)
        for (_, proto), mask in per_complex.items():
            by_protomer[proto].append(mask)
        return {proto: self.merge_func(items, axis=0) for proto, items in by_protomer.items()}

    def _occurrence_masks(self, context):
        paths = context.structures
        poses = {}
        if context.source != SAMPLE:
            poses = getattr(getattr(context.evaluation_result, "complex_poses", None), "poses", None) or {}
        if not paths and not poses:
            raise ValueError("HOLE selectors require evaluated complex coordinates")
        chains_by_complex = defaultdict(list)
        for chain in context.observed_chains():
            if chain.polymer_type == "p" and chain.sequence is not None:
                chains_by_complex[chain.complex].append(chain)

        raw_runtime = (
            self.runtime_context
            if self.runtime_context is not None
            else getattr(context, "runtime_context", None)
        )
        bound_runtime = unwrap_selector_runtime_context(raw_runtime)

        masks = {}
        with bind_selector_runtime_context(raw_runtime):
            for name, chains in chains_by_complex.items():
                path, pose = paths.get(name), poses.get(name)
                if path is None and pose is None:
                    raise ValueError(f"HOLE selector has no coordinates for complex {name!r}")
                if (
                    isinstance(raw_runtime, SelectorRuntimeContext)
                    and bound_runtime is None
                    and raw_runtime.out_dir is not None
                ):
                    step_dir = (
                        Path(raw_runtime.out_dir).expanduser().resolve()
                        / "raw_model_results"
                        / "channel_hole"
                        / f"step_{int(raw_runtime.step or 0):03d}_{name}"
                    )
                else:
                    step_dir = _channel_hole_output_dir(name, runtime_context=bound_runtime)
                scan_dir, aligned_path = bound_selector_scan(
                    step_dir,
                    coordinate_source=context._coordinate_source(name) if path is not None else None,
                    pose=pose,
                    reference_structure_path=self.reference_structure_path,
                    reference_spheres_path=self.reference_spheres_path,
                    alignment_chains=self.alignment_chains,
                    radius_gate_path_len_threshold=self.radius_gate_path_len_threshold,
                    hole_executable=self.hole_executable,
                    hole_radius_file=self.hole_radius_file,
                    runtime_context=bound_runtime,
                )
                summary = scan_dir / "scan_summary.tsv"
                metrics = channel_hole_metrics_from_scan_rows(
                    load_channel_scan_summary(summary),
                    radius_gate_path_len_threshold=self.radius_gate_path_len_threshold,
                )
                prefix = "best_channel" if self.scan_kind == "best_channel" else "max_geometric_channel"
                scan_id = str(metrics.get(f"{prefix}_scan_id", "")).strip()
                if not scan_id:
                    raise ValueError(f"HOLE selector could not resolve {self.scan_kind} scan from {summary}")
                spheres_path = scan_dir / scan_id / f"{scan_id}_spheres.pdb"
                centers, radii = _load_reference_spheres(spheres_path)
                min_radius = float(metrics.get(f"{prefix}_min_radius", 0.0) or 0.0)
                model = PDBParser(QUIET=True).get_structure("aligned", str(aligned_path))[0]
                for chain in chains:
                    if chain.name not in model:
                        raise ValueError(f"Aligned HOLE coordinates are missing physical chain {chain.key}")
                    residues = _polymer_residues(model[chain.name])
                    if len(residues) != len(chain.sequence):
                        raise ValueError(
                            f"Aligned HOLE chain {chain.key} has {len(residues)} residues; "
                            f"expected {len(chain.sequence)} sequence positions"
                        )
                    masks[chain.key] = self._chain_mask(residues, centers, radii, min_radius)
        return masks


class HoleSurfacePositionSelector(_HolePositionSelector):
    """
    Select protein residues close to the HOLE centerline surface.

    Only artifacts bound to the current coordinates, reference and HOLE
    settings can be shared with other pore selectors.
    """

    def __init__(
        self,
        complex_poses: ComplexPoses | None,
        reference_structure_path: str,
        reference_spheres_path: str,
        alignment_chains: str | Sequence[str] | None = None,
        scan_kind: str = "best_channel",
        surface_gap_min: float = -0.25,
        surface_gap_max: float = 1.5,
        radius_gate_path_len_threshold: float = DEFAULT_RADIUS_GATE_PATH_LEN_THRESHOLD,
        hole_executable: str | None = None,
        hole_radius_file: str | None = None,
        merge: str = "any",
        *,
        runtime_context=None,
    ):
        self.surface_gap_min = float(surface_gap_min)
        self.surface_gap_max = float(surface_gap_max)
        if self.surface_gap_min > self.surface_gap_max:
            raise ValueError("surface_gap_min must be <= surface_gap_max")
        super().__init__(
            complex_poses, reference_structure_path, reference_spheres_path,
            alignment_chains, scan_kind, radius_gate_path_len_threshold,
            hole_executable, hole_radius_file, merge,
            runtime_context=runtime_context,
        )

    def _chain_mask(self, residues, sphere_centers, sphere_radii, _min_radius):
        mask = np.zeros(len(residues), dtype=bool)
        for idx, residue in enumerate(residues):
            gap = self._residue_min_surface_gap(
                residue=residue, sphere_centers=sphere_centers, sphere_radii=sphere_radii,
            )
            if self.surface_gap_min <= gap <= self.surface_gap_max:
                mask[idx] = True
        return mask

    @staticmethod
    def _residue_min_surface_gap(
        *,
        residue,
        sphere_centers: np.ndarray,
        sphere_radii: np.ndarray,
    ) -> float:
        min_gap = None
        for atom in residue.get_atoms():
            element = str(getattr(atom, "element", "") or "").strip().upper()
            if element == "H":
                continue
            coord = np.asarray(atom.coord, dtype=float)
            center_dist = np.linalg.norm(sphere_centers - coord[None, :], axis=1)
            gaps = center_dist - sphere_radii - float(_vdw_radius_for_atom(atom))
            atom_gap = float(np.min(gaps))
            if min_gap is None or atom_gap < min_gap:
                min_gap = atom_gap
        if min_gap is None:
            return float("inf")
        return float(min_gap)


class PoreBottleneckPositionSelector(_HolePositionSelector):
    """
    Select protein residues that are closest to current HOLE bottlenecks.

    Unlike :class:`HoleSurfacePositionSelector`, which selects a shell around the
    channel surface, this selector ranks residues by side-chain surface distance
    to all near-minimum-radius bottleneck regions in the selected scan. It is
    intended for small direct mutations of local blockers. ``top_n`` is applied
    per bottleneck region so separate radius-limiting regions are not dropped by
    a single global ranking; use ``max_total_positions`` only when an explicit
    global cap is needed. For failed channels, all spheres below
    ``target_min_radius`` are treated as limiting regions because any of them can
    become the next rmin blocker after the deepest point is mutated.
    """

    def __init__(
        self,
        complex_poses: ComplexPoses | None,
        reference_structure_path: str,
        reference_spheres_path: str,
        alignment_chains: str | Sequence[str] | None = None,
        scan_kind: str = "best_channel",
        top_n: int = 8,
        max_total_positions: int | None = None,
        surface_gap_max: float = 1.5,
        min_radius_window: float = 0.05,
        target_min_radius: float | None = 1.2,
        bottleneck_region_gap: int = 3,
        region_stride: int | None = None,
        region_offset: int = 0,
        region_offset_source: str = "static",
        radius_gate_path_len_threshold: float = DEFAULT_RADIUS_GATE_PATH_LEN_THRESHOLD,
        hole_executable: str | None = None,
        hole_radius_file: str | None = None,
        sidechain_only: bool = True,
        merge: str = "any",
        *,
        runtime_context=None,
    ):
        self.top_n = max(1, int(top_n))
        if max_total_positions in (None, "", 0, "0", "None"):
            self.max_total_positions = None
        else:
            self.max_total_positions = max(1, int(max_total_positions))
        self.surface_gap_max = float(surface_gap_max)
        self.min_radius_window = max(0.0, float(min_radius_window))
        if target_min_radius in (None, "", "None"):
            self.target_min_radius = None
        else:
            self.target_min_radius = float(target_min_radius)
        self.bottleneck_region_gap = max(0, int(bottleneck_region_gap))
        if region_stride in (None, "", 0, "0", "None"):
            self.region_stride = None
        else:
            self.region_stride = max(1, int(region_stride))
        self.region_offset = int(region_offset or 0)
        self.region_offset_source = str(region_offset_source or "static").strip().lower()
        if self.region_offset_source not in {"static", "step", "activation"}:
            raise ValueError(
                "region_offset_source must be 'static', 'step', or 'activation'."
            )
        self.sidechain_only = bool(sidechain_only)
        super().__init__(
            complex_poses, reference_structure_path, reference_spheres_path,
            alignment_chains, scan_kind, radius_gate_path_len_threshold,
            hole_executable, hole_radius_file, merge,
            runtime_context=runtime_context,
        )

    def _chain_mask(self, residues, sphere_centers, sphere_radii, min_radius):
        bottleneck_regions = self._bottleneck_regions(
            sphere_radii=sphere_radii,
            min_radius=min_radius,
        )
        mask = np.zeros(len(residues), dtype=bool)
        selected_indices = self._select_residue_indices_for_regions(
            residues=residues,
            sphere_centers=sphere_centers,
            sphere_radii=sphere_radii,
            bottleneck_regions=bottleneck_regions,
        )
        mask[selected_indices] = True
        return mask

    def _bottleneck_regions(
        self,
        *,
        sphere_radii: np.ndarray,
        min_radius: float,
    ) -> list[np.ndarray]:
        threshold = float(min_radius) + self.min_radius_window
        if self.target_min_radius is not None:
            threshold = max(threshold, float(self.target_min_radius))
        bottleneck_indices = np.where(sphere_radii <= threshold)[0]
        if bottleneck_indices.size == 0:
            bottleneck_indices = np.asarray([int(np.argmin(sphere_radii))], dtype=int)

        regions: list[list[int]] = []
        current: list[int] = []
        previous = None
        for raw_idx in bottleneck_indices.tolist():
            idx = int(raw_idx)
            if previous is None or idx - previous <= self.bottleneck_region_gap + 1:
                current.append(idx)
            else:
                regions.append(current)
                current = [idx]
            previous = idx
        if current:
            regions.append(current)
        return [np.asarray(region, dtype=int) for region in regions]

    def _staged_bottleneck_regions(
        self, bottleneck_regions: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        regions = list(bottleneck_regions)
        if not regions or self.region_stride is None or self.region_stride <= 1:
            return regions

        if self.region_offset_source == "step":
            dynamic_offset = int(resolve_selector_runtime(self.runtime_context).step or 0)
        elif self.region_offset_source == "activation":
            dynamic_offset = int(
                resolve_selector_runtime(self.runtime_context).pore_bottleneck_activation_index or 0
            )
        else:
            dynamic_offset = 0

        effective_stride = min(int(self.region_stride), len(regions))
        offset = (int(self.region_offset) + dynamic_offset) % effective_stride
        staged = [
            region
            for idx, region in enumerate(regions)
            if idx % effective_stride == offset
        ]
        return staged or [regions[offset % len(regions)]]

    def _select_residue_indices_for_regions(
        self,
        *,
        residues,
        sphere_centers: np.ndarray,
        sphere_radii: np.ndarray,
        bottleneck_regions: Sequence[np.ndarray],
    ) -> list[int]:
        ranked_by_region: list[list[tuple[float, int]]] = []
        all_ranked_by_idx: dict[int, float] = {}
        for region_indices in self._staged_bottleneck_regions(bottleneck_regions):
            region_centers = sphere_centers[region_indices]
            region_radii = sphere_radii[region_indices]
            ranked: list[tuple[float, int]] = []
            for idx, residue in enumerate(residues):
                min_surface_gap = self._residue_min_bottleneck_gap(
                    residue=residue,
                    sphere_centers=region_centers,
                    sphere_radii=region_radii,
                )
                if min_surface_gap <= self.surface_gap_max:
                    ranked.append((float(min_surface_gap), idx))
                    if (
                        idx not in all_ranked_by_idx
                        or min_surface_gap < all_ranked_by_idx[idx]
                    ):
                        all_ranked_by_idx[idx] = float(min_surface_gap)
            ranked_by_region.append(sorted(ranked, key=lambda item: (item[0], item[1])))

        selected: list[int] = []
        seen: set[int] = set()
        for ranked in ranked_by_region:
            added_for_region = 0
            for _, idx in ranked:
                if idx in seen:
                    continue
                selected.append(idx)
                seen.add(idx)
                added_for_region += 1
                if added_for_region >= self.top_n:
                    break

        max_total_positions = self.max_total_positions
        if max_total_positions is not None and len(selected) < max_total_positions:
            globally_ranked = sorted(
                all_ranked_by_idx.items(),
                key=lambda item: (item[1], item[0]),
            )
            for idx, _gap in globally_ranked:
                if idx in seen:
                    continue
                selected.append(idx)
                seen.add(idx)
                if len(selected) >= max_total_positions:
                    break

        if max_total_positions is None:
            return selected
        return selected[:max_total_positions]

    def _residue_min_bottleneck_gap(
        self,
        *,
        residue,
        sphere_centers: np.ndarray,
        sphere_radii: np.ndarray,
    ) -> float:
        min_gap = None
        for atom in residue.get_atoms():
            element = str(getattr(atom, "element", "") or "").strip().upper()
            if element == "H":
                continue
            atom_name = str(atom.get_name()).strip().upper()
            if self.sidechain_only and atom_name in {"N", "CA", "C", "O", "OXT"}:
                continue
            coord = np.asarray(atom.coord, dtype=float)
            center_dist = np.linalg.norm(sphere_centers - coord[None, :], axis=1)
            gaps = center_dist - sphere_radii - float(_vdw_radius_for_atom(atom))
            atom_gap = float(np.min(gaps))
            if min_gap is None or atom_gap < min_gap:
                min_gap = atom_gap
        if min_gap is None:
            return float("inf")
        return float(min_gap)


def hole_surface(evaluator, *args, **kwargs):
    selector = HoleSurfacePositionSelector(
        None, *args, runtime_context=getattr(evaluator.context, "runtime_context", None), **kwargs
    )
    return selector.occurrence_sites(evaluator.context, evaluator.identity)


def pore_bottleneck(evaluator, *args, **kwargs):
    selector = PoreBottleneckPositionSelector(
        None, *args, runtime_context=getattr(evaluator.context, "runtime_context", None), **kwargs
    )
    return selector.occurrence_sites(evaluator.context, evaluator.identity)
