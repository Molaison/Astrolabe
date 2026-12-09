from __future__ import annotations

import dataclasses
import copy
import itertools
import json
import os
from pathlib import Path
import logging
import shutil
import time
import threading
from collections import defaultdict
from collections.abc import Mapping
from tempfile import mkdtemp
from typing import Sequence
from types import SimpleNamespace
from urllib.parse import quote

import jax
import numpy as np

# from alphafold.model import features
from alphafold3.common.folding_input import ProteinChain
from alphafold3.data import featurisation
from astrolabe.core.cyclization import serialize_cyclic_relative_patches
from astrolabe.utils.mmcif_ids import int_id_to_str_id
from astrolabe.evaluators.af3_featurisation_settings import (
    featurisation_environment,
    msa_caching_enabled,
)
from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.evaluation_conditions import CoreFeature, CyclicEncoding
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.af3_inputs import (
    apply_feature_masks,
    cyclic_settings,
    native_chain_order,
    project_condition,
    validate_legacy_input,
    validate_native_projection,
)
from astrolabe.evaluators.af3_preparation import MsaRowCache, msa_row_cache_scope
from astrolabe.evaluators.async_io import get_default_writer, parallel_map_ordered, wait_for_path
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.preparation_cache import (
    StaticFileArtifactCache,
    preparation_reuse_enabled,
)
from astrolabe.evaluators.contract import (
    CoreExecution,
    CoreInputField,
    EvaluatorContract,
    UnsupportedCondition,
)
from astrolabe.evaluators.structure_output import project_structure, structure_directory
from astrolabe.evaluators.utils import shutdown_model_handles
from astrolabe.evaluators.scores import (
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifacts,
    Scores,
)
from astrolabe.evaluators.wrappers.alphafold3 import (
    BUCKETS,
    ResultsForSeed,
    get_af3_scores,
    write_outputs,
)
from astrolabe.profiling.deep import deep_profile_scope
from astrolabe.profiling.stages import stage_span
from astrolabe.utils.af3_compat import (
    allow_all_x_protein_chains_during_featurisation,
)
from astrolabe.utils.extra_residues import (
    resolve_ligand_resname_for_protomer,
)

from astrolabe.pre_eval_hooks.af3_antibody_msa_cache import (
    apply_af3_antibody_msa_cache_hook,
    af3_input_to_json_payload,
)


class AlphaFold3Evaluator(Evaluator):
    _staged_evaluation = True
    core_contract = EvaluatorContract(
        conditions=frozenset({
            CoreFeature.BOND, CoreFeature.CYCLIC_BOND, CoreFeature.CYCLIC_ENCODING,
            CoreFeature.FEATURE_MASK,
        }),
        execution=CoreExecution.MIXED,  # Native daemon default; socket and local runners also exist.
        inputs=frozenset({
            CoreInputField.PROTEIN, CoreInputField.RNA, CoreInputField.DNA,
            CoreInputField.SMILES, CoreInputField.CCD, CoreInputField.MODIFICATION,
            CoreInputField.UNPAIRED_MSA, CoreInputField.PAIRED_MSA, CoreInputField.TEMPLATES,
            CoreInputField.USER_CCD, CoreInputField.LEGACY_BONDS, CoreInputField.LEGACY_CYCLIC_ENCODING,
        }),
    )

    def __init__(self, model_runner, output_dir, af3_conf=None):
        self._evaluation_lock = threading.RLock()
        self._reported_seed_count_mismatch = False
        self.model_runner = model_runner
        self.af3_conf = af3_conf
        self._pre_eval_hook_reports = {}
        self._af3_antibody_msa_cache = None
        self._turboab_msa = None
        if self._get_config_value(af3_conf, "turboab") is not None:
            from astrolabe.evaluators.af3_turboab import TurboAbMsa, turboab_settings

            self._turboab_msa = TurboAbMsa(turboab_settings(af3_conf, check_paths=True))
        # The request facade is a shallow copy and shares this immutable-row owner.
        self._msa_rows = MsaRowCache()
        self._artifact_cache = StaticFileArtifactCache(env_var="ASTROLABE_AF3_PREP_REUSE")
        self._prep_topology = None
        from astrolabe.evaluators.af3_buckets import PREFERRED_BUCKETS

        self._bucket_size = 40
        self._bucket_anchors = PREFERRED_BUCKETS
        self._bucket_pad_tolerance = 40
        self._default_buckets: Sequence[int] = BUCKETS
        if af3_conf is not None:
            try:
                self._bucket_pad_tolerance = int(
                    getattr(af3_conf, "bucket_pad_tolerance", 40)
                )
            except Exception:
                self._bucket_pad_tolerance = 40
            self._bucket_size = int(getattr(af3_conf, "bucket_size", 40))
            try:
                override_buckets = getattr(af3_conf, "buckets", None)
            except Exception:
                override_buckets = None
            if override_buckets:
                buckets = tuple(int(x) for x in override_buckets)
                if any(b <= 0 for b in buckets):
                    logging.warning(
                        "Ignoring invalid AF3 buckets override (non-positive): %s",
                        buckets,
                    )
                elif any(prev >= curr for prev, curr in zip(buckets, buckets[1:])):
                    logging.warning(
                        "Ignoring invalid AF3 buckets override (not strictly increasing): %s",
                        buckets,
                    )
                else:
                    self._default_buckets = buckets
                    # Existing explicit lists retain the nearby/exact policy.
                    self._bucket_size = 0
        self.buckets = {}
        self.output_dir = output_dir
        self.save_all_samples = (
            bool(getattr(af3_conf, "save_all_samples", False))
            if af3_conf is not None
            else False
        )
        self.kwargs = defaultdict(dict)
        self.query_residue_index_jumps = self._normalise_query_residue_index_jumps(
            getattr(af3_conf, "query_residue_index_jumps", None)
            if af3_conf is not None
            else None
        )

    def preparation_cache_stats(self) -> dict:
        return {
            "enabled": preparation_reuse_enabled(),
            "artifacts": self._artifact_cache.stats(),
            "msa_rows": {"entries": len(self._msa_rows._rows)},
        }

    @staticmethod
    def _chain_reuse_key(index: int, chain) -> tuple:
        return (
            index,
            type(chain).__name__,
            str(getattr(chain, "id", "") or ""),
            str(getattr(chain, "sequence", "") or ""),
            tuple(getattr(chain, "ptms", ()) or ()),
            repr(getattr(chain, "templates", None)),
            repr(getattr(chain, "ccd_ids", None)),
            repr(getattr(chain, "smiles", None)),
            hash(str(getattr(chain, "unpaired_msa", "") or "")),
            hash(str(getattr(chain, "paired_msa", "") or "")),
        )

    def _af3_input_json_payload(self, input_obj, *, name: str) -> dict:
        return af3_input_to_json_payload(input_obj, name=name)

    def _queue_span(self, step=None):
        from contextlib import contextmanager

        @contextmanager
        def _context():
            with stage_span("evaluator", "queue_wait", alias="alphafold3", step=step):
                self._evaluation_lock.acquire()
            try:
                yield
            finally:
                self._evaluation_lock.release()

        return _context()

    def _prepare_reuse_scope(self, inputs) -> None:
        signature = tuple(
            (state, self._chain_reuse_key(index, chain))
            for state, fold in inputs.items()
            for index, chain in enumerate(getattr(fold, "chains", ()) or ())
        )
        if signature != self._prep_topology:
            self._artifact_cache.clear()
            self._prep_topology = signature

    def shutdown(self) -> None:
        try:
            shutdown_model_handles(self.model_runner)
        finally:
            with featurisation_environment(None):
                self._msa_rows.clear()

    def evaluate(self, inputs=None, runtime_config=None, *, observe_output=None):
        if isinstance(inputs, Mapping) and any(
            getattr(fold, "conditions", ()) for fold in inputs.values()
        ):
            from astrolabe.evaluators.contract import EvaluationRequest

            def evaluate_projected(projected, config):
                return self._evaluate_core_projected(
                    projected, config, observe_output=observe_output,
                )

            result = self._evaluate_core(
                EvaluationRequest(inputs, runtime_config or {}),
                evaluate_projected=evaluate_projected,
            )
            return result.scores
        scores, _ = self._evaluate_af3(
            inputs, runtime_config, include_predictions=False, observe_output=observe_output,
        )
        return scores

    @staticmethod
    def _require_distinct_sample_seeds(inputs):
        for state, fold in inputs.items():
            if not fold.rng_seeds or len(set(fold.rng_seeds)) != len(fold.rng_seeds):
                raise ValueError(f"AF3 {state}: Core output requires one or more distinct native seeds")

    def _evaluate_core_projected_for_sample_loss(self, inputs, runtime_config, sample_directory, *, conditioned):
        if conditioned:
            return self._evaluate_core_projected(inputs, runtime_config, sample_directory=sample_directory)
        # Requesting a Loss crop alone must not change native input preparation.
        self._require_distinct_sample_seeds(inputs)
        return self._evaluate_af3(
            inputs, runtime_config, include_predictions=True, sample_directory=sample_directory, core_input=False,
        )

    def evaluate_core_for_frozen_confidence(self, request, *, sample_directory: Path):
        """Collect native sample observations and temporary CIFs for a frozen Raw producer."""
        def evaluate_projected(inputs, runtime_config):
            return self._evaluate_core_projected(
                inputs, runtime_config, sample_directory=sample_directory, archive_native_outputs=False,
            )

        return self._evaluate_core(request, evaluate_projected=evaluate_projected)

    def _evaluate_core_projected(
        self, inputs, runtime_config, *, sample_directory=None, archive_native_outputs=True,
        observe_output=None,
    ):
        with self._evaluation_lock:
            self._require_distinct_sample_seeds(inputs)
            settings = set()
            validated = {}
            for state, fold in inputs.items():
                validated_fold = validate_legacy_input(state, fold)
                validated[state] = validated_fold
                cyclic = cyclic_settings(validated_fold)
                if self.query_residue_index_jumps and any(cyclic):
                    raise UnsupportedCondition("AF3 cyclic encoding cannot share query residue index jumps")
                settings.add(cyclic)
            if len(settings) > 1:
                raise UnsupportedCondition("AF3 cannot mix cyclic encodings on one resident model owner")
            bound = self._bound_cyclic_settings()
            if settings and bound is not None and settings != {bound}:
                raise UnsupportedCondition("AF3 input cyclic encoding differs from the immutable model owner")
            return self._evaluate_af3(
                validated, runtime_config, include_predictions=True, sample_directory=sample_directory, core_input=True,
                archive_native_outputs=archive_native_outputs, observe_output=observe_output,
            )

    def _bound_cyclic_settings(self):
        runner = self.model_runner
        if getattr(runner, "_client", None) is not None or getattr(runner, "_socket", None) is not None:
            return runner._cyclic_asym_ids, runner._cyclic_relative_patches
        return getattr(runner, "_inference_owner_settings", None)

    def _project_core_condition(self, state, fold, value):
        projected = project_condition(fold, value)
        if isinstance(value, CyclicEncoding):
            if self.query_residue_index_jumps:
                raise UnsupportedCondition("AF3 cyclic encoding cannot share query residue index jumps")
            if not all(callable(getattr(self.model_runner, setter, None)) for setter in (
                "set_cyclic_asym_ids", "set_cyclic_relative_patches",
            )):
                raise UnsupportedCondition("selected AF3 runner does not expose cyclic encoding")
            bound = self._bound_cyclic_settings()
            if bound is not None and any(
                not set(requested).issubset(available)
                for requested, available in zip(cyclic_settings(projected), bound, strict=True)
            ):
                raise UnsupportedCondition("requested AF3 cyclic encoding is not configured on this resident owner")
        return projected

    def _evaluate_af3(
        self, inputs, runtime_config, *, include_predictions, sample_directory=None, core_input=False,
        archive_native_outputs=True, observe_output=None,
    ):
        # Legacy scientific configuration is not qualified for concurrent use.
        # Serialize this facade, but do not acquire a whole-evaluation GPU lease.
        step = getattr(resolve_runtime_context().current_run_state, "step", None)
        with self._queue_span(step):
            request = copy.copy(self)
            if (getattr(self.model_runner, "_client", None) is not None
                    or getattr(self.model_runner, "_socket", None) is not None):
                request.model_runner = copy.copy(self.model_runner)
            request.kwargs = copy.deepcopy(self.kwargs)
            request.buckets = dict(self.buckets)
            request.af3_conf = copy.deepcopy(self.af3_conf)
            request.query_residue_index_jumps = copy.deepcopy(self.query_residue_index_jumps)
            request._pre_eval_hook_reports = {}
            cache = self._af3_antibody_msa_cache
            request._af3_antibody_msa_cache = cache.fork() if cache is not None else None
            if hasattr(self, "pre_eval_hooks_config"):
                request.pre_eval_hooks_config = copy.deepcopy(self.pre_eval_hooks_config)
            runtime_ctx = resolve_runtime_context()
            context = {}
            context.update(
                step=runtime_ctx.current_run_state.step,
                out_dir=runtime_ctx.runtime_resources.out_dir,
                num_tokens=runtime_ctx.current_run_state.num_tokens,
                protomers=runtime_ctx.design_state.protomers,
                pre_eval_hooks=runtime_ctx.components.pre_eval_hooks,
                reference_selection=runtime_ctx.initializer_state.reference_selection,
            )
            for name in ("num_tokens", "pre_eval_hooks"):
                if name in context:
                    context[name] = copy.deepcopy(context[name])
            if "protomers" in context:
                context["protomers"] = {key: copy.copy(value) for key, value in context["protomers"].items()}
            predictions = None
            if include_predictions:
                predictions = []
                if context.get("step") is None:
                    context["step"] = 0
                context.setdefault("num_tokens", {})
                context.setdefault("protomers", {})
                # Standalone Core calls without a legacy trajectory can use
                # the evaluator's configured output directory.
                context.setdefault("out_dir", self.output_dir)
            request._request_context = SimpleNamespace(**context)
            request._core_evaluation = core_input
            frozen_runtime_config = copy.deepcopy(runtime_config)
            from astrolabe.profiling import span

            with stage_span("evaluator", "prepare", alias="alphafold3", step=step):
                with span("evaluator.prepare_input", backend=type(self).__name__):
                    prepared_inputs = request.prepare_input(copy.deepcopy(inputs), frozen_runtime_config)
            self._report_seed_count_mismatch(prepared_inputs)
            with deep_profile_scope("evaluator.infer", mode=None):
                with stage_span("evaluator", "infer", alias="alphafold3", step=step):
                    with span("evaluator.run_host", backend=type(self).__name__):
                        output = request.run_function(prepared_inputs)
            with stage_span("evaluator", "postprocess", alias="alphafold3", step=step):
                with span("evaluator.prepare_output", backend=type(self).__name__):
                    if not archive_native_outputs:
                        scores = Scores(
                            names=list(prepared_inputs),
                            overall=OverallScores(),
                            per_residue=PerResidueScores(metrics={"plddt": {}}),
                            residue_pair=ResiduePairScores(),
                            artifacts=ScoreArtifacts(structures={}),
                        )
                        predictions = request._confidence_samples(output, prepared_inputs, sample_directory)
                    elif include_predictions:
                        scores = request.prepare_output(
                            output, prepared_inputs, frozen_runtime_config, predictions=predictions,
                            sample_directory=sample_directory,
                        )
                    else:
                        scores = request.prepare_output(output, prepared_inputs, frozen_runtime_config)
            if observe_output is not None:
                observe_output(request, output, prepared_inputs, scores)
            # Reuse the hook cache only after this request has finished. All
            # per-request kwargs, buckets, reports and inputs stay on its copy.
            self._af3_antibody_msa_cache = request._af3_antibody_msa_cache
            return scores, tuple(predictions or ())

    def _report_seed_count_mismatch(self, inputs):
        # The default evaluator option is legacy metadata. Explicit Core
        # callers may supply any number of seeds on each folding input.
        requested = getattr(self.af3_conf, "num_seeds", 1)
        if self._reported_seed_count_mismatch or type(requested) is not int or requested <= 1:
            return
        mismatches = tuple(sorted(
            (state, tuple(fold.rng_seeds)) for state, fold in inputs.items()
            if len(fold.rng_seeds) != requested
        ))
        if mismatches:
            self._reported_seed_count_mismatch = True
            logging.warning(
                "AF3 num_seeds=%d does not generate seeds; inference uses the folding input rng_seeds: %s",
                requested, ", ".join(f"{state}={list(seeds)}" for state, seeds in mismatches),
            )

    def _confidence_samples(self, output, inputs, sample_directory):
        from astrolabe.evaluators.af3_predictions import af3_state_prediction

        predictions = []
        for state_index, state in enumerate(inputs):
            results = output[state]
            ranking = (
                (float(sample.metadata["ranking_score"]), (int(seed_result.seed), sample_index))
                for seed_result in results
                for sample_index, sample in enumerate(seed_result.inference_results)
            )
            _, selected = max(ranking, key=lambda row: row[0], default=(None, None))
            coordinate_root = sample_directory / f"state-{state_index}"
            coordinate_root.mkdir(exist_ok=True)
            predictions.append(af3_state_prediction(
                state, results, selected, {}, coordinate_root=coordinate_root,
                shifted_token_indices=bool(self.query_residue_index_jumps),
            ))
        return predictions

    @property
    def _context(self):
        if hasattr(self, "_request_context"):
            return self._request_context
        runtime_ctx = resolve_runtime_context()
        return SimpleNamespace(
            step=runtime_ctx.current_run_state.step,
            out_dir=runtime_ctx.runtime_resources.out_dir,
            num_tokens=runtime_ctx.current_run_state.num_tokens,
            protomers=runtime_ctx.design_state.protomers,
            pre_eval_hooks=runtime_ctx.components.pre_eval_hooks,
            reference_selection=runtime_ctx.initializer_state.reference_selection,
        )

    @staticmethod
    def _get_config_value(config, key, default=None):
        if config is None:
            return default
        if isinstance(config, Mapping):
            return config.get(key, default)
        try:
            return getattr(config, key)
        except (AttributeError, RuntimeError):
            return default

    def _apply_pre_eval_hooks(self, inputs):
        hook_cfg = None
        root_hook_cfg = self._get_config_value(
            getattr(self, "pre_eval_hooks_config", None),
            "af3_antibody_msa_cache",
        )
        if root_hook_cfg is None:
            global_hooks = self._get_config_value(self._context, "pre_eval_hooks")
            root_hook_cfg = self._get_config_value(
                global_hooks,
                "af3_antibody_msa_cache",
            )
        hook_cfg = root_hook_cfg

        af3_hook_cfg = self._get_config_value(self.af3_conf, "pre_eval_hooks")
        if af3_hook_cfg is not None:
            hook_cfg = self._get_config_value(
                af3_hook_cfg,
                "af3_antibody_msa_cache",
                hook_cfg,
            )
        if hook_cfg is None:
            self._pre_eval_hook_reports = {}
            return inputs
        if self._turboab_msa is not None and self._get_config_value(hook_cfg, "enabled", False):
            raise ValueError("AF3 turboab conflicts with the paper af3_antibody_msa_cache hook")

        original_inputs = inputs
        updated_inputs, reports, cache = apply_af3_antibody_msa_cache_hook(
            original_inputs,
            hook_cfg,
            output_dir=self.output_dir,
            cache=self._af3_antibody_msa_cache,
            semantic_protomers=self._semantic_protomer_expectations(),
        )
        if isinstance(original_inputs, dict) and updated_inputs is not original_inputs:
            # Preserve the existing evaluator contract: prepare_input mutates the
            # caller's mapping so prepare_output receives the same prepared inputs.
            original_inputs.clear()
            original_inputs.update(updated_inputs)
            inputs = original_inputs
        else:
            inputs = updated_inputs
        self._pre_eval_hook_reports = reports
        self._af3_antibody_msa_cache = cache
        dump_paths = self._dump_final_af3_input_jsons(
            inputs,
            hook_cfg,
            self._pre_eval_hook_reports,
        )
        for oligo_name, paths in dump_paths.items():
            self._pre_eval_hook_reports.setdefault(oligo_name, []).append(
                {
                    "action": "dump_final_input_json",
                    "path": str(paths["input_json"]),
                    "hook_report_path": str(paths["hook_report"]),
                }
            )
        return inputs

    def _semantic_protomer_expectations(self):
        return self._context.protomers

    @staticmethod
    def _semantic_state_report(reports, oligo_name):
        for report in reports.get(str(oligo_name), []) or []:
            if report.get("action") == "semantic_state_validation":
                return dict(report)
        raise RuntimeError(
            f"No semantic AF3 antibody MSA hook report found for oligo={oligo_name}"
        )

    def _dump_final_af3_input_jsons(self, inputs, hook_cfg, reports):
        if not bool(self._get_config_value(hook_cfg, "dump_final_input_json", False)):
            return {}
        raw_dir = self._get_config_value(hook_cfg, "final_input_json_dir")
        if raw_dir in (None, "", "null", "None"):
            output_dir = self.output_dir / "final_input_json"
        else:
            output_dir = Path(
                os.path.expandvars(os.path.expanduser(str(raw_dir)))
            ).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        step = int(self._get_config_value(self._context, "step", 0))
        paths = {}
        writer = get_default_writer()
        for oligo_name, input_obj in inputs.items():
            path = output_dir / f"step_{step:03d}_{oligo_name}_input.json"
            report_path = output_dir / f"step_{step:03d}_{oligo_name}_hook_report.json"
            payload = self._af3_input_json_payload(
                input_obj,
                name=f"step_{step:03d}_{oligo_name}",
            )
            # Static input staging reuses identical per-chain payloads across
            # same-length point mutations instead of rewriting them.
            self._artifact_cache.stage_text(
                path, json.dumps(payload, indent=2),
            )
            report_payload = self._semantic_state_report(reports, oligo_name)
            report_payload["step"] = step
            report_payload["final_input_json_path"] = str(path)
            writer.write_text(
                report_path, json.dumps(report_payload, indent=2, sort_keys=True),
            )
            wait_for_path(report_path)
            paths[str(oligo_name)] = {
                "input_json": path,
                "hook_report": report_path,
            }
        return paths

    @staticmethod
    def _normalise_query_residue_index_jumps(raw) -> tuple[dict[str, int], ...]:
        if raw is None:
            return ()
        if isinstance(raw, Mapping):
            raw = [raw]
        specs = []
        for item in raw or []:
            if not isinstance(item, Mapping):
                raise TypeError("query_residue_index_jumps entries must be mappings")
            after = item.get("after") or item.get("jump_after") or item.get("break_after")
            offset = item.get("offset") or item.get("jump") or item.get("gap")
            if after is None or offset is None:
                raise ValueError("query_residue_index_jumps entries require after and offset")
            specs.append({"after": int(after), "offset": int(offset)})
        return tuple(specs)

    @staticmethod
    def _reference_soft_select_enabled(context=None) -> bool:
        try:
            if context is None:
                state = resolve_runtime_context().initializer_state.reference_selection
            elif hasattr(context, "reference_selection"):
                state = context.reference_selection
            else:
                state = context.initializer_state.reference_selection
        except (RuntimeError, AttributeError):
            return False
        config = getattr(state, "config", None)
        return bool(config is not None and getattr(config, "mode", None) == "soft_select")

    def _should_use_default_buckets(self, num_tokens: int | None) -> bool:
        """Whether to pad to a nearby default bucket size (vs exact token length)."""
        if num_tokens is None:
            return True
        next_bucket = None
        for b in self._default_buckets:
            if b >= num_tokens:
                next_bucket = b
                break
        if next_bucket is None:
            return False
        return (next_bucket - num_tokens) <= self._bucket_pad_tolerance

    def run_function(self, input_feat):
        output = {}
        for oligo, feat in input_feat.items():
            output[oligo] = self.predict_structure(
                fold_input=feat,
                model_runner=self.model_runner,
                buckets=self.buckets.get(oligo),
                featurisation_config=self.af3_conf,
                msa_row_cache=self._msa_rows,
                **self.kwargs[oligo],
            )
        return output

    def prepare_input(self, inputs, runtime_config=None):
        self.kwargs = defaultdict(dict)
        self._prepare_reuse_scope(inputs)
        inputs = self._apply_pre_eval_hooks(inputs)
        if self._turboab_msa is not None:
            for state, fold in inputs.items():
                inputs[state] = self._turboab_msa.prepare(state, fold)
        # Convert lightweight folding inputs to AF3 folding_input.Input for featurisation.
        # Mutates the `inputs` mapping so `prepare_output` sees AF3 chain types too.
        from astrolabe.utils.af3_compat import to_af3_input

        # Use per-step token counts derived from the *current* inputs (post-mutation),
        # not the one-time `current_run_state.num_tokens` snapshot.
        num_tokens_by_oligo = {}
        for oligo, v in inputs.items():
            token_count = 0
            try:
                chains = getattr(v, "chains", None) or []
                for chain in chains:
                    seq = getattr(chain, "sequence", None)
                    if isinstance(seq, str):
                        token_count += len(seq)
            except Exception:
                token_count = 0
            baseline = self._context.num_tokens.get(oligo)
            if baseline is not None:
                # AF3 tokenization includes non-polymer chains (e.g. ligands). Sequence
                # lengths alone can undercount tokens when small molecules are present,
                # which in turn can disable bucket sharing and cause unnecessary recompiles.
                try:
                    token_count = max(int(token_count), int(baseline))
                except Exception:
                    token_count = int(baseline)
            elif token_count <= 0:
                token_count = baseline
            num_tokens_by_oligo[oligo] = token_count

        for k, v in list(inputs.items()):
            if getattr(self, "_core_evaluation", False):
                cyclic_asym_ids, cyclic_relative_patches = cyclic_settings(v)
                if cyclic_asym_ids or cyclic_relative_patches:
                    self.kwargs[k]["cyclic_asym_ids"] = cyclic_asym_ids
                    self.kwargs[k]["cyclic_relative_patches"] = cyclic_relative_patches
                    self.kwargs[k]["cyclic_chain_order"] = native_chain_order(v)
            else:
                self._prepare_legacy_cyclic_input(k, v)
            if self.query_residue_index_jumps:
                self.kwargs[k]["query_residue_index_jumps"] = self.query_residue_index_jumps
            if getattr(v, "projected_bonds", ()):
                self.kwargs[k]["projected_bonds"] = v.projected_bonds
            if getattr(v, "feature_masks", ()):
                self.kwargs[k]["feature_masks"] = v.feature_masks
            inputs[k] = to_af3_input(v)
        buckets_by_oligo = {}
        for oligo in inputs.keys():
            num_tokens = num_tokens_by_oligo.get(oligo)
            if self._bucket_size:
                from astrolabe.evaluators.af3_buckets import TokenBuckets

                buckets_by_oligo[oligo] = TokenBuckets(
                    width=self._bucket_size,
                    preferred=self._bucket_anchors,
                    tolerance=self._bucket_pad_tolerance,
                )
                continue
            use_defaults = self._should_use_default_buckets(num_tokens)
            buckets_by_oligo[oligo] = self._default_buckets if use_defaults else None
            logging.debug(
                "AF3 buckets for %s: num_tokens=%s use_defaults=%s pad_tolerance=%s",
                oligo,
                num_tokens,
                use_defaults,
                self._bucket_pad_tolerance,
            )
        self.buckets = buckets_by_oligo
        return inputs

    def _prepare_legacy_cyclic_input(self, state, fold):
        chain_ids = [str(getattr(chain, "id", "")) for chain in getattr(fold, "chains", ()) or ()]
        cyclic_chain_ids = {str(chain_id) for chain_id in getattr(fold, "cyclic_chain_ids", None) or ()}
        if cyclic_chain_ids:
            self.kwargs[state]["cyclic_asym_ids"] = tuple(
                index for index, chain_id in enumerate(chain_ids, start=1)
                if chain_id in cyclic_chain_ids
            )
        patches = serialize_cyclic_relative_patches(
            getattr(fold, "cyclic_relative_patches", None), chain_ids=chain_ids
        )
        if patches:
            self.kwargs[state]["cyclic_relative_patches"] = patches

    def prepare_output(self, outputs, inputs, runtime_config, *, predictions=None, sample_directory=None):
        step = self._context.step
        with stage_span("evaluator", "write_io", alias="alphafold3", step=step):
            return self._prepare_output_impl(
                outputs, inputs, runtime_config,
                predictions=predictions, sample_directory=sample_directory,
            )

    def _prepare_output_impl(self, outputs, inputs, runtime_config, *, predictions=None, sample_directory=None):

        per_proto_plddt = defaultdict(list)
        step = self._context.step
        if slot := runtime_config.get("_trajectory_coordinate_slot"):
            structure_path = Path(slot)
            structure_path.mkdir(parents=True, exist_ok=True)
        else:
            structure_path = structure_directory(self._context.out_dir, getattr(self, "alias", None))

        complex_dump_paths = {}
        soft_select_candidates = self._reference_soft_select_enabled(self._context)
        candidate_payloads: dict[tuple[int, int], dict[str, dict]] = defaultdict(
            lambda: {
                "plddt": {},
                "ptm": {},
                "pae": {},
                "pde": {},
                "iptm": {},
                "per_proto_scores": defaultdict(list),
                "chain_pair_scores": {},
                "complex_paths": {},
            }
        )
        candidate_keys_by_oligo: dict[str, set[tuple[int, int]]] = {}
        scores_by_oligo = {}
        core_input = getattr(self, "_core_evaluation", predictions is not None)
        core_archive = None
        if predictions is not None and sample_directory is None:
            root = Path(self.output_dir) / "core_samples"
            root.mkdir(parents=True, exist_ok=True)
            core_archive = Path(mkdtemp(prefix="core-", dir=root))

        def write_model_with_ligand_names(source_path, dest_path, lig_name_mapping):
            with open(source_path, "r") as f:
                lines = f.read()
            for source_name, resolved_name in lig_name_mapping.items():
                lines = lines.replace(source_name, resolved_name)
            lines += '_dummy.title ""\n'
            writer = get_default_writer()
            writer.write_text(dest_path, lines)
            # The caller projects this CIF immediately.
            wait_for_path(dest_path)

        def append_protomer_plddt(dest, oligo_name, chains, sample_plddts, protomer_keys):
            for protomer, chain in zip(protomer_keys, chains):
                if not isinstance(chain, ProteinChain):
                    continue
                values = [sample.get(chain.id, ()) for sample in sample_plddts]
                if not values or any(len(row) != len(chain.sequence) for row in values):
                    raise ValueError(
                        f"AF3 {oligo_name} chain {chain.id} must have "
                        f"{len(chain.sequence)} residue pLDDT values per sample."
                    )
                dest[protomer].append(np.mean(values, axis=0) / 100.0)

        def ligand_resname_mapping_for_oligo(protomer_keys):
            mapping = {}
            for i, proto in enumerate(protomer_keys):
                protomer = self._context.protomers[proto]
                if protomer.type not in {ProtomerTypes.SMILES, ProtomerTypes.CCD}:
                    continue

                cid = int_id_to_str_id(i + 1)
                protomer_name = str(getattr(protomer, "name", proto))
                ccd_code = None
                if protomer.type == ProtomerTypes.CCD:
                    ccd_values = [
                        str(x).strip().upper()
                        for x in str(getattr(protomer, "sequence", "")).split("+")
                        if str(x).strip()
                    ]
                    if len(ccd_values) == 1:
                        ccd_code = ccd_values[0]

                resolved_name = resolve_ligand_resname_for_protomer(
                    protomer_key=proto,
                    protomer_name=protomer_name,
                    ccd_code=ccd_code,
                )
                mapping[f"LIG_{cid}"] = resolved_name
                if ccd_code:
                    mapping[ccd_code] = resolved_name
            return mapping

        # Each state's native samples are independent: score them concurrently
        # while preserving the exact input ordering in the final Scores object.
        scores_by_oligo = dict(parallel_map_ordered(
            lambda name: (name, get_af3_scores(outputs[name])),
            list(inputs.keys()),
        ))

        for state_index, (oligo_name, input) in enumerate(inputs.items()):
            # raw model output
            state_label = quote(oligo_name, safe="") if core_input else oligo_name
            jobname = f"step_{step:03d}_{state_label}"
            protomer_keys = oligo_name
            if core_input and (
                oligo_name not in self._context.num_tokens
                or len(oligo_name) != len(input.chains)
                or not all(key in self._context.protomers for key in oligo_name)
            ):
                # An explicit Core state name is not a sequence of protomer IDs.
                protomer_keys = ()
            lig_name_mapping = ligand_resname_mapping_for_oligo(protomer_keys)

            archive = write_outputs(
                all_inference_results=outputs[oligo_name],
                output_dir=self.output_dir / jobname,
                job_name=jobname,
                save_all_samples=self.save_all_samples,
            )
            archive_paths = dict(archive.samples) if predictions is not None else None
            write_model_with_ligand_names(
                self.output_dir / jobname / f"{jobname}_model.cif",
                structure_path / f"{jobname}_model.cif",
                lig_name_mapping,
            )
            project_structure(structure_path / f"{jobname}_model.cif", self._context.out_dir, getattr(self, "alias", None))
            complex_dump_paths[oligo_name] = structure_path / f"{jobname}_model.cif"

            scores = scores_by_oligo[oligo_name]
            append_protomer_plddt(
                per_proto_plddt, oligo_name, input.chains,
                scores["per_res_scores"]["per_chain_plddt"], protomer_keys,
            )

            if soft_select_candidates:
                candidate_keys_by_oligo[oligo_name] = set()
            candidate_dir = self.output_dir / jobname / "reference_candidates"
            for results_for_seed in outputs[oligo_name] if soft_select_candidates else ():
                seed = int(results_for_seed.seed)
                for sample_idx, inference_result in enumerate(results_for_seed.inference_results):
                    key = (seed, int(sample_idx))
                    candidate_jobname = (
                        f"{jobname}_candidate_seed{seed}_sample{sample_idx:03d}"
                    )
                    single_result = ResultsForSeed(
                        seed=seed,
                        inference_results=[inference_result],
                        full_fold_input=results_for_seed.full_fold_input,
                        embeddings=results_for_seed.embeddings,
                    )
                    candidate_output_dir = candidate_dir / f"seed-{seed}_sample-{sample_idx}"
                    write_outputs(
                        all_inference_results=[single_result],
                        output_dir=candidate_output_dir,
                        job_name=candidate_jobname,
                    )
                    candidate_model = candidate_output_dir / f"{candidate_jobname}_model.cif"
                    if not candidate_model.exists():
                        continue
                    if archive_paths is not None:
                        archive_paths.setdefault(key, candidate_model)
                    candidate_path = structure_path / f"{candidate_jobname}_model.cif"
                    write_model_with_ligand_names(
                        candidate_model,
                        candidate_path,
                        lig_name_mapping,
                    )
                    project_structure(candidate_path, self._context.out_dir, getattr(self, "alias", None))
                    candidate_scores = get_af3_scores([single_result])
                    payload = candidate_payloads[key]
                    payload["complex_paths"][oligo_name] = candidate_path
                    payload["plddt"][oligo_name] = [
                        np.array(candidate_scores["per_res_scores"]["per_res_plddt"][0])
                        / 100.0
                    ]
                    payload["ptm"][oligo_name] = candidate_scores["per_str_scores"]["ptm"]
                    payload["iptm"][oligo_name] = candidate_scores["per_str_scores"]["iptm"]
                    payload["pde"][oligo_name] = candidate_scores["per_str_scores"][
                        "predicted_distance_error"
                    ]
                    payload["pae"][oligo_name] = candidate_scores["inter_o_cross_scores"][
                        "pae_xchain"
                    ]
                    payload["chain_pair_scores"][oligo_name] = candidate_scores[
                        "chain_pair_scores"
                    ]
                    append_protomer_plddt(
                        payload["per_proto_scores"], oligo_name, input.chains,
                        candidate_scores["per_res_scores"]["per_chain_plddt"], protomer_keys,
                    )
                    candidate_keys_by_oligo[oligo_name].add(key)
            if predictions is not None:
                from astrolabe.evaluators.af3_predictions import af3_state_prediction

                coordinate_root = None
                if sample_directory is not None:
                    coordinate_root = sample_directory / f"state-{state_index}"
                    coordinate_root.mkdir(exist_ok=True)
                elif core_archive is not None:
                    archive_state = core_archive / f"state-{state_index}"
                    archive_state.mkdir()
                    for (seed, index), source in archive_paths.items():
                        path = archive_state / f"seed-{seed}_sample-{index}.cif"
                        get_default_writer().copy_file(source, path)
                        wait_for_path(path)
                        archive_paths[seed, index] = path
                predictions.append(af3_state_prediction(
                    oligo_name, outputs[oligo_name], archive.selected, archive_paths,
                    shifted_token_indices=bool(self.query_residue_index_jumps),
                    coordinate_root=coordinate_root,
                ))
        plddt = {}
        ptm = {}
        pae = {}
        pde = {}
        iptm = {}
        chain_pair_scores = {}
        for oligo_name in inputs.keys():
            scores = scores_by_oligo[oligo_name]
            plddt[oligo_name] = [
                np.array(score) / 100
                for score in scores["per_res_scores"]["per_res_plddt"]
            ]
            ptm[oligo_name] = scores["per_str_scores"]["ptm"]
            iptm[oligo_name] = scores["per_str_scores"]["iptm"]
            pde[oligo_name] = scores["per_str_scores"]["predicted_distance_error"]
            pae[oligo_name] = scores["inter_o_cross_scores"]["pae_xchain"]
            chain_pair_scores[oligo_name] = scores["chain_pair_scores"]

        def build_scores(
            *,
            plddt_map,
            ptm_map,
            iptm_map,
            pae_map,
            pde_map,
            protomer_plddt_map,
            chain_pair_map,
            paths_map,
        ) -> Scores:
            overall_metrics = {}
            overall_units = {}
            pair_metrics = {}
            pair_units = {}
            if ptm_map:
                overall_metrics["ptm"] = {
                    k: (v if isinstance(v, list) else [v]) for k, v in ptm_map.items()
                }
                overall_units["ptm"] = "fraction"
            if iptm_map:
                overall_metrics["iptm"] = {
                    k: (v if isinstance(v, list) else [v]) for k, v in iptm_map.items()
                }
                overall_units["iptm"] = "fraction"
            for metric_name, raw_map in (("pae", pae_map), ("pde", pde_map)):
                overall_part = {}
                pair_part = {}
                for oligo, raw_values in raw_map.items():
                    series = raw_values if isinstance(raw_values, list) else [raw_values]
                    ranks = {np.ndim(v) for v in series if v is not None}
                    if ranks == {2}:
                        pair_part[oligo] = series
                    else:
                        overall_part[oligo] = series
                if overall_part:
                    overall_metrics[metric_name] = overall_part
                    overall_units[metric_name] = "angstrom"
                if pair_part:
                    pair_metrics[metric_name] = pair_part
                    pair_units[metric_name] = "angstrom"
            protomer_plddt = dict(protomer_plddt_map)
            return Scores(
                names=list(inputs.keys()),
                overall=OverallScores(
                    metrics=overall_metrics,
                    units=overall_units,
                    chain_pair_metrics=chain_pair_map or None,
                ),
                per_residue=PerResidueScores(
                    metrics={"plddt": plddt_map},
                    units={"plddt": "fraction"} if (plddt_map or protomer_plddt) else {},
                    protomer_plddt=protomer_plddt,
                ),
                residue_pair=ResiduePairScores(
                    metrics=pair_metrics,
                    units=pair_units,
                ),
                artifacts=ScoreArtifacts(structures=paths_map),
            )

        scores = build_scores(
            plddt_map=plddt,
            ptm_map=ptm,
            iptm_map=iptm,
            pae_map=pae,
            pde_map=pde,
            protomer_plddt_map=per_proto_plddt,
            chain_pair_map=chain_pair_scores,
            paths_map=complex_dump_paths,
        )
        # The legacy sidecar reader cannot follow a main CIF after a durable
        # snapshot relocates it. Publish the *selected* sample's full PAE with
        # explicit residue labels before returning the Core result. Keep the
        # existing AF3 token-to-residue mean and native sample selection.
        if predictions is not None:
            from astrolabe.evaluators.contract import Axis, CoordinateLabel
            from astrolabe.losses.utils import pae_residue_aggregation

            for prediction in predictions:
                selected = next(sample for sample in prediction.samples
                                if sample.key == prediction.selected)
                metric, = (metric for metric in selected.metrics if metric.name == "full_pae")
                left, right = metric.axes
                if left.labels is None or left.labels != right.labels:
                    raise ValueError("AF3 selected PAE requires matching explicit token axes")
                matrix, labels = pae_residue_aggregation(
                    [label.residue_index for label in left.labels],
                    [label.chain_id for label in left.labels], metric.values,
                )
                axes = (Axis("residue", tuple(CoordinateLabel(str(chain), int(position))
                                              for chain, position in labels)),) * 2
                scores.residue_pair.publish(
                    "pae", prediction.state, [matrix], unit=metric.unit, axes=axes,
                )
        if self._pre_eval_hook_reports:
            scores.pre_eval_hook_reports = self._pre_eval_hook_reports
        if soft_select_candidates and candidate_keys_by_oligo:
            common_keys = set.intersection(*candidate_keys_by_oligo.values())
            candidates = []
            for key in sorted(common_keys):
                payload = candidate_payloads[key]
                candidates.append(
                    build_scores(
                        plddt_map=payload["plddt"],
                        ptm_map=payload["ptm"],
                        iptm_map=payload["iptm"],
                        pae_map=payload["pae"],
                        pde_map=payload["pde"],
                        protomer_plddt_map=payload["per_proto_scores"],
                        chain_pair_map=payload["chain_pair_scores"],
                        paths_map=payload["complex_paths"],
                    )
                )
            if candidates:
                scores.candidate_scores = candidates
        return scores

    @staticmethod
    def _apply_query_residue_index_jumps(featurised_examples, fold_input, specs) -> list:
        if not specs:
            return featurised_examples
        protein_lengths = [
            len(chain.sequence) for chain in fold_input.chains if isinstance(chain, ProteinChain)
        ]
        if not protein_lengths:
            raise ValueError("query_residue_index_jumps require at least one protein chain")
        starts = np.cumsum([0] + protein_lengths[:-1])
        total_len = sum(protein_lengths)
        patched = []
        for example in featurised_examples:
            if isinstance(example, dict):
                residue_index = np.asarray(example["residue_index"])
                seq_mask = np.asarray(example["seq_mask"]).astype(bool)
                is_protein = np.asarray(example["is_protein"]).astype(bool)
            else:
                token_features = example.token_features
                residue_index = np.asarray(token_features.residue_index)
                seq_mask = np.asarray(token_features.mask).astype(bool)
                is_protein = np.asarray(token_features.is_protein).astype(bool)
            protein_positions = np.where(seq_mask & is_protein)[0]
            if protein_positions.size < total_len:
                raise ValueError(
                    "Cannot apply AF3 query_residue_index_jumps: protein token count "
                    f"{protein_positions.size} < expected {total_len}"
                )
            updated = residue_index.copy()
            protein_positions = protein_positions[:total_len]
            for spec in specs:
                after = spec["after"]
                offset = spec["offset"]
                for start, length in zip(starts, protein_lengths):
                    if after <= 0 or after >= length:
                        raise ValueError(
                            f"query_residue_index_jumps after={after} is outside chain length {length}"
                        )
                    updated[protein_positions[start + after : start + length]] += offset
            if isinstance(example, dict):
                patched_example = dict(example)
                patched_example["residue_index"] = updated.astype(residue_index.dtype, copy=False)
                patched.append(patched_example)
            else:
                patched_token_features = dataclasses.replace(
                    token_features,
                    residue_index=updated.astype(residue_index.dtype, copy=False),
                )
                patched.append(dataclasses.replace(example, token_features=patched_token_features))
        logging.info("AF3 query residue_index jump applied: specs=%s", specs)
        return patched

    @staticmethod
    def predict_structure(fold_input, model_runner, buckets, *, featurisation_config=None,
                          msa_row_cache=None, **kwargs):
        """Runs the full inference pipeline to predict structures for each seed."""

        cyclic_asym_ids = tuple(
            int(x) for x in (kwargs.pop("cyclic_asym_ids", ()) or ())
        )
        if hasattr(model_runner, "set_cyclic_asym_ids"):
            model_runner.set_cyclic_asym_ids(cyclic_asym_ids)
        cyclic_relative_patches = tuple(
            tuple(int(y) for y in x)
            for x in (kwargs.pop("cyclic_relative_patches", ()) or ())
        )
        if hasattr(model_runner, "set_cyclic_relative_patches"):
            model_runner.set_cyclic_relative_patches(cyclic_relative_patches)
        logging.debug(f"Featurising data for seeds {fold_input.rng_seeds}...")
        featurisation_start_time = time.time()
        from astrolabe.utils.af3_compat import request_ccd

        ccd = request_ccd(fold_input.user_ccd)
        if "init_guess_path" in kwargs:
            if "init_guess_chain" not in kwargs:
                raise ValueError("init_guess_chain not found in kwargs")
            init_guess_positions = featurisation.generate_initial_guess(
                init_guess_path=kwargs["init_guess_path"], ccd=ccd
            )
            kwargs["init_guess_positions"] = init_guess_positions
        query_residue_index_jumps = tuple(kwargs.pop("query_residue_index_jumps", ()) or ())
        projected_bonds = kwargs.pop("projected_bonds", ())
        cyclic_chain_order = kwargs.pop("cyclic_chain_order", ())
        feature_masks = kwargs.pop("feature_masks", ())
        from astrolabe.evaluators.af3_buckets import TokenBuckets, install_bucket_dispatch

        if isinstance(buckets, TokenBuckets):
            install_bucket_dispatch(featurisation.pipeline)
        with featurisation_environment(featurisation_config), allow_all_x_protein_chains_during_featurisation(fold_input):
            with msa_row_cache_scope(msa_row_cache if msa_caching_enabled() else None):
                featurised_examples = featurisation.featurise_input(
                    fold_input=fold_input, buckets=buckets, ccd=ccd, verbose=True, **kwargs
                )
        for example in featurised_examples if projected_bonds or cyclic_chain_order else ():
            validate_native_projection(example, projected_bonds, cyclic_chain_order)
        if feature_masks:
            featurised_examples = [apply_feature_masks(example, feature_masks) for example in featurised_examples]
        featurised_examples = AlphaFold3Evaluator._apply_query_residue_index_jumps(
            featurised_examples,
            fold_input,
            query_residue_index_jumps,
        )
        logging.debug(
            f"Featurising data for seeds {fold_input.rng_seeds} took "
            f" {time.time() - featurisation_start_time:.2f} seconds."
        )
        all_inference_start_time = time.time()
        all_inference_results = []
        for seed, example in zip(fold_input.rng_seeds, featurised_examples):
            logging.debug(f"Running model inference for seed {seed}...")
            inference_start_time = time.time()
            staged_extract = getattr(model_runner, "run_inference_and_extract_for_seed", None)
            seeded_remote = getattr(model_runner, "run_inference_for_seed", None)
            if callable(staged_extract):
                inference_results = staged_extract(example, seed, fold_input.name)
            elif callable(seeded_remote):
                result = seeded_remote(example, seed)
            elif (getattr(model_runner, "_client", None) is not None
                    or getattr(model_runner, "_socket", None) is not None):
                # RPC clients only assemble host requests. Even creating a
                # PRNG key on JAX's default GPU would bypass owner admission.
                with jax.default_device(jax.local_devices(backend="cpu")[0]):
                    rng_key = jax.random.PRNGKey(seed)
                result = model_runner.run_inference(example, rng_key)
            else:
                rng_key = jax.random.PRNGKey(seed)
                result = model_runner.run_inference(example, rng_key)
            if not callable(staged_extract):
                inference_results = model_runner.extract_structures(
                    batch=example, result=result, target_name=fold_input.name
                )
            all_inference_results.append(
                ResultsForSeed(
                    seed=seed,
                    inference_results=inference_results,
                    full_fold_input=fold_input,
                )
            )
            logging.debug(
                "Running model inference and extracting output structures for seed"
                f" {seed} took  {time.time() - inference_start_time:.2f} seconds."
            )
        logging.debug(
            "Running model inference and extracting output structures for seeds"
            f" {fold_input.rng_seeds} took "
            f" {time.time() - all_inference_start_time:.2f} seconds."
        )
        return all_inference_results
