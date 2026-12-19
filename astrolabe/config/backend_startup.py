"""Cheap, selected-backend startup checks; never imports or starts a model.

``options`` are the already merged and resolved settings for one selected backend.
Path checks reflect only assets visible to this process, not child imports or
remote service readiness.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import math
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

from astrolabe.config.loss_config import BINDCRAFT_DSSP_LOSSES, odesign_tmscore_cache
from astrolabe.config.mutator_config import PROTEIN_MPNN_MODEL_TYPES


_RNA = frozenset({'drfold2', 'numonomer', 'zfold', 'rnabpflow'})
_MPNN = frozenset({'mpnn', 'ligandmpnn', 'grouped_ligandmpnn', 'ProteinMPNN', 'membranempnn',
                  'MultistateProteinMPNN', 'multistate_proteinmpnn',
                  'FarApartTiedMultitargetLigandMPNN', 'far_apart_tied_multitarget_ligandmpnn'})
_MPNN_CHECKPOINTS = {
    'protein_mpnn': 'checkpoint_protein_mpnn',
    'ligand_mpnn': 'checkpoint_ligand_mpnn',
    'per_residue_label_membrane_mpnn': 'checkpoint_per_residue_label_membrane_mpnn',
    'global_label_membrane_mpnn': 'checkpoint_global_label_membrane_mpnn',
    'soluble_mpnn': 'checkpoint_soluble_mpnn',
}
_MISSING = (None, '', 'None', 'null', '???')
_OWN_PYTHON_ASSET = frozenset({
    'bioemu2', 'esmfold2', 'mol1', 'mol-1', 'rfd4', 'vdm_ligand', 'surfdesign',
    'surfpro', 'dplm', 'nemo', 'proton_pottsmpnn', 'proton-pottsmpnn', 'vdm_proton',
})


def _validate_common_options(family, kind, cfg, root, *, allow_unresolved=False):
    """Check consumed controls, not the vendor's entire scientific schema.

    Only explicitly supplied values are checked. In particular, null remains
    meaningful for optional assets, attached services and inherited execution
    policy. Numeric YAML strings and booleans are not numeric controls.
    """
    errors = []
    absent = object()

    def get(field):
        node = cfg
        for part in field.split('.'):
            if not isinstance(node, Mapping) or part not in node:
                return absent
            node = node[part]
        if allow_unresolved and isinstance(node, str) and '${' in node:
            return absent
        return node

    def fail(field, message):
        errors.append(f'{root}.{field}: {message}')

    def numeric(field, low=0, *, integer=True, high=None, positive=False, nullable=False):
        raw = get(field)
        if raw is absent or (raw is None and nullable):
            return
        correct_type = type(raw) is int if integer else type(raw) in (int, float)
        try:
            good = (correct_type and (type(raw) is int or math.isfinite(raw)) and raw >= low
                    and (not positive or raw > 0) and (high is None or raw <= high))
        except (OverflowError, TypeError, ValueError):
            good = False
        if not good:
            bound = '> 0' if positive else f'>= {low}'
            if high is not None:
                bound += f' and <= {high}'
            fail(field, f'expected {"integer" if integer else "finite number"} {bound}')

    def boolean(field, *, binary=False):
        raw = get(field)
        if raw is not absent and not (type(raw) is bool or (binary and type(raw) is int and raw in (0, 1))):
            fail(field, 'expected boolean' + (' or integer 0/1' if binary else ''))

    def enum(field, allowed, *, nullable=False):
        raw = get(field)
        if raw is not absent and not (raw is None and nullable):
            if not isinstance(raw, str) or raw not in allowed:
                fail(field, f'must be one of {sorted(allowed)!r}')

    def text(field, *, nullable=False):
        raw = get(field)
        if raw is not absent and not (nullable and raw in (None, '')):
            if not isinstance(raw, (str, os.PathLike)) or not str(raw).strip():
                fail(field, 'expected nonempty name or path')

    def mapping(field):
        raw = get(field)
        if raw is not absent and not isinstance(raw, Mapping):
            fail(field, 'expected mapping')

    def seed(field='seed', *, nullable=True):
        numeric(field, high=2**32 - 1, nullable=nullable)

    # NativeModelClient consumes these for AF2/AF3/ESMFold/RhoFold.
    native = family == 'evaluator' and kind in {'alphafold2', 'alphafold3', 'esmfold', 'rhofold'}
    mpnn = family == 'mutator' and str(kind).lower() in {name.lower() for name in _MPNN}
    if native or mpnn:
        enum('execution_mode', {'daemon', 'in_process'}, nullable=True)
        if native:
            enum('execution', {'daemon', 'in_process'}, nullable=True)
    for field in ('execution_request_timeout', 'request_timeout', 'startup_timeout', 'shutdown_timeout'):
        numeric(field, integer=False, positive=True, nullable=True)
    numeric('execution_max_frame_bytes', 1)

    if family == 'evaluator':
        if kind == 'bioemu2':
            for field in ('num_samples', 'batch_size', 'propagation_steps'):
                numeric(field, 1)
            numeric('lag_time_ns', integer=False, positive=True)
            seed()
            enum('mode', {'equilibrium', 'structure', 'propagation'})
            enum('sampler', {'edm', 'edm_gd', 'edm_fk', 'edm_fkc'})
            enum('matmul_precision', {'highest', 'high', 'medium'})
            for field in ('device', 'precision'):
                text(field)
            boolean('compile_denoiser')
        elif kind == 'alphafold2':
            numeric('model_id', 1, high=5)
            enum('suffix', {'ptm', 'multimer', 'multimer_v2', 'multimer_v3'})
            numeric('recycles')
            numeric('msa_clusters', 1)
            mapping('initial_guess')
            for field in ('enabled', 'use_initial_prev_pos', 'use_template_features',
                          'allow_missing_chains', 'allow_missing_residues'):
                # enabled:null means auto-enable when a path is provided.
                if field != 'enabled' or get('initial_guess.enabled') is not None:
                    boolean('initial_guess.' + field)
        elif kind == 'alphafold3':
            for field in ('num_samples', 'num_seeds'):
                numeric(field, 1)
            for field in ('num_recycles', 'refstructure_workers', 'refstructure_cache_max_entries',
                          'msa_cache_max_entries', 'bucket_pad_tolerance', 'bucket_size'):
                numeric(field)
            for field in ('refstructure_cache', 'msa_cache'):
                boolean(field, binary=True)
            boolean('save_embeddings')
            text('service_socket', nullable=True)
            buckets = get('buckets')
            if buckets is not absent and buckets is not None and (
                    not isinstance(buckets, (list, tuple)) or not buckets
                    or any(type(x) is not int or x <= 0 for x in buckets)
                    or list(buckets) != sorted(set(buckets))):
                fail('buckets', 'expected strictly increasing positive integer list or null')
        elif kind == 'esmfold':
            text('model_name')  # Both cache identifiers and local .pt files work.
            text('device', nullable=True)
        elif kind == 'protenix':
            text('model_name', nullable=True)  # May be inferred from checkpoint stem.
            enum('dtype', {'fp32', 'fp16', 'bf16'})
            for field in ('model', 'sample_diffusion', 'sample_diffusion.guidance',
                          'infer_setting', 'data', 'data.msa', 'data.template',
                          'model.constraint_embedder', 'skip_amp'):
                mapping(field)
            numeric('model.N_cycle')  # Native trunk initializes s/z before the recycle loop.
            for field in ('N_sample', 'N_step', 'N_sample_mini_rollout', 'N_step_mini_rollout'):
                numeric('sample_diffusion.' + field, 1)
            for field in ('gamma0', 'gamma_min', 'noise_scale_lambda', 'step_scale_eta'):
                numeric('sample_diffusion.' + field, integer=False)
            for field in ('chunk_size', 'lddt_metrics_chunk_size', 'sample_diffusion_chunk_size'):
                numeric('infer_setting.' + field, 1, nullable=True)
            for field in ('num_workers', 'data.num_dl_workers'):
                numeric(field)
            for field in ('need_atom_confidence', 'sorted_by_ranking_score', 'load_strict',
                          'use_msa', 'enable_tf32', 'enable_efficient_fusion',
                          'enable_diffusion_shared_vars_cache', 'msa_pair_as_unpair',
                          'use_template', 'use_rna_msa', 'use_seeds_in_json',
                          'use_deepspeed_evo_attention', 'data.msa.enable',
                          'data.msa.enable_rna_msa', 'data.template.enable',
                          'sample_diffusion.guidance.enable'):
                boolean(field)
            seed()
            seeds = get('seeds')
            if seeds is not absent:
                if not isinstance(seeds, (list, tuple)) or not seeds:
                    fail('seeds', 'expected nonempty integer seed list')
                else:
                    for index, item in enumerate(seeds):
                        if type(item) is not int or not 0 <= item <= 2**32 - 1:
                            fail(f'seeds.{index}', 'expected integer seed in [0, 4294967295]')
        elif kind == 'boltz':
            numeric('recycling_steps')
            numeric('num_workers')  # DataLoader supports zero workers.
            for field in ('sampling_steps', 'diffusion_samples'):
                numeric(field, 1)
            devices = get('devices')
            if devices is not absent and not (
                    type(devices) is int and devices > 0 or devices == 'auto'
                    or isinstance(devices, (list, tuple)) and devices
                    and all(type(x) is int and x >= 0 for x in devices)
                    and len(set(devices)) == len(devices)):
                fail('devices', 'expected positive count, auto, or unique nonnegative device indices')
            enum('accelerator', {'auto', 'cpu', 'gpu', 'cuda', 'mps', 'tpu'})
            enum('output_format', {'mmcif', 'pdb'})
            enum('msa_pairing_strategy', {'greedy', 'complete'})
            for field in ('write_full_pae', 'write_full_pde', 'use_msa_server'):
                boolean(field)
            text('msa_server_url', nullable=True)
        elif kind == 'chai1':
            numeric('num_trunk_recycles')
            numeric('recycle_msa_subsample')
            for field in ('num_diffn_timesteps', 'num_diffn_samples', 'num_trunk_samples'):
                numeric(field, 1)
            for field in ('use_esm_embeddings', 'use_msa_server', 'use_templates_server',
                          'low_memory', 'fasta_names_as_cif_chains'):
                boolean(field)
            seed()
        elif kind == 'rf3':
            numeric('n_recycles')
            for field in ('diffusion_batch_size', 'num_steps'):
                numeric(field, 1)
            numeric('template_noise_scale', integer=False)
            numeric('early_stopping_plddt_threshold', integer=False, nullable=True)
            for field in ('fallback_conformer_to_input_coords', 'compress_outputs'):
                # Null fallback deliberately removes the override in _engine_config.
                if field != 'fallback_conformer_to_input_coords' or get(field) is not None:
                    boolean(field)
    elif family == 'mutator':
        normalized = str(kind).lower()
        if normalized == 'rfd4':
            numeric('max_fixed_atom_rmsd', integer=False, nullable=True)
            numeric('request_timeout', integer=False, positive=True)
            seed(nullable=False)
        if normalized in {'proton_pottsmpnn', 'proton-pottsmpnn', 'vdm_proton'}:
            boolean('daemon')
            enum('extended_vocab', {'v6'})
            enum('design_mask_adapter', {'none', 'preserve'})
            numeric('n_jobs', 1)
            seed()
            for field in ('network_only', 'preserve_disulfides', 'protect_gly_pro'):
                boolean(field)
            mapping('criteria')
            mapping('network_proposal')
            numeric('max_total_mutations', nullable=True)
        if mpnn:
            numeric('number_of_batches', 1)
            numeric('temperature', integer=False, positive=True)
            seed()
            for field in ('homo_oligomer', 'ligand_mpnn_use_atom_context',
                          'ligand_mpnn_use_side_chain_context', 'parse_atoms_with_zero_occupancy',
                          'save_stats', 'verbose', 'zero_indexed'):
                boolean(field, binary=True)
            enum('bias_mode', {'additive', 'multiplicative'})
            numeric('ligand_mpnn_cutoff_for_score', integer=False)
            for field in ('fallback_to_all_mutable_if_selector_empty', 'enforce_mutation_num',
                          'map_sequence_positions_to_pdb_residues'):
                boolean(field)
            enum('enforce_mutation_distribution', {'raw_log_probs', 'sampling_probs'})
            numeric('supplemental_structure_weight', integer=False)
            numeric('entropy_cutoff', integer=False, nullable=True)
            if normalized == 'membranempnn':
                numeric('batch_size', 1)
                numeric('membrane_rounds', 1)
                text('membrane_reference_chain')
        elif normalized == 'nemo':
            from astrolabe.mutators.nemo_assets import option_errors

            errors.extend(f'{root}.{error}' for error in option_errors(
                cfg, allow_unresolved=allow_unresolved,
            ))
        elif normalized == 'dplm':
            for field in ('max_iter', 'num_samples'):
                numeric(field, 1)
            numeric('temperature', integer=False, positive=True)
            text('model_name')  # HF names and local directories are both supported.
            text('sampling_strategy')  # The installed DPLM defines the strategy names.
            text('device')
            for field in ('daemon', 'response_cache', 'prefetch_save',
                          'prefetch_invalidate_on_sequence_change', 'quality_filter_enable',
                          'quality_filter_fallback_to_raw'):
                boolean(field)
            for field in ('quality_filter_max_rounds', 'quality_filter_attempt_num_samples'):
                numeric(field, nullable=True)
        elif normalized in {'mcmc', 'pore_blocker_mcmc'}:
            # mutation_method is stored but not dispatched on; do not invent an enum.
            numeric('max_mutations', low=-math.inf, nullable=True)
            boolean('avoid_current_residue')
            for field in ('allowed_residues', 'disallowed_residues'):
                residues = get(field)
                if residues is not absent and residues is not None and (
                        not isinstance(residues, (str, list, tuple))
                        or any(not isinstance(x, str) or len(x) != 1 or x.upper() not in 'ACDEFGHIKLMNPQRSTVWY' for x in residues)):
                    fail(field, 'expected protein residue letters or null')
    return errors


def _validate_af2_initial_guess(guess, *, path, base, check_paths, allow_unresolved):
    """Mirror AF2's per-oligomer overlay/path precedence without loading a structure."""
    if not isinstance(guess, Mapping):
        return []  # The common mapping check already reports this.
    errors = []

    def unresolved(raw):
        return allow_unresolved and isinstance(raw, str) and '${' in raw

    def fail(field, reason):
        errors.append(f'{path}.{field}: {reason}')

    def check(block, origins):
        enabled = block.get('enabled')
        if unresolved(enabled):
            return
        # The consumer's auto-enable rule uses path, not source or legacy alias.
        if enabled is False or (enabled is None and not block.get('path')):
            return
        for flag in ('enabled', 'use_initial_prev_pos', 'use_template_features',
                     'allow_missing_chains', 'allow_missing_residues'):
            if flag in block and not unresolved(block[flag]) and not (
                    type(block[flag]) is bool or flag == 'enabled' and block[flag] is None):
                fail(origins.get(flag, flag), 'expected boolean' + (' or null' if flag == 'enabled' else ''))
        field = 'path' if block.get('path') else 'init_guess_path' if 'init_guess_path' in block else 'path'
        raw = block.get(field)
        label = origins.get(field, field)
        if not unresolved(raw):
            if raw is None or raw == '':
                fail(label, 'is required when initial_guess is enabled (path or init_guess_path)')
            elif not isinstance(raw, (str, os.PathLike)) or not str(raw).strip():
                fail(label, 'must be a nonempty structure file path')
            else:
                target = Path(raw).expanduser()
                if base is not None and not target.is_absolute():
                    target = base / target
                if check_paths and not target.is_file():
                    fail(label, f'file does not exist: {target}')
        chain_map = block.get('chain_map')
        if chain_map is None or unresolved(chain_map):
            return
        label = origins.get('chain_map', 'chain_map')
        if not isinstance(chain_map, Mapping):
            fail(label, 'must map input chain or protomer names to source chain names or null')
            return
        for chain, source_chain in chain_map.items():
            if not isinstance(chain, str) or not chain:
                fail(label, 'keys must be nonempty input chain or protomer names')
            elif not unresolved(source_chain):
                if source_chain is not None and not isinstance(source_chain, str):
                    fail(f'{label}.{chain}', 'must be a source chain name or null')
                elif source_chain in (None, '', '-') and not (
                        block.get('allow_missing_chains', False) is True
                        or unresolved(block.get('allow_missing_chains'))):
                    fail(f'{label}.{chain}', 'omitted chain requires allow_missing_chains=true')

    # These are settings, not the consumer's inline per-oligomer blocks.
    fields = {'enabled', 'path', 'source', 'init_guess_path', 'chain_map',
              'allow_missing_chains', 'allow_missing_residues', 'use_initial_prev_pos',
              'use_template_features', 'query_residue_index_jumps', 'residue_index_jumps'}
    tables = {}
    for table in ('references', 'paths', 'chain_maps'):
        raw = guess.get(table)
        if isinstance(raw, Mapping):
            tables[table] = raw
        elif raw is not None and not unresolved(raw) and guess.get('enabled') is not False:
            fail(table, 'expected per-oligomer mapping')
    inline = {key: val for key, val in guess.items()
              if key not in fields | {'references', 'paths', 'chain_maps'} and isinstance(val, Mapping)}
    names = set(inline)
    for table in tables.values():
        names.update(table)
    global_block = {key: val for key, val in guess.items() if key in fields}
    origins = {key: key for key in global_block}
    if not names or guess.get('path'):
        check(global_block, origins)
    for name in names:
        block, locations = dict(global_block), dict(origins)
        override = inline.get(name)
        prefix = str(name)
        if override is None and name in tables.get('references', {}):
            override = tables['references'][name]
            prefix = f'references.{name}'
            if not isinstance(override, Mapping):
                if guess.get('enabled') is not False:
                    fail(prefix, 'expected initial-guess mapping')
                continue
        if override is not None:
            block.update(override)
            locations.update({key: f'{prefix}.{key}' for key in override})
        else:
            for table, field in (('paths', 'path'), ('chain_maps', 'chain_map')):
                if name in tables.get(table, {}):
                    block[field] = tables[table][name]
                    locations[field] = f'{table}.{name}'
        check(block, locations)
    return errors


def validate_backend_settings(family, kind, options, *, path, check_paths,
                              allow_unresolved=False, unresolved_keys=None,
                              record_resource=None, resource_literals=None) -> list[str]:
    """Return field-specific errors without side effects.

    ``allow_unresolved`` is solely for the caller's intentional unresolved
    dry-run pass; disabling filesystem checks alone does not enable it.

    Pass ``record_resource`` to receive the selected asset checks during
    planning, including when ``check_paths`` is false. ``resource_literals``
    is the merged configuration before interpolation. The consumer uses it to
    distinguish a managed reference from a site override. Collection never
    substitutes a path or follows symlinks.
    """
    root = str(path).rstrip('.')
    kind = str(kind).strip().lower()
    errors: list[str] = []
    if not isinstance(options, Mapping):
        return [f'{root}: expected a mapping of resolved backend settings']
    cfg = options
    served_opendde = False
    from astrolabe.core.component_contracts import component_ownership_errors, normalize_evaluator_options

    if family == 'evaluator':
        try:
            cfg = normalize_evaluator_options(kind, cfg, path=root)
        except ValueError as error:
            return [str(error)]
        opendde_v2 = kind == 'opendde' and cfg.get('model_name') == 'opendde_v2'
        if opendde_v2 or (check_paths and (
            os.environ.get('ASTROLABE_MODEL_PROVIDERS')
            or (isinstance(cfg.get('execution_env'), Mapping)
                and 'ASTROLABE_MODEL_PROVIDERS' in cfg['execution_env'])
            or (kind == 'esmfold2' and (os.environ.get('ESMFOLD2_OPT') or os.environ.get('ESMFOLD2_OPT_FORCE')))
        )):
            from astrolabe.evaluators.optimized_backends import OptimizedBackendError
            from astrolabe.runtime.provider_runtime import validate_evaluator_provider

            try:
                served_opendde = validate_evaluator_provider(kind, cfg)
            except OptimizedBackendError as error:
                errors.append(f'{root}.provider: {error}')
    errors.extend(component_ownership_errors(family, kind, cfg, path=root,
                                             allow_unresolved=allow_unresolved))
    if family == 'evaluator' and kind in {'mol1', 'mol-1'}:
        from astrolabe.evaluators.mol1_contract import configuration_errors

        errors.extend(f'{root}.{error}' for error in
                      configuration_errors(cfg, allow_unresolved=allow_unresolved))
    errors.extend(_validate_common_options(family, kind, cfg, root,
                                           allow_unresolved=allow_unresolved))
    child_base = None
    if family == 'evaluator' and kind in {'alphafold2', 'alphafold3', 'esmfold', 'rhofold'}:
        from astrolabe.runtime.model_execution import execution_directory, execution_mode
        try:
            selected_mode = cfg.get('execution_mode')
            if selected_mode is None:
                selected_mode = cfg.get('execution')
            mode = execution_mode(None if allow_unresolved and isinstance(selected_mode, str)
                                  and '${' in selected_mode else selected_mode)
        except (TypeError, ValueError) as error:
            field = 'execution_mode' if cfg.get('execution_mode') is not None else 'execution'
            errors.append(f'{root}.{field}: {error}')
            return errors
        if mode.value == 'daemon':
            try:
                child_base = Path(execution_directory(cfg.get('execution_cwd')))
            except (TypeError, ValueError) as error:
                return [f'{root}.execution_cwd: {error}']

    def fail(field, reason):
        errors.append(f'{root}.{field}: {reason}')

    def lookup(options, field):
        for part in field.split('.'):
            if not isinstance(options, Mapping):
                return None
            options = options.get(part)
        return options

    def value(field):
        return lookup(cfg, field)

    recorded_fields = set()
    backend_kind = kind
    unresolved_set = set(unresolved_keys) if unresolved_keys is not None else None

    def asset(field, *, required=False, kind='file', explicit_only=False,
              base=None, executable=False, path_only=False, default=None,
              strip_whitespace=False):
        raw = value(field)
        if raw in _MISSING:
            raw = default
        if raw in _MISSING:
            if required:
                fail(field, 'is required')
            return None
        if not isinstance(raw, (str, os.PathLike)):
            fail(field, 'must be a path')
            return None
        raw_path = os.fspath(raw)
        if strip_whitespace and isinstance(raw_path, str):
            raw_path = raw_path.strip()
            if not raw_path:
                if required:
                    fail(field, 'is required')
                return None
        is_unresolved = (
            field in unresolved_set
            if unresolved_set is not None
            else bool(allow_unresolved and ('${' in raw_path or raw_path == '???'))
        )
        if is_unresolved:
            target = Path(raw_path)
            if record_resource is not None and field not in recorded_fields:
                literal = lookup(resource_literals, field)
                record_resource({
                    "component": family,
                    "backend": backend_kind,
                    "scope": root,
                    "field": field,
                    "path": raw_path,
                    "literal": os.fspath(literal) if isinstance(literal, (str, os.PathLike)) else raw_path,
                    "kind": kind,
                    "executable": executable,
                    "required": required,
                })
                recorded_fields.add(field)
            return target
        target = Path(raw_path).expanduser()
        bare = os.sep not in raw_path and not raw_path.startswith('~')
        if explicit_only and bare and '${' not in raw_path:
            return target  # model/checkpoint name resolved by the child
        if base is not None and not target.is_absolute():
            target = Path(base).expanduser() / target
        if record_resource is not None and field not in recorded_fields:
            literal = lookup(resource_literals, field)
            resource_path = target
            if executable and (path_only or not bare) and '${' not in raw_path:
                resource_path = target.absolute()
            record_resource({
                "component": family,
                "backend": backend_kind,
                "scope": root,
                "field": field,
                "path": raw_path if executable and bare and not path_only else str(resource_path),
                "literal": os.fspath(literal) if isinstance(literal, (str, os.PathLike)) else raw_path,
                "kind": kind,
                "executable": executable,
                "required": required,
            })
            recorded_fields.add(field)
        if check_paths:
            found = shutil.which(raw_path) if executable and bare and not path_only else None
            if executable and bare and not path_only and not found:
                fail(field, f'executable is not on PATH: {raw_path}')
                return target
            good = bool(found) or (target.is_dir() if kind == 'dir' else target.is_file() if kind == 'file' else target.exists())
            if not good:
                fail(field, f'{kind} does not exist: {target}')
            elif executable and not found and not os.access(target, os.X_OK):
                fail(field, f'is not executable: {target}')
        return target

    def choice(field, allowed, default=None):
        selected = cfg.get(field, default)
        if allow_unresolved and isinstance(selected, str) and '${' in selected:
            return
        if not isinstance(selected, str) or selected not in allowed:
            fail(field, f'must be one of {sorted(allowed)!r}')

    def number(field, default, low, *, integer=False, high=None):
        selected = cfg.get(field, default)
        if allow_unresolved and isinstance(selected, str) and '${' in selected:
            return
        try:
            parsed = int(selected) if integer else float(selected)
            if isinstance(selected, bool) or (integer and (isinstance(selected, float) and not selected.is_integer())):
                raise ValueError
            if not math.isfinite(parsed) or parsed < low or (high is not None and parsed > high):
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            fail(field, f'must be {"an integer" if integer else "a number"} in [{low}, {high if high is not None else "infinity"}]')

    # These controls are consumed by NativeModelClient or explicit subprocess
    # runners. No absent/default control is inferred from another namespace.
    for field in ('execution_python_bin', 'python_bin'):
        if field == 'python_bin' and (family == 'initializer' or kind in _OWN_PYTHON_ASSET):
            continue  # These adapters declare the interpreter in their selected branch.
        if value(field) not in _MISSING:
            asset(field, executable=True)
    if value('execution_cwd') not in _MISSING:
        asset('execution_cwd', kind='dir')
    for field in ('execution_request_timeout', 'request_timeout', 'startup_timeout', 'shutdown_timeout'):
        if value(field) not in _MISSING:
            number(field, None, 0.000000001)
    if value('execution_max_frame_bytes') not in _MISSING:
        number('execution_max_frame_bytes', None, 1, integer=True)
    for field in ('execution_env', 'env'):
        if value(field) is not None:
            env = value(field)
            if allow_unresolved and isinstance(env, str) and '${' in env:
                continue
            if not isinstance(env, Mapping) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in env.items()):
                fail(field, 'must map string names to string values')

    if family == 'evaluator':
        if kind == 'bioemu2':
            asset('python_bin', required=True, executable=True)
            asset('cache_dir', required=True, kind='dir')
            choice('mode', {'equilibrium', 'structure', 'propagation'}, 'equilibrium')
            if value('mode') == 'propagation':
                asset('initial_cif')
            elif value('initial_cif') not in _MISSING and not (
                allow_unresolved and isinstance(value('mode'), str) and '${' in value('mode')
            ):
                fail('initial_cif', 'is supported only in propagation mode')
            for field in ('execution_mode', 'execution'):
                if value(field) not in _MISSING:
                    choice(field, {'daemon', 'subprocess'}, 'daemon')
            if (value('execution_mode') not in _MISSING and value('execution') not in _MISSING
                    and value('execution_mode') != value('execution')):
                fail('execution', 'conflicts with execution_mode')
            if value('compile_denoiser') is True and value('device') == 'cpu':
                fail('compile_denoiser', 'requires a CUDA device')
        elif kind == 'generated_structure':
            structures = value('initial_structures')
            if not (allow_unresolved and isinstance(structures, str) and '${' in structures):
                if not isinstance(structures, Mapping) or not structures:
                    fail('initial_structures', 'must map assembly names to initial generated coordinate files')
                else:
                    for name, filename in structures.items():
                        if not isinstance(filename, (str, os.PathLike)) or not str(filename).strip():
                            fail('initial_structures', f'invalid path for {name!r}')
                        elif check_paths and not Path(filename).expanduser().is_file():
                            fail('initial_structures', f'file does not exist: {filename}')
        elif kind == 'alphafold3':
            if value('turboab') is not None:
                from astrolabe.evaluators.af3_turboab import turboab_settings

                try:
                    turboab_settings(cfg, check_paths=check_paths, allow_unresolved=allow_unresolved)
                except (ValueError, OSError) as error:
                    fail('turboab', str(error))
            if not value('service_socket') and value('model_dir') not in _MISSING:
                asset('model_dir', kind='dir', base=child_base)
            if value('flash_attention_implementation') not in _MISSING:
                choice('flash_attention_implementation', {'cudnn', 'triton', 'xla'})
            # alphafold3_setup returns before local cache setup for attached services.
            cache = value('jax_compilation_cache_dir')
            if not value('service_socket') and cache is not None and cache != '':
                if allow_unresolved and isinstance(cache, str) and '${' in cache:
                    pass
                elif not isinstance(cache, (str, os.PathLike)) or not str(cache).strip():
                    fail('jax_compilation_cache_dir', 'must be a directory path or null')
                else:
                    target = Path(cache).expanduser()
                    if child_base is not None and not target.is_absolute():
                        target = child_base / target
                    if check_paths and target.exists() and not target.is_dir():
                        fail('jax_compilation_cache_dir', f'existing path is not a directory: {target}')
        elif kind == 'alphafold2':
            if value('data_dir') not in _MISSING:
                asset('data_dir', kind='dir', base=child_base)
            errors.extend(_validate_af2_initial_guess(
                value('initial_guess'), path=f'{root}.initial_guess', base=child_base,
                check_paths=check_paths, allow_unresolved=allow_unresolved,
            ))
        elif kind == 'esmfold':
            if value('model_name') not in _MISSING:
                asset('model_name', explicit_only=not str(value('model_name')).endswith('.pt'), base=child_base)
        elif kind == 'protenix':
            if value('load_checkpoint_path') not in _MISSING:
                asset('load_checkpoint_path')
            elif value('load_checkpoint_dir') not in _MISSING:
                asset('load_checkpoint_dir', kind='dir')
            for field in ('ccd_components_file', 'ccd_components_rdkit_mol_file'):
                asset(f'data.{field}')
        elif kind == 'boltz':
            # Boltz creates its cache before download; this is an output path,
            # not an existing model asset. Validation must never create it.
            cache = value('cache')
            if cache not in _MISSING:
                if allow_unresolved and isinstance(cache, str) and '${' in cache:
                    pass
                elif not isinstance(cache, (str, os.PathLike)) or not str(cache).strip():
                    fail('cache', 'must be a directory path')
                else:
                    target = Path(cache).expanduser()
                    if check_paths and target.exists() and not target.is_dir():
                        fail('cache', f'existing path is not a directory: {target}')
            if value('checkpoint') not in _MISSING:
                asset('checkpoint')
        elif kind in _RNA:
            choice('multichain_mode', {'reject', 'experimental'}, 'reject')
            if kind in {'drfold2', 'zfold'} and value('multichain_mode') == 'experimental':
                fail('multichain_mode', f'{kind} has no implemented multichain mode')
            for field in ('execution_mode', 'execution'):
                if value(field) not in _MISSING and value(field) != 'daemon':
                    fail(field, 'RNA backends require daemon')
            device = cfg.get('device', 'cuda:0')
            if not isinstance(device, str) or (device != 'cpu' and re.fullmatch(r'cuda:\d+', device) is None):
                fail('device', "must be 'cpu' or 'cuda:N'")
            repo = asset('repo_path', required=True, kind='dir')
            weights = asset('weights_path', required=True,
                            kind='dir' if kind == 'drfold2' else 'any')
            if kind == 'drfold2':
                experiments = cfg.get('experiments', ('cfg_95', 'cfg_96', 'cfg_97', 'cfg_99'))
                if (not isinstance(experiments, (list, tuple)) or not experiments
                        or any(not isinstance(x, str) or x not in {'cfg_95', 'cfg_96', 'cfg_97', 'cfg_99'} for x in experiments)
                        or len(set(experiments)) != len(experiments)):
                    fail('experiments', 'must be a nonempty unique subset of native experiments')
                for field, default, high in (('num_ensemble', 3, 3), ('num_cycles', 8, 8)):
                    number(field, default, 1, integer=True, high=high)
                selected = cfg.get('checkpoints', {})
                if not isinstance(selected, Mapping) or (isinstance(experiments, (list, tuple)) and all(isinstance(x, str) for x in experiments) and set(selected) - set(experiments)):
                    fail('checkpoints', 'must map selected experiments to checkpoint filenames')
                elif any(not isinstance(names, (list, tuple)) or not names or any(not isinstance(n, str) or Path(n).name != n for n in names) or len(set(names)) != len(names) for names in selected.values()):
                    fail('checkpoints', 'must contain nonempty unique native filenames')
                for field in ('rclm_path', 'selection_config', 'folding_config', 'arena_path'):
                    if value(field) not in _MISSING:
                        asset(field, executable=field == 'arena_path')
                if check_paths and repo is not None and repo.is_dir() and weights is not None and weights.is_dir():
                    for field, target in (
                        ('rclm_path', weights / 'RCLM/epoch_67000'),
                        ('selection_config', repo / 'cfg_for_selection.json'),
                        ('folding_config', repo / 'cfg_for_folding.json'),
                        ('arena_path', repo / 'Arena/Arena'),
                    ):
                        if value(field) in _MISSING and not target.is_file():
                            fail(field, f'default file does not exist: {target}')
                    for name in experiments if isinstance(experiments, (list, tuple)) else ():
                        if not isinstance(name, str) or name not in {'cfg_95', 'cfg_96', 'cfg_97', 'cfg_99'}:
                            continue
                        for filename in ('EvoMSA2XYZ.py', 'data.py', 'util.py', 'base.npy'):
                            if not (repo / name / filename).is_file():
                                fail('repo_path', f'missing {name}/{filename}')
                        weight_dir = weights / name
                        if not weight_dir.is_dir():
                            fail('weights_path', f'missing checkpoint directory {weight_dir}')
                        elif isinstance(selected, Mapping) and name in selected and isinstance(selected[name], (list, tuple)):
                            for filename in selected[name]:
                                if isinstance(filename, str) and not (weight_dir / filename).is_file():
                                    fail('checkpoints', f'missing {name}/{filename}')
                        elif not any(p.is_file() and 'model' in p.name and 'opt' not in p.name for p in weight_dir.iterdir()):
                            fail('weights_path', f'no native checkpoint in {weight_dir}')
                    for filename in ('PotentialFold/Selection.py', 'PotentialFold/Optimization.py'):
                        if not (repo / filename).is_file():
                            fail('repo_path', f'missing {filename}')
                if value('subprocess_timeout') is not None:
                    number('subprocess_timeout', None, 0.000000001)
            elif kind == 'numonomer':
                for field, default, low in (('num_iter', 8, 1), ('clamp_plddt', 512, 1), ('split_seq', 0, 0), ('split_atom', 0, 0), ('seed', 42, 0)):
                    number(field, default, low, integer=True, high=(2**32 - 1 if field == 'seed' else None))
                choice('ftype', {'pdb', 'cif'}, 'cif')
                choice('topology', {'linear', 'circular'}, 'linear')
                if not isinstance(cfg.get('save_last', False), bool):
                    fail('save_last', 'must be a boolean')
            elif kind == 'zfold':
                choice('stru_feat_type', {'LM', 'both'}, 'LM')
                for field, default, low, high in (('window', 100, 50, 256), ('nrows', 200, 1, None), ('nmodels', 5, 1, None), ('cpu', 5, 1, None)):
                    number(field, default, low, integer=True, high=high)
                for field in ('zfold_path', 'config_path', 'lm_weights_path', 'structrfm_weights_path', 'fold_script_path'):
                    if value(field) not in _MISSING:
                        asset(field, kind='dir' if field == 'zfold_path' else 'any' if field in {'lm_weights_path', 'structrfm_weights_path'} else 'file')
                if value('lm_weights_path') in _MISSING and value('structrfm_weights_path') in _MISSING:
                    fail('lm_weights_path', 'LM weights path is required (or structrfm_weights_path)')
            elif kind == 'rnabpflow':
                for field, low in (('samples_per_sequence', 1), ('num_timesteps', 2)):
                    if value(field) is not None:
                        number(field, None, low, integer=True)
                if value('config_path') not in _MISSING:
                    asset('config_path')
        elif kind == 'rf3':
            asset('repo_path', required=True, kind='dir')
            asset('ckpt_path', explicit_only=True)
            # rf3_setup fills an absent daemon interpreter with sys.executable.
        elif kind == 'rhofold':
            asset('checkpoint', required=True, base=child_base)
        elif kind == 'esmfold2':
            from astrolabe.config.software_catalog import ESMFOLD2_MODEL_REVISIONS

            if value('python_bin') not in _MISSING:
                asset('python_bin', executable=True)
            if value('local_files_only') is True and value('cache_dir') not in _MISSING:
                asset('cache_dir', kind='dir')
            model = value('model_name')
            if isinstance(model, str) and (model.startswith(('/', '.', '~')) or Path(model).is_dir()):
                asset('model_name', kind='dir')
            choice('execution_mode', {'daemon', 'subprocess'}, 'daemon')
            if value('kernel_backend') not in _MISSING:
                choice('kernel_backend', {'fused'})
            fields = ('esm_repo_path',)
            if isinstance(model, str) and model not in ESMFOLD2_MODEL_REVISIONS:
                fields += ('transformers_repo_path',)
            for field in fields:
                if value(field) not in _MISSING:
                    asset(field, kind='dir')
        elif kind in {'mol1', 'mol-1'}:
            for field, asset_kind in (('repo_path', 'dir'), ('mol_root_dir', 'dir')):
                asset(field, required=True, kind=asset_kind)
            asset('python_bin', required=True, executable=True)
            from astrolabe.evaluators.mol1_contract import checkpoint_paths, local_assets

            try:
                # auto and explicit base can switch later: freeze/check both now.
                checkpoints = checkpoint_paths(cfg, allow_unresolved=allow_unresolved)
                for model_name, target in checkpoints.items():
                    if allow_unresolved and '${' in str(target):
                        continue
                    if check_paths and not target.is_file():
                        fail('assets', f'{model_name} checkpoint does not exist: {target}')
            except (TypeError, ValueError) as error:
                fail('assets', str(error))
            if check_paths and not errors:
                try:
                    local_assets(cfg)
                except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                    fail('assets', str(error))
        elif kind == 'opendde':
            for field, asset_kind in (('repo_path', 'dir'), ('opendde_root_dir', 'dir'), ('load_checkpoint_path', 'file')):
                if field == 'repo_path' and served_opendde:
                    continue
                if value(field) not in _MISSING:
                    asset(field, kind=asset_kind)
            choice('execution_mode', {'daemon', 'subprocess'}, 'daemon')
            # Optional tools/databases are needed only for the selected feature.
            for feature, fields in (
                ('use_template', ('kalign_binary_path', 'hmmsearch_binary_path',
                                  'hmmbuild_binary_path', 'seqres_database_path')),
                ('use_rna_msa', ('nhmmer_binary_path', 'hmmalign_binary_path', 'hmmbuild_rna_binary_path',
                                 'ntrna_database_path', 'rfam_database_path', 'rna_central_database_path')),
            ):
                if cfg.get(feature) is not True:
                    continue
                for field in fields:
                    if value(field) not in _MISSING:
                        asset(field, executable=field.endswith('binary_path'))
        # alphafold3 service_socket is attached-service identity, not local weights.
    elif family == 'mutator':
        # MutatorRegistry.get lowercases names; honor that native behavior.
        normalized_kind = str(kind).strip().lower()
        if normalized_kind == 'rfd4':
            asset('python_bin', required=True, executable=True)
            source = asset('source_dir', required=True, kind='dir')
            model = asset('model_dir', required=True, kind='dir')
            cache = value('cache_dir')
            if not (allow_unresolved and isinstance(cache, str) and '${' in cache):
                if not isinstance(cache, (str, os.PathLike)) or not str(cache).strip():
                    fail('cache_dir', 'is required as a directory path')
                elif check_paths and Path(cache).exists() and not Path(cache).is_dir():
                    fail('cache_dir', 'existing path is not a directory')
            if check_paths:
                for directory, field, files in (
                    (source, 'source_dir', ('src/rfproteina/generate.py', 'configs/inference.yaml')),
                    (model, 'model_dir', ('model.safetensors', 'config.json')),
                ):
                    if directory is not None and directory.is_dir():
                        for filename in files:
                            if not (directory / filename).is_file():
                                fail(field, f'missing {filename}')
            if value('max_fixed_atom_rmsd') is not None:
                number('max_fixed_atom_rmsd', None, 0)
            number('request_timeout', 1800, 0.000000001)
            generation = cfg.get('generation')
            if not (allow_unresolved and '${' in str(generation)):
                from astrolabe.mutators.rfd4_backend import validate_generation
                try:
                    from astrolabe.mutators.rfd4_types import sequence_release_sites
                    from astrolabe.mutators.rfd4_selectors import validate_selectors
                    mode = validate_generation(generation)["mode"]
                    validate_selectors(cfg.get("fixed_backbone_selector"), cfg.get("fixed_sidechain_selector"),
                                       cfg.get("conditions", ()), cfg.get("movable_ligand_selector"), mode, cfg.get("ligand_conformer"))
                    sequence_release_sites(mode, cfg.get("sequence_release"), cfg.get("binder_chains", ()),
                                           cfg.get("feedback"))
                except (TypeError, ValueError) as error:
                    fail('generation', str(error))
        elif normalized_kind in {'mcmc', 'pore_blocker_mcmc'}:
            modes = {'substitution', 'pore_blocker'} if normalized_kind == 'mcmc' else {'pore_blocker'}
            fallback_mode = 'substitution' if normalized_kind == 'mcmc' else 'pore_blocker'
            choice('mode', modes, fallback_mode)
        elif normalized_kind == 'vdm_ligand':
            asset('python_bin', required=True, executable=True, path_only=True)
            raw_repo = value('repo_path')
            if raw_repo in _MISSING:
                fail('repo_path', 'is required')
            elif not isinstance(raw_repo, (str, os.PathLike)):
                fail('repo_path', 'must be a path')
            else:
                repo_text = os.fspath(raw_repo)
                if not isinstance(repo_text, str) or not repo_text.strip():
                    fail('repo_path', 'is required')
                elif not allow_unresolved and '${' in repo_text:
                    fail('repo_path', f'contains unresolved interpolation: {repo_text}')
            asset('database_path', required=True, kind='dir')
            atommap = asset('cg_atommap', required=True)
            if atommap is not None and '${' not in str(atommap) and atommap.suffix.lower() != '.json':
                fail('cg_atommap', 'expected the vdM Designer JSON atom map')
            if check_paths:
                bundled_sampler = None
                spec = importlib.util.find_spec('vdm_design')
                if spec is None:
                    fail('vdm_design', 'vdm_design package is required for vdm_ligand; install vdm-design[sampler] as described in docs/getting_started.md')
                else:
                    for location in (spec.submodule_search_locations or ()):
                        candidate = Path(location) / 'vdm_core/sample_vdm_with_anchor_ligand_polars_cg_first.py'
                        if candidate.is_file():
                            bundled_sampler = candidate
                            break
                    if bundled_sampler is None:
                        fail('vdm_design', 'vdm_design package is missing vdm_core/sample_vdm_with_anchor_ligand_polars_cg_first.py. '
                             'Install the bundled vdm-design[sampler] build in docs/getting_started.md. '
                             'Older 0.2.0 builds lack this module even with a valid repo_path.')
                    elif value('multi_site') is True and '--defer_clashes' not in bundled_sampler.read_text(encoding='utf-8'):
                        fail('vdm_design', 'multi_site requires vdm_design with deferred sidechain clash screening')
            def _validate_unified_catalog_dir(unified_dir, field_name):
                if not unified_dir.is_dir():
                    fail(field_name, f'missing directory: {unified_dir}')
                    return
                manifest_path = unified_dir / 'manifest.json'
                if not manifest_path.is_file():
                    fail(field_name, f'missing manifest.json in {unified_dir}')
                    return
                try:
                    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                except (OSError, ValueError) as exc:
                    fail(field_name, f'invalid manifest.json: {exc}')
                    return
                if not isinstance(manifest, Mapping) or manifest.get('format') != 'vdm-unified-catalog-v1':
                    fail(field_name, 'manifest.json must declare format vdm-unified-catalog-v1')
                    return
                files = manifest.get('files')
                if not isinstance(files, list) or not files:
                    fail(field_name, 'manifest.json must declare a nonempty files list')
                    return
                for entry in files:
                    if not isinstance(entry, Mapping):
                        fail(field_name, 'manifest.json files entries must be objects')
                        continue
                    rel = entry.get('file')
                    if not isinstance(rel, str) or not rel.strip():
                        fail(field_name, 'manifest.json files entry is missing a valid file path')
                        continue
                    target = unified_dir / rel
                    if not target.is_file():
                        fail(field_name, f'missing catalog file {rel} in {unified_dir}')
                        continue
                    if 'bytes' not in entry:
                        fail(field_name, f'missing byte size for catalog file {rel} in manifest.json')
                        continue
                    expected_bytes = entry['bytes']
                    if (
                        isinstance(expected_bytes, bool)
                        or not isinstance(expected_bytes, int)
                        or expected_bytes < 0
                    ):
                        fail(field_name, f'invalid byte size for catalog file {rel} in manifest.json')
                    elif target.stat().st_size != expected_bytes:
                        fail(field_name, f'catalog file size mismatch for {rel} in {unified_dir}')

            multi_site = value('multi_site')
            unified = asset('unified_catalog', kind='dir') if value('unified_catalog') not in _MISSING else None
            if check_paths and unified is not None and '${' not in str(unified) and unified.is_dir():
                _validate_unified_catalog_dir(unified, 'unified_catalog')
            if unified is not None and multi_site is False:
                fail('unified_catalog', 'unified_catalog requires multi_site=true')
            compiled = asset('compiled_catalog', kind='dir') if value('compiled_catalog') not in _MISSING else None
            if check_paths and compiled is not None and '${' not in str(compiled) and compiled.is_dir():
                if not (compiled / 'catalog.json').is_file():
                    fail('compiled_catalog', f'missing catalog.json in {compiled}')
            pl = asset('pl_catalog', kind='dir') if value('pl_catalog') not in _MISSING else None
            if check_paths and pl is not None and '${' not in str(pl) and pl.is_dir():
                if not (pl / 'build.json').is_file():
                    fail('pl_catalog', f'missing build.json in {pl}')
            if pl is not None and multi_site is False:
                fail('pl_catalog', 'pl_catalog requires multi_site=true')
            compiled_pl = asset('compiled_pl_catalog', kind='dir') if value('compiled_pl_catalog') not in _MISSING else None
            if check_paths and compiled_pl is not None and '${' not in str(compiled_pl) and compiled_pl.is_dir():
                if not (compiled_pl / 'catalog.json').is_file():
                    fail('compiled_pl_catalog', f'missing catalog.json in {compiled_pl}')
            if compiled_pl is not None and pl is None:
                fail('compiled_pl_catalog', 'compiled_pl_catalog requires pl_catalog')
            pl_query_groups = asset('pl_query_groups') if value('pl_query_groups') not in _MISSING else None
            if pl_query_groups is not None and pl is None and unified is None:
                fail('pl_query_groups', 'pl_query_groups requires pl_catalog or unified_catalog')
            goal_context = asset('goal_context') if value('goal_context') not in _MISSING else None
            if goal_context is not None:
                if multi_site is False or compiled is None:
                    fail('goal_context', 'goal_context requires multi_site=true and compiled_catalog')
                if check_paths and '${' not in str(goal_context) and goal_context.is_file():
                    try:
                        goals = json.loads(goal_context.read_text(encoding='utf-8'))
                    except (OSError, ValueError) as exc:
                        fail('goal_context', f'invalid JSON: {exc}')
                    else:
                        if not isinstance(goals, Mapping) or goals.get('schema') != 'astrolabe.vdm_goal_context.v1':
                            fail('goal_context', 'must be an astrolabe.vdm_goal_context.v1 JSON object')
                        else:
                            conformer_ref = goals.get('conformer_catalog')
                            if (
                                not isinstance(conformer_ref, Mapping)
                                or not isinstance(conformer_ref.get('path'), str)
                                or not conformer_ref['path'].strip()
                            ):
                                fail('goal_context', 'missing valid conformer_catalog.path')
                            else:
                                conformer_manifest = Path(conformer_ref['path']).expanduser() / 'conformers.json'
                                if not conformer_manifest.is_file():
                                    fail('goal_context', f'missing conformers.json: {conformer_manifest}')
            if pl is not None and pl_query_groups is None and (unified is None or goal_context is None):
                fail('pl_catalog', 'pl_catalog requires pl_query_groups')
            from astrolabe.config.mutator_config import (
                BUILTIN_ADAPTER_PROTECTED_CONFIG_KEYS,
                effective_vdm_ligand_interaction_validation,
            )

            iv = cfg.get('interaction_validation')
            index_failed = False
            if iv is None:
                try:
                    iv = effective_vdm_ligand_interaction_validation(cfg)
                except ValueError as exc:
                    fail('interaction_validation', str(exc))
                    iv = None
                    index_failed = 'VDM_DESIGN_ASSET_ROOT' in str(exc)
            if check_paths and bundled_sampler is not None and not index_failed:
                db_val, map_val, repo_val = cfg.get('database_path'), cfg.get('cg_atommap'), cfg.get('repo_path')
                if (
                    isinstance(db_val, (str, os.PathLike))
                    and isinstance(map_val, (str, os.PathLike))
                    and isinstance(repo_val, (str, os.PathLike))
                ):
                    db_str, map_str, repo_str = os.fspath(db_val), os.fspath(map_val), os.fspath(repo_val)
                    if (
                        db_str and map_str and repo_str
                        and '${' not in db_str and '${' not in map_str and '${' not in repo_str
                        and Path(db_str).expanduser().is_dir()
                        and Path(map_str).expanduser().is_file()
                    ):
                        try:
                            from astrolabe.mutators.vdm_ligand_assets import configured_index
                        except ImportError:
                            configured_index = None
                        if configured_index is not None:
                            try:
                                selected_index, _ = configured_index(cfg)
                            except (OSError, ValueError) as exc:
                                if os.environ.get('VDM_DESIGN_ASSET_ROOT'):
                                    fail('VDM_DESIGN_ASSET_ROOT', str(exc))
                                selected_index = None
                            if isinstance(selected_index, Mapping) and selected_index.get('unified_catalog'):
                                _validate_unified_catalog_dir(
                                    Path(selected_index['unified_catalog']),
                                    'unified_catalog',
                                )
            if iv is not None and not (allow_unresolved and isinstance(iv, str) and '${' in iv):
                if not isinstance(iv, Mapping):
                    fail('interaction_validation', 'expected a configuration mapping')
                else:
                    mode = iv.get('mode')
                    if mode is not None and mode not in {'fast_physical', 'external'}:
                        fail('interaction_validation', 'mode must be fast_physical or external')
                    elif mode is None and 'command' not in iv:
                        fail('interaction_validation', 'requires mode or nonempty command')
                    if mode == 'fast_physical':
                        if 'command' in iv:
                            fail('interaction_validation', 'fast_physical does not accept command')
                        unknown = set(iv) - {'mode', 'config'}
                        if unknown:
                            fail('interaction_validation', f'unknown fast_physical fields: {sorted(unknown, key=str)}')
                    elif mode in {'external', None}:
                        unknown = set(iv) - {'mode', 'command', 'env', 'config', 'timeout_seconds'}
                        if unknown:
                            fail('interaction_validation', f'unknown external fields: {sorted(unknown, key=str)}')
                        if 'command' in iv:
                            cmd = iv.get('command')
                            if cmd is not None or mode is None:
                                if not (allow_unresolved and isinstance(cmd, str) and '${' in cmd):
                                    if (
                                        not isinstance(cmd, (list, tuple))
                                        or not cmd
                                        or any(not isinstance(arg, str) or not arg.strip() for arg in cmd)
                                    ):
                                        fail('interaction_validation.command', 'requires a nonempty list of nonempty strings')
                        if mode == 'external' and iv.get('command') is None:
                            iv_env = iv.get('env')
                            if iv_env is not None and not (allow_unresolved and isinstance(iv_env, str) and '${' in iv_env):
                                if not isinstance(iv_env, Mapping) or any(
                                    not isinstance(k, str) or not isinstance(v, str) for k, v in iv_env.items()
                                ):
                                    fail('interaction_validation.env', 'must map string names to string values')
                            iv_config = iv.get('config')
                            if iv_config is not None and not (
                                allow_unresolved and isinstance(iv_config, str) and '${' in iv_config
                            ):
                                if not isinstance(iv_config, Mapping):
                                    fail('interaction_validation.config', 'must be a configuration mapping')
                                else:
                                    forbidden = sorted(BUILTIN_ADAPTER_PROTECTED_CONFIG_KEYS.intersection(iv_config))
                                    if forbidden:
                                        fail(
                                            'interaction_validation.config',
                                            'builtin external validation manages task-derived chemistry '
                                            f'config keys and forbids overriding: {forbidden}',
                                        )
        elif normalized_kind == 'vdm_pair':
            asset('library_path', required=True)
            if value('site_map') not in _MISSING:
                asset('site_map')
            if 'daemon' in cfg:
                fail('daemon', 'vdm_pair uses local geometry and has no daemon option')
            network_only = value('network_only')
            if network_only is not None and network_only is not True and not (
                allow_unresolved and isinstance(network_only, str) and '${' in network_only
            ):
                fail('network_only', 'vdm_pair requires true when set')
        elif normalized_kind in {'proton_pottsmpnn', 'proton-pottsmpnn', 'vdm_proton'}:
            repo = asset('repo_path', required=True, kind='dir')
            asset('python_bin', required=True, executable=True)
            asset('hbplus_bin', required=True, executable=True)
            if value('checkpoint_path') in _MISSING:
                if repo is not None and check_paths:
                    target = repo / 'checkpoints/potts_v6_afdb_edge_his0.3_acid0.06/epoch-0125.ckpt'
                    if not target.is_file():
                        fail('checkpoint_path', f'default file does not exist: {target}')
            else:
                asset('checkpoint_path')
            if repo is not None and check_paths and not (repo / 'foundry/models/mpnn/src/mpnn/inference_engines/potts_mpnn_ph.py').is_file():
                fail('repo_path', 'missing native potts_mpnn_ph.py engine')
            if value('daemon') is False:
                fail('daemon', 'Proton-PottsMPNN requires persistent daemon')
            choice('extended_vocab', {'v6'}, 'v6')
            choice('design_mask_adapter', {'none', 'preserve'}, 'none')
            device = cfg.get('device') or 'auto'
            if not (allow_unresolved and isinstance(device, str) and '${' in device):
                if not isinstance(device, str) or re.fullmatch(r'auto|cpu|cuda(?::\d+)?', device) is None:
                    fail('device', 'must be auto, cpu, cuda or cuda:N')
            if value('daemon_script_path') not in _MISSING:
                asset('daemon_script_path')
            if normalized_kind == 'vdm_proton':
                legacy = ('proposal_manifest', 'proposal_id', 'hbond_handoff')
                supplied = [field for field in legacy if value(field) not in _MISSING]
                has_pairset = value('pairset_handoff') not in _MISSING
                if supplied and (has_pairset or len(supplied) != len(legacy)):
                    fail('proposal_manifest', 'provide all three legacy packet fields, or use pairset_handoff alone')
                if has_pairset and value('pairset_handoff_sha256') in _MISSING:
                    fail('pairset_handoff_sha256', 'is required with pairset_handoff')
                parent = value('pairset_parent_id')
                if parent is not None and (
                    not has_pairset or not isinstance(parent, str) or not parent.strip()
                ):
                    fail('pairset_parent_id', 'requires a nonempty parent name and pairset_handoff')
                for field in ('pairset_handoff', 'proposal_manifest', 'hbond_handoff'):
                    if value(field) not in _MISSING:
                        asset(field)
        elif normalized_kind in {name.lower() for name in _MPNN}:
            if normalized_kind == 'membranempnn':
                asset('membrane_reference', required=True)
                choice('model_type', {'per_residue_label_membrane_mpnn'}, 'per_residue_label_membrane_mpnn')
                choice('bias_mode', {'additive'}, 'additive')
                # These inputs would change/replace the request constructed from
                # the parent, position selector and fixed five-layer recipe.
                for field in (
                    'bias_AA_per_residue', 'bias_AA_per_residue_multi', 'chains_to_design',
                    'design_pattern', 'design_pattern_range', 'fixed_residues', 'fixed_residues_multi',
                    'global_transmembrane_label', 'homo_oligomer', 'parse_these_chains_only',
                    'pdb_path', 'pdb_path_multi', 'redesigned_residues', 'redesigned_residues_multi',
                    'symmetry_residues', 'symmetry_weights', 'transmembrane_buried',
                    'transmembrane_interface', 'zero_indexed',
                ):
                    raw = value(field)
                    if raw not in _MISSING and raw not in (False, {}, []) and not (
                        allow_unresolved and isinstance(raw, str) and '${' in raw
                    ):
                        fail(field, 'is owned by the guided five-layer recipe or is not supported')
                for field in (
                    'composition_mode', 'enforce_mutation_num', 'enforce_mutation_distribution',
                    'entropy_cutoff', 'fallback_to_all_mutable_if_selector_empty',
                    'map_sequence_positions_to_pdb_residues', 'membrane_selector', 'membrane_label',
                    'membrane_label_selectors', 'multistate', 'predocker', 'supplemental_structures',
                    'supplemental_structure_weight',
                ):
                    if field in cfg and not (field == 'entropy_cutoff' and value(field) is None):
                        fail(field, 'is not a guided MembraneMPNN option')
            if normalized_kind == 'mpnn':
                choice('multistate', {'probability', 'logits', 'tied'}, 'probability')
                if value('multistate') == 'tied' and str(value('model_type')).lower() != 'protein_mpnn':
                    fail('model_type', 'tied mode requires explicit model_type: protein_mpnn')
                if value('multistate') == 'logits':
                    if value('enforce_mutation_num'):
                        fail('enforce_mutation_num', 'is not supported by logits multistate')
                    if str(value('model_type')).lower() == 'ligand_mpnn' and value('ligand_mpnn_use_side_chain_context') != 0:
                        fail('ligand_mpnn_use_side_chain_context', 'logits requires 0 when using ligand_mpnn')
            if allow_unresolved and isinstance(value('model_type'), str) and '${' in value('model_type'):
                return errors  # The selected checkpoint cannot yet be determined.
            subtype = str(cfg.get('model_type') or 'protein_mpnn').lower()
            allowed = PROTEIN_MPNN_MODEL_TYPES.get(normalized_kind)
            if subtype not in _MPNN_CHECKPOINTS:
                fail('model_type', f'must be one of {sorted(_MPNN_CHECKPOINTS)!r}')
            elif allowed and subtype not in allowed:
                fail('model_type', f"this ProteinMPNN family requires {' or '.join(allowed)}")
            else:
                asset(_MPNN_CHECKPOINTS[subtype], required=True)
        elif normalized_kind == 'nemo':
            from astrolabe.mutators.nemo_assets import runtime_layout

            runtime = asset('runtime_dir', required=True, kind='dir')
            asset('python_bin', required=True, executable=True, path_only=True)
            asset('checkpoint', required=True)
            if runtime is not None and check_paths and runtime.is_dir():
                try:
                    runtime_layout(runtime)
                except ValueError as error:
                    fail('runtime_dir', str(error))
        elif normalized_kind == 'dynamicmpnn':
            mode = cfg.get('execution_mode') or 'daemon'
            if mode == 'daemon' and not isinstance(value('backend_factory'), str):
                fail('backend_factory', 'is required as an import path for daemon mode')
            if mode not in {'daemon', 'in_process'}:
                fail('execution_mode', 'must be daemon or in_process')
            pinned = 'astrolabe.mutators.wrappers.dynamicmpnn_multichain:create_backend'
            pinned_factory = value('backend_factory') in (pinned, pinned.replace(':', '.'))
            repo = asset('repo_path', required=pinned_factory, kind='dir')
            if pinned_factory:
                field = 'checkpoint' if value('checkpoint') not in _MISSING else 'model_ref'
                if value(field) in _MISSING:
                    field = 'checkpoint'
                asset(field, required=True, base=repo)
        elif normalized_kind == 'dplm':
            asset('python_bin', required=True, executable=True, path_only=True)
            asset('repo_path', required=True, kind='dir')
        elif normalized_kind == 'surfdesign':
            for field, asset_kind in (('python_bin', 'file'), ('repo_path', 'dir'), ('experiment_path', 'dir')):
                asset(field, required=True, kind=asset_kind, executable=field == 'python_bin')
            experiment = value('experiment_path')
            if experiment not in _MISSING:
                checkpoint = cfg.get('checkpoint') or 'best.ckpt'
                target = Path(checkpoint).expanduser()
                if not target.is_absolute():
                    target = Path(experiment).expanduser() / 'checkpoints' / target
                if check_paths and not target.is_file():
                    fail('checkpoint', f'file does not exist: {target}')
                if check_paths and not (Path(experiment).expanduser() / '.hydra/config.yaml').is_file():
                    fail('experiment_path', 'missing .hydra/config.yaml')
            choice('surface_mode', {'pymol'}, 'pymol')
            number('logit_temperature', 1.0, 0.000000001)
            if value('daemon') is False:
                fail('daemon', 'SurfDesign requires persistent daemon')
            if value('daemon_script_path') not in _MISSING:
                asset('daemon_script_path')
        elif normalized_kind == 'surfpro':
            asset('python_bin', required=True, executable=True)
            repo = asset('repo_path', required=True, kind='dir')
            if repo is not None and check_paths and not (repo / 'fairseq/models/surface_protein_model.py').is_file():
                fail('repo_path', 'missing fairseq/models/surface_protein_model.py')
            checkpoint = cfg.get('checkpoint') or 'checkpoint_best.pt'
            if Path(checkpoint).is_absolute():
                asset('checkpoint')
            else:
                directory = asset('checkpoint_dir', required=True, kind='dir')
                if directory is not None and check_paths and not (directory / checkpoint).is_file():
                    fail('checkpoint', f'file does not exist: {directory / checkpoint}')
            for field in ('msms_bin', 'pdb_to_xyzrn_bin'):
                asset(field, required=True, executable=True)
            device = str(cfg.get('device') or 'cuda')
            if re.fullmatch(r'cuda(?::\d+)?', device) is None:
                fail('device', 'must be cuda or cuda:N')
            number('logit_temperature', 1.0, 0.000000001)
            number('max_surface_vertices', 5000, 2, integer=True)
            if value('daemon') is False:
                fail('daemon', 'SurfPro requires persistent daemon')
            if value('daemon_script_path') not in _MISSING:
                asset('daemon_script_path')
        elif normalized_kind == 'nampnn':
            repo = asset('repo_path', required=True, kind='dir')
            if value('checkpoint') not in _MISSING:
                asset('checkpoint', base=repo)
            elif repo is not None:
                target = repo / 'models/design_model/s_19137.pt'
                if check_paths and not target.is_file():
                    fail('checkpoint', f'file does not exist: {target}')
            choice('execution_mode', {'daemon', 'subprocess'}, 'daemon')
        elif normalized_kind == 'carbondesign':
            repo = asset('repo_path', required=True, kind='dir')
            for field in ('model_ckpt', 'model_config', 'model_features'):
                asset(field, required=True, base=repo)
    elif family == 'initializer' and kind == 'rfd3':
        asset('repo_path', required=True, kind='dir')
        asset('python_bin', required=True, executable=True)
        asset('ckpt_path', required=True, explicit_only=True)
        choice('execution_mode', {'daemon', 'subprocess'}, 'daemon')
    elif family == 'predocker':
        if kind in {'autodock_gpu', 'autodock_vina'}:
            python_field = 'mk_prepare_python_bin' if value('mk_prepare_python_bin') else 'mk_prepare_python'
            asset(python_field, executable=True)
            executable_scripts = value(python_field) in _MISSING
            asset('obabel_path', required='obabel_path' in cfg, executable=True)
            scripts = ('mk_prepare_ligand',)
            if kind == 'autodock_gpu':
                fields = ('autodock_gpu_path', 'autogrid4_path')
                scripts += ('mk_prepare_receptor',)
            else:
                fields = ('vina_path',)
            for field in fields:
                asset(field, executable=True)
            for field in scripts:
                asset(field if value(field) else field + '_path', executable=executable_scripts)
            asset('reference_structure_path')
        elif kind in {'ligand_centroid_alignment', 'ligand_fpocket_alignment'}:
            asset('obabel_path', executable=True)
            if kind == 'ligand_fpocket_alignment':
                asset('fpocket_path', executable=True)
        elif kind == 'haddock3':
            asset('haddock3_bin', executable=True, default='haddock3')
        elif kind == 'chemnet_placer':
            cwd = asset('cwd', kind='dir')
            asset('weights_path', base=cwd)
        elif kind == 'symmetry_canonicalizer' and value('backend') == 'rpxdock':
            asset('rpxdock_python_bin', executable=True)
            for field in ('rpxdock_vendor_repo', 'rpxdock_willutil_repo'):
                asset(field, kind='dir')
    elif family == 'loss':
        if kind == 'ph_binding_endpoint' and value('metric') == 'wyman':
            asset('wyman_python', executable=True, path_only=True)
        elif (kind == 'ph_core_network' and str(value('metric')).strip().lower() == 'release'
              and isinstance(value('runner_config'), Mapping)):
            asset('runner_config.python_bin', required=True, executable=True, path_only=True)
            asset('runner_config.repo_path', required=True, kind='dir')
            asset('runner_config.hbplus_bin', required=True, executable=True)
            asset('runner_config.checkpoint_path')
            asset('runner_config.daemon_script_path')
        elif kind in BINDCRAFT_DSSP_LOSSES and check_paths:
            if not (shutil.which('mkdssp') or shutil.which('dssp')):
                fail('mkdssp', 'neither mkdssp nor dssp is on PATH')
        elif kind == 'odesign_tmscore':
            asset('reference_structure', required=True)
            if value('tmscore_bin') not in _MISSING:
                asset('tmscore_bin', executable=True, path_only=True)
            elif not check_paths or not odesign_tmscore_cache().exists():
                asset('tmscore_cpp', required=check_paths)
                if check_paths and not shutil.which('g++'):
                    fail('tmscore_cpp', 'compiler is not on PATH: g++')
        elif kind == 'ligand_ring_orientation':
            raw_ref = value('reference_ligand_path')
            is_unresolved_ref = (
                'reference_ligand_path' in unresolved_set
                if unresolved_set is not None
                else bool(
                    allow_unresolved
                    and isinstance(raw_ref, (str, os.PathLike))
                    and ('${' in os.fspath(raw_ref) or os.fspath(raw_ref).strip() == '???')
                )
            )
            if is_unresolved_ref:
                if record_resource is not None:
                    asset('reference_ligand_path', required=True, strip_whitespace=True)
            elif isinstance(raw_ref, (str, os.PathLike)):
                stripped_ref = os.fspath(raw_ref).strip()
                if stripped_ref and stripped_ref != '???':
                    if '${' in stripped_ref:
                        fail('reference_ligand_path', f'contains unresolved interpolation: {stripped_ref}')
                    else:
                        asset('reference_ligand_path', required=True, strip_whitespace=True)
    return errors
