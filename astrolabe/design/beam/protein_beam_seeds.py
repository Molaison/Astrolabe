"""Explicit reuse of an existing root prediction under an unchanged AF3 contract."""
from copy import deepcopy
import hashlib
import json
import pickle
from pathlib import Path


def _source_digest(source_sha256, relpath):
    if relpath in source_sha256:
        return source_sha256[relpath]
    basename = Path(relpath).name
    if basename in source_sha256:
        return source_sha256[basename]
    raise KeyError(relpath)


def load_root(cfg, source_state, contract):
    from omegaconf import OmegaConf
    from astrolabe.design.beam.protein_beam_contract import content_sha256
    path=Path(source_state).resolve()
    prior=json.loads(path.read_text())
    if prior['status']!='complete' or not prior['budget_complete']:
        raise ValueError('Root import requires a completed source beam')
    previous=prior['scientific_contract']
    old=OmegaConf.create(previous['config_yaml'])
    # Proposal/selection policies may change, prediction and raw metric definitions may not.
    def plain(value):
        return OmegaConf.to_container(value,resolve=True) if OmegaConf.is_config(value) else value
    for key in ('seqs','types','homologies','seed','loss'):
        if plain(old[key]) != plain(cfg[key]):
            raise ValueError(f'Root prediction contract differs: {key}')
    def prediction_settings(config):
        from astrolabe.config.component_config import merge_component_config
        value=OmegaConf.to_container(merge_component_config(
            config.evaluator, "alphafold3", {}, family="evaluator"),resolve=True)
        value.pop('service_socket',None)
        return value
    if prediction_settings(old)!=prediction_settings(cfg):
        raise ValueError('Root prediction AF3 settings differ')
    if previous['readonly_weight_asset_stat']!=contract['readonly_weight_asset_stat']:
        raise ValueError('Root prediction model assets differ')
    identity=cfg.protein_beam.get('initial_prediction_identity') if cfg.get('protein_beam') else None
    if identity:
        audit=json.loads(Path(str(cfg.protein_beam.initial_state_audit)).read_text())
        if audit['status']!='passed' or audit['base_commit']!=str(identity.base_commit) or audit['current_source_sha256']!=previous['source_sha256']:
            raise ValueError('Root historical source identity is not established')
        package=Path(__file__).resolve().parents[3]
        required={'astrolabe/losses/confidence.py','astrolabe/evaluators/wrappers/alphafold3.py',
                  'astrolabe/evaluators/af3_service.py','astrolabe/core/folding_input.py'}
        if not required<=set(identity.file_sha256):
            raise ValueError('Incomplete root prediction source identity')
        for filename,digest in identity.file_sha256.items():
            if content_sha256(package/filename)!=str(digest):
                raise ValueError('Root prediction implementation changed')
        inputs_key = 'astrolabe/design/beam/protein_beam_inputs.py'
        if _source_digest(previous['source_sha256'], inputs_key) != _source_digest(contract['source_sha256'], inputs_key):
            raise ValueError('Root fixed-target input adapter changed')
    else:
        for relpath in ('astrolabe/losses/interface_holes.py', 'astrolabe/losses/interaction.py'):
            if _source_digest(previous['source_sha256'], relpath) != _source_digest(contract['source_sha256'], relpath):
                raise ValueError('Root native metric implementation differs without audited prediction provenance')
    for filename,digest in previous['data_sha256'].items():
        if contract['data_sha256'].get(filename)!=digest or content_sha256(filename)!=digest:
            raise ValueError('Root input data differ')
    record=deepcopy(prior['records'][0])
    expected=''.join(str(cfg.seqs.A).replace('+','').split())
    if record['id']!=0 or record['parent_id'] is not None or record['sequence']!=expected or record['seed']!=int(cfg.seed) or record['status']!='done':
        raise ValueError('Source record is not the exact requested root')
    for key in ('snapshot','structure_path'):
        if not Path(record[key]).is_file():
            raise FileNotFoundError(f'Root native {key} unavailable')
    native=path.parent/'candidates/000000/result.json'
    original=json.loads(native.read_text())
    if any(original[k]!=record[k] for k in ('sequence','seed','metrics','snapshot','structure_path','score')):
        raise ValueError('Root checkpoint differs from native terminal result')
    manifest = original.get("native_artifacts")
    if manifest != record.get("native_artifacts"):
        raise ValueError("Root artifact manifest differs from native terminal result")
    if manifest is not None:
        for key in ("snapshot", "structure_path"):
            if Path(manifest[key]["path"]).resolve() != Path(record[key]).resolve():
                raise ValueError(f"Root {key} differs from the native artifact path")
    # A CPU rescore never claims the original run's paid inference token.
    for field in ("selection", "af3_call_token", "attempt", "attempt_history"):
        record.pop(field, None)
    record.update(evaluation_origin='reused_native',
                  imported_from=dict(beam_state=str(path),config_hash=prior['config_hash'],
                                     native_result=str(native),native_result_sha256=content_sha256(native),
                                     original_metrics=deepcopy(record['metrics']),
                                     snapshot_sha256=(manifest["snapshot"]["sha256"] if manifest is not None
                                                      else content_sha256(record["snapshot"])),
                                     structure_sha256=(manifest["structure_path"]["sha256"] if manifest is not None
                                                       else content_sha256(record["structure_path"]))))
    return record


def import_root_scores(task, worker_dir):
    """Verify the admitted bytes and relocate only the delivered structure."""
    from ..retention import materialize_structure

    source = task["imported_from"]
    snapshot = Path(task["snapshot"]).read_bytes()
    if hashlib.sha256(snapshot).hexdigest() != source["snapshot_sha256"]:
        raise ValueError("Imported root snapshot changed")
    scores = pickle.loads(snapshot)
    path = Path(task["structure_path"])
    if Path(scores.artifacts.structures["AB"]).resolve() != path.resolve():
        raise ValueError("Imported root snapshot references a different structure")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != source["structure_sha256"]:
        raise ValueError("Imported root structure changed")
    target, _ = materialize_structure(worker_dir / "structures", content, suffix=path.suffix, sync=True)
    scores.artifacts.structures["AB"] = target
    return scores
