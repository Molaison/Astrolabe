import hashlib
import json
from pathlib import Path
import pytest
from astrolabe.posthoc.proton_states import run_from_config


def _inputs(tmp_path):
    source = tmp_path/'structure.pdb'
    source.write_text('retained input identity\n')
    manifest = tmp_path/'inputs.json'
    record = dict(item_id='parent', pdb_path=str(source),
                  input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  histidine_positions=[])
    manifest.write_text(json.dumps(dict(schema='astrolabe_proton_state_audit_v1', items=[record])))
    config = tmp_path/'config.yaml'
    config.write_text('mutator: {}\n')
    return config, manifest, record


def test_identity_failure_precedes_output_and_model(tmp_path):
    config, manifest, record = _inputs(tmp_path)
    Path(record['pdb_path']).write_text('different input\n')
    output = tmp_path/'out'
    with pytest.raises(ValueError, match='identity/hash mismatch'):
        run_from_config(config_path=config, inputs_path=manifest, output_dir=output)
    assert not output.exists()


def test_repeated_ids_are_rejected(tmp_path):
    config, manifest, record = _inputs(tmp_path)
    manifest.write_text(json.dumps(dict(schema='astrolabe_proton_state_audit_v1', items=[record, record])))
    with pytest.raises(ValueError, match='unique'):
        run_from_config(config_path=config, inputs_path=manifest, output_dir=tmp_path/'out')
