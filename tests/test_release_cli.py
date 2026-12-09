"""Public failure and fresh-configuration contracts; no model installation needed."""
import json
from pathlib import Path

import pytest

from astrolabe.cli import main as cli


@pytest.mark.parametrize("arguments, message", [
    (["run", "--standalone", "absent.yaml"], "--standalone not found"),
    (["run", "--task", "no_such_template", "--dry-run"], "Task template not found"),
    (["posthoc", "collect", "--out-root", "absent", "--db", "scores.sqlite"], "Output root is not a directory"),
    (["posthoc", "filter", "--db", "absent.sqlite", "--expr", "iptm > 0.8"], "Scores database not found"),
])
def test_bad_paths_are_actionable_and_do_not_create_outputs(arguments, message, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert message in stderr
    assert "Traceback" not in stderr
    assert list(tmp_path.iterdir()) == []








def test_refold_run_json_redirects_runtime_stdout_to_stderr(monkeypatch, capsys):
    from astrolabe.posthoc import refold

    summary = {"processed": 1, "skipped": 0, "failed": 0}

    def model_output(**_kwargs):
        print("Model progress")
        return summary

    monkeypatch.setattr(refold, "run_refold", model_output)
    with pytest.raises(SystemExit) as error:
        cli.main([
            "posthoc", "refold-run", "--manifest", "inputs.jsonl",
            "--out-root", "result", "--evaluators", "af3", "--format", "json",
        ])
    assert error.value.code == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == summary
    assert "Model progress" in captured.err
