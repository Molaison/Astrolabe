from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import replace
from pathlib import Path

import pytest


SOURCE_DIR = Path(__file__).resolve().parents[1] / "astrolabe"


def _source_tree(module):
    return ast.parse((SOURCE_DIR / f"{module}.py").read_text(encoding="utf-8"))


def _imported_modules(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 1:
                module = f"astrolabe.{module}".rstrip(".")
            if module == "astrolabe":
                yield from (f"astrolabe.{alias.name}" for alias in node.names)
            else:
                yield module


@pytest.mark.parametrize("module", [
    "configuration", "cli_interactive", "onboarding", "hydra_compose", "doctor",
])
def test_cli_consumers_do_not_import_cli(module):
    imports = set(_imported_modules(_source_tree(module)))
    assert "astrolabe.cli" not in imports
    assert not {name for name in imports if name.startswith("astrolabe.cli.")}


def _nonstdlib_imports(tree):
    return {
        name for name in _imported_modules(tree)
        if name.split(".", 1)[0] not in sys.stdlib_module_names
    }


def test_launcher_bootstrap_has_no_third_party_dependencies():
    assert not _nonstdlib_imports(_source_tree("cli_path_options"))
    launcher = _source_tree("launcher")
    bootstrap = ast.Module(
        body=[
            node for node in launcher.body
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ],
        type_ignores=[],
    )
    assert _nonstdlib_imports(bootstrap) <= {"astrolabe.cli_path_options"}
    # Local imports delegate to the selected Astrolabe runtime, not to third-party packages.
    assert not {
        name for name in _nonstdlib_imports(launcher)
        if not name.startswith("astrolabe.")
    }


def _all_parsers(parser):
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from _all_parsers(child)


def test_mount_path_options_match_public_parser():
    from astrolabe import cli, cli_path_options

    parsers = list(_all_parsers(cli._build_parser()))
    declared = (
        cli_path_options.PATH_OPTIONS
        | cli_path_options.MEMBRANE_PATH_OPTIONS
        | {cli_path_options.SELECTED_STRUCTURES}
    )
    registered = {flag for parser in parsers for flag in parser._option_string_actions}
    assert declared <= registered

    membrane = next(p for p in parsers if p.prog == "astrolabe posthoc membrane-composition")
    assert cli_path_options.MEMBRANE_PATH_OPTIONS <= membrane._option_string_actions.keys()
    assert membrane._option_string_actions[cli_path_options.SELECTED_STRUCTURES].nargs == "+"


@pytest.mark.parametrize(("component", "selected_type"), [
    ("evaluator", "esmfold"),
    ("mutator", "nemo"),
])
def test_compose_uses_catalog_choices_and_saves_selected_type(
    component, selected_type, tmp_path, monkeypatch,
):
    import prompt_toolkit
    from omegaconf import OmegaConf
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from astrolabe import backend_catalog, cli
    from astrolabe.mutator_config import DISABLED_MUTATOR_TYPES

    expected = {
        alias for backend in backend_catalog.BACKENDS if backend.component == component
        for alias in backend.aliases
    }
    # Check that the menu is read live and filters retired aliases even if metadata lists them.
    example = next(backend for backend in backend_catalog.BACKENDS if backend.component == component)
    extra = replace(example, name="catalog-menu-probe", aliases=("catalog-menu-probe",))
    if component == "mutator":
        extra = replace(extra, aliases=(*extra.aliases, "SurfDesign", "SurfPro"))
        expected = {alias for alias in expected if alias.lower() not in DISABLED_MUTATOR_TYPES}
    monkeypatch.setattr(backend_catalog, "BACKENDS", (*backend_catalog.BACKENDS, extra))
    expected.add("catalog-menu-probe")

    prompt_answers = iter((component, selected_type, ":back", ":write-all", ":quit"))
    input_answers = iter(("add", "", ":back"))
    seen_type_menu = []

    def prompt(text, *, completer, **kwargs):
        if text == "type (Tab to complete): ":
            completions = completer.get_completions(Document(), CompleteEvent(completion_requested=True))
            seen_type_menu.append({item.text for item in completions if not item.text.isdigit()})
        return next(prompt_answers)

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(prompt_toolkit, "prompt", prompt)
    monkeypatch.setattr("builtins.input", lambda _: next(input_answers))
    overlay = tmp_path / "case.overlay.yaml"
    standalone = tmp_path / "case.yaml"
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "config", "compose", "--base", "base", "--name", "case",
            "--overlay-out", str(overlay), "--standalone-out", str(standalone),
        ])
    assert exc.value.code == 0
    assert seen_type_menu == [expected]
    terms = {component: {f"{component}_terms": {selected_type: {"_type": selected_type}}}}
    assert overlay.read_text().startswith("# @package _global_\n")
    assert OmegaConf.to_container(OmegaConf.load(overlay), resolve=False) == terms
    assert OmegaConf.to_container(OmegaConf.load(standalone), resolve=False) == {
        "defaults": ["base", "_self_"],
        **terms,
    }


def test_wizard_execute_previews_run_with_filled_value(tmp_path, monkeypatch, capsys):
    from omegaconf import OmegaConf

    from astrolabe import cli

    standalone = tmp_path / "case.yaml"
    original = (
        "task_name: ???\n"
        "seqs:\n"
        "  A: AAAA\n"
        "evaluator:\n"
        "  evaluator_terms:\n"
        "    dummy:\n"
        "      _type: dummy\n"
        "mutator:\n"
        "  MCMC: {}\n"
        "  mutator_terms:\n"
        "    mcmc:\n"
        "      _type: mcmc\n"
        "stages:\n"
        "  default:\n"
        "    mutators: [mcmc]\n"
        "    evaluator: dummy\n"
        "    mutation_num: 1\n"
        "    weighted_score_expression: '1.0'\n"
    )
    standalone.write_text(original, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "wizard-preview")
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "config", "wizard", "--standalone", str(standalone), "--execute",
            "--dry-run", "--overrides", "env=env steps=3",
        ])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "astrolabe run --standalone" in captured.out
    assert "Execution plan" in captured.err
    config = OmegaConf.create(captured.out.split("\n", 4)[-1])
    assert config.task_name == "wizard-preview"
    assert config.steps == 3
    assert standalone.read_text(encoding="utf-8") == original
