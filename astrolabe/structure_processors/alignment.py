"""Predocker adapter for the shared, score-independent structure expression."""
from pathlib import Path

from astrolabe.core import global_config
from astrolabe.structure_expressions import parse_structure_expression, resolve_structure_expression
from astrolabe.structure_processors import StructureProcessor, register_structure_processor


@register_structure_processor("align")
class AlignmentProcessor(StructureProcessor):
    def __init__(self, *, expression, atom_name="CA", **kwargs):
        super().__init__(**kwargs)
        self.expression = parse_structure_expression(expression)
        if not isinstance(atom_name, str) or not atom_name.strip():
            raise ValueError("align.atom_name must be a nonempty atom name")
        self.atom_name = atom_name.strip()

    def _run_impl(self, input_file):
        raise ValueError("align needs assembly IDs; call transform with the input structures")

    def transform(self, structures):
        if self._condition is not None and not self.eval_condition():
            return {assembly: Path(path) for assembly, path in structures.items()}
        named_files = global_config.build_runtime_context().get_const("named_files", {}) or {}
        return resolve_structure_expression(
            self.expression,
            structures,
            named_files={alias: getattr(value, "file_path", value) for alias, value in named_files.items()},
            output_dir=self.debug_dir,
            atom_name=self.atom_name,
        )
