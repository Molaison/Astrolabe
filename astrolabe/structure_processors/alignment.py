"""Predocker adapter for the shared, score-independent structure expression."""
from astrolabe.core import global_config
from astrolabe.structure_expressions import parse_structure_expression, resolve_structure_expression
from astrolabe.structure_processors import StructureProcessor, register_structure_processor
from astrolabe.structure_processors.delivery import StructureDelivery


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

    def _transform_results(self, invocation, *, scores=None):
        if self._condition is not None and not self.eval_condition():
            for assembly in invocation.paths:
                invocation.skip(assembly, "condition_false")
            return
        configured = global_config.build_runtime_context().initializer_state.named_files or {}
        references = global_config.build_runtime_context().initializer_state.structure_references
        named_files = (references.named_paths(configured) if references is not None
                       else {alias: getattr(value, "file_path", value) for alias, value in configured.items()})
        expression = self.expression
        named = expression.validate_references(invocation.paths, named_files)
        reference = invocation.reference(
            "named_file" if named else "assembly", expression.reference,
            (named_files if named else invocation.paths)[expression.reference],
        )

        def align():
            paths = resolve_structure_expression(
                expression, invocation.paths, named_files=named_files,
                output_dir=self.debug_dir, atom_name=self.atom_name,
            )
            return StructureDelivery(paths[expression.mobile])

        invocation.apply(expression.mobile, align, references=(reference,))
        for assembly in invocation.paths:
            if assembly != expression.mobile:
                reason = "reference_frame" if not named and assembly == expression.reference else "not_selected"
                invocation.skip(assembly, reason)
