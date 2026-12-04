"""The three real construction mechanisms; backend imports remain lazy."""
from dataclasses import dataclass
from importlib import import_module

from astrolabe.design.operations import OperationOwner


@dataclass(frozen=True)
class InitializerRegistration:
    name: str
    module: str
    class_name: str
    requires_mutators: bool = False
    uses_segment_plan: bool = False

    def requires_mutators_for(self, args):
        return self.requires_mutators or (self.name == "generator" and bool(args.initializer.get("mutator")))


class InitializerRegistry(OperationOwner):
    _registrations = {
        "sequence_sampling": InitializerRegistration("sequence_sampling", "astrolabe.initializers.builtin", "SequenceSamplingInitializer"),
        "from_mutator": InitializerRegistration("from_mutator", "astrolabe.initializers.structure", "ExistingStructureInitializer", True, True),
        "generator": InitializerRegistration("generator", "astrolabe.initializers.builtin", "GeneratorInitializer", False, True),
    }

    @classmethod
    def get(cls, name):
        try:
            return cls._registrations[name]
        except KeyError as exc:
            raise ValueError(f"Unknown initializer.kind={name!r}; expected {cls.list_available()}") from exc

    @classmethod
    def list_available(cls):
        return tuple(cls._registrations)

    @classmethod
    def construct(cls, name, *, args, mutators, segment_plan, callbacks):
        registration = cls.get(name)
        if registration.requires_mutators_for(args) and mutators is None:
            raise ValueError(f"initializer.kind={name!r} requires initialized Mutators")
        implementation = getattr(import_module(registration.module), registration.class_name)
        if name == "sequence_sampling":
            return implementation(lambda: callbacks["sequence_sampling"](args))
        options = dict(args=args, mutators=mutators, segment_plan=segment_plan)
        if name == "generator":
            options["callbacks"] = callbacks
        return implementation(**options)


construct_initializer = InitializerRegistry.construct
