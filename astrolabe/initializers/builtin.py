from __future__ import annotations

from astrolabe.initializers.base import Initializer, InitializerResult


class SequenceSamplingInitializer(Initializer):
    """One mechanism; distributions and mask policies are parameters."""

    def __init__(self, apply_fn):
        self.apply_fn = apply_fn

    def apply(self):
        self.apply_fn()
        return InitializerResult(mode="sequence_sampling")


class GeneratorInitializer(Initializer):
    """Select one native generator and an explicitly requested composition."""

    def __init__(self, *, args, mutators, segment_plan, callbacks):
        config = args.initializer
        self.generator = config.generator
        if self.generator == "dplm":
            self.apply_fn = lambda: callbacks["dplm"](args)
        else:
            from astrolabe.initializers.rfd3 import RFD3Initializer
            self.apply_fn = RFD3Initializer(args=args, mutators=mutators, segment_plan=segment_plan).apply

    def apply(self):
        result = self.apply_fn()
        if result is None:
            return InitializerResult(mode="generator")
        from dataclasses import replace
        return replace(result, mode="generator")
