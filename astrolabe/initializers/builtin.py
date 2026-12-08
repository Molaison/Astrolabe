from __future__ import annotations

from astrolabe.core.generation import generator_capabilities
from astrolabe.initializers.base import Initializer, InitializerResult


class SequenceSamplingInitializer(Initializer):
    """One mechanism; distributions and mask policies are parameters."""

    def __init__(self, *, args, callbacks):
        self.args = args
        self.callbacks = callbacks

    def apply(self):
        method = self.args.initializer.sampling.method
        # XMix uses the existing per-site Bernoulli + uniform alphabet sampler.
        # Random keeps the draws already made by numeric Segment construction.
        callback = "aa_set" if method == "x_mix" else "sequence_sampling"
        self.callbacks[callback](self.args)
        return InitializerResult(mode="sequence_sampling")


class GeneratorInitializer(Initializer):
    """Select one native generator and an explicitly requested composition."""

    def __init__(self, *, args, mutators, segment_plan, callbacks):
        config = args.initializer
        self.generator = config.generator
        self.capabilities = generator_capabilities(self.generator, role="initializer")
        if config.get("mutator"):
            self.capabilities.require_structure()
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
