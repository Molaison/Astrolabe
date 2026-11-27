# Astrolabe runtime terminology

**Evaluator** — The component that evaluates a workflow input and returns its scores and available structures. A stage refers to its configured evaluator by alias.

**Provider** — The implementation that executes the selected model. The provider and the model version are separate parts of a prediction's identity.

**Exact mode** — A named mode of a specific Anthropic kit revision. An activation claim requires a report from the process that applies the kit to the model. Numerical agreement is established for the inputs and conditions used in a comparison.

**Fold counts** — The number of model loops, diffusion steps and diffusion samples used for one ESMFold2 input. The worker obtains an omitted count from the installed model interface.

**Chunk size** — The block size supplied to a model's chunked operations. A change in chunk size leaves the submitted sequence length intact.
