# Static expression contracts

`astrolabe/expression_typecheck.py` owns static expression checking.
`ExpressionContract` declares input and output types, reference resolution,
allowed functions and optional syntax restrictions. `FunctionSpec` declares a
call signature, parameter types, output type and optional literal validation.
`ExpressionTypeError.diagnostic` records the originating configuration path,
an error code and a message. Checking never evaluates an expression or calls a
Selector leaf, Loss or Evaluator.

## Consumer declarations

| Consumer | Contract owner | Startup or consumer entry |
|---|---|---|
| Stage objective and gates | `stage_config.STAGE_EXPRESSION_TYPES` | `startup_validation.validate_startup_config` |
| Loss expressions and evaluator metric references | `evaluation_metric_reference.score_expression_contract` | `expression_typecheck.validate_score_expressions` |
| Decision history and prefix stopping | Stage and per-residue metadata | Selected stage expressions, with `best.*` restricted to prefix stopping |
| Predocker condition and reference hotspot score | Selected Predocker and reference configuration | Startup traversal checks boolean conditions and scalar hotspot expressions |
| Selector | `selectors.utils.SELECTOR_EXPRESSION` and `SelectorRegistry` | Existing selected-consumer traversal and Selector parser |
| Posthoc filter | `posthoc.filtering.FILTER_EXPRESSION` | `compile_filter_expression`, then database-bound required-value checking |

`cli._run_from_config` enters `startup_validation_scope` before GPU selection,
CUDA preinitialization and the application entry. The application also uses
that scope. Validation checks selected components and the expressions they
consume, including derived Loss dependencies, before model construction.
Inactive backend assets may remain unresolved.

Objectives and soft thresholds accept scalar numbers or booleans. Hard gates,
stage entrances and stopping expressions require booleans. Python `and` and
`or` retain operand types, so a numeric expression remains numeric rather than
becoming a boolean gate. Optional stage gates may be null. Required objectives
and active derived expressions reject missing or empty values. An enabled
reference hotspot expression rejects empty values rather than selecting the
default expression.

Selectors retain literal arguments, set algebra, legacy `+` and the existing
null and boolean selection constants. Built-in registrations expose source
signatures without importing their geometry runtimes. An extension can provide
an explicit contract through `SelectorRegistry.register(..., expression=spec)`.
The contract must describe the callable arguments visible to an expression,
excluding the runtime context injected by the Selector owner.

Posthoc retains its syntax whitelist, dotted and backtick metric references,
`exists` and `missing`. Its metric schema comes from the database, so static
checking does not invent types for unknown row values. Required unknown metrics
fail the existing database preflight. Optional missing metrics remain valid.

## Cache and runtime boundaries

`parse_expression` caches read-only syntax trees across consumers. A transformer
must copy a tree before rewriting it. `ExpressionChecker` caches inferred types
within one contract and effective namespace. A result is checked separately
against each consumer's expected output type. Successful checks for repeated
expressions in that namespace reuse inference. Decision and prefix namespaces
have separate checkers because their legal references differ.

Selector registry revisions replace cached checkers. Posthoc caches compiled
filters with their metric mapping. Configuration-specific score checkers do not
cache runtime values or survive as a namespace for a different configuration.
The original score, Selector and filter evaluators still compute runtime values.

Runtime owners validate numerical domains, array shapes, missing observations
and values that cannot be determined statically. Unspecified NumPy return types
remain unknown. Functions are never executed to infer a type. The existing
`align(...)` parser retains its structure-reference grammar checks. Static
acceptance establishes no model numerical equivalence or GPU performance.
