# Optimized backend selection

`astrolabe.optimized_backends` connects an existing Astrolabe backend to an
Anthropic optimization kit only when the manifest pins a compatible model.
`config/anthropic_kits.yaml` is the source of truth for kit names, advertised
modes, model roles, source revision, and startup variables. The helper has no
second list of available kits.

## API contract

```python
load_manifest(path=None) -> dict
kit_names(manifest=None) -> tuple[str, ...]
selected_kit_specs(manifest, names=None, software_ids=None)
verify_source_checkout(source_root, revision) -> Path
validate_manifest_source(manifest=None, *, source_root=None)
build_kit_selection(
    backend,
    mode="exact",
    model_variant=None,
    *,
    kit_root=None,
    manifest=None,
    verify_source=True,
) -> KitSelection
provider_environment(
    backend,
    mode="exact",
    model_variant=None,
    kit_root=None,
) -> dict[str, str]
activate_provider(selection) -> ActivationReport
reset_activation_state() -> None
```

`KitSelection` contains the validated `spec`, exact kit revision, requested
`mode`, provider model identity, child-startup `env`, and the provider API
record. `ActivationReport` repeats the kit, model identity, mode, and revision;
its `state` carries a provider's `applied`/`deferred` status. `active=True` is
possible only when the called library hook returns a mapping whose own `active`
value is the boolean `True`. A mode-resolution report alone does not activate a
backend. The helper also requires non-empty `levers_applied` evidence or an
explicit applied state. Missing evidence and states such as `armed`, `pending`,
`deferred`, `dry-run`, `failed`, and `mismatch` are refused. An Anthropic
`mode="off"` selection reports `state="upstream-stock"`; it is distinct from the
unconfigured native provider.

Call `provider_environment(...)` before starting a child interpreter. Call
`activate_provider(selection)` inside the process that owns the model, before
the provider's documented construction/import boundary. Repeated compatible
calls return the cached report and call the provider hook once.

`astrolabe.runtime.provider_runtime` provides the daemon boundary:

```python
ProviderConfig(
    provider: Literal["native", "anthropic"],
    mode: str,
    model_variant: str | None = None,
    kit_root: str | None = None,
)
prepare_provider_spec(spec) -> spec
activate_child_provider(spec) -> dict
```

`ASTROLABE_MODEL_PROVIDERS` is a JSON object keyed by backend. An optional
`DaemonSpec.provider` value takes precedence and contains the selected
`ProviderConfig` fields. `prepare_provider_spec` validates the backend, mode,
and model family without reading the kit checkout or importing its packages. It
merges only the selected provider's startup environment and stores a declarative
`settings["_provider_request"]` before daemon identity and child startup.

The child calls `activate_child_provider` after loading its spec and before
importing the model factory. It rebuilds the manifest-backed selection,
verifies the independent checkout at the pinned revision, checks that the
prepared request still matches, calls the provider hook when supported, and
requires an actual active report. The returned event records backend, provider,
kit, mode, revision, model identity, state, activation API, and the provider's
report. Native and upstream-stock states are reported as inactive. Provider
errors propagate; the helper does not retry unoptimized.

Provider mode defaults to `exact`; `fast` and `big` are used only when requested.
The native provider accepts only `mode="off"` and does not import a provider
package. The exact-mode claim remains the upstream kit's definition; this helper
does not establish numerical equivalence, GPU fit, or throughput.

## Provider boundaries

| Backend | Mode | Boundary and result |
|---|---|---|
| `protenix` | `exact`, explicit `fast`, `big` | The v2 worker arms the kit inside the load lease before CUDA RNG setup, then loads the same preset and checkpoint through the upstream runner hooks. Activation checks the installed sampler and prediction patches. The loader retains the selected LayerNorm backend. The old constraint checkpoint requires its own model adapter. |
| `chai1` | `exact` | The daemon preserves the module patched by `chai1_opt.enable(...)` and uses the kit's resident component loader. Requires the unmodified stock wheel and an explicit inference seed. |
| `esmfold2` | `exact` | The load lease arms the kit before CUDA RNG restoration. The loader configures the loaded model and builder before the first staged forward. This kit targets Biohub ESMFold2. |
| `opendde` | `off`, `exact` | An explicit Anthropic selection serves the installed OpenDDE 1.1.1 `opendde_v1` model on one device. Both modes use the upstream resident runner. The default native route uses the vendored `266ce4c` staged forward. |
| `rf3` | `exact` | The isolated RF3 worker arms the kit before importing the engine and requires the configured graph and FPF reports before the first fold. Use the patched interpreter and an unmodified checkout at the kit's Foundry pin; the worker refuses to replace another Foundry version. |

### Evaluator migration status

Use the selected backend, not the presence of an installed `uplift` command or
a daemon PID, to decide which runtime executed. The audit scope is the
evaluator registry (20 backends; `mol1` and `mol-1` count as one).

| Status | Evaluators | Qualification boundary |
|---|---|---|
| Exact structures delivered on H800; original numerics still differ | ESMFold2 | Exact reported a configured provider. The kit's level-1 diagnostic, including disabling MSA column masking, matched published ATOM records and confidence values on two paired requests. |
| Exact structures delivered on H800; original numerics still differ | Protenix v2 | The worker reported the installed runner hooks as applied. With the kit's deterministic recipe and matched Torch RNG, the first observed difference was in the diffusion sampler's output, before confidence scoring. Routing both tested requests away from the sampler CUDA graph left coordinate and confidence differences. |
| Same-input GPU parity at the kit pin | RF3 | The restored Foundry `4010e3e2e` deployment reproduced the coordinate and confidence match on a second RTX 3090, with two requests and one load per worker. The worker rejects the site's `e760139` source. |
| Served GPU parity under the deterministic recipe | OpenDDE 1.1.1 | The recipe matched the two served modes. A diagnostic aligning LayerNorm and CIF publication also matched native 1.0.0 under deterministic settings. With the original `deterministic: false`, both native repeat runs and native-to-served comparisons still differed. |
| Pinned-wheel GPU parity under the deterministic recipe | Chai-1 | Two matching requests on the same RTX 3090 had identical published coordinates and confidence values. Exact used one model load. The original settings showed differences, and cyclic encoding remains specific to the vendored source. |
| Published kit pins a different model | licensed AF3, Boltz-1, ESMFold v1 | The real Astrolabe CLI refused these three exact requests. The corresponding kits pin OF3-converted P2, Boltz-2 and ESMFold2. |
| No corresponding kit for this backend or model version | AF2, Mol-1, RhoFold, DRfold2, NUMonomer, Zfold, RNAbpFlow, BioEmu2, OpenDDE 2.0.0 | The real CLI refused each exact request. The AF2 kit is for the `dl_binder_design` initial-guess path. OpenDDE 2.0.0 has a native served runner and the kit targets OpenDDE 1.1.1. |
| No neural prediction | Sequence, Dummy, generated structures, Rosetta crystal scoring | Keep the existing evaluation; there is no learned forward to replace. |

No existing production configuration was switched. To qualify a deployment,
check a short held-out input through the same Astrolabe evaluator with the
same weights, request, seed, precision and kit-compatible stock settings.
Compare coordinates and confidence from the corresponding samples, then check
two compatible requests for reuse of one owner and record cold and warm
latencies separately. `ASTROLABE_MODEL_REQUEST_TRACE_PATH` records the provider
attestation and lifecycle for the common daemon clients and RF3 when enabled.
RF3 also retains `rf3_execution_provider.json` beside each successful exact request. Requested
exact mode cannot use the kit's force or lever-ablation overrides.
The [December 2 GPU qualification record](development/08_evaluator_score_execution.md#exact-provider-gpu-qualification)
records inputs, attempt IDs, measured differences and resident timings.

`alphafold3` returns provider environment for the explicit `p2` OF3-converted
route, but `activate_provider` refuses it because the existing loaded
`ModelRunner` is not patched and the converted checkpoint is not a licensed
native AlphaFold 3 replacement.

`boltz` is rejected because the kit is Boltz 2 while `Boltz1Runner` loads
Boltz 1 and `boltz1_conf.ckpt`. `esmfold` is rejected because the kit is
ESMFold2. Unmapped backends remain native and raise `NativeBackendOnlyError`
if provider selection is requested.

The ESM-IF1 kit is a separate batched-sampling command path. Its environment
can be generated for that child, but `activate_provider` rejects calls for the
`esmif` backend. An `esm_if1_opt.enable("fast")` report must not be presented
as optimization of `ESMIF1Mutator` probability logits.

The pinned ESMFold2 implementation returns `active=True`,
`applied="deferred"`, and `levers_applied=[]` from `enable()`. That report means
the lazy hook is armed. The helper refuses it. After the kit's `apply_to()`
configures a model, the same report changes to `applied="configured"` with the
model's applied levers; that qualified form can be published as active. The
Astrolabe ESMFold2 worker can serve repeated requests as a daemon. Its staged
forward bypasses the first-fold hook, so the loader calls `stack.apply_to` under
the model load lease. The lease arms the allocator before CUDA RNG restoration.
Both daemon and one-shot execution require a configured report before the first
forward and publish it as `execution_provider` in the native output. The raw
report's `alloc.alloc_export` records whether the allocator policy was exported.
Select `esmfold2` through `ASTROLABE_MODEL_PROVIDERS`. Raw
`ESMFOLD2_OPT` activation and the kit's force override are not accepted.
The pinned kit is for **2.0 only**; the default `biohub/ESMFold2.1` and
`biohub/ESMFold2.1-Fast` use Biohub's v3.5.1 implementation without this kit.
The legacy `biohub/ESMFold2` and `biohub/ESMFold2-Fast` model names select
the kit variants `full_msa` and `fast` respectively; both request kit **mode**
`exact` and retain the evaluator's inputs and fold controls. Use an editable
kit install from the selected checkout in the worker interpreter. The kit
compares against Biohub's **fused, unchunked** backend, not the prior evaluator
default. The evaluator refuses exact unless its alias explicitly selects
`kernel_backend: fused` and `chunk_size: null`. The same settings select this
baseline when the kit is off. Existing configurations are not switched
automatically. On f102 the developer
interpreter's Biohub and transformers commits were both refused by the kit,
including through both the resident worker and one-shot entrypoint.
The deployment rule is recorded in the [provider identity decision](adr/0001-evaluator-provider-identity.md).
This comes from the pinned
[`stack.py` deferred report](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/esmfold2/opt/esmfold2_opt/stack.py#L1265)
and its
[`configured` update](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/esmfold2/opt/esmfold2_opt/stack.py#L1370).

Chai's activation gate requires the installed `chai_lab` distribution version
and Python-file bytes to match its pinned wheel. `activate_provider` therefore
requires `pins.chai_lab.pinned=True` before publishing an active Chai report.
A vendored or otherwise patched `chai_lab` tree is unqualified and refused.
The exact path does not purge the already patched module or wrap the kit
component loader with the native Astrolabe CPU-offload cache. The f102
Astrolabe SIF has Chai 0.6.1 but the kit refused it because the installed files
do not match the wheel. Using a stock wheel also cannot stand in for a task
that requires capabilities exclusive to the constraints fork.

For `mode: exact`, use a clean kit checkout at
`b9f19a8114260172491d792428516664841d1915` as `kit_root`. From the published
kit revision `f4f62fa6592ae4938d49b1757bea0cfeff9f468e`, apply the two commits
in [worker-compat.mbox](../patches/vendor/chai1_opt/worker-compat.mbox) with
their original committer identity and dates:

```bash
git -C "$kit_root" -c user.name=molaison_cluster -c user.email=sub2pro@foxmail.com \
  -c commit.gpgSign=false am --committer-date-is-author-date \
  "$astrolabe_root/patches/vendor/chai1_opt/worker-compat.mbox"
```

Install the kit from this checkout in the worker interpreter. The first
commit exports the allocator before the Torch GPU probe. The second keeps
the public `StructureCandidates` type name for daemon replies. Use the
published revision for `mode: off`.

Set `CHAI_DETERMINISTIC=1` in the worker environment for both stock-wheel modes
to apply the kit's deterministic recipe. The resident worker supplies the
cuBLAS workspace default and disables TorchScript profiling by default for this
recipe. The kit uses eager inference in deterministic exact mode. Two matched
requests on the same RTX 3090 had identical published ATOM records, pLDDT and pTM
in the two modes. [GPU runs and timings](development/08_evaluator_score_execution.md#原配置复跑与确定性对照).

The gate is visible in the pinned
[`check_pins.py` byte comparison](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/chai1/stock/check_pins.py#L174)
and
[`stack.py` activation gate](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/chai1/opt/chai1_opt/stack.py#L738).

### OpenDDE 1.1.1 served runner

Set `ASTROLABE_MODEL_PROVIDERS` to
`{"opendde":{"provider":"anthropic","mode":"exact","kit_root":"/path/to/uplifting-biomolecular-modeling"}}`.
Set the evaluator's `python_bin` to an interpreter with the pinned OpenDDE
1.1.1 stock package and the kit importable from the selected checkout. The
worker uses Git to verify the checkout revision. Use
`model_name: opendde_v1`, `execution_mode: daemon` and single-device FoldCP
settings. `opendde_root_dir` supplies the checkpoint and common assets. An
explicit checkpoint path, evaluator seed schedule, sampling, dtype and
triangle-kernel choices pass through to the upstream runner.

Select `mode: off` in the same `anthropic` entry for the stock 1.1.1 control.
Both modes use the served runner and default to the kit's stock
`LAYERNORM_TYPE=fast_layernorm` when the environment leaves it unset.
The worker requires the exact hook to install on its resident runner and
requires an active, complete kit report after each request. The raw request
directory's `opendde_execution_provider.json` records the kit's process-wide
lever counters, fallbacks, input-dependent exclusions and any refusal reason.
Omitting the provider entry selects the original native staged evaluator.

The kit's bitwise parity claim applies to stock 1.1.1 with the upstream
deterministic recipe. In Astrolabe the diagnostic used `deterministic: true`
and `CUBLAS_WORKSPACE_CONFIG=:4096:8` from process startup. The original task
left deterministic algorithms disabled. See the
[same-device replay](development/08_evaluator_score_execution.md#opendde-deterministic-replay).

## Environment names

The helper emits only the variable for the selected provider:

| Backend | Variable |
|---|---|
| `alphafold3` | `AF3_JAX_OPT` |
| `protenix` | `PROTENIX_OPT` |
| `chai1` | `CHAI1_OPT` |
| `esmif` | `ESM_IF1_OPT` |
| `esmfold2` | `ESMFOLD2_OPT`, plus `ESMFOLD2_VARIANT` when supplied |
| `opendde` | `OPENDDE_OPT` |
| `rf3` | `ROSETTAFOLD3_OPT` |

`mode="off"` emits no optimization variable and does not call a hook.

## Native OpenDDE v2 served runner

Select `_type: opendde` and `model_name: opendde_v2` in the evaluator term.
Use `execution_mode: daemon` and point `python_bin` to an isolated installation
of `opendde==2.0.0` (Python 3.12–3.14, PyTorch `>=2.12,<2.16`). Select the
native provider for v2. The Anthropic provider targets the pinned 1.1.1 API.

Set `opendde_root_dir` to a directory with `common/` and
`checkpoint/opendde_v2.pt`, or set `load_checkpoint_path` to the same released
checkpoint under its original filename at another location. This entry
validates the released general-purpose `opendde_v2.pt`.
See the [upstream 2.0.0 release](https://github.com/aurekaresearch/OpenDDE/releases/tag/v2.0.0)
and the [model manifest](https://github.com/aurekaresearch/OpenDDE/blob/v2.0.0/opendde/config/model_manifest.json)
for the checkpoint identity and the separate
[OpenDDE-v2 Community License](https://github.com/aurekaresearch/OpenDDE/blob/v2.0.0/LICENSE-OpenDDE-v2.md).
For a v2-only task, dependency planning lists `opendde-v2` as site-supplied
software and checks the v2 interpreter and checkpoint. A task that uses
both versions with the native provider can set `python_bin` and
`opendde_root_dir` separately for each term. For container execution, the
site interpreter and data must be visible at their configured paths
(`--extra-bind HOST:CONTAINER` in the source installer, if needed).

The worker checks the installed release and local assets, then builds one
native 2.0.0 `InferenceRunner`. It uses `run_jobs()` with the request's output
location and explicit `modelSeeds`. The public depth and count settings remain
`recycles`, `diffusion_steps`, and `samples`. The worker starts with
`OPENDDE_KERNEL=0`. It maps an unset value or `auto` to `0` and rejects an
explicit request to enable OpenDDE-Kernel. The v2 evaluator accepts structure
prediction through the served runner with default FoldCP settings.

The v2 daemon indexes every component in the native CCD CIF on first use
and passes its original block text to Biotite when the component is requested.
This is an in-process directory of block offsets, **not** a reusable model
trunk or result cache. Same-path file replacement is detected, not treated
as an equivalent CCD. On the qualified eight-state RTX 3090 comparison this
saved 4.31–4.42 seconds in the first inference phase in both execution orders;
it did not improve steady-state publication rate.
See [paired timings and exact-output checks](architecture_convergence.md#first-paired-gpu-measurements-f102-rtx-3090-existing-installations).

## Source verification

The selected source root must contain a top-level `.git` marker. Its
`git rev-parse --show-toplevel` must equal that root, and `HEAD` must equal the
manifest revision. This rejects an empty vendor path whose Git command would
otherwise resolve through the enclosing Astrolabe checkout. The selected kit
must also carry `run.sh` and `opt/pyproject.toml`.

The provider hook performs the kit's runtime version and stock pin checks. The
helper requires the hook to return `active=True`; missing `opt_core`, a drifted
upstream package, failed checkpoint checks, or an unsupported late activation
therefore fail instead of producing a false active report.

The helper establishes source/API compatibility only. Numerical equivalence of
`exact`, GPU memory fit, and end-to-end performance still require separate
qualification.
