---
name: verify-astrolabe
description: "Drive the public Astrolabe CLI from an isolated checkout session and collect evidence for configuration, selectors, CPU trajectories, proposal batches, coordinate analysis, and setup plans."
---

# Verify Astrolabe through its public CLI

The main user surface is the short-lived `astrolabe` CLI; there is no UI server to start. This skill uses the equivalent source entry point `python -m astrolabe` to pin the checkout and interpreter. It does not qualify the installed wheel, the checkout shell launcher's interpreter selection, container dispatch, daemon recovery, or any model backend. Choose the journey that crosses the changed boundary in the [feature map](features/README.md).

## Launch

Start a **disposable Bash shell** at the root of the target checkout. Use Linux, util-linux `script`, `jq`, and an existing Python 3.11+ environment with Astrolabe's CPU package dependencies. Set `ASTROLABE_VERIFY_PYTHON` to the absolute path of its interpreter, or activate that environment and use its `python`. If dependencies are missing, use another prepared environment or follow [CPU installation](../../../docs/getting_started.md#install-the-cpu-package) in a separate venv; do not install into a production environment. The default journey needs no credentials, port, GPU, queue, or downloaded models.

Run this setup once in the disposable shell. It starts each CLI invocation in a new PTY, using an empty, private scratch and evidence directory per session.

~~~bash
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
PY="$(command -v "${ASTROLABE_VERIFY_PYTHON:-python}")"
BASH_BIN="$(command -v bash)"
command -v script jq >/dev/null
SCRATCH="$(mktemp -d /tmp/astrolabe-verify-scratch.XXXXXX)"
EVIDENCE="$(mktemp -d /tmp/astrolabe-verify-evidence.XXXXXX)"
printf 'scratch=%s\nevidence=%s\n' "$SCRATCH" "$EVIDENCE"

touch "$SCRATCH/.astrolabe-verify-owned"
cleanup_verify() {
    if [[ "$SCRATCH" != /tmp/astrolabe-verify-scratch.* || -L "$SCRATCH" ]]; then
        return 1
    fi
    if [[ -e "$SCRATCH" ]]; then
        [[ -f "$SCRATCH/.astrolabe-verify-owned" ]] || return 1
        rm -r -- "$SCRATCH" || return
    fi
    printf 'removed_scratch=%s\nretained_evidence=%s\n' "$SCRATCH" "$EVIDENCE" \
        > "$EVIDENCE/cleanup.txt"
}
trap cleanup_verify EXIT

mkdir "$SCRATCH/tmp" "$SCRATCH/cache" "$SCRATCH/mpl"
export TMPDIR="$SCRATCH/tmp" XDG_CACHE_HOME="$SCRATCH/cache" MPLCONFIGDIR="$SCRATCH/mpl"
# Use this native Python directly rather than any local production launcher profile.
export ASTROLABE_RUNTIME_ACTIVE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

drive() {
    local label="$1" command_line rc=0
    shift
    printf -v command_line '%q ' "$@"
    printf '%s\n' "$command_line" > "$EVIDENCE/$label.command"
    env -u BASH_ENV SHELL="$BASH_BIN" script --quiet --return \
        --command "$command_line" "$EVIDENCE/$label.pty" </dev/null || rc=$?
    printf '%s\n' "$rc" > "$EVIDENCE/$label.exit"
    return "$rc"
}

{
    printf 'checkout=%s\ninterpreter=%s\n' "$ROOT" "$PY"
    hostname
    git rev-parse HEAD
    git status --short
    "$PY" --version
} > "$EVIDENCE/session.txt"
~~~

No app process remains open between commands. The checkout is ready only after Doctor passes. Do not drive two trajectories in the same Python process or give two sessions the same output or raw model directory.

## Doctor

Run Doctor before driving a feature, and after changing checkout or interpreter. These invocations do not launch a trajectory or write app outputs.

~~~bash
drive checkout "$PY" -c '
import sys
from pathlib import Path
import astrolabe
expected = Path(sys.argv[1]) / "astrolabe" / "__init__.py"
actual = Path(astrolabe.__file__).resolve()
print("interpreter:", sys.executable)
print("astrolabe:", actual)
if sys.version_info < (3, 11) or actual != expected.resolve():
    raise SystemExit("Wrong Python version or Astrolabe checkout")
' "$ROOT"
drive doctor "$PY" -m astrolabe doctor
grep -F 'CPU package: ok' "$EVIDENCE/doctor.pty"
grep -F 'bundled demo input: ok' "$EVIDENCE/doctor.pty"
~~~

A missing import, wrong checkout, or nonzero Doctor exit blocks driving this checkout with that interpreter. Keep the failing transcript. The CPU doctor checks package/config/demo-input readiness, not plotting, model weights, or production credentials.

## Drive

The first proof is [CPU coordinate analysis and posthoc reporting](features/cpu-demo.md#driving-it-with-pty). Run the feature's Bash block in the same shell after Doctor; use the other [mapped journeys](features/README.md) when they match the change. Give each action its own `drive` label so failures do not overwrite a prior transcript. Argv, terminal output and the actual process exit are recorded even for expected failures. These are non-interactive CLI commands: no keystroke emulation, background launcher, sleep-based synchronization, or internal API in place of the public command.

If a change requires a new structure prediction, use the project's native Uplift path on immediately available resources with the requested backend, weights and inputs. Ingest managed results into Structset before reporting prediction scores. Do not substitute the geometry demo or Sequence evaluator for that evidence.

## Evidence

At the printed `evidence=` directory, retain `session.txt`, each `<label>.command`, `<label>.pty`, `<label>.exit`, and the mapped result artifacts. Inspect both the action and what it changed: an exit code alone does not prove report selection, selector enforcement, or a proposal/acceptance boundary. For preflight, check the named output paths are still absent; that does not prove the absence of unrelated filesystem reads or network calls. Where a feature writes a stable receipt or CSV, use it rather than parsing terminal display or worker internals. Do not record secrets in command arguments or transcripts. Record the exact runtime and cases actually exercised; report skipped or blocked paths separately.

## Cleanup

The synchronous CPU commands exit before control returns. Do not stop a daemon, detach a job, or reuse a socket from a production run. The EXIT trap removes only this session's marked scratch; it also runs on a failed journey. On successful completion, run the following before leaving the shell:

~~~bash
cleanup_verify
test ! -e "$SCRATCH"
test -s "$EVIDENCE/doctor.pty"
test -s "$EVIDENCE/cleanup.txt"
printf 'Evidence kept at %s\n' "$EVIDENCE"
~~~

Also recheck the chosen feature's primary receipt after cleanup (for the demo, `test -s "$EVIDENCE/demo/onboarding.json"`). Application outputs under `$EVIDENCE` are intentionally kept. If a feature starts an owned worker, use its public shutdown or exit path before cleanup; do not kill by process name.

## Helpers

`drive LABEL COMMAND [ARG ...]` uses the system PTY recorder, without hiding the exit status. `cleanup_verify` removes only the marked scratch created by Launch. Both functions are defined above; there is no extra runner to install. Use `jq` for public JSON artifacts and the app's CSV/text outputs for the remaining checks.
