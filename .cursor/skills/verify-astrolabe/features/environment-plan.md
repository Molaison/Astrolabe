# Backend installation planning

## Sub-features

- Compare the CPU and protein setup profiles before installing model backends.
- Inspect the selected catalog assets and installer argv without executing them.

## How to get to it (user POV)

[Getting started](../../../../docs/getting_started.md#inspect-an-installation-plan): `astrolabe setup --profile cpu --dry-run --json` or `--profile protein`. The JSON mode is plan-only. Do not run the returned argv or accept licenses for this check.

## Driving it with PTY

Capture machine-readable stdout separately while still recording the action, stderr and exit through the PTY. The plan runs with a fresh home and cache in the owned scratch.

~~~bash
mkdir "$SCRATCH/plan-home"
for profile in cpu protein; do
    drive "plan-$profile" bash -c 'receipt=$1; shift; exec "$@" > "$receipt"' \
        bash "$EVIDENCE/plan-$profile.json" env HOME="$SCRATCH/plan-home" \
        "$PY" -m astrolabe setup --profile "$profile" --dry-run --json
done
jq -e '.dry_run == true and .profile.name == "cpu"
    and .profile.software_ids == [] and .software == [] and .argv == []' \
    "$EVIDENCE/plan-cpu.json"
jq -e '.dry_run == true and .profile.name == "protein"
    and ([.software[].name] | sort) == ["alphafold2", "ligandmpnn"]
    and .installer_available == true
    and (.argv | index("--software") != null)' "$EVIDENCE/plan-protein.json"
test -z "$(ls -A "$SCRATCH/plan-home")"
printf 'Setup plans left the fresh plan home empty.\n' > "$EVIDENCE/plan-side-effects.txt"
~~~

## Gotchas

- An empty home and a returned plan are not proof of offline behavior, installed software, available weights or license authorization. This checks the published plan and one writable boundary. The profile is catalog-dependent: if the intended backend list changes, review the current documented profile rather than weakening the comparison.
- A packaged installation can provide plans without a source installer; this checkout journey deliberately requires the installer to be discoverable.
