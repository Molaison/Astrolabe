# CPU geometry and posthoc reporting

## Sub-features

- Analyze the A:1–85 to B:1–87 contact geometry of bundled `9TP_cid.cif` at 8 Å.
- Collect the scored structure, select it on `ca_allowed_min_dist <= 8`, and report the result.

## How to get to it (user POV)

[Getting started](../../../../docs/getting_started.md#install-the-cpu-package): run `astrolabe demo --out-dir NEW_DIRECTORY` from a CPU install or the source checkout. The output directory must not exist.

## Driving it with PTY

After [Doctor](../SKILL.md#doctor), use a new evidence directory allocated by Launch.

~~~bash
test ! -e "$EVIDENCE/demo"
drive cpu-demo "$PY" -m astrolabe demo --out-dir "$EVIDENCE/demo"
DEMO="$EVIDENCE/demo"
jq -e '.device == "CPU" and .model_inference == false
    and .network_required == false
    and (.ca_allowed_min_dist | type == "number" and . <= 8)' \
    "$DEMO/onboarding.json"
jq -e '.input == "examples/input/9TP_cid.cif"
    and .parameters.binder == "A:1-85" and .parameters.target == "B:1-87"
    and .parameters.max_distance == 8 and .state == "geometry_completed"' \
    "$DEMO/raw/9tp_geometry/001_run/provenance.json"
test -s "$DEMO/scores.csv"
test -s "$DEMO/scores.sqlite"
test -s "$DEMO/selected/filter_report.csv"
test -s "$DEMO/selected/9tp_geometry/9tp_geometry__001_run__step_000__ABC_model.cif"
test -s "$DEMO/report/posthoc_report.md"
tr -d '\r' < "$DEMO/report/posthoc_summary.csv" | grep -Fx 'all_designs,1,1,1.0'
grep -F 'selected: 1 / 1' "$DEMO/logs/posthoc.log"
~~~

The action transcript, originating input/parameter receipt, and corresponding selected coordinate and report prove that the analysis reached the public result. After [Cleanup](../SKILL.md#cleanup), check that `$EVIDENCE/demo/onboarding.json` and the report are still readable.

## Gotchas

- Do not create `demo/` before launching or reuse it to retry. The CLI refuses to overwrite it.
- If plotting dependencies or the bundled input are missing, keep the failure. Do not skip posthoc or substitute coordinates.
- The coordinates are from an existing prediction. This journey proves CPU analysis and reporting, not fresh inference, numerical parity across scoring backends, or cold installation.
