#!/usr/bin/env python3
"""Summarize real configured FK/MCTS run artifacts and their RNG receipts."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from typing import Any
from astrolabe.design.runtime import Runtime

def inspect_run(run: Path) -> dict[str, Any]:
    summary_path = next(p for p in (run / "03_final_feynman_kac.json", run / "03_final_mcts.json") if p.is_file())
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    provenance = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    digest_record = provenance.get("config", {}).get("resolved", {})
    events = [json.loads(line) for line in (run / "01_evaluations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    receipts = []
    for item in Runtime.inspect_attempts(run / ".framework"):
        receipt = item.rng
        if receipt is not None:
            receipts.append({"work_id": item.key.work_id, "round": item.key.named_round, "status": item.status,
                             "before": receipt.before.identity.digest, "after": receipt.after.identity.digest})
    digest = digest_record.get("sha256")
    return {"run": str(run.resolve()), "summary": summary_path.name, "resolved_config_digest": digest,
            "digest_reason": digest_record.get("reason"),
            "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            "evaluations": [{k: item.get(k) for k in ("evaluation_id", "generation", "parent_id", "score", "selected")}
                            for item in summary.get("evaluations", [])],
            "selection_weights": summary.get("feynman_kac", {}).get("weighted_particles", []),
            "mcts_nodes": summary.get("mcts", {}).get("nodes", []),
            "selected": summary.get("selected", []), "events": events, "rng_receipts": receipts}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect_run(args.run_dir), indent=2, sort_keys=True))

if __name__ == "__main__":
    main()

