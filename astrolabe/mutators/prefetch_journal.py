"""Durable delivery of RNG-independent speculative CPU requests."""

import json
import os
from pathlib import Path
import uuid

from astrolabe.model_daemon import RequestOutcomeUnknown
from astrolabe.runtime_support import atomic_text_writer

from .proposal_contract import AliasProposal


class PrefetchJournal:
    """One writer per batch, within the ordinary Runtime's run lock."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(exist_ok=True)

    def _save(self, path, record):
        with atomic_text_writer(path) as stream:
            json.dump(record, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def plan(self, step, parent_digest, requests):
        path = self.root / f"{step:06d}.json"
        planned = [request.receipt(uuid.uuid4().hex) for request in requests]
        binding = {
            "parent_digest": parent_digest,
            "requests": [{key: value for key, value in row.items() if key != "proposal_request_id"}
                         for row in planned],
        }
        if path.is_file():
            current = json.loads(path.read_text())
            if current["binding"] != binding:
                raise ValueError(f"Durable prefetch input changed for step {step}")
            rows = current["rows"]
            request_ids = tuple(row["proposal_request_id"] for row in rows)
            if (len(rows) != len(planned) or len(set(request_ids)) != len(rows)
                    or any(any(row[key] != value for key, value in expected.items())
                           for row, expected in zip(rows, binding["requests"], strict=True))):
                raise ValueError(f"Durable prefetch slots changed for step {step}")
            return path, request_ids
        self._save(path, {
            "binding": binding, "rows": [{**row, "status": "reserved"} for row in planned],
        })
        return path, tuple(row["proposal_request_id"] for row in planned)

    def execute(self, path, index, request, client, dispatch, proposal_id):
        record = json.loads(path.read_text())
        row = record["rows"][index]
        if row["proposal_request_id"] != proposal_id:
            raise ValueError(f"Durable prefetch request identity changed for {path.name}")
        if row["status"] in {"issued", "unknown"}:
            row["status"] = "unknown"
            self._save(path, record)
            raise RequestOutcomeUnknown(f"Durable prefetch request {proposal_id} was already issued")
        if row["status"] == "completed":
            samples = tuple({(name, position): residue for name, position, residue in sample}
                            for sample in row["samples"])
            return AliasProposal(request.alias, request.budget, samples, requests=tuple(row["receipts"]))
        if row["status"] == "failed":
            raise RuntimeError(row["error"])
        if row["status"] != "reserved":
            raise ValueError(f"Unknown durable prefetch status for {proposal_id}")
        row["status"] = "issued"
        self._save(path, record)
        try:
            result = request.dispatch(client, dispatch, proposal_id)
        except BaseException as error:
            unknown = not isinstance(error, Exception) or getattr(error, "outcome_unknown", False)
            row["status"] = "unknown" if unknown else "failed"
            row["error"] = f"{type(error).__name__}: {error}"
            self._save(path, record)
            raise
        row.update(
            status="completed", receipts=result.requests,
            samples=[[(name, position, residue) for (name, position), residue in sample.items()]
                     for sample in result.samples],
        )
        self._save(path, record)
        return result

    def discarded(self, path, start):
        record = json.loads(path.read_text())
        outcomes = []
        error = None
        for row in record["rows"][start:]:
            status = row["status"]
            if status in {"issued", "unknown"}:
                error = RequestOutcomeUnknown(
                    f"Durable prefetch request {row['proposal_request_id']} was already issued"
                )
                row["status"] = "unknown"
                self._save(path, record)
                outcomes.append({"outcome": "unknown", "error": str(error)})
            elif status == "completed":
                receipt = row["receipts"][-1]
                outcomes.append({**receipt, "runtime_request_id": receipt["request_id"], "outcome": status})
            elif status == "failed":
                error = error or RuntimeError(row["error"])
                outcomes.append({"outcome": "failed", "error": row["error"]})
            elif status == "reserved":
                outcomes.append({"outcome": "not_sent"})
            else:
                raise ValueError(f"Unknown durable prefetch status for {row['proposal_request_id']}")
        return outcomes, error
