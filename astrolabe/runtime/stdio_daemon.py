"""JSONL daemons; a transport failure never authorizes replay."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext, redirect_stdout
from io import UnsupportedOperation
import json
import math
import os
import select
import sys
import time

from astrolabe.runtime.model_daemon import DaemonStartupError, RequestOutcomeUnknown


def positive_timeout(value, *, default=None):
    if value is None:
        return default
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("daemon timeout must be finite and positive")
    return value


def json_line_request(proc, payload, *, timeout=None, scientific_types=frozenset({"infer", "dock"})):
    """Freeze once, send once, and bind the complete response to this request.

    Callers serialize access. Raw nonblocking descriptors bound both partial
    writes and partial lines; TextIO.readline after select could still hang.
    For `scientific_types`, errors after the first write attempt are unknown:
    legacy daemon errors have no terminal/RNG proof.
    """
    frame = (json.dumps(payload) + "\n").encode("utf-8")
    request_id = payload.get("id")
    scientific = payload.get("type") in scientific_types
    if proc.poll() is not None:
        raise DaemonStartupError("stdio daemon exited before request send")
    incoming, outgoing = proc.stdout.fileno(), proc.stdin.fileno()
    original = {fd: os.get_blocking(fd) for fd in (incoming, outgoing)}
    deadline = None if timeout is None else time.monotonic() + timeout
    attempted = False
    active_error = None

    def ready(*, write=False):
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise TimeoutError("stdio daemon request deadline exceeded")
        readable, writable, _ = select.select(
            [] if write else [incoming], [outgoing] if write else [], [], remaining)
        if not (readable or writable):
            raise TimeoutError("stdio daemon request deadline exceeded")

    try:
        for fd in original:
            os.set_blocking(fd, False)
        view = memoryview(frame)
        while view:
            ready(write=True)
            # Even a failed write can have partially delivered a request.
            attempted = True
            try:
                written = os.write(outgoing, view)
            except BlockingIOError:
                continue
            if written == 0:
                raise BrokenPipeError("zero-byte stdio write")
            view = view[written:]
        response = bytearray()
        while not response.endswith(b"\n"):
            ready()
            try:
                chunk = os.read(incoming, 65536)
            except BlockingIOError:
                continue
            if not chunk:
                raise EOFError("stdio daemon closed before response completion")
            response.extend(chunk)
        result = json.loads(response)
        if not isinstance(result, dict) or result.get("id") != request_id:
            raise ValueError("stdio response request identity mismatch")
        if result.get("type") == "error":
            raise RuntimeError(str(result.get("message") or "daemon returned an unproven failure"))
        return result
    except BaseException as error:
        active_error = error
        if isinstance(error, Exception) and scientific and attempted:
            active_error = RequestOutcomeUnknown(
                f"stdio request outcome unknown; not replayed: {error}",
                request_id=request_id, generation=str(proc.pid),
            )
            raise active_error from error
        raise
    finally:
        restore_error = None
        for fd, blocking in original.items():
            try:
                os.set_blocking(fd, blocking)
            except OSError as error:
                restore_error = error
        if restore_error is not None:
            if active_error is not None:
                active_error.add_note(f"stdio descriptor restoration failed: {restore_error!r}")
            elif scientific and attempted:
                raise RequestOutcomeUnknown(
                    "stdio request completed with unresolved descriptor state",
                    request_id=request_id, generation=str(proc.pid),
                ) from restore_error
            else:
                raise restore_error


@contextmanager
def json_line_stdout():
    """Reserve stdout for protocol writes during daemon startup and serving.

    Redirect the fd as well as Python's stream so native writes and children
    use stderr. This owns process-wide stdout; use it only in a daemon.
    """
    original = sys.stdout
    try:
        stdout_fd, stderr_fd = original.fileno(), sys.stderr.fileno()
    except (AttributeError, UnsupportedOperation):
        # In-process callers can supply streams without real descriptors.
        with redirect_stdout(sys.stderr):
            yield original
        return

    original.flush()
    inheritable = os.get_inheritable(stdout_fd)
    with os.fdopen(os.dup(stdout_fd), "w", encoding="utf-8") as protocol:
        os.dup2(stderr_fd, stdout_fd, inheritable=inheritable)
        try:
            with redirect_stdout(sys.stderr):
                yield protocol
        finally:
            try:
                original.flush()
                sys.stderr.flush()
            finally:
                os.dup2(protocol.fileno(), stdout_fd, inheritable=inheritable)


def serve_json_lines(handler, *, redirect_stdout_to_stderr=True, output=None,
                     legacy_controls=False, raise_handler_errors=False, normalize_id=None):
    """Dispatch one object per line and flush one ID-bound response per request.

    Shutdown replies and exits; EOF exits without a reply. Daemons that
    reserve stdout before model initialization can pass that stream as output
    and disable redirection here. Legacy inference daemons keep ID-less
    control replies and their original invalid JSON message; a legacy caller
    can also retain its fail-stop behavior on handler errors.
    """
    def encode(response, request_id):
        if not isinstance(response, dict):
            raise TypeError("JSONL handler response must be an object.")
        if not legacy_controls or response.get("type") not in ("ok", "error"):
            response = {**response, "id": request_id}
        return json.dumps(response) + "\n"

    def error_frame(error, request_id):
        return encode({"type": "error", "id": request_id, "error_type": type(error).__name__,
                       "message": str(error)}, request_id)

    output_context = json_line_stdout() if redirect_stdout_to_stderr else nullcontext(sys.stdout)
    with output_context as protocol:
        stream = protocol if output is None else output
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            request_id = None
            shutdown = False
            try:
                message = json.loads(line)
            except Exception as error:
                if legacy_controls and isinstance(error, json.JSONDecodeError):
                    frame = encode({"type": "error", "message": f"invalid json: {error}"}, None)
                elif raise_handler_errors:
                    raise
                else:
                    frame = error_frame(error, None)
            else:
                try:
                    if not isinstance(message, dict):
                        raise ValueError("JSONL request must be an object.")
                    request_id = message.get("id")
                    if normalize_id is not None:
                        request_id = normalize_id(request_id)
                    shutdown = message.get("type") == "shutdown"
                    reply = {"type": "ok", "message": "bye"} if shutdown else handler(message)
                    frame = encode(reply, request_id)
                except Exception as error:
                    if raise_handler_errors:
                        raise
                    frame = error_frame(error, request_id)
            stream.write(frame)
            stream.flush()
            if shutdown:
                break
    return 0


def stop_owned_stdio_process(proc):
    """Use the existing owned-process-group teardown and retain errors.

    Only for children created with start_new_session=True. A successful return
    proves no live group members remain, including descendants of an exited
    leader. The caller clears its last handle only after this returns.
    """
    from astrolabe.runtime.process_lifetime import owned_process_group, terminate_process_tree

    if owned_process_group(proc) is not None:
        terminate_process_tree(proc, timeout=10, process_group=True)
    else:
        from astrolabe.runtime.session import _terminate_group
        _terminate_group(proc)
    for stream in (proc.stdin, proc.stdout):
        if stream is not None:
            stream.close()
