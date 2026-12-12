"""Transport for the same run catalogue in live, offline and CLI views."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
import secrets
import threading
import time
from urllib.parse import quote, unquote, urlsplit

from astrolabe.utils.atomic_io import publish_bytes_exclusive


_MAX_ATTACHMENT = 32 * 1024 * 1024


def _json(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def _page(snapshot=None):
    assets = files("astrolabe.posthoc")
    page = (assets / "explorer.html").read_text(encoding="utf-8")
    for name in ("explorer.css", "explorer_viewer.js", "explorer.js"):
        page = page.replace(f"<!--{name}-->", (assets / name).read_text(encoding="utf-8"))
    # A sequence, label or metric name can itself contain an HTML end tag.
    return page.replace("<!--snapshot-->", _json(snapshot).replace("<", r"\u003c"))


class Explorer:
    def __init__(self, catalog, profiles, monitor):
        self.catalog = catalog
        self.profiles = [path.expanduser().absolute() for path in profiles]
        self.monitor = monitor
        self._sampling = threading.Lock()
        self._observed = None
        self._next_sample = 0.0

    def overview(self, *, details=False):
        result = {"schema": "astrolabe.explorer/1", "monitoring": self.monitor is not None}
        if self.catalog is None:
            return {**result, "profiles_only": True, "runs": []}
        result["runs"] = self.catalog.snapshot() if details else self.catalog.overview()
        return result

    def reports(self):
        profiles = []
        if self.profiles:
            from astrolabe.profiling.explorer import read_profile
            for path in self.profiles:
                try:
                    profiles.append(read_profile(path))
                except (OSError, ValueError) as exc:
                    profiles.append({"name": path.name, "status": "unknown", "warnings": [str(exc)]})
        return profiles

    def observe(self):
        if self.monitor is None:
            return None
        with self._sampling:
            if time.monotonic() >= self._next_sample:
                self._observed = self.monitor()
                self._next_sample = time.monotonic() + 5.0
            return self._observed

    def geometry(self, run, key):
        from astrolabe.posthoc.explorer_geometry import load_geometry
        return load_geometry(*self.catalog.read_artifact(run, key))

    def snapshot(self, *, include_files):
        payload = self.overview(details=True)
        if self.catalog is not None and not payload["runs"]:
            raise ValueError("No runs found. Supply a run directory or its task/output parent.")
        payload["monitor"] = self.observe()
        payload["profiles"] = self.reports()
        if not include_files:
            return payload
        budget = _MAX_ATTACHMENT
        payload["attachments"] = {}
        for run in payload["runs"]:
            bucket = payload["attachments"][run["id"]] = {}
            for artifact in run["artifacts"]:
                key = artifact["id"]
                name, data = self.catalog.read_artifact(run["id"], key, budget)
                budget -= len(data)
                entry = {"data": base64.b64encode(data).decode("ascii")}
                if artifact["kind"] == "structure":
                    from astrolabe.posthoc.explorer_geometry import load_geometry
                    entry["geometry"] = load_geometry(name, data)
                bucket[key] = entry
        return payload


def write_snapshot(app, target):
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}. Choose a new --export path.")
    page = _page(app.snapshot(include_files=True))
    publish_bytes_exclusive(target, page.encode("utf-8"), allow_identical=False)


class _Handler(BaseHTTPRequestHandler):
    # Do not write the access token or the operator's file names into access logs.
    def log_request(self, code="-", size="-"):
        pass

    def _send(self, content, mime, status=200, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                         "connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'")
        if filename:
            self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(filename))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        try:
            self._route()
        except (BrokenPipeError, ConnectionResetError):
            return

    def _route(self):
        app = self.server.app
        path = urlsplit(self.path).path
        mime = "application/json; charset=utf-8"
        try:
            if self.headers.get("Host", "").split(":")[0].lower() not in {"127.0.0.1", "localhost"}:
                raise KeyError("host")
            if not path.startswith(self.server.prefix):
                raise KeyError("path")
            route = path[len(self.server.prefix):]
            if not route:
                return self._send(self.server.page, "text/html; charset=utf-8")
            match [unquote(part) for part in route.split("/")]:
                case ["api", "overview"]:
                    result = app.overview()
                case ["api", "monitor"]:
                    result = app.observe()
                case ["api", "profiles"]:
                    result = app.reports()
                case _ if app.catalog is None:
                    raise KeyError("path")
                case ["api", "run", run]:
                    result = app.catalog.detail(run)
                case ["api", "geometry", run, key]:
                    result = app.geometry(run, key)
                case ["api", "file", run, key]:
                    name, data = app.catalog.read_artifact(run, key, _MAX_ATTACHMENT)
                    return self._send(data, "application/octet-stream", filename=name)
                case _:
                    raise KeyError("path")
            content = _json(result).encode()
        except (KeyError, FileNotFoundError):
            return self._send(b'{"error":"Unknown or missing run or artifact."}', mime, 404)
        except (OSError, ValueError) as exc:
            return self._send(_json({"error": str(exc)}).encode(), mime, 422)
        self._send(content, mime)


def serve(app, port):
    app.overview()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    except OSError as exc:
        raise ValueError(f"Cannot start explorer on port {port}: {exc}. Try --port 0.") from exc
    with server:
        server.prefix = f"/{secrets.token_urlsafe(20)}/"
        server.page = _page().encode()
        server.app = app
        print(f"http://127.0.0.1:{server.server_port}{server.prefix}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return
