"""PyCharm-launchable local web interface for the Artistic Patio Generator."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator
from urllib.parse import quote, unquote, urlparse
import webbrowser

APP_DIR = Path(__file__).resolve().parent
INDEX_FILE = APP_DIR / "index.html"
LIBRARY_FILE = APP_DIR / "stone_library.json"
MAX_BODY = 16_384
_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.()-]*$")

class RequestError(ValueError):
    pass

def _number(data: dict[str, Any], name: str) -> float:
    try:
        value = float(data[name])
    except (KeyError, TypeError, ValueError):
        raise RequestError(f"{name.capitalize()} must be a number.") from None
    if value <= 0:
        raise RequestError(f"{name.capitalize()} must be positive.")
    if not (value * 2).is_integer():
        raise RequestError(f"{name.capitalize()} must use 0.5-foot increments.")
    return value

def normalize_output(value: Any) -> str:
    name = str(value or "").strip()
    if not name:
        raise RequestError("Output filename is required.")
    if Path(name).name != name or not _FILENAME.fullmatch(name):
        raise RequestError("Output must be a filename, not a path.")
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    path = (APP_DIR / name).resolve()
    if path.parent != APP_DIR:
        raise RequestError("Output path must stay inside the UI directory.")
    return name

def build_command(data: dict[str, Any]) -> tuple[list[str], Path]:
    known = {"width", "height", "patterns", "output", "seed", "monochrome"}
    unknown = set(data) - known
    if unknown:
        raise RequestError(f"Unknown field(s): {', '.join(sorted(unknown))}.")
    width, height = _number(data, "width"), _number(data, "height")
    patterns = data.get("patterns")
    if isinstance(patterns, bool):
        raise RequestError("Patterns must be a positive integer.")
    try:
        patterns = int(patterns)
    except (TypeError, ValueError):
        raise RequestError("Patterns must be a positive integer.") from None
    if patterns <= 0 or str(data.get("patterns")).strip() not in {str(patterns), f"{patterns}.0"}:
        raise RequestError("Patterns must be a positive integer.")
    output = normalize_output(data.get("output"))
    command = [sys.executable, "-u", "main.py", "--width", str(width), "--height", str(height), "--patterns", str(patterns), "--output", output]
    seed = data.get("seed")
    if seed not in (None, ""):
        if isinstance(seed, bool):
            raise RequestError("Random seed must be an integer.")
        try:
            seed_int = int(seed)
        except (TypeError, ValueError):
            raise RequestError("Random seed must be an integer.") from None
        if str(seed).strip() not in {str(seed_int), f"{seed_int}.0"}:
            raise RequestError("Random seed must be an integer.")
        command += ["--seed", str(seed_int)]
    if data.get("monochrome") is True:
        command.append("--monochrome")
    elif data.get("monochrome") not in (False, None):
        raise RequestError("Monochrome must be true or false.")
    return command, APP_DIR / output

def progress_records(stream: Any) -> Iterator[str]:
    """Yield newline and carriage-return delimited solver updates promptly."""
    pending = ""
    while True:
        # A buffered ``read(256)`` may wait for all 256 bytes on Windows even
        # though the child flushed a shorter status line.  Reading one byte at
        # a time lets both normal lines and the solver's carriage-return
        # progress updates reach the browser as soon as they are flushed.
        chunk = stream.read(1)
        if not chunk:
            break
        if isinstance(chunk, bytes):
            chunk = chunk.decode("utf-8", "replace")
        pending += chunk
        parts = re.split(r"([\r\n])", pending)
        pending = parts.pop()
        for index in range(0, len(parts), 2):
            text = parts[index]
            delimiter = parts[index + 1]
            if delimiter == "\n" and not text and index and parts[index - 1] == "\r":
                continue
            if text:
                yield text
    if pending:
        yield pending

class PatioServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    def __init__(self, address: tuple[str, int], handler= None):
        super().__init__(address, handler or PatioHandler)
        self.job_lock = threading.Lock()
        self.child: subprocess.Popen[Any] | None = None
        self.outputs: set[str] = set()
    def stop_child(self) -> None:
        child = self.child
        if child and child.poll() is None:
            child.terminate()
            try: child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait(timeout=3)
        self.child = None
    def server_close(self) -> None:
        self.stop_child()
        super().server_close()

class PatioHandler(BaseHTTPRequestHandler):
    server: PatioServer
    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stdout.write("Web UI: " + fmt % args + "\n")
    def _json(self, status: int, value: Any) -> None:
        body = json.dumps(value).encode()
        self.send_response(status); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            body = INDEX_FILE.read_bytes(); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        if path == "/api/config":
            tiles = json.loads(LIBRARY_FILE.read_text(encoding="utf-8"))
            self._json(200, {"tiles": tiles, "inventory": "unlimited"}); return
        if path.startswith("/output/"):
            name = unquote(path[len("/output/"):])
            if name not in self.server.outputs or Path(name).name != name:
                self.send_error(HTTPStatus.NOT_FOUND); return
            target = (APP_DIR / name).resolve()
            if target.parent != APP_DIR or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND); return
            body = target.read_bytes(); self.send_response(200); self.send_header("Content-Type", "application/pdf"); self.send_header("Content-Disposition", f'inline; filename="{name}"'); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        self.send_error(HTTPStatus.NOT_FOUND)
    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/run": self.send_error(404); return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY: raise RequestError("Request body is empty or too large.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict): raise RequestError("Request must be a JSON object.")
            command, output = build_command(data)
        except (RequestError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)}); return
        if not self.server.job_lock.acquire(blocking=False):
            self._json(409, {"error": "Another generation job is already running."}); return
        try:
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson; charset=utf-8"); self.send_header("Cache-Control", "no-store"); self.end_headers()
            if output.exists(): output.unlink()
            child = subprocess.Popen(command, cwd=APP_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
            self.server.child = child
            assert child.stdout is not None
            for line in progress_records(child.stdout):
                self._record({"type": "progress", "text": line})
            code = child.wait()
            if code != 0:
                self._record({"type": "error", "message": f"Generator exited with status {code}.", "exit_code": code})
            elif not output.is_file():
                self._record({"type": "error", "message": "Generator finished but did not produce the expected PDF."})
            else:
                self.server.outputs.add(output.name)
                self._record({"type": "complete", "message": "Generation complete.", "pdf_url": "/output/" + quote(output.name)})
        except (BrokenPipeError, ConnectionResetError):
            self.server.stop_child()
        except OSError as exc:
            try: self._record({"type": "error", "message": f"Could not start generator: {exc}"})
            except (BrokenPipeError, ConnectionResetError): pass
        finally:
            self.server.stop_child(); self.server.job_lock.release()
    def _record(self, value: Any) -> None:
        self.wfile.write(json.dumps(value).encode() + b"\n"); self.wfile.flush()

def run(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    try: server = PatioServer((host, port))
    except OSError as exc:
        raise SystemExit(f"Cannot start the web UI on {host}:{port}: {exc}. Try --port 0.") from exc
    actual_port = server.server_address[1]; url = f"http://{host}:{actual_port}/"
    print(f"Artistic Patio Generator is running at {url}", flush=True)
    if open_browser: threading.Timer(0.35, webbrowser.open, args=(url,)).start()
    try: server.serve_forever()
    except KeyboardInterrupt: print("\nStopping web UI…", flush=True)
    finally: server.server_close()

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--host", default="127.0.0.1"); parser.add_argument("--port", type=int, default=8765); parser.add_argument("--no-browser", action="store_true"); args = parser.parse_args()
    run(args.host, args.port, not args.no_browser)

if __name__ == "__main__": main()
