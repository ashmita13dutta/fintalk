"""A thin local HTTP API over the core, and the server for the built web page (web/dist).

    python run_web.py                       http://127.0.0.1:8765, ledger fintalk.db
    python run_web.py --db :memory:         throwaway ledger, for a demonstration

    GET  /api/state        totals and recent entries, every figure computed by the ledger
    POST /api/message      {"text": "..."}  -> the session's reply, plus the new state
    POST /api/transcribe   an audio recording -> {"text": "..."}; nothing is recorded in the ledger

It is a single-user tool for this computer only: it listens on 127.0.0.1, refuses other Host and Origin values (so another
web page cannot drive it) and has no accounts. The ledger and the conversation live on one worker thread.
"""
import argparse
import concurrent.futures
import datetime as dt
import json
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import dates
from .ledger import Ledger
from .session import Session, inr
from .speech import Recogniser

DIST = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "web", "dist"))
MAX_JSON, MAX_AUDIO, MAX_TEXT = 10_000, 10_000_000, 500
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml", ".ico": "image/x-icon", ".png": "image/png"}


class App:
    """The session and its ledger, used from one thread only (SQLite connections are tied to their thread)."""

    def __init__(self, db_path="fintalk.db", clock=dt.datetime.now):
        self.clock = clock
        self._worker = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.session = self._run(lambda: Session(Ledger(db_path), clock=clock))

    def _run(self, fn):
        return self._worker.submit(fn).result()

    def close(self):
        self._run(self.session.ledger.close)
        self._worker.shutdown()

    def message(self, text):
        def work():
            reply = self.session.handle(text)
            return {"reply": reply.text, "action": reply.action, "state": self._state()}
        return self._run(work)

    def state(self):
        return self._run(self._state)

    def _entry(self, t, today):
        return {"id": t.id, "type": t.type, "amount": inr(t.amount_paise), "category": t.category, "merchant": t.merchant,
                "when": dates.describe(t.date, t.date_precision, today)}

    def _state(self):
        ledger, today = self.session.ledger, self.clock().date()
        month = {"start": today.replace(day=1), "end": dates.month_end(today)}
        spent_today, _ = ledger.total(type="expense", start=today, end=today)
        spent, _ = ledger.total(type="expense", **month)
        received, _ = ledger.total(type="income", **month)
        rows = ledger.by_category(type="expense", **month)
        top = max((r[1] for r in rows), default=0)
        return {"spentToday": inr(spent_today), "spentMonth": inr(spent), "receivedMonth": inr(received),
                "month": today.strftime("%B %Y"),
                "categories": [{"name": name or "uncategorised", "amount": inr(paise), "share": paise / top} for name, paise, _ in rows],
                "entries": [self._entry(t, today) for t in ledger.find(limit=20)]}


def make_handler(app, recogniser, dist=DIST):
    class Handler(BaseHTTPRequestHandler):
        server_version = "FinTalk"

        def log_message(self, fmt, *args):
            pass                                                # requests are not logged: they contain what the user spent

        def _local(self):
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

        def _send(self, status, body, content_type="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status, message):
            self._send(status, {"error": message})

        def _body(self, limit):
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return None
            return self.rfile.read(length) if 0 < length <= limit else None

        def do_GET(self):
            if not self._local():
                return self._error(HTTPStatus.FORBIDDEN, "local requests only")
            path = self.path.split("?", 1)[0]
            if path == "/api/state":
                return self._send(HTTPStatus.OK, dict(app.state(), speech=recogniser is not None and recogniser.available()))
            name = "index.html" if path == "/" else path.lstrip("/")
            full = os.path.realpath(os.path.join(dist, name))
            if not full.startswith(os.path.realpath(dist) + os.sep) or not os.path.isfile(full):
                if path == "/":
                    return self._send(HTTPStatus.OK, b"The page is not built yet: run `npm install` and `npm run build` in web/.",
                                      "text/plain; charset=utf-8")
                return self._error(HTTPStatus.NOT_FOUND, "not found")
            with open(full, "rb") as f:
                return self._send(HTTPStatus.OK, f.read(), TYPES.get(os.path.splitext(full)[1], "application/octet-stream"))

        def do_POST(self):
            if not self._local():
                return self._error(HTTPStatus.FORBIDDEN, "local requests only")
            kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if self.path == "/api/message":
                if kind != "application/json":
                    return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send JSON")
                try:
                    text = json.loads(self._body(MAX_JSON).decode("utf-8"))["text"].strip()
                except (AttributeError, KeyError, TypeError, ValueError):
                    return self._error(HTTPStatus.BAD_REQUEST, 'send {"text": "..."}')
                if not text or len(text) > MAX_TEXT:
                    return self._error(HTTPStatus.BAD_REQUEST, f"text must be 1 to {MAX_TEXT} characters")
                return self._send(HTTPStatus.OK, app.message(text))
            if self.path == "/api/transcribe":
                if not kind.startswith("audio/"):
                    return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send audio")
                if recogniser is None or not recogniser.available():
                    return self._error(HTTPStatus.SERVICE_UNAVAILABLE, "speech recognition is not installed")
                audio = self._body(MAX_AUDIO)
                if audio is None:
                    return self._error(HTTPStatus.BAD_REQUEST, "empty or too long a recording")
                try:
                    return self._send(HTTPStatus.OK, {"text": recogniser.transcribe(audio)})
                except Exception as e:                          # a missing model or unreadable audio: say so, keep serving
                    print(f"transcription failed: {type(e).__name__}: {e}", file=sys.stderr)
                    return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "I could not transcribe that recording")
            return self._error(HTTPStatus.NOT_FOUND, "not found")

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fintalk-web", description="FinTalk web page, served on this computer only.")
    ap.add_argument("--db", default="fintalk.db", help="SQLite ledger file (use :memory: for a throwaway ledger)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default="base", help="cached Whisper model for the microphone (tiny, base, small)")
    ap.add_argument("--no-speech", action="store_true", help="typed input only")
    args = ap.parse_args(argv)
    app = App(args.db)
    recogniser = None if args.no_speech else Recogniser(args.model)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app, recogniser))
    print(f"FinTalk is running at http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()
    return 0
