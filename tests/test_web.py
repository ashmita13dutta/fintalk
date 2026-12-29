import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from fintalk.web import App, make_handler


class FakeRecogniser:
    def available(self):
        return True

    def transcribe(self, audio):
        return "I spent 90 on tea"


@pytest.fixture
def server(clock, tmp_path):
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "index.html").write_text("<p>page</p>", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    app = App(":memory:", clock=clock)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app, FakeRecogniser(), dist=str(tmp_path / "dist")))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()
    app.close()


def call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    response = conn.getresponse()
    raw = response.read()
    conn.close()
    is_json = response.headers.get("Content-Type", "").startswith("application/json")
    return response.status, json.loads(raw) if is_json else raw


def say(port, text, headers=None):
    return call(port, "POST", "/api/message", json.dumps({"text": text}), {"Content-Type": "application/json", **(headers or {})})


def test_message_records_and_state_comes_from_the_ledger(server):
    status, body = say(server, "I spent 200 rupees on groceries")
    assert status == 200 and body["action"] == "created"
    assert body["state"]["spentToday"] == "₹200"
    assert body["state"]["entries"][0]["category"] == "groceries"
    status, state = call(server, "GET", "/api/state")
    assert status == 200 and state["spentMonth"] == "₹200" and state["speech"] is True


def test_delete_still_needs_a_yes(server):
    say(server, "I spent 200 rupees on groceries")
    assert say(server, "delete the last transaction")[1]["action"] == "confirm_delete"
    assert say(server, "yes")[1]["action"] == "deleted"


def test_transcribe_returns_text_and_records_nothing(server):
    status, body = call(server, "POST", "/api/transcribe", b"audio", {"Content-Type": "audio/webm"})
    assert status == 200 and body["text"] == "I spent 90 on tea"
    assert call(server, "GET", "/api/state")[1]["entries"] == []


def test_other_sites_are_refused(server):
    assert say(server, "I spent 5 on tea", {"Origin": "http://example.com"})[0] == 403
    assert call(server, "GET", "/api/state", headers={"Host": "example.com"})[0] == 403
    assert call(server, "POST", "/api/message", '{"text": "I spent 5 on tea"}', {"Content-Type": "text/plain"})[0] == 415
    assert call(server, "GET", "/api/state")[1]["entries"] == []


def test_bad_input_is_refused(server):
    assert call(server, "POST", "/api/message", "{", {"Content-Type": "application/json"})[0] == 400
    assert say(server, "   ")[0] == 400
    assert say(server, "x" * 501)[0] == 400


def test_serves_the_page_but_nothing_outside_it(server):
    assert call(server, "GET", "/")[1] == b"<p>page</p>"
    assert call(server, "GET", "/../secret.txt")[0] == 404
