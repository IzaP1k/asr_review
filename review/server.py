import io
import json
import re
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import soundfile as sf

import config
from core.audio_io import load_part, sample_rate
from review import annotations
from review.page import render_page


def available_clips():
    """Return the names of the clips that have a review page (chat.json)."""
    return sorted(path.parent.name for path in config.review_out.glob("*/chat.json"))


def load_chat(name):
    """Return the chat data of a clip."""
    return json.loads((config.review_out / name / "chat.json").read_text())


def page_data(name):
    """Return the chat data of a clip with the proposals of removing repeated words (if they were made)."""
    path = config.review_out / name / "proposals.json"
    proposals = json.loads(path.read_text()) if path.exists() else []
    return {**load_chat(name), "proposals": proposals}


def known_users():
    """Return the names of the people who saved annotations."""
    if not config.annotations_out.exists():
        return []
    return sorted(path.name for path in config.annotations_out.iterdir() if path.is_dir())


def index_page():
    """Return the start page: login and the list of clips."""
    text = config.index_template.read_text()
    text = text.replace("__CLIPS__", json.dumps(available_clips()))
    return text.replace("__USERS__", json.dumps(known_users(), ensure_ascii=False))


@lru_cache(maxsize=8)
def clip_wav(name):
    """Return the audio of a clip as WAV bytes, read from the original file (nothing is saved)."""
    clip = load_chat(name)["clip"]
    # the path saved in chat.json belongs to the computer that made it, so take the one from the config
    source = re.sub(r"_(full|p\d+|\d+_\d+)$", "", name)
    signal = load_part(config.sources[source]["wav"], clip["start"], clip["sec"])
    buffer = io.BytesIO()
    sf.write(buffer, signal, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def byte_range(header, size):
    """Return the (first, last) bytes asked for in a Range header, or None for the whole file."""
    found = re.match(r"bytes=(\d*)-(\d*)", header or "")
    if not found:
        return None
    first = int(found.group(1) or 0)
    last = int(found.group(2) or size - 1)
    return first, min(last, size - 1)


class Handler(BaseHTTPRequestHandler):
    """Requests of the review pages: start page, clip page, clip audio and the annotations API."""

    def send_body(self, body, kind, status=200, headers=None):
        """Send a response with a body."""
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data, status=200):
        """Send data as JSON."""
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_body(body, "application/json; charset=utf-8", status)

    def send_html(self, text):
        """Send an HTML page."""
        self.send_body(text.encode(), "text/html; charset=utf-8")

    def send_audio(self, name):
        """Send the audio of a clip; a Range request gets only the asked part (needed to jump in the player)."""
        data = clip_wav(name)
        asked = byte_range(self.headers.get("Range"), len(data))
        if asked is None:
            self.send_body(data, "audio/wav", headers={"Accept-Ranges": "bytes"})
            return
        first, last = asked
        headers = {"Accept-Ranges": "bytes", "Content-Range": f"bytes {first}-{last}/{len(data)}"}
        self.send_body(data[first : last + 1], "audio/wav", 206, headers)

    def query(self):
        """Return the clip and the user of an API request (None when the clip is unknown or the user empty)."""
        values = parse_qs(urlparse(self.path).query)
        clip = values.get("clip", [""])[0]
        user = annotations.clean_user(values.get("user", [""])[0])
        if clip not in available_clips():
            return None, None
        return clip, user or None

    def do_GET(self):
        """Answer GET requests."""
        path = urlparse(self.path).path
        parts = path.strip("/").split("/")
        if path == "/":
            self.send_html(index_page())
            return
        has_clip = len(parts) == 2 and parts[1] in available_clips()
        if has_clip and parts[0] == "clip":
            self.send_html(render_page(page_data(parts[1])))
            return
        if has_clip and parts[0] == "audio":
            self.send_audio(parts[1])
            return
        if path == "/api/state":
            self.get_state()
            return
        self.send_json({"error": "not found"}, 404)

    def get_state(self):
        """Send the annotations of a person for a clip."""
        clip, user = self.query()
        if not clip or not user:
            self.send_json({"error": "clip or user missing"}, 400)
            return
        self.send_json(annotations.load_state(user, clip))

    def do_POST(self):
        """Save the annotations of a person for a clip (the whole state is sent every time)."""
        clip, user = self.query()
        is_state = urlparse(self.path).path == "/api/state"
        if not is_state or not clip or not user:
            self.send_json({"error": "clip or user missing"}, 400)
            return
        length = int(self.headers.get("Content-Length", 0))
        state = json.loads(self.rfile.read(length))
        path = annotations.save_state(user, clip, state)
        self.send_json({"saved": json.loads(path.read_text())["saved"]})

    def log_message(self, format, *args):
        """Print only failed requests."""
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(format, *args)


def serve():
    """Start the review server (stop with Ctrl+C)."""
    server = ThreadingHTTPServer((config.server_host, config.server_port), Handler)
    print(f"Strona: http://localhost:{config.server_port}/  (Ctrl+C kończy)")
    server.serve_forever()


if __name__ == "__main__":
    serve()
