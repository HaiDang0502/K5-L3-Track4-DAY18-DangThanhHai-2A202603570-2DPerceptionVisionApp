"""Web "Bé học đếm": mở webcam trong trình duyệt, server chạy model và trả số ngón.

Chỉ dùng thư viện chuẩn của Python cho phần web.

    python src/web.py            # mở http://localhost:8000
    python src/web.py --port 8080
"""
import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from predictor import HandCounter

PAGE = Path(__file__).resolve().parent / "web" / "index.html"
MAX_BODY = 5_000_000


class Handler(BaseHTTPRequestHandler):
    counter = None
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        else:
            self.send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/predict":
            return self.send(404, b"not found", "text/plain")
        n = int(self.headers.get("Content-Length", 0))
        if not 0 < n <= MAX_BODY:
            return self.send(413, b"bad size", "text/plain")
        img = cv2.imdecode(np.frombuffer(self.rfile.read(n), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return self.send(400, b"not an image", "text/plain")
        with self.lock:  # model không an toàn khi gọi song song
            out = self.counter(img)
        out["w"], out["h"] = img.shape[1], img.shape[0]
        self.send(200, json.dumps(out).encode(), "application/json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    Handler.counter = HandCounter()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://localhost:{args.port}"
    print(f"Đang chạy {url}  (Ctrl+C để dừng). Phương pháp đếm: {Handler.counter.method}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
