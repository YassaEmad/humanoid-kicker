"""Local manual labeler for the held-out test images (no predictions or old labels loaded).

Run with the project venv:
    .venv\\Scripts\\python.exe tools\\test_labeler\\label_server.py
Then open http://127.0.0.1:8765/ (the script opens it automatically).

Manual labels are written to data/test_manual/:
  labels/<stem>.txt  YOLO format: 0 cx cy w h (normalized)
  state.json         per-image boxes + done flag
"""
import argparse
import csv
import datetime
import json
import mimetypes
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

TOOL_DIR = Path(__file__).resolve().parent
ROOT = TOOL_DIR.parents[1]
TEST_LIST = ROOT / "reports" / "test_files.txt"
IMG_DIR = ROOT / "data" / "images_all"
MANIFEST = ROOT / "reports" / "split_manifest.csv"
DEFAULT_OUT = ROOT / "data" / "test_manual"

static_files = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LabelStore:
    def __init__(self, out_dir: Path, test_files, dims):
        self.out_dir = out_dir
        self.labels_dir = out_dir / "labels"
        self.state_path = out_dir / "state.json"
        self.test_files = list(test_files)
        self.test_set = set(test_files)
        self.dims = dims
        self.lock = threading.Lock()
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            with open(self.state_path, encoding="utf-8") as fh:
                self.state = json.load(fh)
            if not isinstance(self.state.get("images"), dict):
                self.state = {"images": {}}
        else:
            self.state = {"images": {}}

    def images_payload(self):
        out = []
        for name in self.test_files:
            w, h = self.dims.get(name, (None, None))
            out.append({"name": name, "stem": Path(name).stem, "width": w, "height": h})
        return out

    def state_payload(self):
        with self.lock:
            saved = {}
            for name in self.test_files:
                rec = self.state["images"].get(name)
                if rec:
                    saved[name] = {"boxes": rec.get("boxes", []), "done": bool(rec.get("done", False))}
        return saved

    def set_label(self, name, boxes, done):
        if name not in self.test_set:
            raise ValueError("not a test image")
        cleaned = []
        for b in boxes:
            if not isinstance(b, dict):
                raise ValueError("bad box")
            try:
                cx, cy, w, h = (float(b[k]) for k in ("cx", "cy", "w", "h"))
            except Exception as exc:
                raise ValueError("bad box numbers") from exc
            for v in (cx, cy, w, h):
                if v != v or v in (float("inf"), float("-inf")):
                    raise ValueError("non-finite box value")
            x1 = max(0.0, min(1.0, cx - w / 2.0))
            y1 = max(0.0, min(1.0, cy - h / 2.0))
            x2 = max(0.0, min(1.0, cx + w / 2.0))
            y2 = max(0.0, min(1.0, cy + h / 2.0))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1e-6 or bh <= 1e-6:
                continue
            cleaned.append({
                "cx": round((x1 + x2) / 2.0, 6),
                "cy": round((y1 + y2) / 2.0, 6),
                "w": round(bw, 6),
                "h": round(bh, 6),
            })
            if len(cleaned) > 500:
                raise ValueError("too many boxes")
        rec = {"boxes": cleaned, "done": bool(done), "updated": utc_now()}
        with self.lock:
            self.state["images"][name] = rec
            txt_lines = [f"0 {b['cx']:.6f} {b['cy']:.6f} {b['w']:.6f} {b['h']:.6f}" for b in cleaned]
            txt = "\n".join(txt_lines) + ("\n" if txt_lines else "")
            target = self.labels_dir / (Path(name).stem + ".txt")
            tmp_txt = target.with_suffix(".txt.tmp")
            tmp_txt.write_text(txt, encoding="utf-8")
            tmp_txt.replace(target)
            tmp_state = self.state_path.with_suffix(".json.tmp")
            tmp_state.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
            tmp_state.replace(self.state_path)
            done_count = sum(1 for n in self.test_files if self.state["images"].get(n, {}).get("done"))
        return {"ok": True, "boxes": cleaned, "done": bool(done), "done_count": done_count, "total": len(self.test_files)}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--no-browser", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    test_files = [ln.strip() for ln in TEST_LIST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(test_files) != 162:
        raise SystemExit(f"expected 162 test files, found {len(test_files)}")
    missing = [f for f in test_files if not (IMG_DIR / f).is_file()]
    if missing:
        raise SystemExit(f"missing test images in {IMG_DIR}: {missing[:5]}")
    dims = {}
    if MANIFEST.exists():
        with open(MANIFEST, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("filename") in set(test_files):
                    try:
                        dims[row["filename"]] = (int(row["width"]), int(row["height"]))
                    except Exception:
                        pass
    store = LabelStore(Path(args.out_dir), test_files, dims)
    static_dir = TOOL_DIR

    class Handler(BaseHTTPRequestHandler):
        server_version = "TestLabeler/1.0"

        def log_message(self, fmt, *a):
            sys.stdout.write("%s %s\n" % (self.log_date_time_string(), fmt % a))
            sys.stdout.flush()

        def _send(self, code, body=b"", ctype="application/json; charset=utf-8", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra:
                for k, v in extra.items():
                    self.send_header(k, v)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode("utf-8"))

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in static_files:
                fname, ctype = static_files[u.path]
                body = (static_dir / fname).read_bytes()
                self._send(200, body, ctype)
                return
            if u.path == "/api/images":
                self._json({
                    "images": store.images_payload(),
                    "state": store.state_payload(),
                    "total": len(test_files),
                    "output_dir": str(store.out_dir),
                })
                return
            if u.path == "/api/image":
                q = parse_qs(u.query)
                name = (q.get("name") or [""])[0]
                if name not in store.test_set:
                    self._json({"error": "unknown image"}, 404)
                    return
                path = IMG_DIR / name
                if not path.is_file():
                    self._json({"error": "missing image"}, 404)
                    return
                ctype = mimetypes.guess_type(str(path))[0] or "image/jpeg"
                data = path.read_bytes()
                self._send(200, data, ctype, extra={"Cache-Control": "private, max-age=3600"})
                return
            if u.path == "/api/health":
                self._json({"ok": True, "total": len(test_files), "output_dir": str(store.out_dir)})
                return
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            u = urlparse(self.path)
            if u.path != "/api/label":
                self._json({"error": "not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 2_000_000:
                    raise ValueError("bad content length")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                name = payload.get("name")
                boxes = payload.get("boxes", [])
                done = bool(payload.get("done", False))
                res = store.set_label(name, boxes, done)
                self._json(res)
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 400)

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Test labeler running at {url}", flush=True)
    print(f"Test images: {len(test_files)} | labels/state output: {store.out_dir}", flush=True)
    print("No model predictions or old labels are loaded by this tool. Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(0.5), webbrowser.open(url)), daemon=True).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
