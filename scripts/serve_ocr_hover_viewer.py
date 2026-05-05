#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import mimetypes
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse


APP_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OCR Hover Viewer</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f7f7f4;
      --panel: #ffffff;
      --text: #1e2428;
      --muted: #6c737a;
      --line: #dde1e3;
      --accent: #f5c84b;
      --accent-strong: #d99100;
      --active: #fff3bf;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .app {
      min-height: 100vh;
      display: grid;
      grid-template-columns: minmax(320px, 420px) minmax(0, 1fr);
    }
    aside {
      border-right: 1px solid var(--line);
      background: var(--panel);
      padding: 18px;
      overflow: auto;
    }
    main {
      padding: 18px;
      overflow: auto;
    }
    h1 {
      margin: 0 0 4px;
      font-size: 18px;
      line-height: 1.2;
      font-weight: 700;
    }
    .sub {
      margin: 0 0 16px;
      color: var(--muted);
      font-size: 13px;
      overflow-wrap: anywhere;
    }
    .field-list {
      display: grid;
      gap: 8px;
    }
    .field {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      padding: 10px;
      cursor: default;
    }
    .field.active {
      border-color: var(--accent-strong);
      background: var(--active);
    }
    .name {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0;
    }
    .value {
      margin-top: 6px;
      font-size: 15px;
      line-height: 1.35;
      overflow-wrap: anywhere;
    }
    .meta {
      margin-top: 6px;
      font-size: 12px;
      color: var(--muted);
      overflow-wrap: anywhere;
    }
    .stage {
      position: relative;
      display: inline-block;
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
      max-width: 100%;
    }
    #invoice {
      display: block;
      max-width: min(100%, 980px);
      height: auto;
    }
    #overlay {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: auto;
    }
    polygon {
      fill: rgba(245, 200, 75, 0.14);
      stroke: rgba(217, 145, 0, 0.72);
      stroke-width: 2;
      vector-effect: non-scaling-stroke;
      cursor: pointer;
      opacity: 0.45;
    }
    polygon.active {
      fill: rgba(245, 200, 75, 0.45);
      stroke: rgba(217, 145, 0, 1);
      stroke-width: 3;
      opacity: 1;
    }
    .empty {
      color: var(--muted);
      font-style: italic;
    }
    @media (max-width: 860px) {
      .app { grid-template-columns: 1fr; }
      aside { border-right: 0; border-bottom: 1px solid var(--line); }
    }
  </style>
</head>
<body>
  <div class="app">
    <aside>
      <h1 id="title">OCR Hover Viewer</h1>
      <p id="subtitle" class="sub"></p>
      <div id="fields" class="field-list"></div>
    </aside>
    <main>
      <div class="stage">
        <img id="invoice" alt="Invoice" />
        <svg id="overlay"></svg>
      </div>
    </main>
  </div>
  <script>
    const state = { data: null, active: null };
    const params = new URLSearchParams(window.location.search);
    const mapping = params.get("mapping") || "outputs/vlm_ocr_mapping/json/mcocr_val_145114anqqj_best.json";

    const $ = (id) => document.getElementById(id);

    function valueText(field) {
      if (!field || field.value === null || field.value === undefined || field.value === "") return "null";
      return String(field.value);
    }

    function setActive(name) {
      state.active = name;
      document.querySelectorAll(".field").forEach((el) => {
        el.classList.toggle("active", el.dataset.field === name);
      });
      document.querySelectorAll("polygon").forEach((el) => {
        el.classList.toggle("active", el.dataset.field === name);
      });
    }

    function renderFields(fields) {
      const root = $("fields");
      root.innerHTML = "";
      for (const [name, field] of Object.entries(fields)) {
        const item = document.createElement("div");
        item.className = "field";
        item.dataset.field = name;
        item.innerHTML = `
          <div class="name"><span>${name}</span><span>${field.confidence || "low"}</span></div>
          <div class="value ${valueText(field) === "null" ? "empty" : ""}">${valueText(field)}</div>
          <div class="meta">lines: ${(field.source_line_ids || []).join(", ") || "none"} · ${field.mapping_status || ""}</div>
        `;
        item.addEventListener("mouseenter", () => setActive(name));
        item.addEventListener("mouseleave", () => setActive(null));
        root.appendChild(item);
      }
    }

    function polygonPoints(poly) {
      return poly.map(([x, y]) => `${x},${y}`).join(" ");
    }

    function renderOverlay(fields, image) {
      const svg = $("overlay");
      svg.setAttribute("viewBox", `0 0 ${image.naturalWidth} ${image.naturalHeight}`);
      svg.innerHTML = "";
      for (const [name, field] of Object.entries(fields)) {
        for (const bbox of field.source_bboxes || []) {
          const polygon = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
          polygon.setAttribute("points", polygonPoints(bbox));
          polygon.dataset.field = name;
          polygon.addEventListener("mouseenter", () => setActive(name));
          polygon.addEventListener("mouseleave", () => setActive(null));
          svg.appendChild(polygon);
        }
      }
    }

    async function main() {
      const res = await fetch(`/api/doc?mapping=${encodeURIComponent(mapping)}`);
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      state.data = data;
      $("title").textContent = data.document_id || "OCR Hover Viewer";
      $("subtitle").textContent = data.image_path;
      const fields = data.final_extraction?.fields || {};
      renderFields(fields);
      const image = $("invoice");
      image.src = `/file?path=${encodeURIComponent(data.image_path)}`;
      image.onload = () => renderOverlay(fields, image);
    }

    main().catch((err) => {
      $("fields").innerHTML = `<div class="field"><div class="value">${err.message}</div></div>`;
    });
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a local OCR bbox hover viewer.")
    parser.add_argument(
        "--mapping-json",
        type=Path,
        default=Path("outputs/vlm_ocr_mapping/json/mcocr_val_145114anqqj_best.json"),
        help="Default mapping JSON to open.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


class ViewerHandler(BaseHTTPRequestHandler):
    root = Path.cwd().resolve()
    default_mapping = Path()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            path = quote(str(self.default_mapping))
            self.send_bytes(APP_HTML.replace("outputs/vlm_ocr_mapping/json/mcocr_val_145114anqqj_best.json", path).encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/doc":
            query = parse_qs(parsed.query)
            mapping_path = Path(unquote(query.get("mapping", [str(self.default_mapping)])[0]))
            payload = json.loads(self.safe_path(mapping_path).read_text(encoding="utf-8"))
            self.send_json(payload)
            return
        if parsed.path == "/file":
            query = parse_qs(parsed.query)
            file_path = Path(unquote(query.get("path", [""])[0]))
            resolved = self.safe_path(file_path)
            content_type = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
            self.send_bytes(resolved.read_bytes(), content_type)
            return
        self.send_error(404)

    def safe_path(self, path: Path) -> Path:
        resolved = (self.root / path).resolve() if not path.is_absolute() else path.resolve()
        if self.root not in resolved.parents and resolved != self.root:
            raise PermissionError(f"Path outside workspace: {path}")
        if not resolved.exists():
            raise FileNotFoundError(path)
        return resolved

    def send_json(self, value: object) -> None:
        self.send_bytes(json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def send_bytes(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    args = parse_args()
    ViewerHandler.default_mapping = args.mapping_json
    server, port = create_server(args.host, args.port, ViewerHandler)
    url = f"http://{args.host}:{port}/"
    print(f"[OK] OCR hover viewer: {url}")
    print(f"[OK] default mapping: {args.mapping_json}")
    server.serve_forever()


def create_server(
    host: str,
    port: int,
    handler_cls: type[BaseHTTPRequestHandler],
    max_port_tries: int = 20,
) -> tuple[ThreadingHTTPServer, int]:
    for candidate_port in range(port, port + max_port_tries):
        try:
            return ThreadingHTTPServer((host, candidate_port), handler_cls), candidate_port
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            print(f"[WARN] {host}:{candidate_port} is busy, trying next port...")
    raise OSError(
        errno.EADDRINUSE,
        f"No free port found from {port} to {port + max_port_tries - 1}",
    )


if __name__ == "__main__":
    main()
