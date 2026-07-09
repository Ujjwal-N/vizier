"""Minimal local web server for inspecting position datasets and eval runs.

Serves the Alpine.js frontend in `static/` plus a small JSON API:
  - GET /                     -> static/index.html
  - GET /static/<file>        -> a static asset
  - GET /api/sources          -> {runs, datasets, prompt_template}
  - GET /api/run?name=<ts>    -> {rows} from data/runs/<ts>/results.jsonl
  - GET /api/dataset?name=<n> -> {rows} from a registered position dataset

The frontend (board rendering, navigation, run/dataset modes) lives entirely in
`static/`; this module only discovers sources and streams their rows.

Usage: uv run viewer.py [--limit N] [--port P]
"""

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import config
import prompt
import registry
from prepare import PositionRow

_STATIC_DIR = (config.PROJECT_ROOT / "static").resolve()
_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}


def _list_runs() -> list[str]:
    """Run directories (newest first) that hold a non-empty results.jsonl."""
    if not config.DATA_ROOT.exists():
        return []
    return [
        d.name
        for d in sorted(config.DATA_ROOT.iterdir(), reverse=True)
        if (d / "results.jsonl").is_file() and (d / "results.jsonl").stat().st_size > 0
    ]


def _list_datasets() -> list[str]:
    if not config.REGISTRY_FILE.exists():
        return []
    return [r["name"] for r in json.loads(config.REGISTRY_FILE.read_text())]


def _model_alias(summary: dict) -> str:
    """The model alias for a run; reverse-maps older runs that stored a full id."""
    model = summary.get("model")
    if model in config.MODELS:
        return model
    for alias, spec in config.MODELS.items():
        if spec["model_id"] == model:
            return alias
    return str(model) if model else "?"


def _run_options() -> list[dict[str, str]]:
    """Cascade entries for completed runs: dataset + model + labeled metrics.

    Incomplete runs (no summary.json) are skipped — they carry no dataset/model to
    place them under in the dataset -> model -> run cascade.
    """
    options: list[dict[str, str]] = []
    for name in _list_runs():
        summary = config.DATA_ROOT / name / "summary.json"
        if not summary.is_file():
            continue
        s = json.loads(summary.read_text())
        options.append(
            {
                "value": name,
                "dataset": str(s.get("dataset", "?")),
                "model": _model_alias(s),
                "label": (
                    f"{name} · {s.get('all_candidates_legal_pct', '?')}% all-legal · "
                    f"{s.get('n_positions', '?')} pos"
                ),
            }
        )
    return options


def _dataset_options() -> list[dict[str, str]]:
    """Dropdown entries for datasets, labeled with position count."""
    if not config.REGISTRY_FILE.exists():
        return []
    options: list[dict[str, str]] = []
    for rec in json.loads(config.REGISTRY_FILE.read_text()):
        n = rec.get("stats", {}).get("n_positions", "?")
        n_str = f"{n:,}" if isinstance(n, int) else str(n)
        options.append({"value": rec["name"], "label": f"{rec['name']} · {n_str} pos"})
    return options


def _run_rows(name: str) -> list[dict[str, object]]:
    path = config.DATA_ROOT / name / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _run_summary(name: str) -> dict[str, object]:
    path = config.DATA_ROOT / name / "summary.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _dataset_rows(name: str, limit: int | None) -> list[PositionRow]:
    return list(registry.iter_dataset(name, limit))


def _make_handler(limit: int | None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: object) -> None:
            self._send(200, json.dumps(obj).encode(), "application/json")

        def _static(self, filename: str) -> None:
            path = (_STATIC_DIR / filename).resolve()
            if _STATIC_DIR not in path.parents or not path.is_file():
                self._send(404, b"not found", "text/plain")
                return
            ctype = _CONTENT_TYPES.get(path.suffix, "application/octet-stream")
            self._send(200, path.read_bytes(), ctype)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            name = parse_qs(parsed.query).get("name", [""])[0]
            if parsed.path == "/":
                self._static("index.html")
            elif parsed.path.startswith("/static/"):
                self._static(parsed.path[len("/static/") :])
            elif parsed.path == "/api/sources":
                self._json(
                    {
                        "runs": _run_options(),
                        "datasets": _dataset_options(),
                        "prompt_template": prompt.template(),
                    }
                )
            elif parsed.path == "/api/run":
                if name not in _list_runs():
                    self._send(404, b"unknown run", "text/plain")
                else:
                    self._json(
                        {
                            "kind": "run",
                            "name": name,
                            "rows": _run_rows(name),
                            "summary": _run_summary(name),
                        }
                    )
            elif parsed.path == "/api/dataset":
                if name not in _list_datasets():
                    self._send(404, b"unknown dataset", "text/plain")
                else:
                    self._json(
                        {"kind": "dataset", "name": name, "rows": _dataset_rows(name, limit)}
                    )
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, format: str, *args: object) -> None:
            pass  # silence per-request logging

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--limit", type=int, default=None, help="max dataset rows to load")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), _make_handler(args.limit))
    url = f"http://127.0.0.1:{args.port}/"
    print(
        f"Serving viewer at {url} "
        f"({len(_list_runs())} run(s), {len(_list_datasets())} dataset(s)) — Ctrl-C to stop"
    )
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
