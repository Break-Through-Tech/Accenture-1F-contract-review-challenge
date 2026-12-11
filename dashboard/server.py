"""Serve the local contract review dashboard."""

import argparse
from functools import lru_cache, partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from dashboard.documents import MAX_TEXT_BYTES, MAX_UPLOAD_BYTES, extract_upload
from risk.score_contracts import load_gold, norm, run, score_contract
from run_pipeline import load_config, resolve

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "/": ("index.html", "text/html"),
    "/styles.css": ("styles.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
INFERENCE_LOCK = Lock()


def add_review_checks(report, rules):
    protections = {rule["name"]: rule["missing"] for rule in rules["missing_protections"]}
    checks = {}
    for reason in report["reasons"]:
        category = protections.get(reason["name"])
        if category is not None:
            check = checks.setdefault(category, {"category": category, "points": 0, "reasons": []})
            check["points"] += reason["points"]
            check["reasons"].append(reason["name"])
    report["missing_protections"] = list(checks.values())
    return report


@lru_cache(maxsize=1)
def sample_queue():
    rubric = pd.read_csv(ROOT / "evaluation/risk_categories.csv")
    levels = {norm(category): (level, category) for category, level in zip(rubric["category"], rubric["initial_risk"])}
    rules = json.loads((ROOT / "risk/risk_rules.json").read_text(encoding="utf-8"))
    train = load_gold(ROOT / "data/cuad/train_separate_questions.json")
    sources = {}
    test = load_gold(ROOT / "data/cuad/test.json", source_texts=sources)
    scored, _, _ = run(test, train, levels, rules)
    queue = []
    for rank, row in enumerate(scored.sort_values(["score", "contract_title"], ascending=[False, True]).itertuples(), 1):
        title = row.contract_title
        annotation = test[title].get("Document Name", {}).get("evidence", "")
        name = " ".join(annotation.split()) or title
        queue.append({
            "rank": rank,
            "title": name,
            "contract_id": title,
            "score": row.score,
            "risk_bucket": row.risk_bucket,
            "risk_clauses": row.high_risk_clauses + row.medium_risk_clauses,
        })
    return queue, test, sources, levels, rules


def sample_report(rank=None):
    queue, contracts, sources, levels, rules = sample_queue()
    if rank is None:
        entry = next(row for row in queue if row["contract_id"].startswith("FreezeTagInc_20180411"))
        name = "Freeze Tag Sponsorship Agreement"
    elif 1 <= rank <= len(queue):
        entry = queue[rank - 1]
        name = entry["title"]
    else:
        raise ValueError("Unknown contract rank")

    title = entry["contract_id"]
    _, reasons, floor, clauses = score_contract(contracts[title], levels, rules)
    return add_review_checks({
        "contract_title": name,
        "contract_id": title,
        "source": "CUAD annotations",
        "score": entry["score"],
        "risk_bucket": entry["risk_bucket"],
        "rank": entry["rank"],
        "severity_floor_applied": bool(floor),
        "reasons": [{"name": name, "points": points} for name, points in reasons],
        "clauses": clauses,
        "paragraphs": [text for (contract_id, _), text in sources.items() if title == contract_id],
    }, rules)


def analyze(text, title, run_name):
    with INFERENCE_LOCK, TemporaryDirectory(prefix="contract-dashboard-") as directory:
        contract = Path(directory) / "contract.txt"
        output = Path(directory) / "report.json"
        with contract.open("w", encoding="utf-8", newline="") as file:
            file.write(text)
        subprocess.run(
            [sys.executable, str(ROOT / "run_pipeline.py"), "infer",
             "--run-name", run_name, "--contract", str(contract), "--out-json", str(output)],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180,
        )
        report = json.loads(output.read_text(encoding="utf-8"))
    report.pop("contract_path", None)
    report.update(contract_title=title, source=run_name)
    config = load_config(ROOT / "pipeline.yaml")
    rules = json.loads(resolve(config["paths"]["rules"]).read_text(encoding="utf-8"))
    return add_review_checks(report, rules)


class DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, run_name, **kwargs):
        self.run_name = run_name
        super().__init__(*args, **kwargs)

    def respond(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def respond_json(self, result, status=200):
        self.respond(json.dumps(result).encode("utf-8"), "application/json", status)

    def do_GET(self):
        url = urlsplit(self.path)
        route = url.path
        if route in ASSETS:
            name, content_type = ASSETS[route]
            self.respond((Path(__file__).parent / name).read_bytes(), content_type)
        elif route == "/api/example":
            ranks = parse_qs(url.query, keep_blank_values=True).get("rank")
            try:
                report = sample_report(int(ranks[0]) if ranks else None)
            except ValueError:
                self.respond_json({"error": "Contract not found."}, 404)
            else:
                self.respond_json(report)
        elif route == "/api/queue":
            self.respond_json(sample_queue()[0])
        else:
            self.respond_json({"error": "Page not found."}, 404)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/api/analyze":
            self.respond_json({"error": "Page not found."}, 404)
            return
        content_type = self.headers.get_content_type()
        if content_type not in {"application/json", "application/octet-stream"}:
            self.respond_json({"error": "Send pasted text or a PDF, DOCX, or TXT file."}, 415)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0:
                raise ValueError
        except ValueError:
            self.respond_json({"error": "Add a document or paste contract text."}, 400)
            return
        is_upload = content_type == "application/octet-stream"
        limit = MAX_UPLOAD_BYTES if is_upload else MAX_TEXT_BYTES
        if size > limit:
            self.respond_json({"error": f"This request exceeds the {limit // (1024 * 1024)} MB limit."}, 413)
            return

        contents = self.rfile.read(size)
        page_ranges, notes = [], []
        if is_upload:
            filename = parse_qs(url.query).get("filename", [""])[0]
            try:
                title, text, page_ranges, notes = extract_upload(filename, contents)
            except ValueError as error:
                self.respond_json({"error": str(error)}, 400)
                return
        else:
            try:
                payload = json.loads(contents)
                if payload.get("sample") == "freeze-tag":
                    sample = sample_report()
                    title = sample["contract_title"]
                    text = "\n\n".join(sample["paragraphs"])
                    filename = "Freeze Tag demo"
                else:
                    text, title = payload["text"], payload.get("title", "")
                    if not isinstance(text, str) or not text.strip() or "\0" in text or not isinstance(title, str):
                        raise ValueError
                    text.encode("utf-8")
                    filename = "Pasted text"
            except (AttributeError, KeyError, TypeError, ValueError):
                self.respond_json({"error": "Enter a valid plain-text contract."}, 400)
                return

        if not (ROOT / "runs" / self.run_name / "manifest.json").is_file():
            self.respond_json({"error": f"Register {self.run_name} using the README instructions to analyze your own contract."}, 503)
            return
        try:
            report = analyze(text, title.strip()[:200] or "Pasted contract", self.run_name)
        except subprocess.TimeoutExpired:
            self.respond_json({"error": "Analysis timed out. Try a shorter contract."}, 504)
        except (OSError, subprocess.CalledProcessError, ValueError):
            self.respond_json({"error": f"Analysis failed. Verify the checkpoint, labels, and thresholds for {self.run_name}."}, 500)
        else:
            report.update(paragraphs=[text], page_ranges=page_ranges, input_label=filename, extraction_notes=notes)
            self.respond_json(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--run-name", default="sqrt_weighted_run1")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".."}:
        parser.error("--run-name must be a registered run name, not a path")
    handler = partial(DashboardHandler, run_name=args.run_name)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Contract review dashboard at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
