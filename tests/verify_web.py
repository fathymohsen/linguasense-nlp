"""Verify LinguaSense website in BOTH Live Python API mode and Static GitHub Pages mode."""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def check_bundle_and_assets():
    bundle_path = DOCS / "model_bundle.json"
    assert bundle_path.exists(), "Missing docs/model_bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    for lang in ("en", "ar"):
        clf = bundle["classifiers"][lang]
        assert len(clf["classes"]) == 7
        assert len(clf["word_tfidf"]) > 200
        assert len(clf["char_tfidf"]) > 200
        assert len(clf["regex"]["scale"]) == 15
        lm = bundle["language_models"][lang]
        assert len(lm["lstm"]["contexts"]) > 100
        assert len(lm["ngram"]["bigrams"]) > 50
        assert len(bundle["search_corpus"][lang]) == 350
    plots = list((DOCS / "plots").glob("*.png"))
    assert len(plots) == 6, f"Expected 6 plots in docs/plots, found {len(plots)}"
    print(f"[PASS] docs/model_bundle.json ({bundle_path.stat().st_size / 1024:.1f} KB) and 6 plots verified")


def _req(url: str, payload: dict | None = None):
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    else:
        req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, resp.read().decode("utf-8")


def check_live_api_server():
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "server.py")],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        # Wait up to 45s for /api/health (includes spaCy + model warmup)
        ready = False
        for _ in range(90):
            try:
                st, body = _req("http://127.0.0.1:8000/api/health")
                if st == 200 and "ok" in body:
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        assert ready, "server.py failed to start on port 8000"

        st, html = _req("http://127.0.0.1:8000/")
        assert st == 200 and "LinguaSense" in html

        for txt, expected_label in [
            ("WHY DID YOU DELETE MY FILES?!", "shouting"),
            ("هههههه موتني ضحك والله 😂", "humor"),
        ]:
            st, body = _req("http://127.0.0.1:8000/api/classify", {"text": txt, "lang_mode": "auto"})
            assert st == 200
            d = json.loads(body)
            assert d["prediction"]["label"] == expected_label, f"Got {d['prediction']['label']} for {txt}"

        for prompt in ["natural language processing is", "معالجة اللغات الطبيعية هي"]:
            st, body = _req("http://127.0.0.1:8000/api/predict-next", {"prompt": prompt, "num_words": 5})
            assert st == 200
            d = json.loads(body)
            assert len(d["lstm"]["predictions"]) == 5 and len(d["ngram"]["predictions"]) == 5

        st, body = _req("http://127.0.0.1:8000/api/analyze", {"text": "Dr. Ahmed works at Cairo University."})
        assert st == 200 and len(json.loads(body)["similar"]) == 5

        st, body = _req("http://127.0.0.1:8000/api/batch", {"texts": ["Hello world", "كفاية بقى!!"]})
        assert st == 200 and len(json.loads(body)["results"]) == 2

        st, _ = _req("http://127.0.0.1:8000/api/metrics")
        assert st == 200
        print("[PASS] Live Python API server (/, /api/health, /api/classify, /api/predict-next, /api/analyze, /api/batch, /api/metrics)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def check_static_pages_server():
    proc = subprocess.Popen(
        [sys.executable, "-m", "http.server", "8001", "--directory", str(DOCS)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        time.sleep(1.5)
        for path in ["/", "/styles.css", "/app.js", "/model_bundle.json", "/plots/confusion_matrix_en.png"]:
            req = urllib.request.Request(f"http://127.0.0.1:8001{path}")
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200, f"Static {path} returned {resp.status}"
                if path == "/":
                    html = resp.read().decode("utf-8")
                    assert "groq-key-input" in html, "Expected Groq UI in index.html"
        print("[PASS] Static GitHub Pages simulation (HTTP 200 for all assets)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    check_bundle_and_assets()
    check_live_api_server()
    check_static_pages_server()
    print("\nALL WEBSITE VERIFICATION CHECKS PASSED!")
