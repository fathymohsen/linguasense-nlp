"""Live Python + PyTorch + spaCy Backend Server for LinguaSense Website."""

import json
import os
import sys
from pathlib import Path

import joblib
import requests as http_requests
import uvicorn
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR
from src.language_models import LSTMLanguageModel
from src.language_utils import detect_language
from src.linguistic_analyzer import analyze_linguistics
from src.preprocessing import inspect_preprocessing_steps
from src.similarity_search import SimilaritySearchEngine

# Lazy cache of loaded models
_CACHE: dict = {}


def _get_resources():
    if not _CACHE:
        _CACHE["classifiers"] = {
            "en": joblib.load(ARTIFACTS_DIR / "classifier_en.joblib"),
            "ar": joblib.load(ARTIFACTS_DIR / "classifier_ar.joblib"),
        }
        _CACHE["ngram"] = {
            "en": joblib.load(ARTIFACTS_DIR / "lm_ngram_en.joblib"),
            "ar": joblib.load(ARTIFACTS_DIR / "lm_ngram_ar.joblib"),
        }
        _CACHE["lstm"] = {
            "en": LSTMLanguageModel.load("en"),
            "ar": LSTMLanguageModel.load("ar"),
        }
        _CACHE["search"] = {
            "en": SimilaritySearchEngine.load("en"),
            "ar": SimilaritySearchEngine.load("ar"),
        }
        _CACHE["metrics"] = json.loads((ARTIFACTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
        # Warm up spaCy + NLTK pipelines at startup so first /api/analyze request is instant
        inspect_preprocessing_steps("Warmup sentence.", lang="en")
        analyze_linguistics("Dr. Ahmed works at Cairo University.", lang="en")
    return _CACHE


def _resolve_lang(text: str, lang_mode: str | None) -> str:
    if lang_mode == "en":
        return "en"
    if lang_mode == "ar":
        return "ar"
    return detect_language(text)


async def health(request):
    return JSONResponse({"status": "ok", "engine": "Live Python + PyTorch + spaCy API"})


async def api_classify(request):
    body = await request.json()
    text = str(body.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "Empty text"}, status_code=400)
    lang = _resolve_lang(text, body.get("lang_mode", "auto"))
    model_name = body.get("model_name", "Linear SVM (TF-IDF + Regex)")
    res = _get_resources()
    bundle = res["classifiers"][lang]
    if model_name not in bundle.available_models:
        model_name = bundle.available_models[0]
    pred = bundle.predict(text, model_name=model_name)
    exp = bundle.explain_prediction(text, top_k=8)
    return JSONResponse({
        "language": lang,
        "prediction": pred,
        "explanation": exp,
        "available_models": bundle.available_models,
    })


async def api_predict_next(request):
    body = await request.json()
    prompt = str(body.get("prompt", "")).strip()
    if not prompt:
        return JSONResponse({"error": "Empty prompt"}, status_code=400)
    lang = _resolve_lang(prompt, body.get("lang_mode", "auto"))
    num_words = int(body.get("num_words", 6))
    temperature = float(body.get("temperature", 0.8))
    res = _get_resources()
    ng = res["ngram"][lang]
    ls = res["lstm"][lang]
    return JSONResponse({
        "language": lang,
        "lstm": {
            "predictions": ls.predict_next(prompt, top_k=5, temperature=temperature),
            "completion": ls.autocomplete(prompt, num_words=num_words, temperature=temperature),
        },
        "ngram": {
            "predictions": ng.predict_next(prompt, top_k=5),
            "completion": ng.autocomplete(prompt, num_words=num_words),
        },
    })


async def api_analyze(request):
    body = await request.json()
    text = str(body.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "Empty text"}, status_code=400)
    lang = _resolve_lang(text, body.get("lang_mode", "auto"))
    res = _get_resources()
    steps = inspect_preprocessing_steps(text, lang=lang)
    ling = analyze_linguistics(text, lang=lang)
    hits = res["search"][lang].search(text, top_k=5)
    return JSONResponse({
        "language": lang,
        "preprocessing": steps,
        "linguistics": ling,
        "similar": hits,
    })


async def api_batch(request):
    body = await request.json()
    texts = [str(t).strip() for t in body.get("texts", []) if str(t).strip()]
    lang_mode = body.get("lang_mode", "auto")
    model_name = body.get("model_name", "Linear SVM (TF-IDF + Regex)")
    res = _get_resources()
    rows = []
    for txt in texts:
        lang = _resolve_lang(txt, lang_mode)
        bundle = res["classifiers"][lang]
        m = model_name if model_name in bundle.available_models else bundle.available_models[0]
        pred = bundle.predict(txt, model_name=m)
        rows.append({
            "text": txt,
            "lang": lang.upper(),
            "label": pred["label"],
            "display": pred["display"],
            "confidence": pred["confidence"],
        })
    return JSONResponse({"results": rows})


async def api_metrics(request):
    return JSONResponse(_get_resources()["metrics"])


async def api_groq_proxy(request):
    body = await request.json()
    api_key = str(body.get("api_key") or os.environ.get("GROQ_API_KEY") or "").strip()
    if not api_key:
        return JSONResponse({"error": "No GROQ_API_KEY provided"}, status_code=400)
    payload = {
        "model": body.get("model", "llama-3.3-70b-versatile"),
        "messages": body.get("messages", []),
        "temperature": body.get("temperature", 0.2),
        "max_tokens": body.get("max_tokens", 200),
        "response_format": {"type": "json_object"},
    }
    r = http_requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=20,
    )
    return JSONResponse(r.json(), status_code=r.status_code)


routes = [
    Route("/api/health", health, methods=["GET"]),
    Route("/api/classify", api_classify, methods=["POST"]),
    Route("/api/predict-next", api_predict_next, methods=["POST"]),
    Route("/api/analyze", api_analyze, methods=["POST"]),
    Route("/api/batch", api_batch, methods=["POST"]),
    Route("/api/metrics", api_metrics, methods=["GET"]),
    Route("/api/groq-proxy", api_groq_proxy, methods=["POST"]),
    Mount("/", app=StaticFiles(directory=str(ROOT / "docs"), html=True), name="static"),
]

app = Starlette(routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    _get_resources()
    print("Starting LinguaSense Web Server at http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
