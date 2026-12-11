"""End-to-End Verification Suite for LinguaSense NLP Project."""

import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR, DATA_DIR, PLOTS_DIR, TONE_CLASSES
from src.language_models import LSTMLanguageModel
from src.language_utils import detect_language
from src.linguistic_analyzer import analyze_linguistics
from src.preprocessing import inspect_preprocessing_steps
from src.similarity_search import SimilaritySearchEngine


def main():
    print("Running LinguaSense Verification Suite...")

    # 1. Language auto-detection
    assert detect_language("Hello my friend, how are you?") == "en"
    assert detect_language("السلام عليكم ازيك يا صاحبي") == "ar"
    print("[PASS] Language auto-detection")

    # 2. Artifacts & Plots existence
    expected_files = [
        DATA_DIR / "tone_dataset_en.csv",
        DATA_DIR / "tone_dataset_ar.csv",
        DATA_DIR / "tone_eval_unseen_en.csv",
        DATA_DIR / "tone_eval_unseen_ar.csv",
        DATA_DIR / "lm_corpus_en.txt",
        DATA_DIR / "lm_corpus_ar.txt",
        ARTIFACTS_DIR / "classifier_en.joblib",
        ARTIFACTS_DIR / "classifier_ar.joblib",
        ARTIFACTS_DIR / "mlp_classifier_en.pt",
        ARTIFACTS_DIR / "mlp_classifier_ar.pt",
        ARTIFACTS_DIR / "lm_ngram_en.joblib",
        ARTIFACTS_DIR / "lm_ngram_ar.joblib",
        ARTIFACTS_DIR / "lm_lstm_en.pt",
        ARTIFACTS_DIR / "lm_lstm_ar.pt",
        ARTIFACTS_DIR / "search_index_en.joblib",
        ARTIFACTS_DIR / "search_index_ar.joblib",
        ARTIFACTS_DIR / "metrics_summary.json",
        PLOTS_DIR / "model_comparison_en.png",
        PLOTS_DIR / "model_comparison_ar.png",
        PLOTS_DIR / "confusion_matrix_en.png",
        PLOTS_DIR / "confusion_matrix_ar.png",
        PLOTS_DIR / "ablation_preprocessing.png",
        PLOTS_DIR / "lm_perplexity_comparison.png",
    ]
    for f in expected_files:
        assert f.exists(), f"Missing expected artifact: {f}"
    print(f"[PASS] All {len(expected_files)} required datasets, models, and plots exist")

    # 3. Metrics thresholds
    metrics = json.loads((ARTIFACTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    for lang in ("en", "ar"):
        models = {m["model"]: m for m in metrics["classifiers"][lang]["models"]}
        best_f1 = max(m["test_f1"] for m in models.values())
        best_unseen = max(m["unseen_acc"] for m in models.values())
        print(f"  {lang.upper()} -> Best Test F1: {best_f1:.4f}, Best Unseen Acc: {best_unseen:.4f}")
        assert best_f1 >= 0.85, f"{lang} Test Macro-F1 below 0.85: {best_f1}"
        assert best_unseen >= 0.80, f"{lang} Unseen Accuracy below 0.80: {best_unseen}"

        # Check all 4 core architectures produce valid probabilities
        bundle = joblib.load(ARTIFACTS_DIR / f"classifier_{lang}.joblib")
        sample = "WHAT IS WRONG WITH YOU?!" if lang == "en" else "كفاية بقى بطلوا دوشة!!"
        sad_sample = "I feel so sad and lonely today 😢" if lang == "en" else "أنا حزين ومخنوق أوي النهاردة 😢"
        for mname in [
            "Linear SVM (TF-IDF + Regex)",
            "Logistic Regression (TF-IDF + Regex)",
            "Naive Bayes (TF-IDF + Regex)",
            "PyTorch MLP (TF-IDF + Regex)",
        ]:
            res = bundle.predict(sample, model_name=mname)
            assert res["label"] in TONE_CLASSES
            s_probs = sum(res["probabilities"].values())
            assert abs(s_probs - 1.0) < 0.02, f"Prob sum mismatch for {mname}: {s_probs}"
            assert res["label"] == "shouting", f"Expected shouting for {sample} ({mname}), got {res['label']}"
            res_sad = bundle.predict(sad_sample, model_name=mname)
            assert res_sad["label"] == "sad", f"Expected sad for {sad_sample} ({mname}), got {res_sad['label']}"
        exp = bundle.explain_prediction(sample)
        assert "regex" in exp and "top_contributing_features" in exp
    print("[PASS] Classifier metrics & multi-model inference")

    # 4. Language Models (N-gram & LSTM)
    prompts = {
        "en": [
            "natural language processing is",
            "thank you very much for",
            "i want to go to",
            "the weather today is",
            "recurrent neural networks are",
        ],
        "ar": [
            "معالجة اللغات الطبيعية هي",
            "أنا ذاهب إلى الجامعة",
            "السلام عليكم ورحمة",
            "تستخدم الشبكات العصبية في",
            "ازيك يا صاحبي عامل",
        ],
    }
    for lang in ("en", "ar"):
        ng = joblib.load(ARTIFACTS_DIR / f"lm_ngram_{lang}.joblib")
        ls = LSTMLanguageModel.load(lang)
        lm_m = metrics["language_models"][lang]
        assert 1.0 < lm_m["lstm"]["perplexity"] < 1e5
        assert 1.0 < lm_m["ngram"]["perplexity"] < 1e5
        for p in prompts[lang]:
            ng_preds = ng.predict_next(p, top_k=5)
            ls_preds = ls.predict_next(p, top_k=5)
            assert len(ng_preds) == 5 and all(not x["word"].startswith("<") for x in ng_preds)
            assert len(ls_preds) == 5 and all(not x["word"].startswith("<") for x in ls_preds)
            comp = ls.autocomplete(p, num_words=5)
            assert len(comp.split()) >= len(p.split()) + 1
    print("[PASS] N-gram & PyTorch LSTM language models (EN & AR)")

    # 5. Preprocessing & Linguistic Analyzer & Search
    steps_en = inspect_preprocessing_steps("Dr. Ahmed is NOT running fast in Cairo!", lang="en")
    steps_ar = inspect_preprocessing_steps("الدكتور أحمد يدرس معالجة اللغات في القاهرة اليوم", lang="ar")
    assert len(steps_en["tokens"]) >= 5 and len(steps_ar["tokens"]) >= 5

    ling_en = analyze_linguistics("Dr. Ahmed works at Cairo University in Egypt.", lang="en")
    ling_ar = analyze_linguistics("الدكتور أحمد يدرس في جامعة القاهرة اليوم", lang="ar")
    assert len(ling_en["tokens"]) >= 5 and len(ling_ar["tokens"]) >= 5
    assert len(ling_ar["entities"]) >= 1

    for lang, q in [("en", "request extension for research submission"), ("ar", "موعد مناقشة المشروع الخميس")]:
        eng = SimilaritySearchEngine.load(lang)
        hits = eng.search(q, top_k=5)
        assert len(hits) == 5
        assert hits[0]["similarity"] >= hits[-1]["similarity"]
    print("[PASS] Preprocessing, POS/NER Linguistic Analyzer & Cosine Search")
    print("\nALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
