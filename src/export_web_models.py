"""Export trained classifiers, distilled LMs, search corpus, and plots to docs/ for GitHub Pages."""

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR, CLASS_METADATA, DATA_DIR, PLOTS_DIR, RANDOM_SEED, SYLLABUS_MAPPING, TONE_CLASSES
from src.language_models import BOS_TOKEN, EOS_TOKEN, LSTMLanguageModel, PAD_TOKEN, UNK_TOKEN, tokenize_lm_text

DOCS_DIR = ROOT / "docs"
DOCS_PLOTS_DIR = DOCS_DIR / "plots"

CURATED_PROMPTS = {
    "en": [
        "natural language processing is",
        "natural language processing",
        "thank you very much for",
        "i want to go to",
        "the weather today is",
        "recurrent neural networks are",
        "machine learning algorithms",
        "deep learning models",
        "please let me know",
        "good morning everyone",
        "we need to submit",
        "cosine similarity measures",
        "bag of words",
        "regular expressions are",
        "cross validation helps",
        "she walked to the",
        "he went to the",
        "the university library",
        "artificial intelligence",
        "language model predicts",
    ],
    "ar": [
        "معالجة اللغات الطبيعية هي",
        "معالجة اللغات الطبيعية",
        "أنا ذاهب إلى الجامعة",
        "السلام عليكم ورحمة",
        "ازيك يا صاحبي عامل",
        "تستخدم الشبكات العصبية في",
        "الشبكات العصبية المتكررة",
        "تساعد خوارزميات تعلم الآلة",
        "السيد الأستاذ الدكتور",
        "تتشرف إدارة الكلية",
        "نرجو من حضراتكم",
        "الطقس اليوم جميل",
        "ذهبت إلى المكتبة",
        "يجب علينا تسليم",
        "تقطيع النصوص هو",
        "حقيبة الكلمات تمثل",
        "تمييز الكيانات المسماة",
        "تشابه جيب التمام",
        "مقياس الحيرة يقيس",
        "يستخدم الطلاب الحاسوب",
    ],
}


def _export_classifier(lang: str) -> dict:
    bundle = joblib.load(ARTIFACTS_DIR / f"classifier_{lang}.joblib")
    lr = bundle.sklearn_models["Logistic Regression (TF-IDF + Regex)"]
    classes = list(bundle.label_encoder.classes_)

    union = bundle.hybrid_union
    word_pipe = union.named_transformers["word_tfidf"]
    char_pipe = union.named_transformers["char_tfidf"]
    regex_pipe = union.named_transformers["regex"]

    word_vec = word_pipe.named_steps["tfidf"]
    char_vec = char_pipe.named_steps["tfidf"]
    regex_scaler = regex_pipe.named_steps["scaler"]
    regex_weight = float(regex_pipe.named_steps["weight"].weight)

    coef = lr.coef_  # shape: (n_classes, n_total_features)
    intercept = [round(float(x), 4) for x in lr.intercept_]

    n_word = len(word_vec.vocabulary_)
    n_char = len(char_vec.vocabulary_)

    word_coef = coef[:, :n_word]
    char_coef = coef[:, n_word:n_word + n_char]
    regex_coef = coef[:, n_word + n_char:]

    # Select top 2000 highest L2-norm features for word & char to keep JSON fast & compact
    def _extract_top_tfidf(vec, coef_slice, top_k=2000):
        norms = np.linalg.norm(coef_slice, axis=0)
        idx_to_term = {idx: term for term, idx in vec.vocabulary_.items()}
        top_indices = np.argsort(-norms)[:min(top_k, len(norms))]
        items = {}
        for idx in top_indices:
            if norms[idx] <= 1e-4:
                continue
            term = idx_to_term[int(idx)]
            items[term] = {
                "idf": round(float(vec.idf_[idx]), 4),
                "w": [round(float(w), 4) for w in coef_slice[:, idx]],
            }
        return items

    return {
        "classes": classes,
        "intercept": intercept,
        "word_tfidf": _extract_top_tfidf(word_vec, word_coef, top_k=2000),
        "char_tfidf": _extract_top_tfidf(char_vec, char_coef, top_k=2000),
        "regex": {
            "scale": [round(float(s), 4) for s in regex_scaler.scale_],
            "weight": regex_weight,
            "coef": [[round(float(v), 4) for v in row] for row in regex_coef.T],  # 14 x 6
        },
    }


def _export_language_models(lang: str) -> dict:
    ng = joblib.load(ARTIFACTS_DIR / f"lm_ngram_{lang}.joblib")
    ls = LSTMLanguageModel.load(lang)

    # Top unigrams
    top_unigrams = [
        {"w": w, "p": round(float(c) / max(ng.total_tokens, 1) * 100, 2)}
        for w, c in ng.unigrams.most_common(12)
        if w not in (EOS_TOKEN, UNK_TOKEN, PAD_TOKEN, BOS_TOKEN)
    ]

    # Top 400 frequent bigram & trigram contexts for N-gram
    ng_trigrams = {}
    top_tri_keys = sorted(ng.trigram_totals.items(), key=lambda x: x[1], reverse=True)[:400]
    for (w0, w1), _ in top_tri_keys:
        if w0 in (PAD_TOKEN, UNK_TOKEN) or w1 in (PAD_TOKEN, UNK_TOKEN):
            continue
        key = f"{w0} {w1}".replace(f"{BOS_TOKEN} ", "").strip()
        if not key:
            continue
        cands = [
            (w, ng.prob(w0, w1, w))
            for w in ng.trigrams[(w0, w1)]
            if w not in (EOS_TOKEN, UNK_TOKEN, PAD_TOKEN, BOS_TOKEN)
        ]
        cands.sort(key=lambda x: x[1], reverse=True)
        if cands:
            tot = sum(p for _, p in cands[:6]) or 1.0
            ng_trigrams[key] = [{"w": w, "p": round(p / tot * 100, 2)} for w, p in cands[:6]]

    ng_bigrams = {}
    for w1, _ in ng.bigram_totals.most_common(400):
        if w1 in (EOS_TOKEN, UNK_TOKEN, PAD_TOKEN, BOS_TOKEN):
            continue
        cands = [
            (w, ng.bigrams[w1][w])
            for w in ng.bigrams[w1]
            if w not in (EOS_TOKEN, UNK_TOKEN, PAD_TOKEN, BOS_TOKEN)
        ]
        cands.sort(key=lambda x: x[1], reverse=True)
        if cands:
            tot = sum(p for _, p in cands[:6]) or 1.0
            ng_bigrams[w1] = [{"w": w, "p": round(p / tot * 100, 2)} for w, p in cands[:6]]

    # Distill PyTorch LSTM on curated prompts + sliding contexts from corpus
    lines = (DATA_DIR / f"lm_corpus_{lang}.txt").read_text(encoding="utf-8").splitlines()
    ctx2_counts = Counter()
    ctx1_counts = Counter()
    for ln in lines:
        toks = tokenize_lm_text(ln, lang)
        for i in range(len(toks)):
            ctx1_counts[toks[i]] += 1
            if i >= 1:
                ctx2_counts[(toks[i - 1], toks[i])] += 1

    lstm_table = {}
    # 1. Curated multi-word prompts & prefixes
    prompts_to_eval = set()
    for p in CURATED_PROMPTS[lang]:
        toks = tokenize_lm_text(p, lang)
        for k in range(1, len(toks) + 1):
            prompts_to_eval.add(" ".join(toks[:k]))

    # 2. Top 250 bigram contexts & top 200 unigram contexts
    for (w0, w1), _ in ctx2_counts.most_common(250):
        prompts_to_eval.add(f"{w0} {w1}")
    for w0, _ in ctx1_counts.most_common(200):
        prompts_to_eval.add(w0)

    for ctx_str in sorted(prompts_to_eval):
        preds = ls.predict_next(ctx_str, top_k=6, temperature=1.0)
        lstm_table[ctx_str] = [{"w": x["word"], "p": x["prob"]} for x in preds]
        # Also ensure N-gram has curated prompt entries
        if ctx_str not in ng_trigrams and len(ctx_str.split()) >= 2:
            ng_preds = ng.predict_next(ctx_str, top_k=6)
            ng_trigrams[ctx_str] = [{"w": x["word"], "p": x["prob"]} for x in ng_preds]

    return {
        "ngram": {"trigrams": ng_trigrams, "bigrams": ng_bigrams, "unigrams": top_unigrams},
        "lstm": {"contexts": lstm_table, "fallback": top_unigrams[:6]},
    }


def _export_search_corpus(lang: str, per_class: int = 50) -> list[dict]:
    df = pd.read_csv(DATA_DIR / f"tone_dataset_{lang}.csv")
    rows = []
    for cls in TONE_CLASSES:
        sub = df[df["label"] == cls].sample(n=min(per_class, len(df[df["label"] == cls])), random_state=RANDOM_SEED)
        for _, r in sub.iterrows():
            rows.append({"text": str(r["text"]), "label": str(r["label"])})
    return rows


def main():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Copy matplotlib plots
    for png in PLOTS_DIR.glob("*.png"):
        shutil.copy2(png, DOCS_PLOTS_DIR / png.name)

    metrics = json.loads((ARTIFACTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))

    bundle = {
        "class_metadata": CLASS_METADATA,
        "tone_classes": TONE_CLASSES,
        "syllabus_mapping": SYLLABUS_MAPPING,
        "metrics": metrics,
        "classifiers": {
            "en": _export_classifier("en"),
            "ar": _export_classifier("ar"),
        },
        "language_models": {
            "en": _export_language_models("en"),
            "ar": _export_language_models("ar"),
        },
        "search_corpus": {
            "en": _export_search_corpus("en", per_class=50),
            "ar": _export_search_corpus("ar", per_class=50),
        },
    }

    out_file = DOCS_DIR / "model_bundle.json"
    out_file.write_text(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"Exported web model bundle to {out_file} ({size_mb:.2f} MB)")
    print(f"Copied {len(list(DOCS_PLOTS_DIR.glob('*.png')))} plots to {DOCS_PLOTS_DIR}")


if __name__ == "__main__":
    main()
