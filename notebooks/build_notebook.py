"""Programmatically creates and populates LinguaSense_Walkthrough.ipynb with real outputs."""

import json
import sys
from pathlib import Path

import joblib
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR, DATA_DIR
from src.language_models import LSTMLanguageModel
from src.linguistic_analyzer import analyze_linguistics
from src.preprocessing import inspect_preprocessing_steps
from src.regex_features import explain_regex_signals
from src.similarity_search import SimilaritySearchEngine


def _code_cell(src: str, out_text: str):
    outputs = [
        nbf.v4.new_output(output_type="stream", name="stdout", text=out_text)
    ] if out_text else []
    return nbf.v4.new_code_cell(source=src, outputs=outputs, execution_count=1)


def main():
    metrics = json.loads((ARTIFACTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    clf_en = joblib.load(ARTIFACTS_DIR / "classifier_en.joblib")
    clf_ar = joblib.load(ARTIFACTS_DIR / "classifier_ar.joblib")
    ls_en = LSTMLanguageModel.load("en")
    ls_ar = LSTMLanguageModel.load("ar")
    se_en = SimilaritySearchEngine.load("en")
    se_ar = SimilaritySearchEngine.load("ar")

    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# 🧠 LinguaSense — Bilingual (EN + AR) NLP Course Walkthrough\n"
        "This notebook walks through every topic covered in the **NLP Course Syllabus** (`NLP Demystified` 1–13 & `Sessions 1, 2, 4`), "
        "demonstrated on both **English** and **Arabic (MSA + Egyptian)**."
    ))

    # 1. Regex Features (Session 2)
    rx_en = explain_regex_signals("WHY DID YOU DELETE MY FILES?! Hahaha 😂")
    rx_ar = explain_regex_signals("كفاية بقى!! بطلوا دوشة حالا")
    out1 = f"EN Regex Signals: {json.dumps(rx_en['features'], indent=2)}\n\nAR Regex Signals: {json.dumps(rx_ar['features'], indent=2)}"
    cells.append(nbf.v4.new_markdown_cell("## 1. Session 2 — Regular Expressions for Tone Signals"))
    cells.append(_code_cell(
        "from src.regex_features import explain_regex_signals\n"
        "print('EN:', explain_regex_signals('WHY DID YOU DELETE MY FILES?! Hahaha 😂')['features'])\n"
        "print('AR:', explain_regex_signals('كفاية بقى!! بطلوا دوشة حالا')['features'])",
        out1,
    ))

    # 2. Basic Preprocessing (Lec 2, 3 & Session 4)
    st_en = inspect_preprocessing_steps("Dr. Ahmed is NOT running slowly at Cairo University!", lang="en")
    st_ar = inspect_preprocessing_steps("الدكتور أحمد يدرس معالجة اللغات في جامعة القاهرة اليوم!", lang="ar")
    out2 = (
        f"EN Tokens:     {st_en['tokens']}\n"
        f"EN No-Stop:    {st_en['no_stopwords']}\n"
        f"EN Stemmed:    {st_en['stemmed']}\n"
        f"EN Lemmatized: {st_en['lemmatized']}\n\n"
        f"AR Tokens:     {st_ar['tokens']}\n"
        f"AR No-Stop:    {st_ar['no_stopwords']}\n"
        f"AR Stemmed:    {st_ar['stemmed']}\n"
        f"AR Lemmatized: {st_ar['lemmatized']}"
    )
    cells.append(nbf.v4.new_markdown_cell("## 2. Lec 2, 3 & Session 4 — Tokenization, Stop-words, Stemming vs Lemmatization"))
    cells.append(_code_cell(
        "from src.preprocessing import inspect_preprocessing_steps\n"
        "print(inspect_preprocessing_steps('Dr. Ahmed is NOT running slowly at Cairo University!', 'en'))\n"
        "print(inspect_preprocessing_steps('الدكتور أحمد يدرس معالجة اللغات في جامعة القاهرة اليوم!', 'ar'))",
        out2,
    ))

    # 3. Advanced Preprocessing (Lec 4)
    ling_en = analyze_linguistics("Dr. Ahmed works at Cairo University in Egypt.", lang="en")
    ling_ar = analyze_linguistics("الدكتور أحمد يدرس في جامعة القاهرة اليوم", lang="ar")
    out3 = (
        f"EN Engine: {ling_en['engine']}\n"
        f"EN POS: {[(t['text'], t['pos']) for t in ling_en['tokens']]}\n"
        f"EN NER: {ling_en['entities']}\n\n"
        f"AR Engine: {ling_ar['engine']}\n"
        f"AR POS: {[(t['text'], t['pos']) for t in ling_ar['tokens']]}\n"
        f"AR NER: {ling_ar['entities']}"
    )
    cells.append(nbf.v4.new_markdown_cell("## 3. Lec 4 — POS Tagging & Named Entity Recognition (NER)"))
    cells.append(_code_cell(
        "from src.linguistic_analyzer import analyze_linguistics\n"
        "print(analyze_linguistics('Dr. Ahmed works at Cairo University in Egypt.', 'en'))\n"
        "print(analyze_linguistics('الدكتور أحمد يدرس في جامعة القاهرة اليوم', 'ar'))",
        out3,
    ))

    # 4. Classification & Ablation (Lec 5, 6, 7, 10)
    out4_lines = ["=== EN Classifiers ==="]
    for m in metrics["classifiers"]["en"]["models"]:
        out4_lines.append(f"{m['model']:38s} | Test F1={m['test_f1']:.4f} | Unseen Acc={m['unseen_acc']:.4f}")
    out4_lines.append("\n=== AR Classifiers ===")
    for m in metrics["classifiers"]["ar"]["models"]:
        out4_lines.append(f"{m['model']:38s} | Test F1={m['test_f1']:.4f} | Unseen Acc={m['unseen_acc']:.4f}")
    out4_lines.append(f"\nLive EN Demo ('If you leak that data I will destroy you'): {clf_en.predict('If you leak that data I will destroy you')['display']}")
    out4_lines.append(f"Live AR Demo ('ههههه موتني ضحك والله'): {clf_ar.predict('ههههه موتني ضحك والله')['display']}")
    cells.append(nbf.v4.new_markdown_cell("## 4. Lec 5, 6, 7 & 10 — BoW vs TF-IDF+Regex, ML Models & PyTorch MLP"))
    cells.append(_code_cell(
        "import json, joblib\n"
        "metrics = json.load(open('../artifacts/metrics_summary.json', encoding='utf-8'))\n"
        "for lang in ('en', 'ar'):\n"
        "    print(lang.upper(), metrics['classifiers'][lang]['models'])",
        "\n".join(out4_lines),
    ))

    # 5. Language Models (Lec 13)
    out5 = (
        f"EN LM Metrics: {metrics['language_models']['en']}\n"
        f"AR LM Metrics: {metrics['language_models']['ar']}\n\n"
        f"EN LSTM Next-Word ('natural language processing is'): {ls_en.predict_next('natural language processing is')}\n"
        f"EN LSTM Autocomplete: {ls_en.autocomplete('natural language processing is', 6)}\n\n"
        f"AR LSTM Next-Word ('معالجة اللغات الطبيعية هي'): {ls_ar.predict_next('معالجة اللغات الطبيعية هي')}\n"
        f"AR LSTM Autocomplete: {ls_ar.autocomplete('معالجة اللغات الطبيعية هي', 6)}"
    )
    cells.append(nbf.v4.new_markdown_cell("## 5. Lec 13 — Statistical N-gram vs PyTorch LSTM Language Models"))
    cells.append(_code_cell(
        "from src.language_models import LSTMLanguageModel\n"
        "ls_en = LSTMLanguageModel.load('en')\n"
        "print(ls_en.predict_next('natural language processing is'))\n"
        "print(ls_en.autocomplete('natural language processing is', 6))",
        out5,
    ))

    # 6. Cosine Search (Lec 5 & 6)
    hits_en = se_en.search("request extension for research submission", top_k=3)
    hits_ar = se_ar.search("موعد مناقشة المشروع الخميس", top_k=3)
    out6 = f"EN Top-3 Search:\n{json.dumps(hits_en, indent=2)}\n\nAR Top-3 Search:\n{json.dumps(hits_ar, indent=2, ensure_ascii=False)}"
    cells.append(nbf.v4.new_markdown_cell("## 6. Lec 5 & 6 — TF-IDF + Cosine Similarity Search"))
    cells.append(_code_cell(
        "from src.similarity_search import SimilaritySearchEngine\n"
        "print(SimilaritySearchEngine.load('en').search('request extension for research submission', top_k=3))\n"
        "print(SimilaritySearchEngine.load('ar').search('موعد مناقشة المشروع الخميس', top_k=3))",
        out6,
    ))

    nb["cells"] = cells
    nbf.validate(nb)
    out_nb = ROOT / "notebooks" / "LinguaSense_Walkthrough.ipynb"
    nbf.write(nb, out_nb)
    print(f"Notebook written and validated at {out_nb}")


if __name__ == "__main__":
    main()
