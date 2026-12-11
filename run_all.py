"""End-to-End Orchestrator for LinguaSense NLP Project."""

import json
import time

from src.config import ARTIFACTS_DIR
from src.data_builder import build_all_datasets
from src.language_models import train_all_language_models
from src.similarity_search import build_all_search_indices
from src.train_classifiers import train_all_classifiers


def main():
    t0 = time.time()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("[1/4] Building Bilingual Tone Datasets & LM Corpora...")
    data_info = build_all_datasets(target_per_class=380)
    print("      Done:", data_info)

    print("=" * 60)
    print("[2/4] Training Classifiers (BoW, TF-IDF+Regex, SVM, PyTorch MLP) & Ablation...")
    clf_summary = train_all_classifiers()
    for lang in ("en", "ar"):
        print(f"  --- {lang.upper()} Classifier Results ---")
        for m in clf_summary[lang]["models"]:
            print(f"    {m['model']:38s} | Test F1: {m['test_f1']:.4f} | Unseen Acc: {m['unseen_acc']:.4f}")

    print("=" * 60)
    print("[3/4] Training Language Models (N-gram vs PyTorch LSTM)...")
    lm_summary = train_all_language_models()
    for lang in ("en", "ar"):
        ng = lm_summary[lang]["ngram"]
        ls = lm_summary[lang]["lstm"]
        print(f"  --- {lang.upper()} LM (vocab={lm_summary[lang]['vocab_size']}) ---")
        print(f"    N-gram: PPL={ng['perplexity']:.2f} | Top-1={ng['top1_acc']:.4f} | Top-5={ng['top5_acc']:.4f}")
        print(f"    LSTM:   PPL={ls['perplexity']:.2f} | Top-1={ls['top1_acc']:.4f} | Top-5={ls['top5_acc']:.4f}")

    print("=" * 60)
    print("[4/4] Building TF-IDF Cosine Similarity Search Indices...")
    search_summary = build_all_search_indices()
    print("      Done:", search_summary)

    elapsed = round(time.time() - t0, 2)
    full_summary = {
        "elapsed_seconds": elapsed,
        "datasets": data_info,
        "classifiers": clf_summary,
        "language_models": lm_summary,
        "similarity_search": search_summary,
    }
    summary_path = ARTIFACTS_DIR / "metrics_summary.json"
    summary_path.write_text(json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 60)
    print(f"ALL DONE in {elapsed}s! Metrics saved to {summary_path}")


if __name__ == "__main__":
    main()
