"""TF-IDF & Cosine Similarity Document Search Engine (Lectures 5 & 6)."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import ARTIFACTS_DIR, CLASS_METADATA, DATA_DIR
from .language_utils import normalize_arabic


class SimilaritySearchEngine:
    """Indexes labeled sentences with TF-IDF and retrieves top-k similar matches via cosine similarity."""

    def __init__(self, lang: str = "en"):
        self.lang = lang
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=8000,
            lowercase=(lang == "en"),
        )
        self.texts: list[str] = []
        self.labels: list[str] = []
        self.matrix = None

    def _prepare(self, text: str) -> str:
        if self.lang == "ar":
            return normalize_arabic(text, strip_tashkeel=True, normalize_letters=True, collapse_elongation=True)
        return (text or "").lower()

    def fit(self, texts: list[str], labels: list[str]) -> "SimilaritySearchEngine":
        self.texts = list(texts)
        self.labels = list(labels)
        prepared = [self._prepare(t) for t in self.texts]
        self.matrix = self.vectorizer.fit_transform(prepared)
        return self

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if self.matrix is None or not query or not query.strip():
            return []
        q_vec = self.vectorizer.transform([self._prepare(query)])
        sims = cosine_similarity(q_vec, self.matrix).ravel()
        top_idx = np.argsort(-sims)[:top_k]

        q_terms = set(self.vectorizer.build_analyzer()(self._prepare(query)))
        analyzer = self.vectorizer.build_analyzer()

        results = []
        for idx in top_idx:
            score = float(sims[idx])
            doc_text = self.texts[idx]
            label = self.labels[idx]
            doc_terms = set(analyzer(self._prepare(doc_text)))
            overlap = sorted(q_terms & doc_terms)
            meta = CLASS_METADATA.get(label, {})
            results.append({
                "text": doc_text,
                "label": label,
                "label_display": f"{meta.get('emoji', '')} {meta.get(self.lang, label)}",
                "similarity": round(score * 100, 2),
                "matched_terms": overlap[:6],
            })
        return results

    def save(self, path: Path | None = None) -> Path:
        out_path = path or (ARTIFACTS_DIR / f"search_index_{self.lang}.joblib")
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, lang: str) -> "SimilaritySearchEngine":
        return joblib.load(ARTIFACTS_DIR / f"search_index_{lang}.joblib")


def build_all_search_indices() -> dict:
    summary = {}
    for lang in ("en", "ar"):
        df = pd.read_csv(DATA_DIR / f"tone_dataset_{lang}.csv")
        engine = SimilaritySearchEngine(lang=lang).fit(df["text"].tolist(), df["label"].tolist())
        out_path = engine.save()
        summary[lang] = {"indexed_docs": len(df), "vocab_size": len(engine.vectorizer.vocabulary_), "path": str(out_path)}
    return summary


if __name__ == "__main__":
    print(build_all_search_indices())
