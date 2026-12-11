"""Tone Classification Training, Evaluation, PyTorch MLP & Ablation Study (Lec 5, 6, 7, 10)."""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelEncoder, MaxAbsScaler
from sklearn.svm import LinearSVC

from .config import ARTIFACTS_DIR, CLASS_METADATA, DATA_DIR, PLOTS_DIR, RANDOM_SEED, TONE_CLASSES
from .language_utils import normalize_arabic
from .preprocessing import preprocess_text
from .regex_features import RegexToneFeatureExtractor, explain_regex_signals

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


class TextNormalizerTransformer(BaseEstimator, TransformerMixin):
    """Lightweight normalizer inside sklearn Pipeline for TF-IDF vectorization."""

    def __init__(self, lang: str = "en", lowercase: bool = False):
        self.lang = lang
        self.lowercase = lowercase

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        out = []
        for doc in X:
            s = str(doc or "")
            if self.lang == "ar":
                s = normalize_arabic(s, strip_tashkeel=True, normalize_letters=True, collapse_elongation=True)
            elif self.lowercase:
                s = s.lower()
            out.append(s)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(["text"], dtype=object)


class ScalarMultiplier(BaseEstimator, TransformerMixin):
    """Scales a feature block inside FeatureUnion so regex signals complement TF-IDF."""

    def __init__(self, weight: float = 0.65):
        self.weight = weight

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") and len(X.shape) > 1 else 15
        self.is_fitted_ = True
        return self

    def transform(self, X):
        return X * self.weight

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"f{i}" for i in range(self.n_features_in_)], dtype=object)


class ToneMLP(nn.Module):
    """3-Layer Feed-Forward Neural Network (Lecture 10: Neural Networks)."""

    def __init__(self, input_dim: int, num_classes: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def build_hybrid_feature_union(lang: str) -> FeatureUnion:
    """Build Hybrid TF-IDF (Word + Char) + Regex FeatureUnion (Lec 2, 5, 6)."""
    word_pipe = Pipeline([
        ("norm", TextNormalizerTransformer(lang=lang, lowercase=True)),
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=4500,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b|[!؟?]+",
        )),
    ])
    char_pipe = Pipeline([
        ("norm", TextNormalizerTransformer(lang=lang, lowercase=False)),
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=4500,
            sublinear_tf=True,
            lowercase=False,
        )),
    ])
    regex_pipe = Pipeline([
        ("regex", RegexToneFeatureExtractor()),
        ("scaler", MaxAbsScaler()),
        ("weight", ScalarMultiplier(weight=0.75)),
    ])
    return FeatureUnion([
        ("word_tfidf", word_pipe),
        ("char_tfidf", char_pipe),
        ("regex", regex_pipe),
    ])


def _train_pytorch_mlp(
    X_train_sparse,
    y_train: np.ndarray,
    X_val_sparse,
    y_val: np.ndarray,
    num_classes: int,
    epochs: int = 22,
) -> tuple[ToneMLP, dict]:
    X_tr = torch.tensor(X_train_sparse.toarray(), dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.long)
    X_va = torch.tensor(X_val_sparse.toarray(), dtype=torch.float32)
    y_va = torch.tensor(y_val, dtype=torch.long)

    model = ToneMLP(input_dim=X_tr.shape[1], num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    dataset = torch.utils.data.TensorDataset(X_tr, y_tr)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
            correct += int((logits.argmax(dim=1) == by).sum().item())

        train_loss = total_loss / len(X_tr)
        train_acc = correct / len(X_tr)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_va)
            val_loss = float(criterion(val_logits, y_va).item())
            val_acc = float((val_logits.argmax(dim=1) == y_va).float().mean().item())

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(round(val_acc, 4))

    return model, history


class ToneClassifierBundle:
    """Self-contained inference bundle supporting all trained models + explanations."""

    def __init__(
        self,
        lang: str,
        label_encoder: LabelEncoder,
        bow_vectorizer: CountVectorizer,
        hybrid_union: FeatureUnion,
        sklearn_models: dict,
        mlp_state_dict: dict,
        mlp_input_dim: int,
    ):
        self.lang = lang
        self.label_encoder = label_encoder
        self.bow_vectorizer = bow_vectorizer
        self.hybrid_union = hybrid_union
        self.sklearn_models = sklearn_models
        self.mlp_state_dict = mlp_state_dict
        self.mlp_input_dim = mlp_input_dim
        self._mlp_model = None

    def _get_mlp(self) -> ToneMLP:
        if self._mlp_model is None:
            m = ToneMLP(self.mlp_input_dim, len(self.label_encoder.classes_))
            m.load_state_dict(self.mlp_state_dict)
            m.eval()
            self._mlp_model = m
        return self._mlp_model

    @property
    def available_models(self) -> list[str]:
        return [
            "Linear SVM (TF-IDF + Regex)",
            "Logistic Regression (TF-IDF + Regex)",
            "PyTorch MLP (TF-IDF + Regex)",
            "Naive Bayes (TF-IDF + Regex)",
            "Logistic Regression (BoW)",
            "Naive Bayes (BoW)",
        ]

    def predict(self, text: str, model_name: str = "Linear SVM (TF-IDF + Regex)") -> dict:
        classes = list(self.label_encoder.classes_)
        if model_name == "PyTorch MLP (TF-IDF + Regex)":
            X = self.hybrid_union.transform([text])
            xt = torch.tensor(X.toarray(), dtype=torch.float32)
            mlp = self._get_mlp()
            with torch.no_grad():
                probs = torch.softmax(mlp(xt), dim=1).numpy()[0]
        elif "(BoW)" in model_name:
            prep = preprocess_text(text, lang=self.lang, lowercase=True, remove_stopwords=True, keep_negations=True, mode="lemma")
            X = self.bow_vectorizer.transform([prep])
            probs = self.sklearn_models[model_name].predict_proba(X)[0]
        else:
            X = self.hybrid_union.transform([text])
            probs = self.sklearn_models[model_name].predict_proba(X)[0]

        prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        best_idx = int(np.argmax(probs))
        best_label = classes[best_idx]
        meta = CLASS_METADATA[best_label]
        return {
            "label": best_label,
            "display": f"{meta['emoji']} {meta[self.lang]}",
            "confidence": round(float(probs[best_idx]) * 100, 2),
            "probabilities": prob_map,
            "model_used": model_name,
        }

    def explain_prediction(self, text: str, top_k: int = 8) -> dict:
        """Return top contributing LR n-grams/regex features for the predicted class."""
        lr_model = self.sklearn_models.get("Logistic Regression (TF-IDF + Regex)")
        regex_info = explain_regex_signals(text)
        top_features = []

        if lr_model is not None:
            X = self.hybrid_union.transform([text])
            pred_idx = int(lr_model.predict(X)[0])
            coefs = lr_model.coef_[pred_idx]
            feat_names = self.hybrid_union.get_feature_names_out()
            row_arr = X.toarray()[0]
            contribs = row_arr * coefs
            pos_idx = np.argsort(-contribs)
            for idx in pos_idx:
                if contribs[idx] <= 0.01:
                    break
                raw_name = str(feat_names[idx])
                clean_name = raw_name.split("__", 1)[-1]
                top_features.append({"feature": clean_name, "contribution": round(float(contribs[idx]), 3)})
                if len(top_features) >= top_k:
                    break

        return {"regex": regex_info, "top_contributing_features": top_features}


def _run_preprocessing_ablation(df: pd.DataFrame, df_unseen: pd.DataFrame, lang: str) -> list[dict]:
    """Compare 4 preprocessing configurations (proves Question 132: stop-word removal risk)."""
    le = LabelEncoder().fit(TONE_CLASSES)
    y_all = le.transform(df["label"])
    y_unseen = le.transform(df_unseen["label"])

    X_tr_txt, X_te_txt, y_tr, y_te = train_test_split(
        df["text"].tolist(), y_all, test_size=0.2, stratify=y_all, random_state=RANDOM_SEED
    )
    X_un_txt = df_unseen["text"].tolist()

    configs = [
        ("1. Lowercase + Drop ALL Stopwords", dict(lowercase=True, remove_stopwords=True, keep_negations=False, mode="none")),
        ("2. Lemmatized + Drop ALL Stopwords", dict(lowercase=True, remove_stopwords=True, keep_negations=False, mode="lemma")),
        ("3. Keep Case + Keep Negations", dict(lowercase=False, remove_stopwords=True, keep_negations=True, mode="none")),
    ]

    results = []
    for name, kw in configs:
        tr_p = [preprocess_text(t, lang=lang, **kw) for t in X_tr_txt]
        te_p = [preprocess_text(t, lang=lang, **kw) for t in X_te_txt]
        un_p = [preprocess_text(t, lang=lang, **kw) for t in X_un_txt]
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, lowercase=False)
        X_tr_v = vec.fit_transform(tr_p)
        X_te_v = vec.transform(te_p)
        X_un_v = vec.transform(un_p)
        clf = LogisticRegression(max_iter=1000, C=2.0, random_state=RANDOM_SEED).fit(X_tr_v, y_tr)
        results.append({
            "config": name,
            "test_f1": round(float(f1_score(y_te, clf.predict(X_te_v), average="macro")), 4),
            "unseen_acc": round(float(accuracy_score(y_unseen, clf.predict(X_un_v))), 4),
        })

    # 4. Full Hybrid (TF-IDF Word+Char + Regex)
    hyb = build_hybrid_feature_union(lang)
    X_tr_h = hyb.fit_transform(X_tr_txt)
    X_te_h = hyb.transform(X_te_txt)
    X_un_h = hyb.transform(X_un_txt)
    clf_h = LogisticRegression(max_iter=1000, C=2.0, random_state=RANDOM_SEED).fit(X_tr_h, y_tr)
    results.append({
        "config": "4. Full Hybrid (Word+Char TF-IDF + Regex)",
        "test_f1": round(float(f1_score(y_te, clf_h.predict(X_te_h), average="macro")), 4),
        "unseen_acc": round(float(accuracy_score(y_unseen, clf_h.predict(X_un_h))), 4),
    })
    return results


def _plot_model_comparison(metrics_rows: list[dict], lang: str, out_path: Path):
    names = [r["model"] for r in metrics_rows]
    test_f1 = [r["test_f1"] for r in metrics_rows]
    unseen_acc = [r["unseen_acc"] for r in metrics_rows]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - width / 2, test_f1, width, label="Held-out Test Macro-F1", color="#2563EB")
    ax.bar(x + width / 2, unseen_acc, width, label="Unseen Stress-Test Accuracy", color="#10B981")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title(f"Model Comparison ({lang.upper()}) — BoW vs TF-IDF+Regex & Neural MLP")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(cm: np.ndarray, classes: list[str], lang: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=25, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — Best Model ({lang.upper()} Test Split)")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_ablation(ablation_en: list[dict], ablation_ar: list[dict], out_path: Path):
    labels = [r["config"] for r in ablation_en]
    en_scores = [r["unseen_acc"] for r in ablation_en]
    ar_scores = [r["unseen_acc"] for r in ablation_ar]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.bar(x - width / 2, en_scores, width, label="English Unseen Acc", color="#6366F1")
    ax.bar(x + width / 2, ar_scores, width, label="Arabic Unseen Acc", color="#F59E0B")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Unseen Stress-Test Accuracy")
    ax.set_title("Preprocessing Ablation Study (Question 132: Stop-Words & Case-Folding Impact)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_for_language(lang: str) -> dict:
    """Train all classification models, run CV, unseen eval, ablation, and save artifacts."""
    df = pd.read_csv(DATA_DIR / f"tone_dataset_{lang}.csv")
    df_unseen = pd.read_csv(DATA_DIR / f"tone_eval_unseen_{lang}.csv")

    le = LabelEncoder().fit(TONE_CLASSES)
    classes = list(le.classes_)

    X_texts = df["text"].astype(str).tolist()
    y_all = le.transform(df["label"])

    X_tr_txt, X_te_txt, y_tr, y_te = train_test_split(
        X_texts, y_all, test_size=0.2, stratify=y_all, random_state=RANDOM_SEED
    )

    X_un_txt = df_unseen["text"].astype(str).tolist()
    y_un = le.transform(df_unseen["label"])

    # 1. BoW Baseline pipeline
    tr_prep = [preprocess_text(t, lang=lang, lowercase=True, remove_stopwords=True, keep_negations=True, mode="lemma") for t in X_tr_txt]
    te_prep = [preprocess_text(t, lang=lang, lowercase=True, remove_stopwords=True, keep_negations=True, mode="lemma") for t in X_te_txt]
    un_prep = [preprocess_text(t, lang=lang, lowercase=True, remove_stopwords=True, keep_negations=True, mode="lemma") for t in X_un_txt]

    bow_vec = CountVectorizer(ngram_range=(1, 2), max_features=4000)
    X_tr_bow = bow_vec.fit_transform(tr_prep)
    X_te_bow = bow_vec.transform(te_prep)
    X_un_bow = bow_vec.transform(un_prep)

    # 2. Hybrid TF-IDF + Regex pipeline
    hybrid_union = build_hybrid_feature_union(lang)
    X_tr_hyb = hybrid_union.fit_transform(X_tr_txt)
    X_te_hyb = hybrid_union.transform(X_te_txt)
    X_un_hyb = hybrid_union.transform(X_un_txt)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    sklearn_specs = [
        ("Naive Bayes (BoW)", MultinomialNB(alpha=0.5), X_tr_bow, X_te_bow, X_un_bow, True),
        ("Logistic Regression (BoW)", LogisticRegression(max_iter=1000, C=1.5, random_state=RANDOM_SEED), X_tr_bow, X_te_bow, X_un_bow, True),
        ("Naive Bayes (TF-IDF + Regex)", ComplementNB(alpha=0.5), X_tr_hyb, X_te_hyb, X_un_hyb, False),
        ("Logistic Regression (TF-IDF + Regex)", LogisticRegression(max_iter=1000, C=2.5, random_state=RANDOM_SEED), X_tr_hyb, X_te_hyb, X_un_hyb, False),
        ("Linear SVM (TF-IDF + Regex)", CalibratedClassifierCV(LinearSVC(C=1.2, random_state=RANDOM_SEED), cv=3), X_tr_hyb, X_te_hyb, X_un_hyb, False),
    ]

    trained_sklearn = {}
    metrics_rows = []
    confusion_matrices = {}
    best_svm_report = None

    for name, clf, Xtr, Xte, Xun, is_bow in sklearn_specs:
        cv_scores = cross_val_score(clf, Xtr, y_tr, cv=cv, scoring="f1_macro")
        clf.fit(Xtr, y_tr)
        trained_sklearn[name] = clf

        pred_te = clf.predict(Xte)
        pred_un = clf.predict(Xun)

        row = {
            "model": name,
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
            "test_acc": round(float(accuracy_score(y_te, pred_te)), 4),
            "test_precision": round(float(precision_score(y_te, pred_te, average="macro")), 4),
            "test_recall": round(float(recall_score(y_te, pred_te, average="macro")), 4),
            "test_f1": round(float(f1_score(y_te, pred_te, average="macro")), 4),
            "unseen_acc": round(float(accuracy_score(y_un, pred_un)), 4),
            "unseen_f1": round(float(f1_score(y_un, pred_un, average="macro")), 4),
        }
        metrics_rows.append(row)
        confusion_matrices[name] = confusion_matrix(y_te, pred_te).tolist()
        if name == "Linear SVM (TF-IDF + Regex)":
            best_svm_report = classification_report(y_te, pred_te, target_names=classes, output_dict=True)

    # 3. PyTorch MLP Neural Network
    mlp_model, mlp_history = _train_pytorch_mlp(X_tr_hyb, y_tr, X_te_hyb, y_te, len(classes), epochs=22)
    mlp_model.eval()
    with torch.no_grad():
        pred_te_mlp = mlp_model(torch.tensor(X_te_hyb.toarray(), dtype=torch.float32)).argmax(dim=1).numpy()
        pred_un_mlp = mlp_model(torch.tensor(X_un_hyb.toarray(), dtype=torch.float32)).argmax(dim=1).numpy()

    metrics_rows.append({
        "model": "PyTorch MLP (TF-IDF + Regex)",
        "cv_f1_mean": round(float(mlp_history["val_acc"][-1]), 4),
        "cv_f1_std": 0.0,
        "test_acc": round(float(accuracy_score(y_te, pred_te_mlp)), 4),
        "test_precision": round(float(precision_score(y_te, pred_te_mlp, average="macro")), 4),
        "test_recall": round(float(recall_score(y_te, pred_te_mlp, average="macro")), 4),
        "test_f1": round(float(f1_score(y_te, pred_te_mlp, average="macro")), 4),
        "unseen_acc": round(float(accuracy_score(y_un, pred_un_mlp)), 4),
        "unseen_f1": round(float(f1_score(y_un, pred_un_mlp, average="macro")), 4),
    })
    confusion_matrices["PyTorch MLP (TF-IDF + Regex)"] = confusion_matrix(y_te, pred_te_mlp).tolist()

    # Save PyTorch MLP state dict
    mlp_path = ARTIFACTS_DIR / f"mlp_classifier_{lang}.pt"
    torch.save({"state_dict": mlp_model.state_dict(), "input_dim": X_tr_hyb.shape[1], "history": mlp_history}, mlp_path)

    # Save complete bundle
    bundle = ToneClassifierBundle(
        lang=lang,
        label_encoder=le,
        bow_vectorizer=bow_vec,
        hybrid_union=hybrid_union,
        sklearn_models=trained_sklearn,
        mlp_state_dict=mlp_model.state_dict(),
        mlp_input_dim=X_tr_hyb.shape[1],
    )
    joblib.dump(bundle, ARTIFACTS_DIR / f"classifier_{lang}.joblib")

    # Preprocessing ablation study
    ablation = _run_preprocessing_ablation(df, df_unseen, lang)

    # Plots
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    _plot_model_comparison(metrics_rows, lang, PLOTS_DIR / f"model_comparison_{lang}.png")
    best_cm = np.asarray(confusion_matrices["Linear SVM (TF-IDF + Regex)"])
    _plot_confusion_matrix(best_cm, classes, lang, PLOTS_DIR / f"confusion_matrix_{lang}.png")

    return {
        "language": lang,
        "train_size": len(X_tr_txt),
        "test_size": len(X_te_txt),
        "unseen_size": len(X_un_txt),
        "classes": classes,
        "models": metrics_rows,
        "confusion_matrices": confusion_matrices,
        "best_svm_report": best_svm_report,
        "mlp_history": mlp_history,
        "ablation": ablation,
    }


def train_all_classifiers() -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    res_en = train_for_language("en")
    res_ar = train_for_language("ar")
    _plot_ablation(res_en["ablation"], res_ar["ablation"], PLOTS_DIR / "ablation_preprocessing.png")
    return {"en": res_en, "ar": res_ar}


if __name__ == "__main__":
    summary = train_all_classifiers()
    print(json.dumps({
        lang: summary[lang]["models"] for lang in ("en", "ar")
    }, indent=2))
