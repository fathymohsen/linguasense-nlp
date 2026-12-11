"""Statistical N-gram & PyTorch LSTM Neural Language Models (Lecture 13)."""

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from .config import ARTIFACTS_DIR, DATA_DIR, PLOTS_DIR, RANDOM_SEED
from .language_utils import normalize_arabic

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]


def tokenize_lm_text(text: str, lang: str) -> list[str]:
    if lang == "ar":
        norm = normalize_arabic(text, strip_tashkeel=True, normalize_letters=False, collapse_elongation=True)
        return re.findall(r"[\u0600-\u06FF]+|[0-9]+", norm)
    return re.findall(r"[A-Za-z0-9']+", (text or "").lower())


def build_vocab(tokenized_sents: list[list[str]], min_freq: int = 2, max_vocab: int = 3500) -> dict[str, int]:
    counts = Counter(tok for s in tokenized_sents for tok in s)
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for word, freq in counts.most_common():
        if freq < min_freq:
            continue
        if word not in vocab:
            vocab[word] = len(vocab)
        if len(vocab) >= max_vocab:
            break
    return vocab


class NGramLanguageModel:
    """Interpolated Trigram + Bigram + Unigram Language Model (Statistical Baseline)."""

    def __init__(self, lang: str, lambdas: tuple[float, float, float] = (0.6, 0.3, 0.1)):
        self.lang = lang
        self.l3, self.l2, self.l1 = lambdas
        self.unigrams = Counter()
        self.bigrams = defaultdict(Counter)
        self.trigrams = defaultdict(Counter)
        self.bigram_totals = Counter()
        self.trigram_totals = defaultdict(int)
        self.total_tokens = 0
        self.vocab: list[str] = []

    def fit(self, tokenized_sents: list[list[str]], vocab_set: set[str]) -> "NGramLanguageModel":
        self.vocab = sorted(w for w in vocab_set if w not in (PAD_TOKEN, BOS_TOKEN, UNK_TOKEN))
        for sent in tokenized_sents:
            seq = [BOS_TOKEN, BOS_TOKEN] + [w if w in vocab_set else UNK_TOKEN for w in sent] + [EOS_TOKEN]
            for i in range(2, len(seq)):
                w0, w1, w2 = seq[i - 2], seq[i - 1], seq[i]
                self.unigrams[w2] += 1
                self.bigrams[w1][w2] += 1
                self.bigram_totals[w1] += 1
                self.trigrams[(w0, w1)][w2] += 1
                self.trigram_totals[(w0, w1)] += 1
                self.total_tokens += 1
        return self

    def prob(self, w0: str, w1: str, w2: str) -> float:
        v_size = max(len(self.vocab), 1)
        p1 = (self.unigrams[w2] + 0.5) / (self.total_tokens + 0.5 * v_size)
        p2 = (self.bigrams[w1][w2] / self.bigram_totals[w1]) if self.bigram_totals[w1] > 0 else p1
        p3 = (self.trigrams[(w0, w1)][w2] / self.trigram_totals[(w0, w1)]) if self.trigram_totals[(w0, w1)] > 0 else p2
        return max(self.l3 * p3 + self.l2 * p2 + self.l1 * p1, 1e-12)

    def _next_distribution(self, context_tokens: list[str]) -> list[tuple[str, float]]:
        seq = [BOS_TOKEN, BOS_TOKEN] + context_tokens
        w0, w1 = seq[-2], seq[-1]
        scored = []
        for cand in self.vocab:
            if cand in (EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, BOS_TOKEN):
                continue
            scored.append((cand, self.prob(w0, w1, cand)))
        total = sum(p for _, p in scored) or 1.0
        scored = [(w, p / total) for w, p in scored]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def predict_next(self, prompt: str, top_k: int = 5) -> list[dict]:
        toks = tokenize_lm_text(prompt, self.lang)
        dist = self._next_distribution(toks)[:top_k]
        return [{"word": w, "prob": round(float(p) * 100, 2)} for w, p in dist]

    def autocomplete(self, prompt: str, num_words: int = 6) -> str:
        toks = tokenize_lm_text(prompt, self.lang)
        generated = list(toks)
        for _ in range(num_words):
            dist = self._next_distribution(generated)
            chosen = None
            for w, _ in dist[:5]:
                if not generated or w != generated[-1]:
                    chosen = w
                    break
            if chosen is None:
                break
            generated.append(chosen)
        return " ".join(generated)

    def evaluate(self, test_sents: list[list[str]], vocab_set: set[str]) -> dict:
        log_prob_sum = 0.0
        n_tokens = 0
        top1_hits = 0
        top5_hits = 0
        valid_preds = 0

        for sent in test_sents:
            seq = [BOS_TOKEN, BOS_TOKEN] + [w if w in vocab_set else UNK_TOKEN for w in sent] + [EOS_TOKEN]
            for i in range(2, len(seq)):
                w0, w1, target = seq[i - 2], seq[i - 1], seq[i]
                p = self.prob(w0, w1, target)
                log_prob_sum += -math.log(p)
                n_tokens += 1
                if target not in (EOS_TOKEN, UNK_TOKEN):
                    # Quick top-5 using combined bigram+trigram candidates + top unigrams
                    cands = set(self.trigrams[(w0, w1)].keys()) | set(self.bigrams[w1].keys()) | {
                        w for w, _ in self.unigrams.most_common(12)
                    }
                    cands.discard(EOS_TOKEN)
                    cands.discard(UNK_TOKEN)
                    ranked = sorted(cands, key=lambda c: self.prob(w0, w1, c), reverse=True)
                    if ranked and ranked[0] == target:
                        top1_hits += 1
                    if target in ranked[:5]:
                        top5_hits += 1
                    valid_preds += 1

        ppl = math.exp(min(log_prob_sum / max(n_tokens, 1), 20.0))
        return {
            "perplexity": round(float(ppl), 2),
            "top1_acc": round(float(top1_hits / max(valid_preds, 1)), 4),
            "top5_acc": round(float(top5_hits / max(valid_preds, 1)), 4),
        }


class LSTMNet(nn.Module):
    """2-Layer LSTM Language Model (Lecture 13: RNNs & Language Models)."""

    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        emb = self.embedding(x)
        out, _ = self.lstm(emb)
        return self.fc(out[:, -1, :])


class LSTMLanguageModel:
    """Wrapper around PyTorch LSTMNet with sliding-window training, Perplexity eval, and inference."""

    def __init__(self, lang: str, vocab: dict[str, int], seq_len: int = 5):
        self.lang = lang
        self.vocab = vocab
        self.idx_to_word = {i: w for w, i in vocab.items()}
        self.seq_len = seq_len
        self.net = LSTMNet(len(vocab))
        self.history: dict = {"train_loss": [], "val_loss": [], "val_ppl": []}

    def _encode_windows(self, sents: list[list[str]]) -> tuple[np.ndarray, np.ndarray]:
        pad_id = self.vocab[PAD_TOKEN]
        unk_id = self.vocab[UNK_TOKEN]
        bos_id = self.vocab[BOS_TOKEN]
        eos_id = self.vocab[EOS_TOKEN]

        X_rows, y_rows = [], []
        for s in sents:
            ids = [bos_id] + [self.vocab.get(w, unk_id) for w in s] + [eos_id]
            for i in range(1, len(ids)):
                ctx = ids[max(0, i - self.seq_len):i]
                if len(ctx) < self.seq_len:
                    ctx = [pad_id] * (self.seq_len - len(ctx)) + ctx
                X_rows.append(ctx)
                y_rows.append(ids[i])
        return np.asarray(X_rows, dtype=np.int64), np.asarray(y_rows, dtype=np.int64)

    def fit(self, train_sents: list[list[str]], val_sents: list[list[str]], epochs: int = 12) -> "LSTMLanguageModel":
        X_tr, y_tr = self._encode_windows(train_sents)
        X_va, y_va = self._encode_windows(val_sents)

        tr_ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        tr_loader = torch.utils.data.DataLoader(tr_ds, batch_size=256, shuffle=True)
        X_va_t = torch.from_numpy(X_va)
        y_va_t = torch.from_numpy(y_va)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.net.parameters(), lr=3e-3)

        for _ in range(epochs):
            self.net.train()
            tot_loss = 0.0
            for bx, by in tr_loader:
                optimizer.zero_grad()
                logits = self.net(bx)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
                tot_loss += float(loss.item()) * len(bx)
            tr_loss = tot_loss / max(len(X_tr), 1)

            self.net.eval()
            with torch.no_grad():
                val_logits = self.net(X_va_t)
                va_loss = float(criterion(val_logits, y_va_t).item())
                va_ppl = math.exp(min(va_loss, 20.0))

            self.history["train_loss"].append(round(tr_loss, 4))
            self.history["val_loss"].append(round(va_loss, 4))
            self.history["val_ppl"].append(round(va_ppl, 2))
        return self

    def evaluate(self, test_sents: list[list[str]]) -> dict:
        X_te, y_te = self._encode_windows(test_sents)
        X_te_t = torch.from_numpy(X_te)
        y_te_t = torch.from_numpy(y_te)
        criterion = nn.CrossEntropyLoss()

        self.net.eval()
        with torch.no_grad():
            logits = self.net(X_te_t)
            loss = float(criterion(logits, y_te_t).item())
            ppl = math.exp(min(loss, 20.0))

            # Mask special tokens for real-word Top-1 / Top-5 evaluation
            masked = logits.clone()
            for sp in SPECIAL_TOKENS:
                masked[:, self.vocab[sp]] = -1e9
            eos_id = self.vocab[EOS_TOKEN]
            unk_id = self.vocab[UNK_TOKEN]
            valid_mask = (y_te_t != eos_id) & (y_te_t != unk_id)
            valid_logits = masked[valid_mask]
            valid_y = y_te_t[valid_mask]

            top5 = valid_logits.topk(5, dim=1).indices
            top1_acc = float((top5[:, 0] == valid_y).float().mean().item()) if len(valid_y) else 0.0
            top5_acc = float((top5 == valid_y.unsqueeze(1)).any(dim=1).float().mean().item()) if len(valid_y) else 0.0

        return {
            "perplexity": round(float(ppl), 2),
            "top1_acc": round(top1_acc, 4),
            "top5_acc": round(top5_acc, 4),
        }

    def _predict_probs(self, tokens: list[str], temperature: float = 1.0) -> torch.Tensor:
        pad_id = self.vocab[PAD_TOKEN]
        unk_id = self.vocab[UNK_TOKEN]
        bos_id = self.vocab[BOS_TOKEN]
        ids = [bos_id] + [self.vocab.get(t, unk_id) for t in tokens]
        ctx = ids[-self.seq_len:]
        if len(ctx) < self.seq_len:
            ctx = [pad_id] * (self.seq_len - len(ctx)) + ctx
        xt = torch.tensor([ctx], dtype=torch.long)

        self.net.eval()
        with torch.no_grad():
            logits = self.net(xt)[0] / max(temperature, 0.2)
            for sp in SPECIAL_TOKENS:
                logits[self.vocab[sp]] = -1e9
            probs = torch.softmax(logits, dim=0)
        return probs

    def predict_next(self, prompt: str, top_k: int = 5, temperature: float = 1.0) -> list[dict]:
        toks = tokenize_lm_text(prompt, self.lang)
        probs = self._predict_probs(toks, temperature=temperature)
        top_vals, top_ids = torch.topk(probs, k=min(top_k, len(self.vocab) - 4))
        return [
            {"word": self.idx_to_word[int(idx)], "prob": round(float(val) * 100, 2)}
            for val, idx in zip(top_vals, top_ids)
        ]

    def autocomplete(self, prompt: str, num_words: int = 6, temperature: float = 0.8) -> str:
        toks = tokenize_lm_text(prompt, self.lang)
        generated = list(toks)
        for _ in range(num_words):
            probs = self._predict_probs(generated, temperature=temperature)
            _, top_ids = torch.topk(probs, k=5)
            chosen = None
            for idx in top_ids:
                w = self.idx_to_word[int(idx)]
                if not generated or w != generated[-1]:
                    chosen = w
                    break
            if chosen is None:
                break
            generated.append(chosen)
        return " ".join(generated)

    def save(self, path: Path | None = None) -> Path:
        out_path = path or (ARTIFACTS_DIR / f"lm_lstm_{self.lang}.pt")
        torch.save({
            "lang": self.lang,
            "vocab": self.vocab,
            "seq_len": self.seq_len,
            "state_dict": self.net.state_dict(),
            "history": self.history,
        }, out_path)
        return out_path

    @classmethod
    def load(cls, lang: str) -> "LSTMLanguageModel":
        ckpt = torch.load(ARTIFACTS_DIR / f"lm_lstm_{lang}.pt", map_location="cpu", weights_only=False)
        obj = cls(lang=ckpt["lang"], vocab=ckpt["vocab"], seq_len=ckpt["seq_len"])
        obj.net.load_state_dict(ckpt["state_dict"])
        obj.history = ckpt["history"]
        obj.net.eval()
        return obj


def _plot_lm_comparison(lm_summary: dict, out_path: Path):
    groups = ["EN N-gram", "EN LSTM", "AR N-gram", "AR LSTM"]
    ppls = [
        lm_summary["en"]["ngram"]["perplexity"],
        lm_summary["en"]["lstm"]["perplexity"],
        lm_summary["ar"]["ngram"]["perplexity"],
        lm_summary["ar"]["lstm"]["perplexity"],
    ]
    top5s = [
        lm_summary["en"]["ngram"]["top5_acc"] * 100,
        lm_summary["en"]["lstm"]["top5_acc"] * 100,
        lm_summary["ar"]["ngram"]["top5_acc"] * 100,
        lm_summary["ar"]["lstm"]["top5_acc"] * 100,
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    colors = ["#64748B", "#2563EB", "#64748B", "#10B981"]

    axes[0].bar(groups, ppls, color=colors)
    axes[0].set_title("Perplexity Comparison (Lower is Better)")
    axes[0].set_ylabel("Held-out Perplexity")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(groups, top5s, color=colors)
    axes[1].set_title("Top-5 Next-Word Accuracy (%)")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_all_language_models() -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    for lang in ("en", "ar"):
        lines = (DATA_DIR / f"lm_corpus_{lang}.txt").read_text(encoding="utf-8").splitlines()
        tokenized = [tokenize_lm_text(line, lang) for line in lines if line.strip()]
        tokenized = [t for t in tokenized if len(t) >= 3]

        split_idx = int(len(tokenized) * 0.9)
        train_sents = tokenized[:split_idx]
        test_sents = tokenized[split_idx:]

        vocab = build_vocab(train_sents, min_freq=2, max_vocab=3500)
        vocab_set = set(vocab.keys())

        # N-gram LM
        ngram = NGramLanguageModel(lang=lang).fit(train_sents, vocab_set)
        ngram_metrics = ngram.evaluate(test_sents, vocab_set)
        joblib.dump(ngram, ARTIFACTS_DIR / f"lm_ngram_{lang}.joblib")

        # PyTorch LSTM LM
        lstm = LSTMLanguageModel(lang=lang, vocab=vocab, seq_len=5).fit(train_sents, test_sents, epochs=12)
        lstm_metrics = lstm.evaluate(test_sents)
        lstm.save()

        summary[lang] = {
            "vocab_size": len(vocab),
            "train_sentences": len(train_sents),
            "test_sentences": len(test_sents),
            "ngram": ngram_metrics,
            "lstm": lstm_metrics,
            "lstm_history": lstm.history,
        }

    _plot_lm_comparison(summary, PLOTS_DIR / "lm_perplexity_comparison.png")
    return summary


if __name__ == "__main__":
    print(train_all_language_models())
