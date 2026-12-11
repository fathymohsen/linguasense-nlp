"""Configurable bilingual preprocessing pipeline (Lec 2, 3 & Session 4)."""

import re
from functools import lru_cache

from .language_utils import (
    AR_NEGATIONS,
    AR_STOPWORDS_FULL,
    EN_NEGATIONS,
    detect_language,
    normalize_arabic,
)

# Lazy-loaded NLP tools
_SPACY_EN = None
_SPACY_TRIED = False
_PORTER = None
_WN_LEMMA = None
_ISRI = None
_EN_STOPWORDS = None


def _get_spacy_en():
    global _SPACY_EN, _SPACY_TRIED
    if not _SPACY_TRIED:
        _SPACY_TRIED = True
        try:
            import spacy
            _SPACY_EN = spacy.load("en_core_web_sm")
        except Exception:
            _SPACY_EN = None
    return _SPACY_EN


def _get_nltk_tools():
    global _PORTER, _WN_LEMMA, _ISRI, _EN_STOPWORDS
    if _PORTER is None:
        from nltk.stem import ISRIStemmer, PorterStemmer, WordNetLemmatizer
        from nltk.corpus import stopwords
        _PORTER = PorterStemmer()
        _WN_LEMMA = WordNetLemmatizer()
        _ISRI = ISRIStemmer()
        try:
            _EN_STOPWORDS = set(stopwords.words("english"))
        except Exception:
            _EN_STOPWORDS = {
                "i", "me", "my", "myself", "we", "our", "ours", "you", "your",
                "he", "him", "his", "she", "her", "it", "its", "they", "them",
                "what", "which", "who", "this", "that", "these", "those", "am",
                "is", "are", "was", "were", "be", "been", "being", "have", "has",
                "had", "do", "does", "did", "a", "an", "the", "and", "but", "if",
                "or", "because", "as", "until", "while", "of", "at", "by", "for",
                "with", "about", "against", "between", "into", "through", "to",
                "from", "in", "out", "on", "off", "over", "under", "again",
                "then", "once", "here", "there", "when", "where", "why", "how",
                "all", "any", "both", "each", "few", "more", "most", "other",
                "some", "such", "no", "nor", "not", "only", "own", "same", "so",
                "than", "too", "very", "can", "will", "just", "don", "should", "now",
            }
    return _PORTER, _WN_LEMMA, _ISRI, _EN_STOPWORDS


_AR_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
_AR_SUFFIXES = ("ون", "ين", "ات", "هم", "هن", "كم", "نا", "ها", "ه", "ة")


def light_arabic_lemma(word: str) -> str:
    """Light morphological lemmatization for Arabic tokens while preserving core roots."""
    w = normalize_arabic(word, strip_tashkeel=True, normalize_letters=True, collapse_elongation=True)
    if len(w) <= 3:
        return w
    for pref in _AR_PREFIXES:
        if w.startswith(pref) and len(w) - len(pref) >= 3:
            w = w[len(pref):]
            break
    for suff in _AR_SUFFIXES:
        if w.endswith(suff) and len(w) - len(suff) >= 3:
            w = w[:-len(suff)]
            break
    return w


def tokenize_text(text: str, lang: str | None = None, keep_punct: bool = False) -> list[str]:
    """Tokenize English or Arabic text cleanly using regex rules."""
    lang = lang or detect_language(text)
    if lang == "ar":
        cleaned = normalize_arabic(text, strip_tashkeel=True, normalize_letters=False, collapse_elongation=True)
        pattern = r"[\u0600-\u06FF]+|[A-Za-z0-9]+|[!؟?.،؛]+" if keep_punct else r"[\u0600-\u06FF]+|[A-Za-z0-9]+"
        return re.findall(pattern, cleaned)
    else:
        pattern = r"[A-Za-z0-9']+|[!?.]+" if keep_punct else r"[A-Za-z0-9']+"
        return re.findall(pattern, text or "")


def preprocess_text(
    text: str,
    lang: str | None = None,
    lowercase: bool = True,
    remove_stopwords: bool = True,
    keep_negations: bool = True,
    mode: str = "lemma",
) -> str:
    """
    Preprocess text according to configurable NLP options.

    mode: 'none' | 'stem' | 'lemma'
    """
    lang = lang or detect_language(text)
    porter, wn_lemma, isri, en_stops = _get_nltk_tools()

    if lang == "ar":
        norm = normalize_arabic(text, strip_tashkeel=True, normalize_letters=True, collapse_elongation=True)
        tokens = re.findall(r"[\u0600-\u06FF]+|[A-Za-z0-9]+", norm)
        stops = {normalize_arabic(w) for w in AR_STOPWORDS_FULL}
        negs = {normalize_arabic(w) for w in AR_NEGATIONS}
        if keep_negations:
            stops = stops - negs
        if remove_stopwords:
            tokens = [t for t in tokens if t not in stops]
        if mode == "stem":
            tokens = [isri.stem(t) for t in tokens]
        elif mode == "lemma":
            tokens = [light_arabic_lemma(t) for t in tokens]
        return " ".join(tokens)

    # English pipeline
    nlp = _get_spacy_en() if mode == "lemma" else None
    if nlp is not None and not lowercase:
        doc = nlp(text or "")
        raw_tokens = [tok.text for tok in doc if not tok.is_space and re.search(r"[A-Za-z0-9]", tok.text)]
    else:
        raw_tokens = re.findall(r"[A-Za-z0-9']+", text or "")

    stops = set(en_stops)
    if keep_negations:
        stops = stops - EN_NEGATIONS

    processed = []
    if nlp is not None and mode == "lemma":
        doc = nlp(text or "")
        for tok in doc:
            txt = tok.text
            if not re.search(r"[A-Za-z0-9]", txt):
                continue
            low = txt.lower()
            if remove_stopwords and low in stops:
                continue
            lem = tok.lemma_.lower() if lowercase else tok.lemma_
            if lem == "-pron-":
                lem = low if lowercase else txt
            processed.append(lem)
        return " ".join(processed)

    for tok in raw_tokens:
        low = tok.lower()
        if remove_stopwords and low in stops:
            continue
        base = low if lowercase else tok
        if mode == "stem":
            base = porter.stem(low)
        elif mode == "lemma":
            try:
                base = wn_lemma.lemmatize(low)
            except Exception:
                base = low
        processed.append(base)
    return " ".join(processed)


@lru_cache(maxsize=256)
def inspect_preprocessing_steps(text: str, lang: str | None = None) -> dict:
    """Return every intermediate preprocessing step for side-by-side educational comparison."""
    lang = lang or detect_language(text)
    porter, wn_lemma, isri, en_stops = _get_nltk_tools()

    if lang == "ar":
        regex_cleaned = normalize_arabic(text, strip_tashkeel=True, normalize_letters=True, collapse_elongation=True)
        regex_cleaned = re.sub(r"[^\u0600-\u06FF0-9\s!؟?.]", " ", regex_cleaned).strip()
        tokens = tokenize_text(text, lang="ar", keep_punct=False)
        stops = {normalize_arabic(w) for w in AR_STOPWORDS_FULL} - {normalize_arabic(w) for w in AR_NEGATIONS}
        norm_tokens = [normalize_arabic(t) for t in tokens]
        no_stop = [t for t in norm_tokens if t not in stops]
        stemmed = [isri.stem(t) for t in no_stop]
        lemmatized = [light_arabic_lemma(t) for t in no_stop]
        return {
            "language": "ar",
            "raw": text,
            "regex_cleaned": regex_cleaned,
            "tokens": tokens,
            "case_folded": norm_tokens,
            "no_stopwords": no_stop,
            "stemmed": stemmed,
            "lemmatized": lemmatized,
        }

    # English
    regex_cleaned = re.sub(r"[^A-Za-z0-9\s'!?.,]", " ", text or "").strip()
    tokens = tokenize_text(text, lang="en", keep_punct=False)
    case_folded = [t.lower() for t in tokens]
    stops = set(en_stops) - EN_NEGATIONS
    no_stop = [t for t in case_folded if t not in stops]
    stemmed = [porter.stem(t) for t in no_stop]

    nlp = _get_spacy_en()
    if nlp is not None:
        doc = nlp(" ".join(no_stop))
        lemmatized = [tok.lemma_.lower() for tok in doc if not tok.is_space]
    else:
        lemmatized = []
        for t in no_stop:
            try:
                lemmatized.append(wn_lemma.lemmatize(t))
            except Exception:
                lemmatized.append(t)

    return {
        "language": "en",
        "raw": text,
        "regex_cleaned": regex_cleaned,
        "tokens": tokens,
        "case_folded": case_folded,
        "no_stopwords": no_stop,
        "stemmed": stemmed,
        "lemmatized": lemmatized,
    }
