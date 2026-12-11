"""Central configuration and metadata for LinguaSense NLP Project."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

RANDOM_SEED = 42

TONE_CLASSES = [
    "sad",
    "humor",
    "shouting",
    "threat",
    "formal",
    "informal",
    "normal",
]

CLASS_METADATA = {
    "sad": {
        "en": "Sad / Emotional",
        "ar": "حزين / حزن",
        "emoji": "😢",
        "color": "#0284C7",
        "desc_en": "Sadness, grief, loneliness, heartbreak, disappointment, or emotional pain.",
        "desc_ar": "حزن، زعل، وحدة، اكتئاب، أو ألم نفسي.",
    },
    "humor": {
        "en": "Humor / Laughing",
        "ar": "ضحك / فكاهة",
        "emoji": "😂",
        "color": "#F59E0B",
        "desc_en": "Jokes, laughter, teasing, memes, or lighthearted sarcasm.",
        "desc_ar": "نكت، ضحك، هزار، أو كلام ساخر لطيف.",
    },
    "shouting": {
        "en": "Shouting / Angry",
        "ar": "زعيق / غضب",
        "emoji": "😡",
        "color": "#EF4444",
        "desc_en": "ALL CAPS, intense anger, frustration, or yelling without direct violence.",
        "desc_ar": "كلام بصوت عالي، عصبية، أو انفعال شديد.",
    },
    "threat": {
        "en": "Threat / Aggressive",
        "ar": "تهديد / عدواني",
        "emoji": "⚠️",
        "color": "#991B1B",
        "desc_en": "Explicit or implicit threats of harm, revenge, or intimidation.",
        "desc_ar": "تهديد صريح أو ضمني بالأذى أو الانتقام أو التخويف.",
    },
    "formal": {
        "en": "Formal",
        "ar": "كلام رسمي",
        "emoji": "🎩",
        "color": "#2563EB",
        "desc_en": "Polite, professional, academic, or official correspondence.",
        "desc_ar": "خطاب رسمي أو أكاديمي أو مهني بصيغة مهذبة.",
    },
    "informal": {
        "en": "Informal / Casual",
        "ar": "كلام غير رسمي",
        "emoji": "💬",
        "color": "#8B5CF6",
        "desc_en": "Everyday slang, friendly chat, colloquial expressions.",
        "desc_ar": "كلام عامي يومي ودردشة غير رسمية بين الأصدقاء.",
    },
    "normal": {
        "en": "Normal / Neutral",
        "ar": "كلام عادي",
        "emoji": "📄",
        "color": "#10B981",
        "desc_en": "Objective, calm, everyday factual or descriptive statements.",
        "desc_ar": "جمل إخبارية أو وصفية هادئة ومحايدة.",
    },
}

SYLLABUS_MAPPING = [
    {
        "lecture": "Session 1 & Lec 1 — Introduction",
        "concept": "NLP Goals, Ambiguity & Evolution (Rules -> Stats -> Neural)",
        "implementation": "Hybrid system combining Regex Rules, Statistical ML, and Neural Networks.",
    },
    {
        "lecture": "Session 2 — Regular Expressions",
        "concept": "Pattern Matching, Character Classes, Quantifiers",
        "implementation": "14 RegexToneFeatureExtractor signals (ALL CAPS, !!!, laughter, threat/formal patterns).",
    },
    {
        "lecture": "Lec 2, 3 & Session 4 — Preprocessing",
        "concept": "Tokenization, Case-folding, Stop words, Stemming vs Lemmatization",
        "implementation": "Configurable pipeline + Ablation Study proving Question 132 (negation & stop-word risk).",
    },
    {
        "lecture": "Lec 4 — Advanced Preprocessing",
        "concept": "POS Tagging, Named Entity Recognition (NER), Parsing",
        "implementation": "spaCy POS/NER for English + Hybrid Arabic Morphological POS & NER Analyzer.",
    },
    {
        "lecture": "Lec 5 — Bag-of-Words & Similarity",
        "concept": "BoW Vectorization & Cosine Similarity",
        "implementation": "BoW baseline models + Cosine Similarity search across labeled corpus.",
    },
    {
        "lecture": "Lec 6 — TF-IDF & Document Search",
        "concept": "Term Frequency-Inverse Document Frequency & Search",
        "implementation": "Word+Char TF-IDF hybrid representation + TF-IDF Cosine Search Engine.",
    },
    {
        "lecture": "Lec 7 — ML Modelling & Evaluation",
        "concept": "Naive Bayes, Logistic Regression, SVM, CV, Bias-Variance, F1",
        "implementation": "5-fold Stratified CV, Confusion Matrices, Held-out & Unseen Stress-Tests.",
    },
    {
        "lecture": "Lec 10 — Neural Networks",
        "concept": "Multi-Layer Perceptron (MLP), Backprop, Dropout, Loss Curves",
        "implementation": "PyTorch 3-layer MLP Classifier with Train/Val Bias-Variance monitoring.",
    },
    {
        "lecture": "Lec 13 — RNNs & Language Models",
        "concept": "N-gram LM vs LSTM Sequence Modeling, Perplexity",
        "implementation": "Interpolated Trigram LM vs 2-layer PyTorch LSTM Next-Word Predictor (EN & AR).",
    },
]
