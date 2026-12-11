"""Regex-based interpretable tone features (Directly applies Session 2: Regular Expressions)."""

import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .language_utils import ARABIC_DIACRITICS_RE

# Compiled regex patterns for interpretable speech-tone signals
RE_ASCII_LETTERS = re.compile(r"[A-Za-z]")
RE_ASCII_UPPER = re.compile(r"[A-Z]")
RE_ALL_CAPS_WORD = re.compile(r"\b[A-Z]{2,}\b")
RE_EXCLAMATION = re.compile(r"!")
RE_REPEATED_EXCLAMATION = re.compile(r"!{2,}")
RE_QUESTION_EXCLAMATION = re.compile(r"\?!|!\?")
RE_ELONGATION = re.compile(r"(.)\1{2,}", re.UNICODE)
RE_PUNCT = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~؟،؛]")
RE_WORD_TOKENS = re.compile(r"[A-Za-z0-9']+|\w+", re.UNICODE)

# Laugh / humor cues (English + Arabic + Egyptian + Emojis)
RE_LAUGH = re.compile(
    r"(?:h+a+h+a+|h+e+h+e+|a+h+a+h+a+|"
    r"\b(?:lol|lmao|rofl|lmfao|haha|hehe|hilarious|joke|kidding|comedy|meme|lmao+|funny|laughing|punchline)\b|"
    r"ه{3,}|خ{3,}|"
    r"(?:^|[\s\W])(?:ضحك|نكته|نكتة|مسخره|مسخرة|فصلتني|هموت من الضحك|موتني ضحك|هههه|ههه|كوميدي|هزار|بهزر|بجد تحفه|عسل اوي)(?=$|[\s\W])|"
    r"[😂🤣😆😹😜])",
    re.IGNORECASE | re.UNICODE,
)

# Formal cues (English + Arabic)
RE_FORMAL = re.compile(
    r"(?:\b(?:dear|sincerely|regards|respectfully|hereby|therefore|attached|pursuant|kindly|apologize|"
    r"committee|request|furthermore|accordingly|concerning|esteemed|chairperson|prof|dr|madam|sir|"
    r"please be advised|thank you for your consideration|in accordance with)\b|"
    r"(?:^|[\s\W])(?:سيادتكم|حضراتكم|المحترم|الموقر|تتشرف|نود|احاطة|إحاطة|التكرم|الموافقة|الموافقه|"
    r"تحية طيبة|تحيه طيبه|وتفضلوا|المقدم|الأستاذ الدكتور|الاستاذ الدكتور|السيد|معالي|بناءً على|بناء على|"
    r"يرجى العلم|نرجو منكم|خالص التقدير|ببالغ الاحترام|مرفق لسيادتكم|السادة)(?=$|[\s\W]))",
    re.IGNORECASE | re.UNICODE,
)

# Informal / casual cues (English + Arabic + Egyptian)
RE_INFORMAL = re.compile(
    r"(?:\b(?:bro|dude|man|hey|sup|wanna|gonna|kinda|sorta|ngl|tbh|btw|idk|omg|u|ur|ya|chill|vibe|"
    r"hang out|grab some|no worries|what's up|wassup|gotta|ain't|bruh|mate|bestie|totally)\b|"
    r"(?:^|[\s\W])(?:يا اسطى|يا اسطا|يا صاحبي|يا معلم|يا عم|يا زميلي|ازيك|ازيكم|عامل ايه|عامله ايه|"
    r"فينك|خالص|اوي|قوي|كده|بص|عشان|علشان|جامد|متقلقش|تعالى|هنتقابل|طب|يعني|النهارده|يلا بينا|بجد|هبقى)(?=$|[\s\W]))",
    re.IGNORECASE | re.UNICODE,
)

# Threat / aggressive intimidation cues (English + Arabic)
RE_THREAT = re.compile(
    r"(?:\b(?:kill|hurt|destroy|ruin|regret|watch your back|pay for this|punch|beat|smash|break your|"
    r"coming for you|dead meat|warn|consequences|else|make you suffer|crush you|hunt you down|regret this|"
    r"end you|teach you a lesson|last warning)\b|"
    r"(?:^|[\s\W])(?:هأذيك|هاذيك|هضربك|هتندم|هموتك|هقتلك|هدمرك|هنتقم|خلي بالك من نفسك|هتشوف|"
    r"مش هسيبك|هكسر|هخرب|حسابك|تهديد|لو قربت|عواقب|هدفعك التمن|ورحمة|هزعلك|اخر تحذير|مستنيك برا)(?=$|[\s\W]))",
    re.IGNORECASE | re.UNICODE,
)

# Anger / shouting cues (English + Arabic)
RE_ANGER = re.compile(
    r"(?:\b(?:shut up|idiot|stupid|furious|sick of|nonsense|enough|ridiculous|unacceptable|stop it|"
    r"leave me alone|how dare|what is wrong|out of my sight|listening to me|lost my patience)\b|"
    r"(?:^|[\s\W])(?:كفايه|كفاية|زهقت|قرف|اخرس|مبتفهمش|غبي|حرام عليكم|استهبال|بطل|قلتلك مية مرة|"
    r"اسكت|مقرف|تعبان|مستفز|فاشل|ايه الهبل|بصوت عالي|اتجننت|انت بتستهبل|مش معقول كده)(?=$|[\s\W]))",
    re.IGNORECASE | re.UNICODE,
)

# Sad / emotional cues (English + Arabic)
RE_SAD = re.compile(
    r"(?:\b(?:sad|sadness|lonely|depressed|heartbroken|crying|tears|miss you|grief|hopeless|"
    r"miserable|unhappy|pain|broken|devastated|passed away|exhausted|hurt inside|feel empty|"
    r"lost someone|sobbing|sorrow|gloomy|down today)\b|"
    r"(?:^|[\s\W])(?:حزين|حزينه|حزينة|حزن|زعلان|زعلانه|زعلانة|مخنوق|مخنوقه|مخنوقة|مكتئب|اكتئاب|"
    r"بعيط|دموع|دموعي|وحيد|وحيده|وحيدة|وحده|وحدة|مكسور|قلبي وجعني|تعبان نفسيا|مقهور|خسرت|"
    r"فقدت|مات|توفي|توفى|وحشني|مضايق|الدنيا سودا|هموم|يأس|وجع|ألم|الم|حسرة|حسره|تعبان اوي|مش قادر اكمل)(?=$|[\s\W])|"
    r"[😭😢💔😞😔])",
    re.IGNORECASE | re.UNICODE,
)

FEATURE_NAMES = [
    "uppercase_ratio",
    "all_caps_word_count",
    "exclamation_count",
    "repeated_exclamation",
    "question_exclamation",
    "elongation_count",
    "laugh_pattern",
    "formal_pattern",
    "informal_pattern",
    "threat_pattern",
    "anger_pattern",
    "sad_pattern",
    "word_count_norm",
    "avg_word_len_norm",
    "punct_density",
]


def _extract_single(text: str) -> list[float]:
    text = text or ""
    clean_ar = ARABIC_DIACRITICS_RE.sub("", text)

    ascii_letters = RE_ASCII_LETTERS.findall(text)
    ascii_upper = RE_ASCII_UPPER.findall(text)
    uppercase_ratio = (len(ascii_upper) / len(ascii_letters)) if len(ascii_letters) > 0 else 0.0

    all_caps_words = len(RE_ALL_CAPS_WORD.findall(text))
    excl_count = min(len(RE_EXCLAMATION.findall(text)), 5) / 5.0
    rep_excl = 1.0 if RE_REPEATED_EXCLAMATION.search(text) else 0.0
    q_excl = min(len(RE_QUESTION_EXCLAMATION.findall(text)), 3) / 3.0
    elong_count = min(len(RE_ELONGATION.findall(clean_ar)), 4) / 4.0

    laugh_hits = min(len(RE_LAUGH.findall(clean_ar)), 3) / 3.0
    formal_hits = min(len(RE_FORMAL.findall(clean_ar)), 3) / 3.0
    informal_hits = min(len(RE_INFORMAL.findall(clean_ar)), 3) / 3.0
    threat_hits = min(len(RE_THREAT.findall(clean_ar)), 3) / 3.0
    anger_hits = min(len(RE_ANGER.findall(clean_ar)), 3) / 3.0
    sad_hits = min(len(RE_SAD.findall(clean_ar)), 3) / 3.0

    tokens = RE_WORD_TOKENS.findall(clean_ar)
    word_count_norm = min(len(tokens), 30) / 30.0
    avg_len = (sum(len(t) for t in tokens) / len(tokens)) if tokens else 0.0
    avg_word_len_norm = min(avg_len, 10.0) / 10.0
    punct_density = min(len(RE_PUNCT.findall(text)) / max(len(text), 1), 0.5) * 2.0

    return [
        uppercase_ratio,
        min(all_caps_words, 6) / 6.0,
        excl_count,
        rep_excl,
        q_excl,
        elong_count,
        laugh_hits,
        formal_hits,
        informal_hits,
        threat_hits,
        anger_hits,
        sad_hits,
        word_count_norm,
        avg_word_len_norm,
        punct_density,
    ]


class RegexToneFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer extracting 14 interpretable regex features."""

    def fit(self, X, y=None):
        self.n_features_in_ = 1
        self.is_fitted_ = True
        return self

    def transform(self, X):
        rows = [_extract_single(str(doc)) for doc in X]
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURE_NAMES, dtype=object)


def explain_regex_signals(text: str) -> dict[str, dict]:
    """Return human-readable regex matches and numeric values for UI explainability."""
    vec = _extract_single(text)
    clean_ar = ARABIC_DIACRITICS_RE.sub("", text or "")
    matches = {
        "all_caps_words": RE_ALL_CAPS_WORD.findall(text or ""),
        "elongations": [m.group(0) for m in RE_ELONGATION.finditer(clean_ar)],
        "laugh_matches": RE_LAUGH.findall(clean_ar),
        "formal_matches": RE_FORMAL.findall(clean_ar),
        "informal_matches": RE_INFORMAL.findall(clean_ar),
        "threat_matches": RE_THREAT.findall(clean_ar),
        "anger_matches": RE_ANGER.findall(clean_ar),
        "sad_matches": RE_SAD.findall(clean_ar),
    }
    values = dict(zip(FEATURE_NAMES, [round(v, 3) for v in vec]))
    return {"features": values, "matches": matches}
