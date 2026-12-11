"""Language detection, Arabic normalization, and bilingual stop-word sets."""

import re

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
ELONGATION_RE = re.compile(r"(.)\1{2,}")

EN_NEGATIONS = {
    "not", "no", "never", "neither", "nor", "none", "nothing", "nowhere",
    "hardly", "barely", "scarcely", "don't", "dont", "doesn't", "doesnt",
    "didn't", "didnt", "can't", "cant", "cannot", "couldn't", "couldnt",
    "won't", "wont", "wouldn't", "wouldnt", "shouldn't", "shouldnt",
    "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt", "weren't", "werent",
    "haven't", "havent", "hasn't", "hasnt", "hadn't", "hadnt", "without",
}

AR_NEGATIONS = {
    "لا", "لم", "لن", "ليس", "ليست", "ليسوا", "مش", "ما", "غير", "بلا",
    "دون", "بدون", "مفيش", "مافيش", "عمر", "عمري", "ابدا", "أبدا", "كلا",
}

AR_STOPWORDS_FULL = {
    "من", "إلى", "الى", "عن", "على", "في", "مع", "بين", "حتى", "منذ", "نحو",
    "هذا", "هذه", "هؤلاء", "ذلك", "تلك", "أولئك", "هنا", "هناك", "الذي", "التي",
    "الذين", "اللواتي", "اللتان", "اللذان", "هو", "هي", "هم", "هن", "هما", "أنا",
    "انا", "نحن", "أنت", "انت", "أنتي", "انتي", "أنتم", "انتم", "أنتن", "كان",
    "كانت", "كانوا", "يكون", "تكون", "أصبح", "صار", "ظل", "مازال", "إن", "ان",
    "أن", "كأن", "لكن", "لعل", "ليت", "لو", "لولا", "إذا", "اذا", "إذ", "اذ",
    "عند", "عندما", "حيث", "كيف", "متى", "أين", "اين", "ماذا", "لماذا", "هل",
    "قد", "لقد", "سوف", "ثم", "أو", "او", "أم", "ام", "بل", "و", "ف", "ب", "ك", "ل",
    "كل", "بعض", "جميع", "معظم", "أي", "اي", "أية", "كم", "مثل", "حول", "ضد",
    "فوق", "تحت", "أمام", "امام", "خلف", "قبل", "بعد", "خلال", "أثناء", "اثناء",
    "عبر", "وفق", "نفس", "ذات", "جدا", "جداً", "فقط", "أيضا", "ايضا", "أيضاً",
    "كذلك", "هكذا", "لذلك", "بسبب", "رغم", "إلا", "الا", "سوى", "حالي", "الآن",
    "الان", "الي", "اللي", "ده", "دي", "دول", "كده", "عشان", "علشان", "بس", "يعني",
    "برضو", "برضه", "كمان", "خالص", "اوي", "قوي", "فيها", "فيه", "منه", "منها",
    "عليه", "عليها", "معاه", "معاها", "له", "لها", "لهم", "به", "بها", "بهم",
    "لا", "لم", "لن", "ليس", "مش", "ما", "غير", "بلا", "دون",
}


def detect_language(text: str) -> str:
    """Detect whether input text is primarily Arabic ('ar') or English ('en')."""
    if not text:
        return "en"
    ar_count = len(ARABIC_CHAR_RE.findall(text))
    en_count = len(LATIN_CHAR_RE.findall(text))
    if ar_count > 0 and ar_count >= en_count:
        return "ar"
    return "en"


def normalize_arabic(
    text: str,
    strip_tashkeel: bool = True,
    normalize_letters: bool = True,
    collapse_elongation: bool = True,
) -> str:
    """Normalize Arabic text: remove diacritics/tatweel, unify alef/yaa/taa, collapse elongations."""
    if not text:
        return ""
    res = text
    if strip_tashkeel:
        res = ARABIC_DIACRITICS_RE.sub("", res)
    if normalize_letters:
        res = re.sub(r"[أإآٱ]", "ا", res)
        res = re.sub(r"ى", "ي", res)
        res = re.sub(r"ة", "ه", res)
        res = re.sub(r"ؤ", "و", res)
        res = re.sub(r"ئ", "ي", res)
    if collapse_elongation:
        res = ELONGATION_RE.sub(r"\1\1", res)
    return res
