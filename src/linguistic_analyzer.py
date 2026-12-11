"""Advanced Preprocessing: POS Tagging & Named Entity Recognition (Lec 4)."""

import re

from .language_utils import AR_NEGATIONS, AR_STOPWORDS_FULL, detect_language, normalize_arabic
from .preprocessing import _get_nltk_tools, _get_spacy_en, light_arabic_lemma, tokenize_text

POS_EXPLANATIONS = {
    "NOUN": "Noun / اسم",
    "PROPN": "Proper Noun / اسم علم",
    "VERB": "Verb / فعل",
    "ADJ": "Adjective / صفة",
    "ADV": "Adverb / ظرف",
    "PRON": "Pronoun / ضمير",
    "ADP": "Preposition / حرف جر",
    "CONJ": "Conjunction / حرف عطف",
    "CCONJ": "Coordinating Conj / حرف عطف",
    "SCONJ": "Subordinating Conj / أداة ربط",
    "DET": "Determiner / أداة تعريف",
    "PART": "Particle / أداة",
    "NUM": "Number / رقم",
    "INTJ": "Interjection / تعجب",
    "PUNCT": "Punctuation / ترقيم",
    "AUX": "Auxiliary / فعل مساعد",
}

NER_EXPLANATIONS = {
    "PERSON": "Person / شخص",
    "ORG": "Organization / مؤسسة",
    "GPE": "Location / مكان أو بلد",
    "LOC": "Location / موقع",
    "DATE": "Date / تاريخ",
    "TIME": "Time / وقت",
    "MONEY": "Money / مبلغ مالي",
    "CARDINAL": "Number / رقم",
}

# Curated Arabic lexicons for accurate POS tagging & NER
AR_PRONOUNS = {
    "انا", "نحن", "انت", "انتي", "انتم", "انتن", "هو", "هي", "هم", "هن", "هما",
    "هذا", "هذه", "هؤلاء", "ذلك", "تلك", "الذي", "التي", "الذين",
}
AR_PREPOSITIONS = {
    "في", "من", "الي", "على", "عن", "مع", "بين", "حتي", "منذ", "نحو", "عند",
    "خلال", "ضد", "فوق", "تحت", "امام", "خلف", "قبل", "بعد", "عشان", "علشان",
}
AR_CONJUNCTIONS = {"و", "او", "ثم", "لكن", "بل", "ام", "ان", "لو", "اذا", "لان"}
AR_PARTICLES = {"هل", "قد", "لقد", "سوف", "يا", "لا", "لم", "لن", "ليس", "مش", "ما", "غير"}
AR_INTJ = {"هههه", "ههه", "اخ", "اه", "اوه", "والله", "يلا", "تمام", "طيب", "بص", "عاش"}

AR_KNOWN_VERBS = {
    "قال", "يقول", "ذهب", "يذهب", "كتب", "يكتب", "قرأ", "يقرأ", "فهم", "يفهم",
    "عمل", "يعمل", "راح", "يروح", "جه", "يجي", "شاف", "يشوف", "سمع", "يسمع",
    "تستخدم", "يستخدم", "يساعد", "تساعد", "يستطيع", "تستطيع", "نود", "ارجو",
    "نرجو", "تتشرف", "احذر", "هقتلك", "هضربك", "هتندم", "هدمرك", "هاذيك",
    "بحب", "احب", "يحب", "تحدث", "يتحدث", "يعمل", "يدرس", "ادرس", "نتعلم",
    "تعلم", "اقترح", "تعتبر", "يعتبر", "يمكن", "يحتاج", "تحتاج", "ارسل", "يرسل",
}

AR_PERSON_NAMES = {
    "محمد", "احمد", "علي", "محمود", "مصطفي", "عمر", "يوسف", "كريم", "طارق",
    "خالد", "حسن", "حسين", "ابراهيم", "اسماعيل", "ساره", "فاطمه", "مريم", "نور",
    "سلمي", "هدي", "منة", "ايه", "زياد", "مازن", "عبدالله", "رامي", "شريف",
}
AR_PERSON_TITLES = {"دكتور", "الدكتور", "استاذ", "الاستاذ", "مهندس", "المهندس", "سيد", "السيد", "كابتن"}

AR_ORG_KEYWORDS = {
    "جامعه", "كليه", "شركه", "وزاره", "معهد", "بنك", "مؤسسه", "مستشفي",
    "هيئه", "منظمه", "اكاديميه", "مركز", "القوات", "جوجل", "مايكروسوفت",
}
AR_LOC_KEYWORDS = {
    "مصر", "القاهره", "الاسكندريه", "الجيزه", "السعوديه", "الرياض", "جده",
    "الامارات", "دبي", "ابوظبي", "الكويت", "قطر", "الاردن", "عمان", "لبنان",
    "بيروت", "المغرب", "تونس", "الجزائر", "لندن", "باريس", "امريكا", "نيويورك",
}
AR_DATE_KEYWORDS = {
    "اليوم", "غدا", "امس", "النهارده", "بكره", "امبارح", "السبت", "الاحد",
    "الاثنين", "الثلاثاء", "الاربعاء", "الخميس", "الجمعه", "يناير", "فبراير",
    "مارس", "ابريل", "مايو", "يونيو", "يوليو", "اغسطس", "سبتمبر", "اكتوبر",
    "نوفمبر", "ديسمبر", "الساعه", "صباحا", "مساء",
}


def _nltk_pos_to_universal(tag: str) -> str:
    if tag.startswith("NNP"):
        return "PROPN"
    if tag.startswith("NN"):
        return "NOUN"
    if tag.startswith("VB"):
        return "VERB"
    if tag.startswith("JJ"):
        return "ADJ"
    if tag.startswith("RB"):
        return "ADV"
    if tag.startswith("PRP") or tag in ("WP", "WP$"):
        return "PRON"
    if tag in ("IN", "TO"):
        return "ADP"
    if tag in ("DT", "PDT", "WDT"):
        return "DET"
    if tag in ("CC",):
        return "CCONJ"
    if tag == "CD":
        return "NUM"
    if tag == "UH":
        return "INTJ"
    if tag in (".", ",", ":", "``", "''"):
        return "PUNCT"
    return "PART"


def _analyze_english(text: str) -> dict:
    porter, wn_lemma, _, en_stops = _get_nltk_tools()
    nlp = _get_spacy_en()

    if nlp is not None:
        doc = nlp(text or "")
        tokens = []
        for tok in doc:
            if tok.is_space:
                continue
            tokens.append({
                "text": tok.text,
                "lemma": tok.lemma_,
                "stem": porter.stem(tok.text.lower()) if tok.text.isalpha() else tok.text,
                "pos": tok.pos_,
                "tag_explain": POS_EXPLANATIONS.get(tok.pos_, tok.pos_),
                "is_stop": bool(tok.is_stop),
                "dep": tok.dep_,
            })
        entities = [
            {
                "text": ent.text,
                "label": ent.label_,
                "label_explain": NER_EXPLANATIONS.get(ent.label_, ent.label_),
            }
            for ent in doc.ents
        ]
        return {"engine": "spaCy (en_core_web_sm)", "language": "en", "tokens": tokens, "entities": entities}

    # NLTK fallback
    import nltk
    raw_tokens = tokenize_text(text, lang="en", keep_punct=True)
    try:
        tagged = nltk.pos_tag(raw_tokens)
    except Exception:
        tagged = [(t, "NN") for t in raw_tokens]

    tokens = []
    for word, tag in tagged:
        pos = _nltk_pos_to_universal(tag)
        try:
            lemma = wn_lemma.lemmatize(word.lower())
        except Exception:
            lemma = word.lower()
        tokens.append({
            "text": word,
            "lemma": lemma,
            "stem": porter.stem(word.lower()) if word.isalpha() else word,
            "pos": pos,
            "tag_explain": POS_EXPLANATIONS.get(pos, pos),
            "is_stop": word.lower() in en_stops,
            "dep": "-",
        })

    # Simple regex fallback NER
    entities = []
    for m in re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text or ""):
        entities.append({"text": m.group(0), "label": "ENTITY", "label_explain": "Named Entity"})
    return {"engine": "NLTK POS + Regex NER (Fallback)", "language": "en", "tokens": tokens, "entities": entities}


def _guess_arabic_pos(raw_tok: str, norm_tok: str) -> str:
    if re.fullmatch(r"[!؟?.،؛\-:()\"']+", raw_tok):
        return "PUNCT"
    if re.fullmatch(r"[0-9٠-٩]+", raw_tok):
        return "NUM"
    if norm_tok in AR_PRONOUNS:
        return "PRON"
    if norm_tok in AR_PREPOSITIONS:
        return "ADP"
    if norm_tok in AR_CONJUNCTIONS:
        return "CCONJ"
    if norm_tok in AR_PARTICLES or norm_tok in {normalize_arabic(x) for x in AR_NEGATIONS}:
        return "PART"
    if norm_tok in AR_INTJ or re.search(r"ه{3,}|خ{3,}", norm_tok):
        return "INTJ"
    if norm_tok in AR_PERSON_NAMES or norm_tok in AR_LOC_KEYWORDS:
        return "PROPN"
    if norm_tok in AR_KNOWN_VERBS:
        return "VERB"
    # Morphological heuristics for Arabic verbs vs nouns/adjectives
    if norm_tok.startswith(("ال", "وال", "بال", "كال", "فال", "لل")) and len(norm_tok) > 4:
        if norm_tok.endswith(("ي", "يه", "ه")) and len(norm_tok) > 5:
            return "NOUN"
        return "NOUN"
    if norm_tok.startswith(("ي", "ت", "ن", "ه")) and len(norm_tok) >= 4 and not norm_tok.endswith(("ه", "ات", "يه")):
        return "VERB"
    if norm_tok.endswith(("يه", "ي", "ين")) and len(norm_tok) >= 5 and not norm_tok.startswith("ال"):
        return "ADJ"
    return "NOUN"


def _analyze_arabic(text: str) -> dict:
    _, _, isri, _ = _get_nltk_tools()
    raw_tokens = tokenize_text(text, lang="ar", keep_punct=True)
    stops_norm = {normalize_arabic(w) for w in AR_STOPWORDS_FULL}

    tokens = []
    entities = []
    seen_ents = set()

    i = 0
    while i < len(raw_tokens):
        tok = raw_tokens[i]
        norm = normalize_arabic(tok)
        pos = _guess_arabic_pos(tok, norm)
        lemma = light_arabic_lemma(tok) if pos != "PUNCT" else tok
        stem = isri.stem(norm) if pos != "PUNCT" and re.search(r"[\u0600-\u06FF]", norm) else tok
        tokens.append({
            "text": tok,
            "lemma": lemma,
            "stem": stem,
            "pos": pos,
            "tag_explain": POS_EXPLANATIONS.get(pos, pos),
            "is_stop": norm in stops_norm,
            "dep": "-",
        })

        # NER checks
        if norm in AR_PERSON_TITLES and i + 1 < len(raw_tokens):
            ent_text = f"{tok} {raw_tokens[i + 1]}"
            if ent_text not in seen_ents:
                seen_ents.add(ent_text)
                entities.append({"text": ent_text, "label": "PERSON", "label_explain": NER_EXPLANATIONS["PERSON"]})
        elif norm in AR_PERSON_NAMES:
            if tok not in seen_ents:
                seen_ents.add(tok)
                entities.append({"text": tok, "label": "PERSON", "label_explain": NER_EXPLANATIONS["PERSON"]})
        elif norm in AR_ORG_KEYWORDS or any(norm.startswith(k) for k in ("جامع", "شرك", "وزار", "كلي")):
            ent_text = tok
            if i + 1 < len(raw_tokens) and not re.fullmatch(r"[!؟?.،؛]+", raw_tokens[i + 1]):
                ent_text = f"{tok} {raw_tokens[i + 1]}"
            if ent_text not in seen_ents:
                seen_ents.add(ent_text)
                entities.append({"text": ent_text, "label": "ORG", "label_explain": NER_EXPLANATIONS["ORG"]})
        elif norm in AR_LOC_KEYWORDS:
            if tok not in seen_ents:
                seen_ents.add(tok)
                entities.append({"text": tok, "label": "GPE", "label_explain": NER_EXPLANATIONS["GPE"]})
        elif norm in AR_DATE_KEYWORDS or re.fullmatch(r"20[0-9]{2}|19[0-9]{2}", tok):
            if tok not in seen_ents:
                seen_ents.add(tok)
                entities.append({"text": tok, "label": "DATE", "label_explain": NER_EXPLANATIONS["DATE"]})
        elif re.fullmatch(r"[0-9٠-٩]+", tok):
            if tok not in seen_ents:
                seen_ents.add(tok)
                entities.append({"text": tok, "label": "CARDINAL", "label_explain": NER_EXPLANATIONS["CARDINAL"]})
        i += 1

    return {
        "engine": "Hybrid Arabic Morphological & Lexicon Analyzer",
        "language": "ar",
        "tokens": tokens,
        "entities": entities,
    }


def analyze_linguistics(text: str, lang: str | None = None) -> dict:
    """Run POS tagging, lemmatization, stemming, and NER on English or Arabic text."""
    lang = lang or detect_language(text)
    if lang == "ar":
        return _analyze_arabic(text)
    return _analyze_english(text)
