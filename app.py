"""LinguaSense — Interactive Bilingual (EN + AR) NLP Web Application."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR, CLASS_METADATA, PLOTS_DIR, SYLLABUS_MAPPING, TONE_CLASSES
from src.language_models import LSTMLanguageModel
from src.language_utils import detect_language
from src.linguistic_analyzer import analyze_linguistics
from src.preprocessing import inspect_preprocessing_steps
from src.similarity_search import SimilaritySearchEngine

st.set_page_config(
    page_title="LinguaSense | Bilingual NLP Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS with clean badges & automatic RTL container styling
st.markdown(
    """
    <style>
    .tone-card {
        padding: 1.1rem 1.4rem;
        border-radius: 12px;
        border-left: 6px solid #2563EB;
        background: #F8FAFC;
        margin-bottom: 1rem;
    }
    .rtl-box {
        direction: rtl;
        text-align: right;
        font-family: 'Segoe UI', Tahoma, Arial, sans-serif;
    }
    .ltr-box {
        direction: ltr;
        text-align: left;
    }
    .entity-pill {
        display: inline-block;
        padding: 4px 10px;
        margin: 3px;
        border-radius: 16px;
        font-size: 0.85rem;
        font-weight: 600;
        background: #E0E7FF;
        color: #1E3A8A;
    }
    .pos-pill {
        display: inline-block;
        padding: 4px 8px;
        margin: 3px;
        border-radius: 8px;
        font-size: 0.82rem;
        background: #F1F5F9;
        border: 1px solid #CBD5E1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_resources():
    classifiers = {
        "en": joblib.load(ARTIFACTS_DIR / "classifier_en.joblib"),
        "ar": joblib.load(ARTIFACTS_DIR / "classifier_ar.joblib"),
    }
    ngram_lms = {
        "en": joblib.load(ARTIFACTS_DIR / "lm_ngram_en.joblib"),
        "ar": joblib.load(ARTIFACTS_DIR / "lm_ngram_ar.joblib"),
    }
    lstm_lms = {
        "en": LSTMLanguageModel.load("en"),
        "ar": LSTMLanguageModel.load("ar"),
    }
    search_engines = {
        "en": SimilaritySearchEngine.load("en"),
        "ar": SimilaritySearchEngine.load("ar"),
    }
    metrics = json.loads((ARTIFACTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    return classifiers, ngram_lms, lstm_lms, search_engines, metrics


def resolve_lang(text: str, mode: str) -> str:
    if mode == "English":
        return "en"
    if mode == "العربية":
        return "ar"
    return detect_language(text)


def render_text_box(text: str, lang: str) -> str:
    cls = "rtl-box" if lang == "ar" else "ltr-box"
    return f'<div class="{cls}" style="font-size:1.05rem; padding:8px 12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">{text}</div>'


# Quick demo presets
EN_DEMOS = {
    "😂 Humor (EN)": "Hahaha my code compiled on the first try and now I'm suspicious 😂",
    "😡 Shouting (EN)": "WHY DID YOU DELETE THE PROJECT FILES RIGHT BEFORE THE DEADLINE?!",
    "⚠️ Threat (EN)": "If you leak that data I will hunt you down and ruin your career.",
    "🎩 Formal (EN)": "Dear Professor, please find attached our finalized research report for your review.",
    "💬 Informal (EN)": "Hey bro, wanna grab some coffee after class and chill for a bit?",
    "📄 Normal (EN)": "The university library opens at eight AM and closes at nine PM on weekdays.",
}

AR_DEMOS = {
    "😂 ضحك (AR)": "هههههه الكود اشتغل من اول مرة وانا دلوقتي شاكك ان فيه مصيبة 😂",
    "😡 زعيق (AR)": "كفاية بقى!! انتو ازاي مسحتوا المشروع كله قبل التسليم بساعتين!!",
    "⚠️ تهديد (AR)": "خلي بالك من نفسك لو قربت من المكان ده تاني هتندم طول عمرك.",
    "🎩 رسمي (AR)": "السيد الأستاذ الدكتور، نرجو من سيادتكم التكرم بالموافقة على موعد المناقشة المقترح.",
    "💬 غير رسمي (AR)": "ازيك يا صاحبي عامل ايه؟ تيجي نشرب قهوة بعد السكشن؟",
    "📄 عادي (AR)": "تقع مدينة الإسكندرية على ساحل البحر الأبيض المتوسط في شمال مصر.",
}

try:
    classifiers, ngram_lms, lstm_lms, search_engines, metrics = load_resources()
except Exception as exc:
    st.error(f"Could not load trained models from `{ARTIFACTS_DIR}`. Please run `python run_all.py` first.\n\nDetails: {exc}")
    st.stop()

# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.title("🧠 LinguaSense NLP")
    st.caption("Bilingual Tone Analyzer & Next-Word Predictor (EN + AR)")

    lang_mode = st.radio(
        "🌐 Language Mode / لغة الإدخال",
        ["Auto-Detect / تلقائي", "English", "العربية"],
        index=0,
    )

    st.divider()
    st.subheader("⚡ Quick Demo Inputs")
    if "tone_input" not in st.session_state:
        st.session_state["tone_input"] = EN_DEMOS["😂 Humor (EN)"]
    if "lm_input_en" not in st.session_state:
        st.session_state["lm_input_en"] = "Natural language processing is"
    if "lm_input_ar" not in st.session_state:
        st.session_state["lm_input_ar"] = "معالجة اللغات الطبيعية هي"

    st.caption("English Samples:")
    cols_en = st.columns(2)
    for idx, (label, sample) in enumerate(EN_DEMOS.items()):
        if cols_en[idx % 2].button(label, key=f"demo_en_{idx}", use_container_width=True):
            st.session_state["tone_input"] = sample

    st.caption("عينات عربية:")
    cols_ar = st.columns(2)
    for idx, (label, sample) in enumerate(AR_DEMOS.items()):
        if cols_ar[idx % 2].button(label, key=f"demo_ar_{idx}", use_container_width=True):
            st.session_state["tone_input"] = sample

    st.divider()
    with st.expander("📚 Course Syllabus Coverage", expanded=False):
        for item in SYLLABUS_MAPPING:
            st.markdown(f"**{item['lecture']}**\n- *{item['concept']}*\n- {item['implementation']}")

# ==============================================================================
# MAIN HEADER & TABS
# ==============================================================================
st.markdown("## 🧠 LinguaSense — Smart Text Tone Analyzer & Next-Word Predictor")
st.caption("نظام ذكي ثنائي اللغة (عربي + إنجليزي) لتحليل نبرة ونوع الكلام، التنبؤ بالكلمة القادمة، والتحليل اللغوي الشامل")

tab1, tab2, tab3, tab4 = st.tabs([
    "🎭 Tone & Speech Classifier | تصنيف نوع الكلام",
    "🔮 Next-Word Predictor | التنبؤ بالكلمة وإكمال الجمل",
    "🔬 NLP Lab & Search | التحليل اللغوي والبحث بالتشابه",
    "📊 Evaluation & Benchmarks | تقييم النماذج والمنهج",
])

# ==============================================================================
# TAB 1: TONE & SPEECH CLASSIFIER
# ==============================================================================
with tab1:
    col_in, col_cfg = st.columns([3, 1.3])
    with col_in:
        user_text = st.text_area(
            "Enter English or Arabic text / اكتب جملة بالعربي أو الإنجليزي:",
            key="tone_input",
            height=110,
        )
    with col_cfg:
        detected_lang = resolve_lang(user_text, lang_mode)
        st.info(f"**Active Language:** {'العربية (AR)' if detected_lang == 'ar' else 'English (EN)'}")
        bundle = classifiers[detected_lang]
        selected_model = st.selectbox("Select Model / اختر النموذج:", bundle.available_models, index=0)

    if user_text.strip():
        pred = bundle.predict(user_text, model_name=selected_model)
        meta = CLASS_METADATA[pred["label"]]

        c1, c2 = st.columns([1.2, 1.8])
        with c1:
            st.markdown(
                f"""
                <div class="tone-card" style="border-left-color: {meta['color']};">
                    <div style="font-size:0.9rem; color:#475569;">Predicted Speech Type / نوع الكلام المتوقع</div>
                    <div style="font-size:1.85rem; font-weight:700; margin:4px 0;">
                        {meta['emoji']} {meta['en']} — {meta['ar']}
                    </div>
                    <div style="font-size:1.05rem; font-weight:600; color:{meta['color']};">
                        Confidence: {pred['confidence']:.2f}%
                    </div>
                    <div style="font-size:0.88rem; color:#334155; margin-top:6px;">
                        {meta['desc_en']}<br/>{meta['desc_ar']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Input Preview:**")
            st.markdown(render_text_box(user_text, detected_lang), unsafe_allow_html=True)

        with c2:
            prob_rows = []
            for cls_name in TONE_CLASSES:
                m = CLASS_METADATA[cls_name]
                prob_rows.append({
                    "Class": f"{m['emoji']} {m[detected_lang]}",
                    "Probability (%)": round(pred["probabilities"][cls_name] * 100, 2),
                    "Color": m["color"],
                })
            df_prob = pd.DataFrame(prob_rows).sort_values("Probability (%)", ascending=True)
            fig = px.bar(
                df_prob,
                x="Probability (%)",
                y="Class",
                orientation="h",
                color="Class",
                color_discrete_sequence=df_prob["Color"].tolist(),
                text="Probability (%)",
                title="Class Confidence Distribution / توزيع الاحتمالات",
            )
            fig.update_layout(showlegend=False, height=300, margin=dict(l=10, r=10, t=40, b=10), xaxis_range=[0, 105])
            st.plotly_chart(fig, use_container_width=True)

        # Explainability section
        with st.expander("🔍 Why this prediction? (Regex Signals + Top Contributing Features)", expanded=True):
            exp = bundle.explain_prediction(user_text)
            ex_c1, ex_c2 = st.columns(2)
            with ex_c1:
                st.markdown("**Session 2 — Regex Tone Signals Detected:**")
                rx_vals = {k: v for k, v in exp["regex"]["features"].items() if v > 0}
                if rx_vals:
                    st.json(rx_vals)
                else:
                    st.caption("No special regex tone markers triggered (neutral punctuation/casing).")
            with ex_c2:
                st.markdown("**Top Contributing N-gram / Feature Weights:**")
                if exp["top_contributing_features"]:
                    st.dataframe(pd.DataFrame(exp["top_contributing_features"]), use_container_width=True, hide_index=True)
                else:
                    st.caption("Contributions below display threshold.")

    st.divider()
    with st.expander("📂 Batch Text Analysis / تحليل مجموعة جمل دفعة واحدة (Paste Lines or Upload CSV)"):
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            batch_lines = st.text_area(
                "Paste multiple lines (one sentence per line):",
                value="Hahaha that was hilarious!\nSTOP YELLING AT ME!!\nDear Sir, please review the attached document.\nههههه موتني ضحك والله\nخلي بالك من نفسك لو قربت تاني هتندم\nمتقلقش يا صاحبي هنتقابل بكرة",
                height=150,
            )
        with b_col2:
            uploaded = st.file_uploader("Or upload CSV with a `text` column", type=["csv"])

        if st.button("🚀 Run Batch Classification"):
            if uploaded is not None:
                df_in = pd.read_csv(uploaded)
                texts_batch = df_in["text"].dropna().astype(str).tolist()
            else:
                texts_batch = [ln.strip() for ln in batch_lines.splitlines() if ln.strip()]

            out_rows = []
            for txt in texts_batch:
                lg = resolve_lang(txt, lang_mode)
                b = classifiers[lg]
                p = b.predict(txt, model_name=selected_model if selected_model in b.available_models else b.available_models[0])
                out_rows.append({
                    "text": txt,
                    "lang": lg.upper(),
                    "predicted_tone": p["display"],
                    "label": p["label"],
                    "confidence_%": p["confidence"],
                })
            df_out = pd.DataFrame(out_rows)
            st.dataframe(df_out, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download Labeled CSV",
                data=df_out.to_csv(index=False).encode("utf-8-sig"),
                file_name="linguasense_batch_predictions.csv",
                mime="text/csv",
            )

# ==============================================================================
# TAB 2: NEXT-WORD PREDICTOR & AUTOCOMPLETE
# ==============================================================================
with tab2:
    st.markdown("### 🔮 Lecture 13: RNN / LSTM Neural Language Model vs Statistical N-gram")
    lm_col1, lm_col2 = st.columns([2.5, 1.2])
    with lm_col1:
        default_lm = st.session_state["lm_input_ar"] if lang_mode == "العربية" else st.session_state["lm_input_en"]
        lm_prompt = st.text_input("Type the beginning of a sentence / اكتب بداية الجملة:", value=default_lm)
    with lm_col2:
        num_gen = st.slider("Autocomplete length (words)", min_value=2, max_value=12, value=6)
        temp = st.slider("Sampling Temperature", min_value=0.4, max_value=1.5, value=0.8, step=0.1)

    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    if p_col1.button("EN: Natural language processing is"):
        lm_prompt = "Natural language processing is"
    if p_col2.button("EN: Thank you very much for"):
        lm_prompt = "Thank you very much for"
    if p_col3.button("AR: معالجة اللغات الطبيعية هي"):
        lm_prompt = "معالجة اللغات الطبيعية هي"
    if p_col4.button("AR: أنا ذاهب إلى الجامعة"):
        lm_prompt = "أنا ذاهب إلى الجامعة"

    if lm_prompt.strip():
        lm_lang = resolve_lang(lm_prompt, lang_mode)
        ng_model = ngram_lms[lm_lang]
        ls_model = lstm_lms[lm_lang]

        st.info(f"**Active LM Language:** {'العربية (AR)' if lm_lang == 'ar' else 'English (EN)'}")

        ng_preds = ng_model.predict_next(lm_prompt, top_k=5)
        ls_preds = ls_model.predict_next(lm_prompt, top_k=5, temperature=temp)

        c_lstm, c_ng = st.columns(2)
        with c_lstm:
            st.subheader("🧠 PyTorch LSTM Predictions (Top-5)")
            df_ls = pd.DataFrame(ls_preds)
            fig_ls = px.bar(df_ls.iloc[::-1], x="prob", y="word", orientation="h", text="prob",
                            color_discrete_sequence=["#2563EB"], labels={"prob": "Probability (%)", "word": "Next Word"})
            fig_ls.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_ls, use_container_width=True)

            ls_comp = ls_model.autocomplete(lm_prompt, num_words=num_gen, temperature=temp)
            st.markdown("**LSTM Sentence Completion:**")
            st.markdown(render_text_box(ls_comp, lm_lang), unsafe_allow_html=True)

        with c_ng:
            st.subheader("📐 Statistical N-gram Predictions (Top-5)")
            df_ng = pd.DataFrame(ng_preds)
            fig_ng = px.bar(df_ng.iloc[::-1], x="prob", y="word", orientation="h", text="prob",
                            color_discrete_sequence=["#64748B"], labels={"prob": "Probability (%)", "word": "Next Word"})
            fig_ng.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_ng, use_container_width=True)

            ng_comp = ng_model.autocomplete(lm_prompt, num_words=num_gen)
            st.markdown("**N-gram Sentence Completion:**")
            st.markdown(render_text_box(ng_comp, lm_lang), unsafe_allow_html=True)

# ==============================================================================
# TAB 3: NLP LAB & COSINE SIMILARITY SEARCH
# ==============================================================================
with tab3:
    st.markdown("### 🔬 Preprocessing Pipeline, POS/NER (Lec 3–4) & Cosine Search (Lec 5–6)")
    lab_text = st.text_input(
        "Analyze any English or Arabic sentence / حلّل أي جملة:",
        value="Dr. Ahmed is NOT running slowly at Cairo University today!" if lang_mode != "العربية" else "الدكتور أحمد يدرس معالجة اللغات الطبيعية في جامعة القاهرة اليوم!",
    )

    if lab_text.strip():
        lab_lang = resolve_lang(lab_text, lang_mode)
        steps = inspect_preprocessing_steps(lab_text, lang=lab_lang)
        ling = analyze_linguistics(lab_text, lang=lab_lang)

        st.subheader("1️⃣ Basic Preprocessing Stages (Lec 2, 3 & Session 4)")
        stage_df = pd.DataFrame([
            {"Stage": "1. Raw Input", "Output": steps["raw"]},
            {"Stage": "2. Regex Cleaned", "Output": steps["regex_cleaned"]},
            {"Stage": "3. Tokenized", "Output": " | ".join(steps["tokens"])},
            {"Stage": "4. Stop-words Removed (Negations Kept)", "Output": " | ".join(steps["no_stopwords"])},
            {"Stage": "5A. Stemming (Porter / ISRI)", "Output": " | ".join(steps["stemmed"])},
            {"Stage": "5B. Lemmatization (spaCy / Arabic Light)", "Output": " | ".join(steps["lemmatized"])},
        ])
        st.dataframe(stage_df, use_container_width=True, hide_index=True)

        st.subheader(f"2️⃣ POS Tagging & Named Entity Recognition — Engine: `{ling['engine']}`")
        pos_html = " ".join(
            f'<span class="pos-pill"><b>{t["text"]}</b> → <code>{t["pos"]}</code> <small>({t["lemma"]})</small></span>'
            for t in ling["tokens"]
        )
        st.markdown(f'<div class="{"rtl-box" if lab_lang == "ar" else "ltr-box"}">{pos_html}</div>', unsafe_allow_html=True)

        with st.expander("View Full Token Linguistic Table (Lemma, Stem, POS, Stopword)"):
            st.dataframe(pd.DataFrame(ling["tokens"]), use_container_width=True, hide_index=True)

        st.markdown("**Detected Named Entities (NER):**")
        if ling["entities"]:
            ent_html = " ".join(
                f'<span class="entity-pill">{e["text"]} — {e["label"]} ({e["label_explain"]})</span>'
                for e in ling["entities"]
            )
            st.markdown(ent_html, unsafe_allow_html=True)
        else:
            st.caption("No named entities detected in this sentence.")

        st.subheader("3️⃣ TF-IDF + Cosine Similarity Search (Lec 5 & 6)")
        hits = search_engines[lab_lang].search(lab_text, top_k=5)
        st.dataframe(
            pd.DataFrame([
                {
                    "Rank": i + 1,
                    "Matched Corpus Sentence": h["text"],
                    "Tone Class": h["label_display"],
                    "Cosine Similarity (%)": h["similarity"],
                    "Overlapping Terms": ", ".join(h["matched_terms"]),
                }
                for i, h in enumerate(hits)
            ]),
            use_container_width=True,
            hide_index=True,
        )

# ==============================================================================
# TAB 4: EVALUATION & BENCHMARKS
# ==============================================================================
with tab4:
    st.markdown("### 📊 Experimental Benchmarks & Curriculum Alignment")
    bench_lang = st.radio("Select Benchmark Language:", ["en", "ar"], format_func=lambda x: "English (EN)" if x == "en" else "العربية (AR)", horizontal=True)
    clf_m = metrics["classifiers"][bench_lang]
    lm_m = metrics["language_models"][bench_lang]

    st.subheader("1️⃣ Tone Classifier Comparison (5-Fold CV, Test Split & Independent Unseen Stress-Test)")
    df_models = pd.DataFrame(clf_m["models"])
    st.dataframe(df_models, use_container_width=True, hide_index=True)

    c_p1, c_p2 = st.columns(2)
    with c_p1:
        st.image(str(PLOTS_DIR / f"model_comparison_{bench_lang}.png"), caption=f"Model Comparison ({bench_lang.upper()})")
    with c_p2:
        st.image(str(PLOTS_DIR / f"confusion_matrix_{bench_lang}.png"), caption=f"Confusion Matrix ({bench_lang.upper()})")

    st.subheader("2️⃣ Preprocessing Ablation Study (Question 132: Stop-word Removal & Case-Folding Risk)")
    col_ab1, col_ab2 = st.columns([1.1, 1.3])
    with col_ab1:
        st.dataframe(pd.DataFrame(clf_m["ablation"]), use_container_width=True, hide_index=True)
        st.caption("Removing negation stop words ('not', 'لا', 'مش') and lowercasing ALL CAPS drops tone/sentiment accuracy.")
    with col_ab2:
        st.image(str(PLOTS_DIR / "ablation_preprocessing.png"), caption="Ablation Study across EN & AR")

    st.subheader("3️⃣ Neural Curves (PyTorch MLP & LSTM) + Language Model Perplexity (Lec 10 & 13)")
    c_lm1, c_lm2 = st.columns([1.1, 1.3])
    with c_lm1:
        lm_df = pd.DataFrame([
            {"Language": "EN", "Model": "Statistical N-gram", **metrics["language_models"]["en"]["ngram"]},
            {"Language": "EN", "Model": "PyTorch LSTM", **metrics["language_models"]["en"]["lstm"]},
            {"Language": "AR", "Model": "Statistical N-gram", **metrics["language_models"]["ar"]["ngram"]},
            {"Language": "AR", "Model": "PyTorch LSTM", **metrics["language_models"]["ar"]["lstm"]},
        ])
        st.dataframe(lm_df, use_container_width=True, hide_index=True)

        # MLP Bias-Variance curve
        hist = clf_m["mlp_history"]
        fig_mlp = go.Figure()
        fig_mlp.add_trace(go.Scatter(y=hist["train_loss"], mode="lines+markers", name="Train Loss"))
        fig_mlp.add_trace(go.Scatter(y=hist["val_loss"], mode="lines+markers", name="Val Loss"))
        fig_mlp.update_layout(title=f"PyTorch MLP Bias-Variance Loss Curve ({bench_lang.upper()})",
                              xaxis_title="Epoch", yaxis_title="Cross-Entropy Loss", height=290)
        st.plotly_chart(fig_mlp, use_container_width=True)
    with c_lm2:
        st.image(str(PLOTS_DIR / "lm_perplexity_comparison.png"), caption="N-gram vs PyTorch LSTM Perplexity & Top-5 Accuracy")
