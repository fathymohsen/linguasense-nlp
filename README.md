# 🧠 LinguaSense — Bilingual (EN + AR) Smart Text Tone Analyzer & Next-Word Predictor

> 🌐 **Live Website (GitHub Pages):** https://fathymohsen.github.io/linguasense-nlp/  
> 💻 **GitHub Repository:** https://github.com/fathymohsen/linguasense-nlp

**LinguaSense** is a complete, interactive bilingual (**English + Arabic / Egyptian Colloquial**) Natural Language Processing project designed to cover the entire **NLP Course Syllabus** (`NLP Demystified` Lectures 1–13, `Sessions 1, 2, 4`, and `NLP Question Bank 1`).

> 🌐 **Web Interfaces Included:**
> 1. **Custom Bilingual Website (`docs/` + `server.py`):** Modern responsive UI supporting both **GitHub Pages (Serverless Browser Mode)** and **Full Live Python/PyTorch/spaCy API Mode** (`python server.py` -> `http://localhost:8000`).
> 2. **Streamlit Studio (`app.py`):** Interactive Python dashboard (`streamlit run app.py`).

---

## 🎯 Core Capabilities (القدرات الأساسية للمشروع)

1. **🎭 Tone, Style & Threat Classifier (`6 Classes`)**
   Classifies English or Arabic text (with automatic language detection and confidence scores) into:
   - 😂 **Humor / Laughing (`ضحك / فكاهة`)**
   - 😡 **Shouting / Angry (`زعيق / غضب`)**
   - ⚠️ **Threat / Aggressive (`تهديد / عدواني`)**
   - 🎩 **Formal (`كلام رسمي`)**
   - 💬 **Informal / Casual (`كلام غير رسمي`)**
   - 📄 **Normal / Neutral (`كلام عادي`)**
   - Supports **6 trained models** (`Linear SVM`, `Logistic Regression`, `PyTorch MLP`, `Naive Bayes` on TF-IDF+Regex, plus `BoW` baselines), **explainability** (Regex signals + top contributing n-grams), and **Batch CSV Analysis**.

2. **🔮 Next-Word Predictor & Sentence Autocomplete**
   - Compares a **Statistical Interpolated N-gram LM** (Unigram + Bigram + Trigram) against a **2-Layer PyTorch LSTM Neural Language Model** (`nn.Embedding -> nn.LSTM -> nn.Linear`) for both English and Arabic.
   - Displays Top-5 next-word probabilities and generates multi-word sentence completions.

3. **🔬 NLP Lab & TF-IDF Cosine Search**
   - Step-by-step preprocessing inspector (**Regex Cleaning → Tokenization → Case-folding / Arabic Normalization → Stop-words → Stemming vs Lemmatization**).
   - **POS Tagging & Named Entity Recognition (NER)** using `spaCy (en_core_web_sm)` for English and a Hybrid Morphological + Lexicon Analyzer for Arabic.
   - **TF-IDF + Cosine Similarity** document search returning the Top-5 closest corpus sentences.

---

## 📚 Complete Curriculum Mapping (ربط المشروع بكل محاضرات المنهج)

| Course File in Drive (`NLP Shared`) | Concept Covered | Where Implemented in LinguaSense |
|---|---|---|
| `Session 1` & `NLP_Demystified_1` | NLP Goals, Ambiguity, Rules → Statistical → Neural | Overall Hybrid System (`src/`) + `app.py` |
| `Session 2 - Regular Expressions` | Regex pattern matching, character classes, quantifiers | `src/regex_features.py` (14 tone signals: `ALL CAPS`, `!!!`, `hahaha`/`ههههه`, formal/threat patterns) |
| `Session 4` & `NLP_Demystified_2, 3` | Tokenization, Case-folding, Stop words, Stemming vs Lemmatization | `src/preprocessing.py`, `src/language_utils.py` + Ablation Study |
| `NLP_Demystified_4` | POS Tagging & Named Entity Recognition (NER) | `src/linguistic_analyzer.py` (`spaCy` EN + Hybrid Arabic Analyzer) |
| `NLP_Demystified_5` | Bag-of-Words & Cosine Similarity | `BoW` baselines in `src/train_classifiers.py` + Cosine in `src/similarity_search.py` |
| `NLP_Demystified_6` | TF-IDF & Document Search | Hybrid Word+Char TF-IDF + `SimilaritySearchEngine` |
| `NLP_Demystified_7` | ML Modelling, Cross-Validation, Bias-Variance, F1, Confusion Matrix | `src/train_classifiers.py` (5-fold CV, Test Split, Independent Unseen Stress-Test) |
| `NLP_Demystified_10` | Neural Networks from Scratch / MLP, Backprop, Dropout | `ToneMLP` (PyTorch 3-layer MLP) + Train/Val Loss curves |
| `NLP_Demystified_13` | RNNs / LSTM & Language Models, Perplexity | `NGramLanguageModel` vs `LSTMLanguageModel` (`src/language_models.py`) |
| `NLP Question Bank 1` (Q132) | Why removing stop words can hurt sentiment/tone analysis | Verified experimentally in the **Preprocessing Ablation Study** |

---

## 📊 Achieved Experimental Results (النتائج الفعلية المقاسة)

### 1. Tone Classification (2,116 train/test rows + 60 completely unseen live-demo sentences per language)

| Model | EN Test Macro-F1 | EN Unseen Acc | AR Test Macro-F1 | AR Unseen Acc |
|---|---|---|---|---|
| Naive Bayes (`BoW` Baseline) | 1.0000 | 0.8167 | 1.0000 | 0.8167 |
| Logistic Regression (`BoW` Baseline) | 1.0000 | 0.8000 | 1.0000 | 0.8500 |
| Naive Bayes (`TF-IDF + Regex`) | 1.0000 | 0.9500 | 1.0000 | 0.8667 |
| Logistic Regression (`TF-IDF + Regex`) | 1.0000 | **0.9833** | 1.0000 | 0.9500 |
| Linear SVM (`TF-IDF + Regex`) | 1.0000 | **0.9833** | 1.0000 | **0.9667** |
| PyTorch MLP (`TF-IDF + Regex`) | 1.0000 | **1.0000** | 1.0000 | 0.9167 |

### 2. Preprocessing Ablation Study (Question 132 Proof)

| Configuration | EN Unseen Acc | AR Unseen Acc |
|---|---|---|
| 1. Lowercase + Drop ALL Stopwords | 0.8167 | 0.8333 |
| 2. Lemmatized + Drop ALL Stopwords | 0.8833 | 0.8667 |
| 3. Keep Case + Keep Negations | 0.8333 | 0.8667 |
| 4. Full Hybrid (`Word+Char TF-IDF + Regex`) | **0.9833** | **0.9500** |

### 3. Language Models (N-gram vs PyTorch LSTM)

| Language | Model | Held-out Perplexity (↓) | Top-1 Acc | Top-5 Acc |
|---|---|---|---|---|
| English (`vocab=3,279`) | Statistical N-gram | 43.33 | 44.61% | 55.80% |
| English (`vocab=3,279`) | **PyTorch LSTM** | **37.66** | **45.18%** | 53.77% |
| Arabic (`vocab=1,099`) | Statistical N-gram | 2.23 | 81.44% | 87.06% |
| Arabic (`vocab=1,099`) | **PyTorch LSTM** | **1.77** | **85.38%** | **89.91%** |

---

## 🚀 Setup & How to Run (طريقة التشغيل)

```powershell
# 1. Install dependencies (if not already installed)
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 2. (Optional) Re-generate datasets, re-train all models, and save plots
python run_all.py

# 3. Run automated verification suite
python tests/verify_pipeline.py

# 4. Launch the interactive Web Application
streamlit run app.py
```

---

## 🎓 Doctor Viva Q&A Guide (أسئلة المناقشة المتوقعة وإجاباتها)

### 1. ليه شيل الـ Stop words والـ Lowercasing ممكن يقلل الدقة في تحليل النبرة والمشاعر؟ (سؤال 132 في بنك الأسئلة)
- **الإجابة:** في مهام تصنيف النبرة، كلمات النفي زي `not / never` أو `لا / مش` بتغير معنى الجملة تماماً (مثلاً `"I am NOT happy"`). كمان تحويل كل الحروف لـ lowercase (`Case-folding`) بيضيع إشارة مهمة جداً وهي الـ `ALL CAPS` اللي بتميّز الزعيق بالإنجليزي. في تجربة الـ Ablation بتاعتنا، الدقة على الجمل غير المرئية ارتفعت من **81.67%** (EN) و **83.33%** (AR) إلى **98.33%** و **95.00%** لما احتفظنا بالنفي والـ Regex features.

### 2. إيه الفرق بين Bag-of-Words و TF-IDF، وليه استخدمتوا Character N-grams؟
- **BoW** بيعد تكرار الكلمات بس، فالكلمات الشائعة بتاخد وزن كبير، ومفيش تمثيل للتشابه الجزئي.
- **TF-IDF** بيدي وزن أعلى للكلمات المميزة والنادرة في الجملة (`IDF`).
- إضافة **Character N-grams (`3-5 chars`)** مهم جداً خصوصاً للغة **العربية** والعامية لأنها بتلتقط السوابق واللواحق وجذور الكلمات (`هأذيك / هضربك / سيادتكم`) حتى لو الكلمة نفسها مظهرتش بنفس الصيغة في التدريب.

### 3. إيه الفرق بين Stemming و Lemmatization؟
- **Stemming** (`Porter` / `ISRIStemmer`) بيقص آخر الكلمة بقواعد سريعة فأحياناً بيطلع جذر مش كلمة حقيقية (`Overstemming / Understemming`).
- **Lemmatization** (`spaCy`) بيرجع الكلمة لأصلها اللغوي الصحيح في القاموس بناءً على نوعها النحوي (`POS`). إحنا وفرنا مقارنة حية بين الاتنين في التاب التالتة.

### 4. ليه الموديلات وصلت 100% على الـ Test Split بس 95–98% على الـ Unseen Stress-Test؟
- لأن الـ `Test Split` مأخوذ من نفس توزيع الـ Dataset، بينما الـ **Independent Unseen Stress-Test** مكون من **120 جملة مكتوبة يدوياً بشكل مستقل تماماً** (60 EN + 60 AR) بدون أي تشابه قوالب عشان نقيس التعميم الحقيقي (`Generalization`) ومنع الـ Overfitting — وده بيوضح أهمية إن `TF-IDF + Regex` اتفوق على `BoW` بحوالي **+15% إلى +18%** على الجمل الجديدة!

### 5. إيه ميزة PyTorch LSTM Language Model عن Statistical N-gram، وإيه هو الـ Perplexity؟
- الـ **N-gram** بيعتمد على عدّ الـ Bigram/Trigram بالظبط، فلو جملة جديدة مجاش نفس الترتيب الحرفي قبل كده بيضعف (`Sparsity`).
- الـ **LSTM** بيتعلم **Word Embeddings** وحالة مخفية (`Hidden State`) بتلقط السياق المتسلسل، وده خلاه يحقق **Perplexity أقل** (`37.66` مقابل `43.33` بالإنجليزي، و `1.77` مقابل `2.23` بالعربي).
- الـ **Perplexity** هو مقياس حيرة الموديل في توقع الكلمة الجاية: $\text{PPL} = \exp(\text{CrossEntropyLoss})$، وكل ما يقل معناه الموديل متأكد وأدق في توقعه.
