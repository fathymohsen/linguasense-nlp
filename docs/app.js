/* LinguaSense Clean & Simple Dual-Mode App */

let API_ONLINE = false;
let BUNDLE = null;
let LANG_MODE = "auto";
let LM_ENGINE = "lstm";

async function init() {
  bindEvents();

  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 500);
    const res = await fetch("/api/health", { signal: ctrl.signal });
    API_ONLINE = res.ok;
    clearTimeout(timer);
  } catch (_) {
    API_ONLINE = false;
  }

  try {
    const res = await fetch("./model_bundle.json");
    BUNDLE = await res.json();
  } catch (err) {
    console.error("Failed to load model_bundle.json", err);
  }

  await runClassify();
  await runPredict();
}

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });

  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".lang-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      LANG_MODE = btn.dataset.lang;
      runClassify();
      runPredict();
    });
  });

  document.querySelectorAll(".mini-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mini-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      LM_ENGINE = btn.dataset.lm;
      runPredict();
    });
  });

  document.querySelectorAll("#tone-demos .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("tone-input").value = btn.dataset.text;
      runClassify();
    });
  });

  document.querySelectorAll("#lm-demos .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("lm-input").value = btn.dataset.prompt;
      runPredict();
    });
  });

  document.getElementById("btn-classify").addEventListener("click", runClassify);
  document.getElementById("btn-predict").addEventListener("click", runPredict);
}

// ============================================================================
// LANGUAGE & TEXT HELPERS
// ============================================================================
function detectLanguage(text) {
  if (LANG_MODE === "en" || LANG_MODE === "ar") return LANG_MODE;
  const ar = (text.match(/[\u0600-\u06FF]/g) || []).length;
  const en = (text.match(/[A-Za-z]/g) || []).length;
  return ar > 0 && ar >= en ? "ar" : "en";
}

function normalizeArabic(text, stripTashkeel = true, normLetters = true, collapseElong = true) {
  let s = text || "";
  if (stripTashkeel) s = s.replace(/[\u064B-\u065F\u0670\u0640]/g, "");
  if (normLetters) {
    s = s.replace(/[أإآٱ]/g, "ا").replace(/ى/g, "ي").replace(/ة/g, "ه").replace(/ؤ/g, "و").replace(/ئ/g, "ي");
  }
  if (collapseElong) s = s.replace(/(.)\1{2,}/g, "$1$1");
  return s;
}

function extractRegexFeatures(text) {
  const raw = text || "";
  const cleanAr = raw.replace(/[\u064B-\u065F\u0670\u0640]/g, "");
  const asciiLetters = (raw.match(/[A-Za-z]/g) || []).length;
  const asciiUpper = (raw.match(/[A-Z]/g) || []).length;
  const uppercaseRatio = asciiLetters > 0 ? asciiUpper / asciiLetters : 0;
  const allCapsWords = (raw.match(/\b[A-Z]{2,}\b/g) || []).length;
  const exclCount = Math.min((raw.match(/!/g) || []).length, 5) / 5.0;
  const repExcl = /!{2,}/.test(raw) ? 1.0 : 0.0;
  const qExcl = Math.min((raw.match(/\?!|!\?/g) || []).length, 3) / 3.0;
  const elongCount = Math.min((cleanAr.match(/(.)\1{2,}/gu) || []).length, 4) / 4.0;

  const reLaugh = /(h+a+h+a+|h+e+h+e+|\b(lol|lmao|rofl|lmfao|haha|hehe|hilarious|joke|kidding|comedy|meme|funny|laughing|punchline)\b|ه{3,}|خ{3,}|ضحك|نكته|نكتة|مسخره|مسخرة|فصلتني|هموت من الضحك|موتني ضحك|هههه|ههه|كوميدي|هزار|بهزر|[😂🤣😆😹😜])/giu;
  const reFormal = /(\b(dear|sincerely|regards|respectfully|hereby|therefore|attached|pursuant|kindly|apologize|committee|request|furthermore|accordingly|concerning|esteemed|chairperson|prof|dr|madam|sir)\b|سيادتكم|حضراتكم|المحترم|الموقر|تتشرف|نود|احاطة|إحاطة|التكرم|الموافقة|الموافقه|تحية طيبة|تحيه طيبه|وتفضلوا|المقدم|الأستاذ الدكتور|الاستاذ الدكتور|السيد|معالي|يرجى العلم|نرجو منكم|خالص التقدير|مرفق لسيادتكم|السادة)/giu;
  const reInformal = /(\b(bro|dude|man|hey|sup|wanna|gonna|kinda|sorta|ngl|tbh|btw|idk|omg|u|ur|ya|chill|vibe|hang out|no worries|what's up|gotta|ain't|bruh|mate|bestie|totally)\b|يا اسطى|يا صاحبي|يا معلم|يا عم|يا زميلي|ازيك|عامل ايه|فينك|خالص|اوي|قوي|كده|بص|عشان|علشان|جامد|متقلقش|تعالى|هنتقابل|طب|يعني|النهارده|يلا بينا|بجد)/giu;
  const reThreat = /(\b(kill|hurt|destroy|ruin|regret|watch your back|pay for|punch|beat|smash|break your|coming for you|dead meat|warn|consequences|else|suffer|crush you|hunt you down|end you)\b|هأذيك|هاذيك|هضربك|هتندم|هموتك|هقتلك|هدمرك|هنتقم|خلي بالك من نفسك|هتشوف|مش هسيبك|هكسر|هخرب|حسابك|تهديد|لو قربت|عواقب|هدفعك التمن|هزعلك|اخر تحذير|مستنيك برا)/giu;
  const reAnger = /(\b(shut up|idiot|stupid|furious|sick of|nonsense|enough|ridiculous|unacceptable|stop it|leave me alone|how dare|what is wrong)\b|كفايه|كفاية|زهقت|قرف|اخرس|مبتفهمش|غبي|حرام عليكم|استهبال|بطل|قلتلك مية مرة|اسكت|مقرف|تعبان|مستفز|فاشل|ايه الهبل)/giu;

  const tokens = cleanAr.match(/[A-Za-z0-9']+|[\u0600-\u06FF]+/g) || [];
  const avgLen = tokens.length ? tokens.reduce((a, t) => a + t.length, 0) / tokens.length : 0;
  const punctCount = (raw.match(/[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~؟،؛]/g) || []).length;

  return [
    uppercaseRatio,
    Math.min(allCapsWords, 6) / 6.0,
    exclCount,
    repExcl,
    qExcl,
    elongCount,
    Math.min((cleanAr.match(reLaugh) || []).length, 3) / 3.0,
    Math.min((cleanAr.match(reFormal) || []).length, 3) / 3.0,
    Math.min((cleanAr.match(reInformal) || []).length, 3) / 3.0,
    Math.min((cleanAr.match(reThreat) || []).length, 3) / 3.0,
    Math.min((cleanAr.match(reAnger) || []).length, 3) / 3.0,
    Math.min(tokens.length, 30) / 30.0,
    Math.min(avgLen, 10) / 10.0,
    Math.min(punctCount / Math.max(raw.length, 1), 0.5) * 2.0,
  ];
}

// ============================================================================
// TONE CLASSIFIER
// ============================================================================
function classifyLocal(text, lang) {
  const clf = BUNDLE.classifiers[lang];
  const classes = clf.classes;
  const scores = [...clf.intercept];
  const contribs = [];

  const normWordText = lang === "ar" ? normalizeArabic(text, true, true, true) : text.toLowerCase();
  const wToks = normWordText.match(/[\u0600-\u06FFa-zA-Z0-9_]+|[!؟?]+/g) || [];
  const wordGrams = [];
  for (let i = 0; i < wToks.length; i++) {
    wordGrams.push(wToks[i]);
    if (i + 1 < wToks.length) wordGrams.push(`${wToks[i]} ${wToks[i + 1]}`);
  }
  const wCounts = {};
  wordGrams.forEach((g) => { if (clf.word_tfidf[g]) wCounts[g] = (wCounts[g] || 0) + 1; });
  let wNormSq = 0;
  const wVec = {};
  Object.entries(wCounts).forEach(([g, c]) => {
    const val = (1 + Math.log(c)) * clf.word_tfidf[g].idf;
    wVec[g] = val;
    wNormSq += val * val;
  });
  const wNorm = Math.sqrt(wNormSq) || 1;

  const normCharText = lang === "ar" ? normalizeArabic(text, true, true, true) : text;
  const cCounts = {};
  normCharText.split(/\s+/).filter(Boolean).forEach((w) => {
    const padded = ` ${w} `;
    for (let n = 3; n <= 5; n++) {
      for (let i = 0; i <= padded.length - n; i++) {
        const ng = padded.slice(i, i + n);
        if (clf.char_tfidf[ng]) cCounts[ng] = (cCounts[ng] || 0) + 1;
      }
    }
  });
  let cNormSq = 0;
  const cVec = {};
  Object.entries(cCounts).forEach(([g, c]) => {
    const val = (1 + Math.log(c)) * clf.char_tfidf[g].idf;
    cVec[g] = val;
    cNormSq += val * val;
  });
  const cNorm = Math.sqrt(cNormSq) || 1;

  Object.entries(wVec).forEach(([g, v]) => {
    const nv = v / wNorm;
    const weights = clf.word_tfidf[g].w;
    for (let c = 0; c < classes.length; c++) scores[c] += nv * weights[c];
    contribs.push({ feature: g, nv, weights });
  });
  Object.entries(cVec).forEach(([g, v]) => {
    const nv = v / cNorm;
    const weights = clf.char_tfidf[g].w;
    for (let c = 0; c < classes.length; c++) scores[c] += nv * weights[c];
    contribs.push({ feature: `char:"${g}"`, nv, weights });
  });

  const rxRaw = extractRegexFeatures(text);
  const rxScaled = rxRaw.map((v, i) => (v / (clf.regex.scale[i] || 1)) * clf.regex.weight);
  for (let i = 0; i < rxScaled.length; i++) {
    for (let c = 0; c < classes.length; c++) scores[c] += rxScaled[i] * clf.regex.coef[i][c];
  }

  const maxS = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(s - maxS));
  const sumExps = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((e) => e / sumExps);

  let bestIdx = 0;
  probs.forEach((p, idx) => { if (p > probs[bestIdx]) bestIdx = idx; });
  const bestLabel = classes[bestIdx];

  const probMap = {};
  classes.forEach((cls, idx) => { probMap[cls] = Number(probs[idx].toFixed(4)); });

  const topFeatures = contribs
    .map((item) => ({ feature: item.feature, contribution: Number((item.nv * item.weights[bestIdx]).toFixed(3)) }))
    .filter((x) => x.contribution > 0.01)
    .sort((a, b) => b.contribution - a.contribution)
    .slice(0, 6);

  return {
    language: lang,
    prediction: { label: bestLabel, confidence: Number((probs[bestIdx] * 100).toFixed(2)), probabilities: probMap },
    explanation: { top_contributing_features: topFeatures },
  };
}

function quickPosLocal(text, lang) {
  const isAr = lang === "ar";
  const tokens = text.match(isAr ? /[\u0600-\u06FF]+|[A-Za-z0-9]+/g : /[A-Za-z0-9']+/g) || [];
  const stops = isAr
    ? new Set(["من", "الي", "على", "في", "مع", "هذا", "هذه", "هو", "هي", "و", "ان", "لو", "ده", "دي"])
    : new Set(["the", "is", "are", "a", "an", "and", "or", "in", "on", "at", "to", "of", "for", "with"]);
  return tokens.slice(0, 14).map((t) => {
    const low = isAr ? normalizeArabic(t) : t.toLowerCase();
    let pos = "NOUN";
    if (stops.has(low)) pos = "ADP/DET";
    else if (["not", "لا", "لم", "مش"].includes(low)) pos = "PART";
    else if (/(ing|ed)$/.test(low) || ["is", "are", "يدرس", "يعمل", "اشتغل"].includes(low)) pos = "VERB";
    else if (/^[A-Z][a-z]+$/.test(t)) pos = "PROPN";
    return { text: t, pos };
  });
}

async function runClassify() {
  const inputEl = document.getElementById("tone-input");
  const text = inputEl.value.trim();
  if (!text) return;

  let data;
  let posTokens = [];

  if (API_ONLINE) {
    const [clfRes, anRes] = await Promise.all([
      fetch("/api/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, lang_mode: LANG_MODE, model_name: "Linear SVM (TF-IDF + Regex)" }),
      }),
      fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, lang_mode: LANG_MODE }),
      }),
    ]);
    data = await clfRes.json();
    const anData = await anRes.json();
    posTokens = anData.linguistics.tokens || [];
  } else if (BUNDLE) {
    const lg = detectLanguage(text);
    data = classifyLocal(text, lg);
    posTokens = quickPosLocal(text, lg);
  } else {
    return;
  }

  const lang = data.language;
  inputEl.dir = lang === "ar" ? "rtl" : "ltr";
  document.getElementById("tone-lang-tag").textContent = lang === "ar" ? "العربية" : "English";

  const pred = data.prediction;
  const meta = BUNDLE.class_metadata[pred.label];
  const card = document.getElementById("tone-result-card");
  card.style.borderTopColor = meta.color;

  document.getElementById("res-emoji").textContent = meta.emoji;
  document.getElementById("res-ar").textContent = meta.ar;
  document.getElementById("res-en").textContent = meta.en;
  document.getElementById("res-conf").textContent = `${pred.confidence.toFixed(1)}%`;

  // Render clean CSS probability bars sorted descending
  const barsEl = document.getElementById("prob-bars");
  barsEl.innerHTML = "";
  const sorted = BUNDLE.tone_classes
    .map((cls) => ({ cls, pct: (pred.probabilities[cls] || 0) * 100, m: BUNDLE.class_metadata[cls] }))
    .sort((a, b) => b.pct - a.pct);

  sorted.forEach(({ pct, m }) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span class="bar-label">${m.emoji} ${lang === "ar" ? m.ar : m.en}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%; background:${m.color};"></div></div>
      <span class="bar-pct">${pct.toFixed(1)}%</span>
    `;
    barsEl.appendChild(row);
  });

  // Optional Details Drawer
  const expEl = document.getElementById("explain-pills");
  expEl.innerHTML = "";
  const feats = data.explanation.top_contributing_features || [];
  if (feats.length === 0) {
    expEl.innerHTML = '<span class="pill">تحليل عام متوازن</span>';
  } else {
    feats.forEach((f) => {
      const s = document.createElement("span");
      s.className = "pill";
      s.textContent = `${f.feature} (+${f.contribution})`;
      expEl.appendChild(s);
    });
  }

  const posEl = document.getElementById("pos-pills");
  posEl.innerHTML = "";
  posEl.dir = lang === "ar" ? "rtl" : "ltr";
  posTokens.slice(0, 14).forEach((t) => {
    const s = document.createElement("span");
    s.className = "pill";
    s.innerHTML = `<b>${escapeHtml(t.text)}</b> (${t.pos})`;
    posEl.appendChild(s);
  });
}

// ============================================================================
// NEXT-WORD PREDICTOR
// ============================================================================
function lookupLstmLocal(tokens, lang) {
  const tbl = BUNDLE.language_models[lang].lstm;
  for (let len = Math.min(tokens.length, 4); len >= 1; len--) {
    const key = tokens.slice(-len).join(" ");
    if (tbl.contexts[key]) return tbl.contexts[key];
  }
  return tbl.fallback;
}

function lookupNgramLocal(tokens, lang) {
  const ng = BUNDLE.language_models[lang].ngram;
  if (tokens.length >= 2) {
    const triKey = `${tokens[tokens.length - 2]} ${tokens[tokens.length - 1]}`;
    if (ng.trigrams[triKey]) return ng.trigrams[triKey];
  }
  if (tokens.length >= 1) {
    const biKey = tokens[tokens.length - 1];
    if (ng.bigrams[biKey]) return ng.bigrams[biKey];
  }
  return ng.unigrams.slice(0, 6);
}

function predictLocal(prompt, lang) {
  const clean = lang === "ar" ? normalizeArabic(prompt, true, false, true) : prompt.toLowerCase();
  const toks = clean.match(lang === "ar" ? /[\u0600-\u06FF0-9]+/g : /[a-z0-9']+/g) || [];
  const fn = LM_ENGINE === "lstm" ? lookupLstmLocal : lookupNgramLocal;
  const preds = fn(toks, lang).slice(0, 5).map((x) => ({ word: x.w, prob: x.p }));

  const seq = [...toks];
  for (let i = 0; i < 6; i++) {
    const cands = fn(seq, lang);
    const pick = cands.find((c) => c.w !== seq[seq.length - 1]) || cands[0];
    if (pick) seq.push(pick.w);
  }
  return { language: lang, predictions: preds, completion: seq.join(" ") };
}

async function runPredict() {
  const inp = document.getElementById("lm-input");
  const prompt = inp.value.trim();
  if (!prompt) return;

  let out;
  if (API_ONLINE) {
    const res = await fetch("/api/predict-next", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, lang_mode: LANG_MODE, num_words: 6, temperature: 0.8 }),
    });
    const d = await res.json();
    const chosen = d[LM_ENGINE];
    out = { language: d.language, predictions: chosen.predictions, completion: chosen.completion };
  } else if (BUNDLE) {
    out = predictLocal(prompt, detectLanguage(prompt));
  } else {
    return;
  }

  const isAr = out.language === "ar";
  inp.dir = isAr ? "rtl" : "ltr";

  const pillsBox = document.getElementById("next-word-pills");
  pillsBox.innerHTML = "";
  pillsBox.dir = isAr ? "rtl" : "ltr";
  out.predictions.forEach((p) => {
    const btn = document.createElement("button");
    btn.className = "word-btn";
    btn.innerHTML = `${escapeHtml(p.word)} <small>${p.prob}%</small>`;
    btn.onclick = () => {
      inp.value = `${inp.value.trim()} ${p.word}`;
      runPredict();
    };
    pillsBox.appendChild(btn);
  });

  const compEl = document.getElementById("lm-completion");
  compEl.textContent = out.completion;
  compEl.dir = isAr ? "rtl" : "ltr";
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

window.addEventListener("DOMContentLoaded", init);
