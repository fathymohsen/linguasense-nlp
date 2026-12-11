/* LinguaSense Dual-Mode Frontend Engine (Live Python API + GitHub Pages In-Browser Engine) */

let API_ONLINE = false;
let BUNDLE = null;
let LANG_MODE = "auto";
let BENCH_LANG = "en";
let LAST_BATCH_ROWS = [];

const CHARTS = {};

const EN_DEMOS = [
  { label: "😂 Humor", text: "Hahaha my code compiled on the first try and now I'm suspicious 😂" },
  { label: "😡 Shouting", text: "WHY DID YOU DELETE THE PROJECT FILES RIGHT BEFORE THE DEADLINE?!" },
  { label: "⚠️ Threat", text: "If you leak that data I will hunt you down and ruin your career." },
  { label: "🎩 Formal", text: "Dear Professor, please find attached our finalized research report for your review." },
  { label: "💬 Informal", text: "Hey bro, wanna grab some coffee after class and chill for a bit?" },
  { label: "📄 Normal", text: "The university library opens at eight AM and closes at nine PM on weekdays." },
];

const AR_DEMOS = [
  { label: "😂 ضحك", text: "هههههه الكود اشتغل من اول مرة وانا دلوقتي شاكك ان فيه مصيبة 😂" },
  { label: "😡 زعيق", text: "كفاية بقى!! انتو ازاي مسحتوا المشروع كله قبل التسليم بساعتين!!" },
  { label: "⚠️ تهديد", text: "خلي بالك من نفسك لو قربت من المكان ده تاني هتندم طول عمرك." },
  { label: "🎩 رسمي", text: "السيد الأستاذ الدكتور، نرجو من سيادتكم التكرم بالموافقة على موعد المناقشة المقترح." },
  { label: "💬 عامي", text: "ازيك يا صاحبي عامل ايه؟ تيجي نشرب قهوة بعد السكشن؟" },
  { label: "📄 عادي", text: "تقع مدينة الإسكندرية على ساحل البحر الأبيض المتوسط في شمال مصر." },
];

// ============================================================================
// INITIALIZATION
// ============================================================================
async function initApp() {
  renderDemoChips();
  setupEventListeners();

  // Check if local Python/PyTorch/spaCy server is running
  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 600);
    const res = await fetch("/api/health", { signal: ctrl.signal });
    if (res.ok) {
      API_ONLINE = true;
    }
    clearTimeout(timer);
  } catch (_) {
    API_ONLINE = false;
  }

  // Always load model_bundle.json for fast metadata/benchmarks & GitHub Pages offline engine
  try {
    const res = await fetch("./model_bundle.json");
    BUNDLE = await res.json();
  } catch (err) {
    console.error("Failed to load model_bundle.json", err);
  }

  const badge = document.getElementById("engine-badge");
  if (API_ONLINE) {
    badge.textContent = "🟢 Live Python + PyTorch + spaCy API";
    document.getElementById("footer-mode").textContent = "Connected to Live Python/PyTorch Backend";
  } else {
    badge.textContent = "⚡ GitHub Pages Live Browser Engine";
    document.getElementById("footer-mode").textContent = "Static Serverless Mode (GitHub Pages)";
    // Disable models that require live PyTorch/SVM server if on GitHub Pages
    const sel = document.getElementById("tone-model-select");
    sel.value = "Logistic Regression (TF-IDF + Regex)";
    Array.from(sel.options).forEach((opt) => {
      if (opt.value !== "Logistic Regression (TF-IDF + Regex)") {
        opt.textContent += " (Local Python API only)";
        opt.disabled = true;
      }
    });
  }

  populateHeroAndBenchmarks();
  await runClassify();
  await runPredictNext();
  await runAnalyze();
}

function setupEventListeners() {
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });

  // Global Language Switch
  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".lang-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      LANG_MODE = btn.dataset.lang;
      runClassify();
      runPredictNext();
      runAnalyze();
    });
  });

  // Benchmark Language Switch
  document.querySelectorAll(".bench-lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".bench-lang-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      BENCH_LANG = btn.dataset.blang;
      renderBenchmarkTab();
    });
  });

  document.getElementById("btn-classify").addEventListener("click", runClassify);
  document.getElementById("tone-model-select").addEventListener("change", runClassify);
  document.getElementById("btn-batch").addEventListener("click", runBatch);
  document.getElementById("btn-download-batch").addEventListener("click", downloadBatchCsv);
  document.getElementById("btn-predict-next").addEventListener("click", runPredictNext);
  document.getElementById("btn-analyze").addEventListener("click", runAnalyze);

  document.querySelectorAll("#lm-presets .chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("lm-input").value = btn.dataset.prompt;
      runPredictNext();
    });
  });

  document.querySelectorAll(".lab-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("lab-input").value = btn.dataset.text;
      runAnalyze();
    });
  });
}

function renderDemoChips() {
  const enRow = document.getElementById("en-demo-chips");
  const arRow = document.getElementById("ar-demo-chips");
  EN_DEMOS.forEach((d) => {
    const b = document.createElement("button");
    b.className = "chip-btn";
    b.textContent = d.label;
    b.onclick = () => {
      document.getElementById("tone-input").value = d.text;
      runClassify();
    };
    enRow.appendChild(b);
  });
  AR_DEMOS.forEach((d) => {
    const b = document.createElement("button");
    b.className = "chip-btn";
    b.textContent = d.label;
    b.onclick = () => {
      document.getElementById("tone-input").value = d.text;
      runClassify();
    };
    arRow.appendChild(b);
  });
}

// ============================================================================
// LANGUAGE UTILS & REGEX FEATURES (In-Browser Parity with Python)
// ============================================================================
function detectLanguage(text) {
  if (LANG_MODE === "en" || LANG_MODE === "ar") return LANG_MODE;
  const arCount = (text.match(/[\u0600-\u06FF]/g) || []).length;
  const enCount = (text.match(/[A-Za-z]/g) || []).length;
  return arCount > 0 && arCount >= enCount ? "ar" : "en";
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

const REGEX_FEATURE_NAMES = [
  "uppercase_ratio", "all_caps_word_count", "exclamation_count", "repeated_exclamation",
  "question_exclamation", "elongation_count", "laugh_pattern", "formal_pattern",
  "informal_pattern", "threat_pattern", "anger_pattern", "word_count_norm",
  "avg_word_len_norm", "punct_density",
];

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

  const laughHits = Math.min((cleanAr.match(reLaugh) || []).length, 3) / 3.0;
  const formalHits = Math.min((cleanAr.match(reFormal) || []).length, 3) / 3.0;
  const informalHits = Math.min((cleanAr.match(reInformal) || []).length, 3) / 3.0;
  const threatHits = Math.min((cleanAr.match(reThreat) || []).length, 3) / 3.0;
  const angerHits = Math.min((cleanAr.match(reAnger) || []).length, 3) / 3.0;

  const tokens = cleanAr.match(/[A-Za-z0-9']+|[\u0600-\u06FF]+/g) || [];
  const wordCountNorm = Math.min(tokens.length, 30) / 30.0;
  const avgLen = tokens.length ? tokens.reduce((a, t) => a + t.length, 0) / tokens.length : 0;
  const avgWordLenNorm = Math.min(avgLen, 10) / 10.0;
  const punctCount = (raw.match(/[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~؟،؛]/g) || []).length;
  const punctDensity = Math.min(punctCount / Math.max(raw.length, 1), 0.5) * 2.0;

  return [
    uppercaseRatio, Math.min(allCapsWords, 6) / 6.0, exclCount, repExcl, qExcl,
    elongCount, laughHits, formalHits, informalHits, threatHits, angerHits,
    wordCountNorm, avgWordLenNorm, punctDensity,
  ];
}

// ============================================================================
// TAB 1: TONE CLASSIFIER
// ============================================================================
function classifyLocal(text, lang) {
  const clf = BUNDLE.classifiers[lang];
  const classes = clf.classes;
  const scores = [...clf.intercept];
  const contribs = [];

  // Word TF-IDF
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

  // Char_wb (3..5) TF-IDF
  const normCharText = lang === "ar" ? normalizeArabic(text, true, true, true) : text;
  const charWords = normCharText.split(/\s+/).filter(Boolean);
  const cCounts = {};
  charWords.forEach((w) => {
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

  // Accumulate scores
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

  // Regex features
  const rxRaw = extractRegexFeatures(text);
  const rxScaled = rxRaw.map((v, i) => (v / (clf.regex.scale[i] || 1)) * clf.regex.weight);
  for (let i = 0; i < rxScaled.length; i++) {
    for (let c = 0; c < classes.length; c++) scores[c] += rxScaled[i] * clf.regex.coef[i][c];
  }

  // Softmax
  const maxS = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(s - maxS));
  const sumExps = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((e) => e / sumExps);

  let bestIdx = 0;
  probs.forEach((p, idx) => { if (p > probs[bestIdx]) bestIdx = idx; });
  const bestLabel = classes[bestIdx];
  const meta = BUNDLE.class_metadata[bestLabel];

  const probMap = {};
  classes.forEach((cls, idx) => { probMap[cls] = Number(probs[idx].toFixed(4)); });

  const topFeatures = contribs
    .map((item) => ({ feature: item.feature, contribution: Number((item.nv * item.weights[bestIdx]).toFixed(3)) }))
    .filter((x) => x.contribution > 0.01)
    .sort((a, b) => b.contribution - a.contribution)
    .slice(0, 8);

  const rxFeatures = {};
  REGEX_FEATURE_NAMES.forEach((nm, idx) => { rxFeatures[nm] = Number(rxRaw[idx].toFixed(3)); });

  return {
    language: lang,
    prediction: {
      label: bestLabel,
      display: `${meta.emoji} ${meta[lang]}`,
      confidence: Number((probs[bestIdx] * 100).toFixed(2)),
      probabilities: probMap,
    },
    explanation: {
      regex: { features: rxFeatures },
      top_contributing_features: topFeatures,
    },
  };
}

async function runClassify() {
  const text = document.getElementById("tone-input").value.trim();
  if (!text) return;
  const modelName = document.getElementById("tone-model-select").value;
  let data;

  if (API_ONLINE) {
    const res = await fetch("/api/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, lang_mode: LANG_MODE, model_name: modelName }),
    });
    data = await res.json();
  } else if (BUNDLE) {
    data = classifyLocal(text, detectLanguage(text));
  } else {
    return;
  }

  const lang = data.language;
  const pred = data.prediction;
  const meta = BUNDLE ? BUNDLE.class_metadata[pred.label] : {};

  document.getElementById("tone-detected-lang").textContent = lang === "ar" ? "العربية (AR)" : "English (EN)";
  document.getElementById("tone-input").dir = lang === "ar" ? "rtl" : "ltr";

  const card = document.getElementById("tone-result-card");
  card.style.borderLeftColor = meta.color || "#6366f1";
  document.getElementById("tone-result-main").textContent = `${meta.emoji || ""} ${meta.en || pred.label}`;
  document.getElementById("tone-result-ar").textContent = meta.ar || "";
  document.getElementById("tone-confidence").textContent = `${pred.confidence.toFixed(1)}%`;

  const bar = document.getElementById("tone-confidence-bar");
  bar.style.width = `${pred.confidence}%`;
  bar.style.background = meta.color || "#6366f1";
  document.getElementById("tone-result-desc").textContent = `${meta.desc_en || ""} — ${meta.desc_ar || ""}`;

  // Probability Bar Chart
  const classes = BUNDLE ? BUNDLE.tone_classes : Object.keys(pred.probabilities);
  const labels = classes.map((c) => `${BUNDLE.class_metadata[c].emoji} ${BUNDLE.class_metadata[c][lang]}`);
  const values = classes.map((c) => Number(((pred.probabilities[c] || 0) * 100).toFixed(2)));
  const colors = classes.map((c) => BUNDLE.class_metadata[c].color);

  renderChart("tone-prob-chart", {
    type: "bar",
    data: {
      labels,
      datasets: [{ label: "Confidence (%)", data: values, backgroundColor: colors, borderRadius: 6 }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { min: 0, max: 100, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
        y: { ticks: { color: "#e2e8f0" }, grid: { display: false } },
      },
    },
  });

  // Explainability pills
  const rxBox = document.getElementById("regex-signals-box");
  rxBox.innerHTML = "";
  const activeRx = Object.entries(data.explanation.regex.features || {}).filter(([, v]) => v > 0);
  if (activeRx.length === 0) {
    rxBox.innerHTML = '<span class="muted">No special regex markers triggered.</span>';
  } else {
    activeRx.forEach(([k, v]) => {
      const span = document.createElement("span");
      span.className = "signal-pill";
      span.textContent = `${k}: ${v}`;
      rxBox.appendChild(span);
    });
  }

  const tfBox = document.getElementById("top-features-box");
  tfBox.innerHTML = "";
  const topF = data.explanation.top_contributing_features || [];
  if (topF.length === 0) {
    tfBox.innerHTML = '<span class="muted">Neutral feature weights.</span>';
  } else {
    topF.forEach((item) => {
      const span = document.createElement("span");
      span.className = "signal-pill";
      span.textContent = `${item.feature} (+${item.contribution})`;
      tfBox.appendChild(span);
    });
  }
}

async function runBatch() {
  const fileEl = document.getElementById("batch-file");
  let lines = document.getElementById("batch-input").value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);

  if (fileEl.files && fileEl.files[0]) {
    const txt = await fileEl.files[0].text();
    lines = txt.split(/\r?\n/).map((s) => s.replace(/^["']|["']$/g, "").split(",")[0].trim()).filter((s) => s && s.toLowerCase() !== "text");
  }

  const modelName = document.getElementById("tone-model-select").value;
  let rows = [];
  if (API_ONLINE) {
    const res = await fetch("/api/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texts: lines, lang_mode: LANG_MODE, model_name: modelName }),
    });
    const d = await res.json();
    rows = d.results;
  } else if (BUNDLE) {
    rows = lines.map((txt) => {
      const lg = detectLanguage(txt);
      const r = classifyLocal(txt, lg);
      return { text: txt, lang: lg.toUpperCase(), label: r.prediction.label, display: r.prediction.display, confidence: r.prediction.confidence };
    });
  }

  LAST_BATCH_ROWS = rows;
  const tbody = document.querySelector("#batch-table tbody");
  tbody.innerHTML = "";
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${escapeHtml(r.text)}</td><td>${r.lang}</td><td>${r.display}</td><td><b>${r.confidence}%</b></td>`;
    tbody.appendChild(tr);
  });
  document.getElementById("btn-download-batch").classList.toggle("hidden", rows.length === 0);
}

function downloadBatchCsv() {
  const header = "text,language,label,display,confidence\n";
  const body = LAST_BATCH_ROWS.map((r) => `"${r.text.replace(/"/g, '""')}",${r.lang},${r.label},"${r.display}",${r.confidence}`).join("\n");
  const blob = new Blob(["\uFEFF" + header + body], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "linguasense_batch_results.csv";
  a.click();
  URL.revokeObjectURL(url);
}

// ============================================================================
// TAB 2: NEXT-WORD PREDICTOR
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

function predictNextLocal(prompt, lang, numWords) {
  const clean = lang === "ar" ? normalizeArabic(prompt, true, false, true) : prompt.toLowerCase();
  const toks = clean.match(lang === "ar" ? /[\u0600-\u06FF0-9]+/g : /[a-z0-9']+/g) || [];

  const lstmTop = lookupLstmLocal(toks, lang).slice(0, 5).map((x) => ({ word: x.w, prob: x.p }));
  const ngTop = lookupNgramLocal(toks, lang).slice(0, 5).map((x) => ({ word: x.w, prob: x.p }));

  // Autocomplete
  const lsSeq = [...toks];
  const ngSeq = [...toks];
  for (let i = 0; i < numWords; i++) {
    const lsCands = lookupLstmLocal(lsSeq, lang);
    const chosenLs = lsCands.find((c) => c.w !== lsSeq[lsSeq.length - 1]) || lsCands[0];
    if (chosenLs) lsSeq.push(chosenLs.w);

    const ngCands = lookupNgramLocal(ngSeq, lang);
    const chosenNg = ngCands.find((c) => c.w !== ngSeq[ngSeq.length - 1]) || ngCands[0];
    if (chosenNg) ngSeq.push(chosenNg.w);
  }

  return {
    language: lang,
    lstm: { predictions: lstmTop, completion: lsSeq.join(" ") },
    ngram: { predictions: ngTop, completion: ngSeq.join(" ") },
  };
}

async function runPredictNext() {
  const prompt = document.getElementById("lm-input").value.trim();
  if (!prompt) return;
  const numWords = Number(document.getElementById("lm-num-words").value || 6);
  let data;

  if (API_ONLINE) {
    const res = await fetch("/api/predict-next", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, lang_mode: LANG_MODE, num_words: numWords, temperature: 0.8 }),
    });
    data = await res.json();
  } else if (BUNDLE) {
    data = predictNextLocal(prompt, detectLanguage(prompt), numWords);
  } else {
    return;
  }

  const lang = data.language;
  document.getElementById("lm-detected-lang").textContent = lang === "ar" ? "العربية (AR)" : "English (EN)";
  document.getElementById("lm-input").dir = lang === "ar" ? "rtl" : "ltr";

  renderWordButtons("lstm-word-buttons", data.lstm.predictions);
  renderWordButtons("ngram-word-buttons", data.ngram.predictions);

  renderLmChart("lstm-prob-chart", data.lstm.predictions, "#6366f1");
  renderLmChart("ngram-prob-chart", data.ngram.predictions, "#64748b");

  const lsComp = document.getElementById("lstm-completion");
  const ngComp = document.getElementById("ngram-completion");
  lsComp.textContent = data.lstm.completion;
  ngComp.textContent = data.ngram.completion;
  lsComp.dir = ngComp.dir = lang === "ar" ? "rtl" : "ltr";
}

function renderWordButtons(containerId, preds) {
  const box = document.getElementById(containerId);
  box.innerHTML = "";
  preds.forEach((p) => {
    const btn = document.createElement("button");
    btn.className = "word-choice-btn";
    btn.innerHTML = `${escapeHtml(p.word)} <small>${p.prob}%</small>`;
    btn.onclick = () => {
      const inp = document.getElementById("lm-input");
      inp.value = `${inp.value.trim()} ${p.word}`;
      runPredictNext();
    };
    box.appendChild(btn);
  });
}

function renderLmChart(canvasId, preds, color) {
  renderChart(canvasId, {
    type: "bar",
    data: {
      labels: preds.map((x) => x.word),
      datasets: [{ label: "Probability (%)", data: preds.map((x) => x.prob), backgroundColor: color, borderRadius: 6 }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { min: 0, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
        y: { ticks: { color: "#e2e8f0" }, grid: { display: false } },
      },
    },
  });
}

// ============================================================================
// TAB 3: NLP LAB & COSINE SEARCH
// ============================================================================
function analyzeLocal(text, lang) {
  const isAr = lang === "ar";
  const cleaned = isAr
    ? normalizeArabic(text, true, true, true).replace(/[^\u0600-\u06FF0-9\s!؟?.]/g, " ").trim()
    : text.replace(/[^A-Za-z0-9\s'!?.,]/g, " ").trim();

  const tokens = text.match(isAr ? /[\u0600-\u06FF]+|[A-Za-z0-9]+/g : /[A-Za-z0-9']+/g) || [];
  const folded = tokens.map((t) => (isAr ? normalizeArabic(t) : t.toLowerCase()));

  const enStops = new Set(["the", "is", "are", "was", "were", "a", "an", "and", "or", "in", "on", "at", "to", "of", "for", "with", "it", "this", "that"]);
  const arStops = new Set(["من", "الي", "عن", "علي", "في", "مع", "هذا", "هذه", "هو", "هي", "و", "او", "ان", "كان"]);
  const stops = isAr ? arStops : enStops;
  const noStops = folded.filter((t) => !stops.has(t));

  const stemmed = noStops.map((t) => (isAr ? t.replace(/^(ال|وال|بال)/, "").slice(0, 4) : t.replace(/(ing|ed|ly|s)$/, "")));
  const lemmatized = noStops.map((t) => (isAr ? t.replace(/^(ال|وال|بال)/, "").replace(/(ه|ون|ين|ات)$/, "") : (t === "running" ? "run" : t.replace(/s$/, ""))));

  // Lightweight POS + NER for static fallback
  const arPersons = new Set(["محمد", "احمد", "علي", "ساره", "دكتور", "الدكتور"]);
  const arLocs = new Set(["مصر", "القاهره", "الاسكندريه", "الرياض", "لندن"]);
  const arOrgs = new Set(["جامعه", "كليه", "شركه", "وزاره"]);
  const entities = [];
  const lingTokens = tokens.map((t, idx) => {
    const f = folded[idx];
    let pos = "NOUN";
    if (stops.has(f)) pos = "ADP/DET";
    else if (["not", "لا", "لم", "مش"].includes(f)) pos = "PART";
    else if (/(ing|ed)$/.test(f) || ["is", "are", "يدرس", "يعمل"].includes(f)) pos = "VERB";
    else if (arPersons.has(f) || arLocs.has(f) || /^[A-Z][a-z]+$/.test(t)) pos = "PROPN";

    if (isAr) {
      if (arPersons.has(f)) entities.push({ text: t, label: "PERSON", label_explain: "Person / شخص" });
      if (arLocs.has(f)) entities.push({ text: t, label: "GPE", label_explain: "Location / مكان" });
      if (arOrgs.has(f)) entities.push({ text: t, label: "ORG", label_explain: "Organization / مؤسسة" });
      if (["اليوم", "غدا", "امس"].includes(f)) entities.push({ text: t, label: "DATE", label_explain: "Date / تاريخ" });
    } else if (/^[A-Z][a-z]+$/.test(t) && idx > 0) {
      entities.push({ text: t, label: "ENTITY", label_explain: "Proper Entity" });
    }
    return { text: t, lemma: lemmatized[idx] || f, pos };
  });

  // Cosine search over exported 300-doc corpus
  const qSet = new Set(noStops);
  const corpus = BUNDLE.search_corpus[lang];
  const scored = corpus.map((doc) => {
    const dClean = isAr ? normalizeArabic(doc.text, true, true, true) : doc.text.toLowerCase();
    const dToks = (dClean.match(isAr ? /[\u0600-\u06FF]+|[A-Za-z0-9]+/g : /[A-Za-z0-9']+/g) || []).filter((t) => !stops.has(t));
    const dSet = new Set(dToks);
    const overlap = [...qSet].filter((x) => dSet.has(x));
    const sim = overlap.length / (Math.sqrt(qSet.size * dSet.size) || 1);
    const meta = BUNDLE.class_metadata[doc.label];
    return {
      text: doc.text,
      label: doc.label,
      label_display: `${meta.emoji} ${meta[lang]}`,
      similarity: Number((sim * 100).toFixed(2)),
      matched_terms: overlap.slice(0, 6),
    };
  }).sort((a, b) => b.similarity - a.similarity).slice(0, 5);

  return {
    language: lang,
    preprocessing: { raw: text, regex_cleaned: cleaned, tokens, no_stopwords: noStops, stemmed, lemmatized },
    linguistics: { engine: "Browser Linguistic Analyzer (Static Mode)", tokens: lingTokens, entities },
    similar: scored,
  };
}

async function runAnalyze() {
  const text = document.getElementById("lab-input").value.trim();
  if (!text) return;
  let data;

  if (API_ONLINE) {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, lang_mode: LANG_MODE }),
    });
    data = await res.json();
  } else if (BUNDLE) {
    data = analyzeLocal(text, detectLanguage(text));
  } else {
    return;
  }

  const lang = data.language;
  document.getElementById("lab-detected-lang").textContent = lang === "ar" ? "العربية (AR)" : "English (EN)";
  document.getElementById("lab-input").dir = lang === "ar" ? "rtl" : "ltr";

  const p = data.preprocessing;
  const rows = [
    ["1. Raw Input", p.raw],
    ["2. Regex Cleaned", p.regex_cleaned],
    ["3. Tokenized", p.tokens.join(" | ")],
    ["4. Stop-words Removed", p.no_stopwords.join(" | ")],
    ["5A. Stemmed", p.stemmed.join(" | ")],
    ["5B. Lemmatized", p.lemmatized.join(" | ")],
  ];
  const prepBody = document.querySelector("#prep-table tbody");
  prepBody.innerHTML = "";
  rows.forEach(([k, v]) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><b>${k}</b></td><td>${escapeHtml(v)}</td>`;
    prepBody.appendChild(tr);
  });

  document.getElementById("ling-engine-badge").textContent = data.linguistics.engine;
  const posBox = document.getElementById("pos-pills");
  posBox.innerHTML = "";
  posBox.dir = lang === "ar" ? "rtl" : "ltr";
  data.linguistics.tokens.forEach((t) => {
    const span = document.createElement("span");
    span.className = "signal-pill";
    span.innerHTML = `<b>${escapeHtml(t.text)}</b> → <code>${t.pos}</code>`;
    posBox.appendChild(span);
  });

  const nerBox = document.getElementById("ner-pills");
  nerBox.innerHTML = "";
  if (!data.linguistics.entities.length) {
    nerBox.innerHTML = '<span class="muted">No named entities detected.</span>';
  } else {
    data.linguistics.entities.forEach((e) => {
      const span = document.createElement("span");
      span.className = "entity-pill";
      span.textContent = `${e.text} (${e.label})`;
      nerBox.appendChild(span);
    });
  }

  const searchBody = document.querySelector("#search-table tbody");
  searchBody.innerHTML = "";
  data.similar.forEach((hit, idx) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${idx + 1}</td><td>${escapeHtml(hit.text)}</td><td>${hit.label_display}</td><td><b>${hit.similarity}%</b></td><td><code>${hit.matched_terms.join(", ")}</code></td>`;
    searchBody.appendChild(tr);
  });
}

// ============================================================================
// TAB 4: BENCHMARKS & SYLLABUS
// ============================================================================
function populateHeroAndBenchmarks() {
  if (!BUNDLE || !BUNDLE.metrics) return;
  const m = BUNDLE.metrics;
  const enBest = Math.max(...m.classifiers.en.models.map((x) => x.unseen_acc));
  const arBest = Math.max(...m.classifiers.ar.models.map((x) => x.unseen_acc));
  document.getElementById("stat-en-acc").textContent = `${(enBest * 100).toFixed(1)}%`;
  document.getElementById("stat-ar-acc").textContent = `${(arBest * 100).toFixed(1)}%`;
  document.getElementById("stat-ppl").textContent = `${m.language_models.en.lstm.perplexity} / ${m.language_models.ar.lstm.perplexity}`;

  // LM table
  const lmBody = document.querySelector("#bench-lm-table tbody");
  lmBody.innerHTML = "";
  [["EN", "Statistical N-gram", m.language_models.en.ngram],
   ["EN", "PyTorch LSTM", m.language_models.en.lstm],
   ["AR", "Statistical N-gram", m.language_models.ar.ngram],
   ["AR", "PyTorch LSTM", m.language_models.ar.lstm]].forEach(([lg, name, obj]) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${lg}</td><td><b>${name}</b></td><td>${obj.perplexity}</td><td>${(obj.top1_acc * 100).toFixed(2)}%</td><td>${(obj.top5_acc * 100).toFixed(2)}%</td>`;
    lmBody.appendChild(tr);
  });

  // Syllabus table
  const sylBody = document.querySelector("#syllabus-table tbody");
  sylBody.innerHTML = "";
  BUNDLE.syllabus_mapping.forEach((s) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><b>${escapeHtml(s.lecture)}</b></td><td>${escapeHtml(s.concept)}</td><td>${escapeHtml(s.implementation)}</td>`;
    sylBody.appendChild(tr);
  });

  renderBenchmarkTab();
}

function renderBenchmarkTab() {
  if (!BUNDLE || !BUNDLE.metrics) return;
  const clf = BUNDLE.metrics.classifiers[BENCH_LANG];

  const tbody = document.querySelector("#bench-models-table tbody");
  tbody.innerHTML = "";
  clf.models.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><b>${row.model}</b></td><td>${(row.cv_f1_mean * 100).toFixed(2)}%</td><td>${(row.test_acc * 100).toFixed(2)}%</td><td>${(row.test_f1 * 100).toFixed(2)}%</td><td><b>${(row.unseen_acc * 100).toFixed(2)}%</b></td>`;
    tbody.appendChild(tr);
  });

  document.getElementById("bench-cm-img").src = `./plots/confusion_matrix_${BENCH_LANG}.png`;

  renderChart("bench-compare-chart", {
    type: "bar",
    data: {
      labels: clf.models.map((r) => r.model.replace(" (TF-IDF + Regex)", "\n(TF-IDF+Regex)")),
      datasets: [
        { label: "Held-out Test F1 (%)", data: clf.models.map((r) => +(r.test_f1 * 100).toFixed(2)), backgroundColor: "#6366f1", borderRadius: 5 },
        { label: "Unseen Stress-Test Acc (%)", data: clf.models.map((r) => +(r.unseen_acc * 100).toFixed(2)), backgroundColor: "#10b981", borderRadius: 5 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { min: 60, max: 105, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
        x: { ticks: { color: "#cbd5e1", font: { size: 10 } }, grid: { display: false } },
      },
      plugins: { legend: { labels: { color: "#e2e8f0" } } },
    },
  });

  const abl = clf.ablation;
  renderChart("bench-ablation-chart", {
    type: "bar",
    data: {
      labels: abl.map((a) => a.config),
      datasets: [{ label: "Unseen Accuracy (%)", data: abl.map((a) => +(a.unseen_acc * 100).toFixed(2)), backgroundColor: ["#ef4444", "#f59e0b", "#8b5cf6", "#10b981"], borderRadius: 6 }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { min: 70, max: 102, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
        x: { ticks: { color: "#cbd5e1", font: { size: 10 } }, grid: { display: false } },
      },
    },
  });

  const hist = clf.mlp_history;
  renderChart("bench-mlp-chart", {
    type: "line",
    data: {
      labels: hist.train_loss.map((_, i) => `E${i + 1}`),
      datasets: [
        { label: "Train Loss", data: hist.train_loss, borderColor: "#6366f1", tension: 0.3 },
        { label: "Val Loss", data: hist.val_loss, borderColor: "#10b981", tension: 0.3 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#e2e8f0" } } },
      scales: {
        y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.1)" } },
        x: { ticks: { color: "#94a3b8" }, grid: { display: false } },
      },
    },
  });
}

// ============================================================================
// HELPERS
// ============================================================================
function renderChart(canvasId, config) {
  if (CHARTS[canvasId]) CHARTS[canvasId].destroy();
  const ctx = document.getElementById(canvasId).getContext("2d");
  CHARTS[canvasId] = new Chart(ctx, config);
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

window.addEventListener("DOMContentLoaded", initApp);
