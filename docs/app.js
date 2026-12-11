/* LinguaSense — Universal Free AI API (Gemini / OpenRouter / Groq) + Instant Course Model Fallback */

const AI_KEY_STORAGE = "linguasense_ai_key";
const LEGACY_GROQ_STORAGE = "linguasense_groq_key";

const GROQ_URL = "https://api.groq.com/openai/v1/chat/completions";
const GROQ_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"];

const OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions";
const OPENROUTER_MODELS = [
  "meta-llama/llama-3.3-70b-instruct:free",
  "google/gemma-3-27b-it:free",
  "openrouter/free",
];

const GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.8-flash"];
const AI_CLASSES = ["happy", "sad", "humor", "shouting", "threat", "formal", "informal", "normal"];
const UI_CLASS_META = {
  happy: { en: "Happy / Joyful", ar: "سعيد / فرحان", emoji: "😊", color: "#16a34a" },
};

let API_ONLINE = false;
let BUNDLE = null;
let LANG_MODE = "auto";
let API_KEY = localStorage.getItem(AI_KEY_STORAGE) || localStorage.getItem(LEGACY_GROQ_STORAGE) || "";
let CACHED_GEMINI_MODEL = null;

function getClassMeta(cls) {
  return UI_CLASS_META[cls] || (BUNDLE && BUNDLE.class_metadata[cls]) || { en: cls, ar: cls, emoji: "📄", color: "#4f46e5" };
}

function detectProvider(key) {
  const k = (key || "").trim();
  if (k.startsWith("AIza")) return "gemini";
  if (k.startsWith("sk-or-")) return "openrouter";
  if (k.startsWith("gsk_")) return "groq";
  return "gemini";
}

function providerLabel(provider) {
  if (provider === "gemini") return `Google Gemini (${CACHED_GEMINI_MODEL || "3.8 Flash"})`;
  if (provider === "openrouter") return "OpenRouter Free AI";
  if (provider === "groq") return "Groq AI (Llama 3.3 70B)";
  return "AI API";
}

async function init() {
  bindEvents();
  refreshAiUi();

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

  document.getElementById("btn-save-groq").addEventListener("click", () => {
    const val = document.getElementById("groq-key-input").value.trim();
    if (!val) return;
    API_KEY = val;
    localStorage.setItem(AI_KEY_STORAGE, val);
    document.getElementById("groq-key-input").value = "";
    refreshAiUi();
    runClassify();
    runPredict();
  });

  document.getElementById("btn-clear-groq").addEventListener("click", () => {
    API_KEY = "";
    localStorage.removeItem(AI_KEY_STORAGE);
    localStorage.removeItem(LEGACY_GROQ_STORAGE);
    refreshAiUi();
    runClassify();
    runPredict();
  });

  document.getElementById("btn-classify").addEventListener("click", runClassify);
  document.getElementById("btn-predict").addEventListener("click", runPredict);
}

function refreshAiUi() {
  const setupBox = document.getElementById("groq-setup-box");
  const connBox = document.getElementById("groq-connected-box");
  const connLabel = document.getElementById("ai-connected-label");

  if (API_KEY) {
    setupBox.classList.add("hidden");
    connBox.classList.remove("hidden");
    connLabel.innerHTML = "🟢 <b>الذكاء الاصطناعي مفعّل</b> — يفهم ويصنف ويكمل أي جملة";
  } else {
    setupBox.classList.remove("hidden");
    connBox.classList.add("hidden");
  }
}

// ============================================================================
// UNIVERSAL AI CLIENT (Gemini / OpenRouter / Groq)
// ============================================================================
function parseJsonSafe(rawText) {
  let clean = String(rawText || "").trim();
  clean = clean.replace(/^```(?:json)?\s*/i, "").replace(/```$/i, "").trim();
  const firstBrace = clean.indexOf("{");
  const lastBrace = clean.lastIndexOf("}");
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    try {
      return JSON.parse(clean.slice(firstBrace, lastBrace + 1));
    } catch (_) {}
  } else if (firstBrace !== -1) {
    try {
      return JSON.parse(clean.slice(firstBrace));
    } catch (_) {}
  }

  // Resilient regex recovery if output was truncated or had unescaped quotes
  const recovered = {};
  const lblMatch = clean.match(/"label"\s*:\s*"([a-z]+)"/i);
  if (lblMatch) recovered.label = lblMatch[1].toLowerCase();
  const confMatch = clean.match(/"confidence"\s*:\s*(\d+(?:\.\d+)?)/);
  if (confMatch) recovered.confidence = Number(confMatch[1]);
  const reasonMatch = clean.match(/"reason"\s*:\s*"([^"\n]*)/);
  if (reasonMatch) recovered.reason = reasonMatch[1].trim();
  const contMatch = clean.match(/"continuation"\s*:\s*"([^"\n]*)/);
  if (contMatch) recovered.continuation = contMatch[1].trim();

  const words = [];
  const wordRe = /"word"\s*:\s*"([^"\n]+)"(?:\s*,\s*"prob"\s*:\s*(\d+))?/g;
  let wm;
  while ((wm = wordRe.exec(clean)) !== null) {
    words.push({ word: wm[1].trim(), prob: Number(wm[2] || 20) });
  }
  if (words.length) recovered.next_words = words;

  if (Object.keys(recovered).length > 0) return recovered;
  if (!clean.startsWith("{") && clean.length > 0) {
    return { continuation: clean, next_words: [] };
  }
  return {};
}

function extractGeminiText(json) {
  const parts = json?.candidates?.[0]?.content?.parts || [];
  const nonThought = parts
    .filter((p) => !p.thought && typeof p.text === "string")
    .map((p) => p.text)
    .join("\n")
    .trim();
  return nonThought || parts.map((p) => p.text || "").join("\n").trim() || "{}";
}

async function discoverGeminiModels(apiKey) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models?key=${encodeURIComponent(apiKey)}`;
  const res = await fetch(url);
  if (!res.ok) return [];
  const data = await res.json();
  const models = (data.models || []).filter(
    (m) =>
      Array.isArray(m.supportedGenerationMethods) &&
      m.supportedGenerationMethods.includes("generateContent") &&
      !/embed|imagen|veo|tts|audio|robotics/i.test(m.name || "")
  );
  const flash = models.filter((m) => /flash/i.test(m.name || "")).sort((a, b) => b.name.localeCompare(a.name));
  const others = models.filter((m) => !/flash/i.test(m.name || "")).sort((a, b) => b.name.localeCompare(a.name));
  return [...flash, ...others].map((m) => (m.name || "").replace(/^models\//, "")).filter(Boolean);
}

async function _invokeGeminiModel(model, systemPrompt, userPrompt, temperature, maxTokens) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(API_KEY)}`;
  return fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: systemPrompt }] },
      contents: [{ role: "user", parts: [{ text: userPrompt }] }],
      generationConfig: {
        temperature,
        maxOutputTokens: maxTokens,
        responseMimeType: "application/json",
      },
    }),
  });
}

async function callGemini(systemPrompt, userPrompt, temperature = 0.2, maxTokens = 1024) {
  let lastError = null;
  const candidates = [...new Set([...(CACHED_GEMINI_MODEL ? [CACHED_GEMINI_MODEL] : []), ...GEMINI_MODELS])];

  for (const model of candidates) {
    const res = await _invokeGeminiModel(model, systemPrompt, userPrompt, temperature, maxTokens);
    if (res.ok) {
      CACHED_GEMINI_MODEL = model;
      refreshAiUi();
      const json = await res.json();
      return parseJsonSafe(extractGeminiText(json));
    }
    const errText = await res.text();
    if (res.status === 400 || res.status === 403) {
      throw new Error(`مفتاح Gemini غير صحيح أو مرفوض (${res.status}). تأكد من المفتاح.`);
    }
    if ([404, 429, 500, 502, 503, 504].includes(res.status)) {
      if (CACHED_GEMINI_MODEL === model) CACHED_GEMINI_MODEL = null;
      lastError = new Error(`Gemini (${res.status}): ${errText}`);
      continue;
    }
    throw new Error(`Gemini API Error (${res.status}): ${errText}`);
  }

  // Fallback: dynamically discover all available Gemini models for this API key and try until one succeeds
  const discovered = await discoverGeminiModels(API_KEY);
  for (const model of discovered) {
    if (candidates.includes(model)) continue;
    const res = await _invokeGeminiModel(model, systemPrompt, userPrompt, temperature, maxTokens);
    if (res.ok) {
      CACHED_GEMINI_MODEL = model;
      refreshAiUi();
      const json = await res.json();
      return parseJsonSafe(extractGeminiText(json));
    }
    if ([404, 429, 500, 502, 503, 504].includes(res.status)) {
      const errText = await res.text();
      lastError = new Error(`Gemini (${res.status}): ${errText}`);
      continue;
    }
  }
  throw lastError || new Error("تعذر الاتصال بـ Gemini API.");
}

async function callOpenRouter(messages, temperature = 0.2, maxTokens = 260) {
  let lastError = null;
  for (const model of OPENROUTER_MODELS) {
    const res = await fetch(OPENROUTER_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${API_KEY}`,
        "HTTP-Referer": window.location.origin,
        "X-Title": "LinguaSense NLP",
      },
      body: JSON.stringify({ model, messages, temperature, max_tokens: maxTokens }),
    });
    if (res.ok) {
      const json = await res.json();
      const text = json?.choices?.[0]?.message?.content || "{}";
      return parseJsonSafe(text);
    }
    const errText = await res.text();
    if (res.status === 401) throw new Error("مفتاح OpenRouter غير صحيح (401).");
    if (res.status === 404 || res.status === 429) {
      lastError = new Error(`OpenRouter (${res.status}): ${errText}`);
      continue;
    }
    throw new Error(`OpenRouter Error (${res.status}): ${errText}`);
  }
  throw lastError || new Error("تعذر الاتصال بـ OpenRouter.");
}

async function callGroq(messages, temperature = 0.2, maxTokens = 240) {
  let lastError = null;
  for (const model of GROQ_MODELS) {
    const res = await fetch(GROQ_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${API_KEY}`,
      },
      body: JSON.stringify({
        model,
        messages,
        temperature,
        max_tokens: maxTokens,
        response_format: { type: "json_object" },
      }),
    });
    if (res.ok) {
      const json = await res.json();
      return parseJsonSafe(json?.choices?.[0]?.message?.content || "{}");
    }
    const errText = await res.text();
    if (res.status === 401) throw new Error("مفتاح Groq غير صحيح (401).");
    if (res.status === 429 || res.status === 404) {
      lastError = new Error(`Groq (${res.status}): ${errText}`);
      continue;
    }
    throw new Error(`Groq Error (${res.status}): ${errText}`);
  }
  throw lastError || new Error("تعذر الاتصال بـ Groq API.");
}

async function callAI(systemPrompt, userPrompt, temperature = 0.2, maxTokens = 1024) {
  const provider = detectProvider(API_KEY);
  if (provider === "gemini") return callGemini(systemPrompt, userPrompt, temperature, maxTokens);
  const messages = [
    { role: "system", content: systemPrompt },
    { role: "user", content: userPrompt },
  ];
  if (provider === "openrouter") return callOpenRouter(messages, temperature, maxTokens);
  return callGroq(messages, temperature, maxTokens);
}

async function classifyWithAI(text, lang) {
  const isAr = lang === "ar";
  const sysPrompt =
    "You are an expert bilingual (Arabic + English) speech tone classifier. " +
    "Analyze the user's text and classify it into EXACTLY ONE primary label from: " +
    "happy, sad, humor, shouting, threat, formal, informal, normal. " +
    "Return valid JSON ONLY with keys: " +
    '"label" (one of the 8 labels), ' +
    '"confidence" (number 50-99), ' +
    `"reason" (one short clear sentence in ${isAr ? "Egyptian Arabic" : "English"} explaining why this text expresses that tone), ` +
    '"scores" (object mapping all 8 labels: happy, sad, humor, shouting, threat, formal, informal, normal to percentages summing to 100).';

  const res = await callAI(sysPrompt, text, 0.15, 1024);

  const valid = new Set(AI_CLASSES);
  const label = valid.has(res.label) ? res.label : "normal";
  const rawScores = res.scores || {};
  const probs = {};
  let sum = 0;
  AI_CLASSES.forEach((c) => {
    const v = Math.max(0, Number(rawScores[c] ?? (c === label ? res.confidence || 85 : 2)));
    probs[c] = v;
    sum += v;
  });
  AI_CLASSES.forEach((c) => {
    probs[c] = Number((probs[c] / (sum || 1)).toFixed(4));
  });

  return {
    language: lang,
    prediction: {
      label,
      confidence: Number((probs[label] * 100).toFixed(1)),
      probabilities: probs,
    },
    reason: res.reason || "",
  };
}

async function completeWithAI(prompt, lang) {
  const sysPrompt =
    "You are a natural bilingual sentence completion and next-word prediction engine. " +
    "Given a partial sentence from the user, continue it naturally in the EXACT same language and dialect (Egyptian/MSA Arabic or English). " +
    "Return valid JSON ONLY with keys: " +
    '"continuation" (only the remaining words to finish the sentence naturally, 5 to 14 words, WITHOUT repeating the user\'s input text), ' +
    '"next_words" (array of 5 objects [{"word": "<single word>", "prob": <int 1-99>}] representing the top 5 most likely single next words right after the user\'s text, summing roughly to 100).';

  const res = await callAI(sysPrompt, `Complete this partial sentence: "${prompt}"`, 0.65, 1024);

  let cont = String(res.continuation || "").replace(/^["'«»\s]+|["'«»\s]+$/g, "").trim();
  if (cont.toLowerCase().startsWith(prompt.trim().toLowerCase())) {
    cont = cont.slice(prompt.trim().length).trim();
  }

  let nextWords = Array.isArray(res.next_words) ? res.next_words : [];
  nextWords = nextWords
    .map((x) => ({
      word: String(x?.word || "").trim().split(/\s+/)[0] || "",
      prob: Math.max(1, Math.min(99, Math.round(Number(x?.prob || 15)))),
    }))
    .filter((x) => x.word.length > 0)
    .slice(0, 5);

  if (nextWords.length === 0 && cont) {
    const firstW = cont.split(/\s+/)[0];
    if (firstW) nextWords.push({ word: firstW, prob: 45 });
  }

  return {
    language: lang,
    prompt: prompt.trim(),
    continuation: cont,
    predictions: nextWords,
  };
}

// ============================================================================
// LOCAL COURSE MODEL FALLBACK (7 Classes + Regex + LSTM)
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
  const reSad = /(\b(sad|sadness|lonely|depressed|heartbroken|crying|tears|miss you|grief|hopeless|miserable|unhappy|pain|broken|devastated|passed away|exhausted|hurt inside|feel empty|lost someone|sobbing|sorrow|gloomy|down today)\b|حزين|حزينه|حزينة|حزن|زعلان|زعلانه|زعلانة|مخنوق|مخنوقه|مخنوقة|مكتئب|اكتئاب|بعيط|دموع|دموعي|وحيد|وحيده|وحيدة|وحده|وحدة|مكسور|قلبي وجعني|تعبان نفسيا|مقهور|خسرت|فقدت|مات|توفي|توفى|وحشني|مضايق|الدنيا سودا|هموم|يأس|وجع|ألم|الم|حسرة|حسره|تعبان اوي|مش قادر اكمل|[😭😢💔😞😔])/giu;

  const tokens = cleanAr.match(/[A-Za-z0-9']+|[\u0600-\u06FF]+/g) || [];
  const avgLen = tokens.length ? tokens.reduce((a, t) => a + t.length, 0) / tokens.length : 0;
  const punctCount = (raw.match(/[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~؟،؛]/g) || []).length;

  return [
    uppercaseRatio, Math.min(allCapsWords, 6) / 6.0, exclCount, repExcl, qExcl, elongCount,
    Math.min((cleanAr.match(reLaugh) || []).length, 3) / 3.0,
    Math.min((cleanAr.match(reFormal) || []).length, 3) / 3.0,
    Math.min((cleanAr.match(reInformal) || []).length, 3) / 3.0,
    Math.min((cleanAr.match(reThreat) || []).length, 3) / 3.0,
    Math.min((cleanAr.match(reAnger) || []).length, 3) / 3.0,
    Math.min((cleanAr.match(reSad) || []).length, 3) / 3.0,
    Math.min(tokens.length, 30) / 30.0,
    Math.min(avgLen, 10) / 10.0,
    Math.min(punctCount / Math.max(raw.length, 1), 0.5) * 2.0,
  ];
}

function classifyLocal(text, lang) {
  const clf = BUNDLE.classifiers[lang];
  const classes = clf.classes;
  const scores = [...clf.intercept];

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
  });
  Object.entries(cVec).forEach(([g, v]) => {
    const nv = v / cNorm;
    const weights = clf.char_tfidf[g].w;
    for (let c = 0; c < classes.length; c++) scores[c] += nv * weights[c];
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

  return {
    language: lang,
    prediction: { label: bestLabel, confidence: Number((probs[bestIdx] * 100).toFixed(2)), probabilities: probMap },
    reason: "",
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

function predictLocal(prompt, lang) {
  const clean = lang === "ar" ? normalizeArabic(prompt, true, false, true) : prompt.toLowerCase();
  const toks = clean.match(lang === "ar" ? /[\u0600-\u06FF0-9]+/g : /[a-z0-9']+/g) || [];
  const tbl = BUNDLE.language_models[lang].lstm;
  const lookup = (seq) => {
    for (let len = Math.min(seq.length, 4); len >= 1; len--) {
      const k = seq.slice(-len).join(" ");
      if (tbl.contexts[k]) return tbl.contexts[k];
    }
    return tbl.fallback;
  };
  const preds = lookup(toks).slice(0, 5).map((x) => ({ word: x.w, prob: x.p }));
  const added = [];
  const seq = [...toks];
  for (let i = 0; i < 6; i++) {
    const cands = lookup(seq);
    const pick = cands.find((c) => c.w !== seq[seq.length - 1]) || cands[0];
    if (pick) {
      seq.push(pick.w);
      added.push(pick.w);
    }
  }
  return { language: lang, prompt: prompt.trim(), continuation: added.join(" "), predictions: preds };
}

// ============================================================================
// RUNNERS (UI HANDLERS)
// ============================================================================
async function runClassify() {
  const inputEl = document.getElementById("tone-input");
  const btn = document.getElementById("btn-classify");
  const reasonEl = document.getElementById("groq-reason");
  const text = inputEl.value.trim();
  if (!text || !BUNDLE) return;

  const lg = detectLanguage(text);
  inputEl.dir = lg === "ar" ? "rtl" : "ltr";
  document.getElementById("tone-lang-tag").textContent = lg === "ar" ? "العربية" : "English";

  let data = null;
  let posTokens = quickPosLocal(text, lg);
  reasonEl.classList.add("hidden");
  reasonEl.textContent = "";

  if (API_KEY) {
    btn.disabled = true;
    btn.textContent = "⏳ جاري التحليل...";
    try {
      data = await classifyWithAI(text, lg);
    } catch (err) {
      reasonEl.textContent = `⚠️ ${err.message}`;
      reasonEl.classList.remove("hidden");
      data = classifyLocal(text, lg);
    } finally {
      btn.disabled = false;
      btn.textContent = "تحليل الجملة / Analyze";
    }
  } else if (API_ONLINE) {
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
    posTokens = anData.linguistics.tokens || posTokens;
  } else {
    data = classifyLocal(text, lg);
  }

  const pred = data.prediction;
  const meta = getClassMeta(pred.label);
  document.getElementById("tone-result-card").style.borderTopColor = meta.color;
  document.getElementById("res-emoji").textContent = meta.emoji;
  document.getElementById("res-ar").textContent = meta.ar;
  document.getElementById("res-en").textContent = meta.en;
  document.getElementById("res-conf").textContent = `${pred.confidence.toFixed(1)}%`;

  if (data.reason) {
    reasonEl.textContent = `💬 التفسير: ${data.reason}`;
    reasonEl.dir = lg === "ar" ? "rtl" : "ltr";
    reasonEl.classList.remove("hidden");
  }

  const barsEl = document.getElementById("prob-bars");
  barsEl.innerHTML = "";
  const clsKeys = Object.keys(pred.probabilities || {});
  const sorted = clsKeys
    .map((cls) => ({ cls, pct: (pred.probabilities[cls] || 0) * 100, m: getClassMeta(cls) }))
    .sort((a, b) => b.pct - a.pct);

  sorted.forEach(({ pct, m }) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span class="bar-label">${m.emoji} ${lg === "ar" ? m.ar : m.en}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%; background:${m.color};"></div></div>
      <span class="bar-pct">${pct.toFixed(1)}%</span>
    `;
    barsEl.appendChild(row);
  });

  const posEl = document.getElementById("pos-pills");
  posEl.innerHTML = "";
  posEl.dir = lg === "ar" ? "rtl" : "ltr";
  posTokens.slice(0, 14).forEach((t) => {
    const s = document.createElement("span");
    s.className = "pill";
    s.innerHTML = `<b>${escapeHtml(t.text)}</b> (${t.pos})`;
    posEl.appendChild(s);
  });
}

async function runPredict() {
  const inp = document.getElementById("lm-input");
  const btn = document.getElementById("btn-predict");
  const prompt = inp.value.trim();
  if (!prompt || !BUNDLE) return;

  const lg = detectLanguage(prompt);
  inp.dir = lg === "ar" ? "rtl" : "ltr";
  const lmTag = document.getElementById("lm-engine-tag");
  if (lmTag) lmTag.textContent = lg === "ar" ? "العربية" : "English";

  let out;
  if (API_KEY) {
    btn.disabled = true;
    btn.textContent = "⏳ بيكمل الجملة...";
    try {
      out = await completeWithAI(prompt, lg);
    } catch (err) {
      out = { language: lg, prompt, continuation: `(⚠️ ${err.message})`, predictions: [] };
    } finally {
      btn.disabled = false;
      btn.textContent = "كمّل الجملة / Complete";
    }
  } else if (API_ONLINE) {
    const res = await fetch("/api/predict-next", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, lang_mode: LANG_MODE, num_words: 6, temperature: 0.8 }),
    });
    const d = await res.json();
    const full = d.lstm.completion || prompt;
    const cont = full.toLowerCase().startsWith(prompt.toLowerCase()) ? full.slice(prompt.length).trim() : full;
    out = { language: d.language, prompt, continuation: cont, predictions: d.lstm.predictions };
  } else {
    out = predictLocal(prompt, lg);
  }

  const isAr = out.language === "ar";
  const compEl = document.getElementById("lm-completion");
  compEl.dir = isAr ? "rtl" : "ltr";
  compEl.innerHTML = `${escapeHtml(out.prompt)} <span class="cont-highlight">${escapeHtml(out.continuation)}</span>`;

  const pillsBox = document.getElementById("next-word-pills");
  pillsBox.innerHTML = "";
  pillsBox.dir = isAr ? "rtl" : "ltr";
  (out.predictions || []).forEach((p) => {
    const b = document.createElement("button");
    b.className = "word-btn";
    b.innerHTML = `${escapeHtml(p.word)} <small>${p.prob}%</small>`;
    b.onclick = () => {
      inp.value = `${inp.value.trim()} ${p.word}`;
      runPredict();
    };
    pillsBox.appendChild(b);
  });
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

window.addEventListener("DOMContentLoaded", init);
