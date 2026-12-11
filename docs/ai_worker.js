/* Browser Open-Domain Multilingual AI Worker (Transformers.js v3 + Qwen2.5-0.5B-Instruct) */

import { env, pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

env.allowLocalModels = false;

const MODEL_ID = "onnx-community/Qwen2.5-0.5B-Instruct";
let generator = null;
let loadingPromise = null;

const VALID_LABELS = ["sad", "humor", "shouting", "threat", "formal", "informal", "normal"];
const AR_LABEL_MAP = [
  [/sad|حزين|حزن|زعلان|مخنوق|اكتئاب|بعيط|مكسور|مقهور|ألم|الم/i, "sad"],
  [/humor|funny|laugh|مضحك|ضحك|نكتة|نكته|هزار|كوميدي|فكاهة/i, "humor"],
  [/shout|angry|anger|yell|زعيق|غضب|عصبي|متعصب|صراخ/i, "shouting"],
  [/threat|aggress|danger|تهديد|عدواني|توعد|أذى/i, "threat"],
  [/formal|official|polite|رسمي|أكاديمي|اكاديمي|مهذب/i, "formal"],
  [/informal|casual|slang|غير رسمي|عامي|عادي بين/i, "informal"],
  [/normal|neutral|عادي|محايد|طبيعي/i, "normal"],
];

function parseLabel(rawText) {
  const clean = (rawText || "").trim().toLowerCase();
  for (const lbl of VALID_LABELS) {
    if (clean === lbl || new RegExp(`\\b${lbl}\\b`).test(clean)) return lbl;
  }
  for (const [rx, lbl] of AR_LABEL_MAP) {
    if (rx.test(rawText || "")) return lbl;
  }
  return null;
}

async function ensureLoaded() {
  if (generator) return generator;
  if (!loadingPromise) {
    loadingPromise = pipeline("text-generation", MODEL_ID, {
      dtype: "q4",
      progress_callback: (info) => {
        if (info && typeof info.progress === "number") {
          self.postMessage({
            type: "progress",
            progress: Math.round(info.progress),
            file: info.file || "",
            status: info.status || "downloading",
          });
        }
      },
    }).then((pipe) => {
      generator = pipe;
      self.postMessage({ type: "ready" });
      return pipe;
    }).catch((err) => {
      loadingPromise = null;
      self.postMessage({ type: "error", message: String(err?.message || err) });
      throw err;
    });
  }
  return loadingPromise;
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  try {
    if (msg.type === "load") {
      await ensureLoaded();
      return;
    }

    const pipe = await ensureLoaded();

    if (msg.type === "classify") {
      const messages = [
        {
          role: "system",
          content:
            "You are a bilingual Arabic and English text tone classifier. " +
            "Classify the user's text into EXACTLY ONE label from: sad, humor, shouting, threat, formal, informal, normal. " +
            "Reply with ONLY that single lowercase English label and nothing else.",
        },
        { role: "user", content: msg.text },
      ];
      const out = await pipe(messages, { max_new_tokens: 10, do_sample: false });
      const raw = out?.[0]?.generated_text?.at(-1)?.content || "";
      const label = parseLabel(raw);
      self.postMessage({ type: "classify_result", id: msg.id, label, raw });
    } else if (msg.type === "complete") {
      const isAr = msg.lang === "ar";
      const contMessages = [
        {
          role: "system",
          content: isAr
            ? "أنت نظام ذكي لإكمال الجمل العربية. أكمل الجملة التي يكتبها المستخدم مباشرة بـ 5 إلى 10 كلمات طبيعية ومناسبة للسياق. اكتب التكملة فقط بدون إعادة الجملة الأصلية وبدون شرح أو علامات تنصيص."
            : "You are a smart sentence autocomplete engine. Continue the user's partial sentence naturally with 5 to 10 words. Output ONLY the continuation words without repeating the prompt, without quotes, and without explanation.",
        },
        { role: "user", content: msg.prompt },
      ];
      const out1 = await pipe(contMessages, {
        max_new_tokens: 34,
        do_sample: true,
        temperature: 0.7,
        top_p: 0.9,
        repetition_penalty: 1.15,
      });
      let cont = (out1?.[0]?.generated_text?.at(-1)?.content || "")
        .replace(/^["'«»\s]+|["'«»\s]+$/g, "")
        .replace(/\s+/g, " ")
        .trim();

      // Avoid echoing prompt if model repeated it
      if (cont.toLowerCase().startsWith(msg.prompt.trim().toLowerCase())) {
        cont = cont.slice(msg.prompt.trim().length).trim();
      }
      const fullCompletion = cont ? `${msg.prompt.trim()} ${cont}` : msg.prompt.trim();

      // Generate 5 contextual single-word next-word options
      const nextMessages = [
        {
          role: "system",
          content: isAr
            ? "اقترح 5 كلمات عربية مفردة فقط يمكن أن تأتي مباشرة بعد الجملة التالية. افصل بينها بفاصلة فقط بدون أرقام أو شرح."
            : "Give ONLY 5 single-word natural next words that could immediately follow the user's text, separated by commas, in English. No numbering, no explanation.",
        },
        { role: "user", content: msg.prompt },
      ];
      const out2 = await pipe(nextMessages, { max_new_tokens: 24, do_sample: false });
      const rawNext = out2?.[0]?.generated_text?.at(-1)?.content || "";

      const candidates = [];
      const firstContWord = cont.split(/\s+/)[0]?.replace(/[.,!؟?؛:،"']/g, "");
      if (firstContWord && firstContWord.length >= 1) candidates.push(firstContWord);

      rawNext
        .split(/[,،\n]+/)
        .map((w) => w.trim().split(/\s+/)[0]?.replace(/[.,!؟?؛:،"'\-0-9]/g, ""))
        .filter((w) => w && w.length >= 1)
        .forEach((w) => {
          if (!candidates.includes(w)) candidates.push(w);
        });

      const weights = [42, 24, 16, 11, 7];
      const nextWords = candidates.slice(0, 5).map((word, idx) => ({
        word,
        prob: weights[idx] || 5,
      }));

      self.postMessage({
        type: "complete_result",
        id: msg.id,
        completion: fullCompletion,
        nextWords,
      });
    }
  } catch (err) {
    self.postMessage({ type: "error", id: msg.id, message: String(err?.message || err) });
  }
};
