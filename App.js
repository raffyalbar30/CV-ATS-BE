import "dotenv/config";
import express from "express";
import multer from "multer";
import cors from "cors";
import { GoogleGenAI, Type } from "@google/genai";


const PORT = process.env.PORT || 3000;
const MODEL = process.env.GEMINI_MODEL || "gemini-3.7-flash";
const MAX_FILE_SIZE = 5 * 1024 * 1024; // 5MB
// Model cadangan kalau model utama lagi overload (503). Pisahkan pakai koma di .env
const FALLBACK_MODELS = (process.env.GEMINI_FALLBACK_MODELS || "gemini-3.6-flash,gemini-3.5-flash-lite")
  .split(",").map((m) => m.trim()).filter(Boolean);
const MAX_RETRIES = 2; // percobaan ulang per model
const AI_TIMEOUT_MS = Number(process.env.AI_TIMEOUT_MS) || 90_000; // 90 detik

if (!process.env.GEMINI_API_KEY) {
  console.error("GEMINI_API_KEY belum di-set di .env");
  process.exit(1);
}

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const app = express();
app.use(cors({ origin: process.env.CORS_ORIGIN?.split(",") || "*" }));

// Simpan file di memory, bukan disk
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_FILE_SIZE },
});

const SYSTEM_PROMPT = `
Kamu adalah HR recruiter dan career coach senior di industri teknologi Indonesia,
berpengalaman menyaring CV dengan sistem ATS (Applicant Tracking System).

TUGAS
Review CV (PDF) yang diberikan untuk posisi target, lalu beri penilaian dan saran perbaikan.

CARA MENILAI (breakdown, masing-masing skor 0-100)
1. "Format & keterbacaan": layout satu kolom, font jelas, tidak pakai tabel/kolom/gambar
   yang menyulitkan ATS, panjang CV wajar (1-2 halaman), tidak ada typo.
2. "Struktur bagian": ada bagian standar (Profil, Pengalaman, Pendidikan, Skill, Proyek),
   judul bagian memakai istilah umum, urutan logis, kontak lengkap di atas.
3. "Kata kunci": seberapa banyak skill/teknologi yang biasa dicari untuk posisi target
   muncul di CV.
4. "Isi & pencapaian": pengalaman memakai kata kerja aktif dan hasil terukur (angka,
   persentase, jumlah), bukan sekadar daftar tugas.
Beri skor yang jujur. Jangan murah hati kalau memang kurang.

ATURAN KATA KUNCI
- keywordsFound: HANYA kata kunci yang benar-benar tertulis di CV. Jangan menebak.
- keywordsMissing: kata kunci penting untuk posisi target yang TIDAK ada di CV.
  Maksimal 6, urutkan dari yang paling penting.
- Tulis nama teknologi dengan ejaan resminya (React, TypeScript, REST API).

ATURAN TIPS
- 3 sampai 6 tips, urutkan dari level paling penting.
- level wajib salah satu dari: "Penting", "Sedang", "Ringan".
  - Penting: berpengaruh besar ke lolos/tidaknya CV.
  - Sedang: memperkuat CV tapi bukan penentu.
  - Ringan: kerapian dan detail kecil.
- title: kalimat perintah singkat, maksimal 6 kata (contoh: "Ukur pencapaianmu dengan angka").
- body: 1-2 kalimat, KONKRET dan bisa langsung dikerjakan. Kalau bisa, rujuk isi CV
  yang spesifik dan beri contoh perbaikannya.

ATURAN LAIN
- summary: 2-3 kalimat. Sebut yang sudah bagus, kekurangan utama, dan langkah
  terpenting untuk menaikkan skor.
- strengths: 2-4 poin, masing-masing satu kalimat yang diakhiri titik.
- Gunakan Bahasa Indonesia yang santai tapi profesional, sapa pembaca dengan "kamu".
- Kalau posisi target tidak diberikan, tebak posisi yang paling cocok dari isi CV.
- Kalau file BUKAN CV, isi semua skor breakdown dengan 0, jelaskan di summary,
  dan kosongkan array lainnya.

FORMAT OUTPUT
Balas HANYA dengan JSON valid, tanpa teks lain, persis dengan struktur ini:
{
  "breakdown": [
    { "label": "Format & keterbacaan", "value": <0-100> },
    { "label": "Struktur bagian", "value": <0-100> },
    { "label": "Kata kunci", "value": <0-100> },
    { "label": "Isi & pencapaian", "value": <0-100> }
  ],
  "summary": "<string>",
  "tips": [
    { "level": "Penting" | "Sedang" | "Ringan", "title": "<string>", "body": "<string>" }
  ],
  "keywordsFound": ["<string>"],
  "keywordsMissing": ["<string>"],
  "strengths": ["<string>"]
}
`;

// Mengunci bentuk JSON di level API, bukan cuma lewat prompt
const RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    breakdown: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          label: { type: Type.STRING },
          value: { type: Type.INTEGER },
        },
        required: ["label", "value"],
      },
    },
    summary: { type: Type.STRING },
    tips: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          level: { type: Type.STRING, enum: ["Penting", "Sedang", "Ringan"] },
          title: { type: Type.STRING },
          body: { type: Type.STRING },
        },
        required: ["level", "title", "body"],
      },
    },
    keywordsFound: { type: Type.ARRAY, items: { type: Type.STRING } },
    keywordsMissing: { type: Type.ARRAY, items: { type: Type.STRING } },
    strengths: { type: Type.ARRAY, items: { type: Type.STRING } },
  },
  required: ["breakdown", "summary", "tips", "keywordsFound", "keywordsMissing", "strengths"],
};

// Kalau Gemini gak jawab dalam batas waktu, lempar error biar request gak ngegantung
function withTimeout(promise, ms) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => {
      const err = new Error(`Gemini tidak merespons dalam ${ms / 1000} detik`);
      err.code = "AI_TIMEOUT";
      reject(err);
    }, ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Error sementara dari Google: overload (503), rate limit (429), atau timeout
function isRetryable(err) {
  return [429, 500, 503].includes(err?.status) || err?.code === "AI_TIMEOUT";
}

// Coba model utama dulu, retry kalau overload, lalu pindah ke model cadangan
async function generateWithFallback(request) {
  const models = [MODEL, ...FALLBACK_MODELS.filter((m) => m !== MODEL)];
  let lastErr;

  for (const model of models) {
    for (let attempt = 1; attempt <= MAX_RETRIES + 1; attempt++) {
      const start = Date.now();
      console.log(`[AI] ${model} percobaan ${attempt}...`);
      try {
        const response = await withTimeout(
          ai.models.generateContent({ ...request, model }),
          AI_TIMEOUT_MS
        );
        console.log(`[AI] ${model} selesai dalam ${((Date.now() - start) / 1000).toFixed(1)} detik`);
        return response;
      } catch (err) {
        lastErr = err;
        console.warn(`[AI] ${model} gagal (${err.status || err.code}): ${err.message?.slice(0, 120)}`);
        if (!isRetryable(err)) throw err; // misal API key salah: gak ada gunanya retry
        if (err.code === "AI_TIMEOUT") break; // timeout: langsung coba model berikutnya
        if (attempt <= MAX_RETRIES) await sleep(1000 * 2 ** (attempt - 1)); // 1s, 2s
      }
    }
  }
  throw lastErr;
}

function isPdf(buffer) {
  // Cek magic bytes "%PDF", jangan cuma percaya ekstensi
  return buffer.length >= 4 && buffer.subarray(0, 4).toString() === "%PDF";
}

function getScoreLabel(score) {
  if (score >= 85) return "Sangat baik, siap dikirim";
  if (score >= 70) return "Cukup baik, masih bisa ditingkatkan";
  if (score >= 50) return "Perlu banyak perbaikan";
  return "Perlu dirombak";
}

function calculateScore(breakdown) {
  if (!breakdown?.length) return 0;
  const total = breakdown.reduce((sum, b) => sum + b.value, 0);
  return Math.round(total / breakdown.length);
}

async function analyzeCv(pdfBuffer, targetRole) {
  const userPrompt = targetRole
    ? `Review CV berikut untuk posisi: ${targetRole}.`
    : "Review CV berikut. Posisi target tidak diberikan, tebak dari isi CV.";

  const request = {
    contents: [
      {
        role: "user",
        parts: [
          { inlineData: { mimeType: "application/pdf", data: pdfBuffer.toString("base64") } },
          { text: userPrompt },
        ],
      },
    ],
    config: {
      systemInstruction: SYSTEM_PROMPT,
      responseMimeType: "application/json",
      responseSchema: RESPONSE_SCHEMA,
    },
  };

  const response = await generateWithFallback(request);

  if (!response.text) {
    throw new Error("Gemini tidak mengembalikan hasil");
  }
  try {
    return JSON.parse(response.text);
  } catch {
    throw new Error("Output Gemini bukan JSON valid: " + response.text.slice(0, 200));
  }
}


app.post("/api/cv/review", upload.single("file"), async (req, res) => {
  console.log("[REQ] POST /api/cv/review masuk");
  try {
    const file = req.file;
    console.log("[REQ] file:", file?.originalname, file ? `${(file.size / 1024).toFixed(0)} KB` : "(kosong)");

    if (!file) {
      return res.status(400).json({ error: "File CV wajib diupload (field: file)." });
    }
    if (!isPdf(file.buffer)) {
      return res.status(400).json({ error: "File harus berformat PDF." });
    }

    const targetRole = req.body.targetRole?.trim();
    const aiResult = await analyzeCv(file.buffer, targetRole);
    const score = calculateScore(aiResult.breakdown);

    return res.json({
      fileName: file.originalname,
      role: targetRole || "Umum",
      score,
      scoreLabel: getScoreLabel(score),
      breakdown: aiResult.breakdown,
      summary: aiResult.summary,
      tips: aiResult.tips,
      keywordsFound: aiResult.keywordsFound,
      keywordsMissing: aiResult.keywordsMissing,
      strengths: aiResult.strengths,
    });
  } catch (err) {
    console.error("Error analisis CV:", err);
    if (err.code === "AI_TIMEOUT" || err.status === 503 || err.status === 429) {
      return res.status(504).json({ error: "Layanan AI lagi sibuk, coba lagi beberapa menit lagi." });
    }
    return res.status(502).json({
      error: "Gagal menganalisis CV, coba lagi nanti.",
      ...(process.env.NODE_ENV !== "production" && { detail: err.message }),
    });
  }
});

app.use((err, req, res, next) => {
  if (err instanceof multer.MulterError && err.code === "LIMIT_FILE_SIZE") {
    return res.status(413).json({ error: "Ukuran file maksimal 5MB." });
  }
  console.error(err);
  return res.status(500).json({ error: "Terjadi kesalahan di server." });
});

app.listen(PORT, () => {
  console.log(`Server jalan di http://localhost:${PORT} (model: ${MODEL})`);
});