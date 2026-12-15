import os
import re
import gc
import glob
import json
import time
import uuid
import asyncio
from pathlib import Path
from typing import Optional, List, Dict, Any

import httpx
import numpy as np
import librosa
import yt_dlp
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="GuitarSense Backend v5", version="5.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

AUDIO_DIR = Path("/tmp/guitarsense_audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
MAX_CACHED_FILES = 12
MAX_AUDIO_SECONDS = 360  # 6 mins max to keep Render 512MB RAM safe
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

NOTES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']


class AnalyzeUrlRequest(BaseModel):
    url: str
    gemini_api_key: Optional[str] = None
    song_hint: Optional[str] = None


class AiCoachRequest(BaseModel):
    query: str
    gemini_api_key: Optional[str] = None


def cleanup_old_audio():
    files = sorted(AUDIO_DIR.glob("*.mp3"), key=lambda p: p.stat().st_mtime)
    now = time.time()
    for p in files:
        if now - p.stat().st_mtime > 1200:
            try:
                p.unlink()
            except Exception:
                pass
    files = sorted(AUDIO_DIR.glob("*.mp3"), key=lambda p: p.stat().st_mtime)
    while len(files) > MAX_CACHED_FILES:
        oldest = files.pop(0)
        try:
            oldest.unlink()
        except Exception:
            pass


def build_chord_templates() -> Dict[str, np.ndarray]:
    templates = {}
    for i, root in enumerate(NOTES):
        maj = np.zeros(12, dtype=np.float32)
        maj[i] = 1.25
        maj[(i + 4) % 12] = 1.0
        maj[(i + 7) % 12] = 1.0
        templates[root] = maj / np.linalg.norm(maj)

        min_v = np.zeros(12, dtype=np.float32)
        min_v[i] = 1.25
        min_v[(i + 3) % 12] = 1.0
        min_v[(i + 7) % 12] = 1.0
        templates[root + "m"] = min_v / np.linalg.norm(min_v)

        dom7 = np.zeros(12, dtype=np.float32)
        dom7[i] = 1.2
        dom7[(i + 4) % 12] = 0.95
        dom7[(i + 7) % 12] = 0.95
        dom7[(i + 10) % 12] = 0.85
        templates[root + "7"] = dom7 / np.linalg.norm(dom7)
    return templates


CHORD_TEMPLATES = build_chord_templates()


def match_chroma_vector(vec: np.ndarray) -> str:
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return "C"
    v = vec / norm
    best_chord = "C"
    best_score = -1.0
    for name, tpl in CHORD_TEMPLATES.items():
        score = float(np.dot(v, tpl))
        if name.endswith("7"):
            score *= 0.94
        if score > best_score:
            best_score = score
            best_chord = name
    return best_chord


def download_audio_from_url(url: str, job_id: str) -> Dict[str, Any]:
    out_tpl = str(AUDIO_DIR / f"{job_id}.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_tpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 20,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "96",
            }
        ],
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        duration = float(info.get("duration") or 0)
        if duration > MAX_AUDIO_SECONDS:
            raise ValueError(f"Video quá dài ({int(duration)}s). Vui lòng chọn bản cover dưới 6 phút.")
        title = info.get("title") or "Bản cover chưa đặt tên"
        uploader = info.get("uploader") or info.get("channel") or ""

    mp3_path = AUDIO_DIR / f"{job_id}.mp3"
    if not mp3_path.exists():
        matches = glob.glob(str(AUDIO_DIR / f"{job_id}.*"))
        if not matches:
            raise FileNotFoundError("Không thể tải luồng âm thanh từ đường dẫn này.")
        mp3_path = Path(matches[0])

    return {
        "path": mp3_path,
        "title": title,
        "uploader": uploader,
        "duration": duration,
    }


def analyze_audio_file(audio_path: Path) -> Dict[str, Any]:
    # sr=16000 keeps memory low for Render Free 512MB RAM
    y, sr = librosa.load(str(audio_path), sr=16000, mono=True, duration=MAX_AUDIO_SECONDS)
    duration = float(librosa.get_duration(y=y, sr=sr))
    if duration < 2.0:
        raise ValueError("File âm thanh quá ngắn để phân tích.")

    num_bars = 120
    hop_wave = max(1, len(y) // num_bars)
    waveform = []
    for i in range(num_bars):
        seg = y[i * hop_wave : (i + 1) * hop_wave]
        peak = float(np.max(np.abs(seg))) if len(seg) else 0.1
        waveform.append(round(max(0.08, min(0.98, peak)), 3))

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = int(round(float(np.atleast_1d(tempo)[0])))
    if bpm < 55:
        bpm = bpm * 2 if bpm > 28 else 78
    elif bpm > 175:
        bpm = bpm // 2

    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=1024)
    times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=1024)

    sec_per_bar = (60.0 / bpm) * 4.0
    num_music_bars = max(4, min(110, int(duration // sec_per_bar)))
    timeline = []
    chord_counts: Dict[str, int] = {}

    for b in range(num_music_bars):
        t0 = b * sec_per_bar
        t1 = (b + 1) * sec_per_bar
        mask = (times >= t0) & (times < t1)
        if not np.any(mask):
            continue
        bar_chroma = np.mean(chroma[:, mask], axis=1)
        chord = match_chroma_vector(bar_chroma)
        timeline.append({"time": round(t0, 2), "chord": chord})
        chord_counts[chord] = chord_counts.get(chord, 0) + 1

    top_key = max(chord_counts.items(), key=lambda kv: kv[1])[0] if chord_counts else "Am"

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    mean_onset = float(np.mean(onset_env))
    if bpm < 84:
        style = "Ballad 4/4"
        pattern = ["D", "-", "D", "U", "-", "U", "D", "U"]
    elif bpm < 105:
        style = "Pop Acoustic (Có đập dây)"
        pattern = ["D", "-", "X", "U", "-", "U", "X", "U"]
    elif mean_onset > 1.35:
        style = "Disco / Upbeat 4/4"
        pattern = ["D", "U", "X", "U", "D", "U", "X", "U"]
    else:
        style = "Pop Rock 8 phách"
        pattern = ["D", "-", "D", "U", "D", "U", "D", "U"]

    del y, chroma, onset_env
    gc.collect()

    return {
        "duration": round(duration, 2),
        "bpm": bpm,
        "key": top_key,
        "style": style,
        "pattern": pattern,
        "timeline": timeline,
        "waveform": waveform,
    }


async def call_gemini_guitar_coach(
    api_key: str,
    title: str,
    uploader: str = "",
    detected_bpm: Optional[int] = None,
    detected_key: Optional[str] = None,
    detected_chords: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    if not api_key:
        return None

    chord_summary = ", ".join(detected_chords[:24]) if detected_chords else "Chưa phân tích âm thanh"
    prompt = f"""Bạn là giảng viên Guitar đệm hát chuyên nghiệp tại Việt Nam.
Hãy phân tích chi tiết, gợi ý **3 kiểu đánh khác nhau** (từ dễ đến nâng cao) VÀ ghép **hợp âm chuẩn vào lời bài hát** (dạng [Am]Lời bài hát...) để người dùng nhìn app vừa đàn vừa hát ngay cho bài hát/bản cover sau:
- Tên bài / Truy vấn: {title}
- Người cover / Ca sĩ (nếu có): {uploader or 'Không rõ'}
- Dữ liệu âm thanh đo được (nếu có): BPM = {detected_bpm or 'Tự ước lượng'}, Tông chính = {detected_key or 'Tự ước lượng'}, Hợp âm đo được = [{chord_summary}].

Hãy trả về DUY NHẤT một đối tượng JSON hợp lệ (không bọc markdown ```json, không thêm lời bình ngoài JSON) theo đúng cấu trúc sau:
{{
  "song_title": "Tên bài hát - Ca sĩ",
  "original_key": "Am",
  "recommended_capo": 0,
  "easy_key": "Am",
  "bpm": 78,
  "time_signature": "4/4",
  "difficulty": "Dễ / Trung bình / Khá",
  "style": "Ballad 4/4",
  "pattern_steps": ["D", "-", "D", "U", "-", "U", "D", "U"],
  "chords_progression": ["Am", "F", "C", "G", "Am", "F", "C", "G"],
  "playing_styles": [
    {{
      "name": "Kiểu 1: Rải dây nhẹ nhàng (Phiên khúc / Mở bài)",
      "level": "Dễ",
      "best_for": "Đoạn Verse / Intro nhẹ nhàng",
      "formula_text": "Bass - 3 - 2 - 3 - 1 - 3 - 2 - 3",
      "steps": ["B", "-", "D", "U", "-", "U", "D", "U"],
      "tip": "Rải đều bằng ngón cái (dây bass) và 3 ngón trỏ-giữa-áp út, giữ ngân dây."
    }},
    {{
      "name": "Kiểu 2: Quạt chả Ballad 4/4 chuẩn (Điệp khúc)",
      "level": "Trung bình",
      "best_for": "Điệp khúc / Cao trào",
      "formula_text": "Xuống - Xuống Lên - Lên Xuống Lên",
      "steps": ["D", "-", "D", "U", "-", "U", "D", "U"],
      "tip": "Lắc cổ tay đều theo phách 1 & 2 & 3 & 4 &, quạt gọn các dây dưới khi đánh lên."
    }},
    {{
      "name": "Kiểu 3: Quạt chả đập dây Chuck / Biến tấu hiện đại",
      "level": "Nâng cao",
      "best_for": "Tạo nhịp trống hiện đại, đánh acoustic chill",
      "formula_text": "Xuống - Đập Lên - Lên Đập Lên",
      "steps": ["D", "-", "X", "U", "-", "U", "X", "U"],
      "tip": "Chặn nhẹ cạnh lòng bàn tay ở phách 2 và 4 để tạo tiếng 'chát' dứt khoát."
    }}
  ],
  "lyrics_with_chords": [
    {{
      "section": "Verse 1",
      "style_hint": "Dùng Kiểu 1 (Rải dây nhẹ)",
      "lines": [
        "[Am]Câu hát mẫu dòng một có [F]chèn hợp âm đúng chữ",
        "[C]Câu hát mẫu dòng hai chuyển [G]sang hợp âm tiếp theo"
      ]
    }},
    {{
      "section": "Điệp khúc (Chorus)",
      "style_hint": "Chuyển sang Kiểu 2 hoặc Kiểu 3 (Quạt chả)",
      "lines": [
        "[F]Câu điệp khúc cao trào [G]với hợp âm đặt ngay [Em]trước chữ cần [Am]chuyển"
      ]
    }}
  ],
  "tips": [
    "Mẹo thực chiến 1 ngắn gọn",
    "Mẹo thực chiến 2 ngắn gọn",
    "Mẹo thực chiến 3 ngắn gọn"
  ]
}}

Lưu ý bắt buộc:
- `playing_styles` PHẢI có đúng 3 kiểu đánh khác nhau thực sự phù hợp với bài hát (ví dụ bài 6/8 thì dùng steps 6 phần tử, bài 4/4 dùng steps 8 phần tử).
- Mảng `steps` và `pattern_steps` CHỈ dùng ký tự: "D" (quạt xuống), "U" (quạt lên), "X" (đập dây), "B" (bass), "-" (nghỉ).
- `lyrics_with_chords`: Viết đầy đủ các đoạn chính (Verse 1, Pre-Chorus nếu có, Điệp khúc/Chorus, Verse 2/Outro nếu biết rõ lời bài hát) với ký hiệu hợp âm đặt trong ngoặc vuông `[Am]` ngay trước âm tiết cần đổi hợp âm (giống Hợp Âm Chuẩn), dùng tông `easy_key` sau khi kẹp Capo để người chơi dễ bấm nhất.
- Hợp âm dùng ký hiệu chuẩn ngắn gọn (C, Cm, C7, D, Dm, D7, E, Em, E7, F, Fm, G, G7, A, Am, A7, Bb, Bm, B7).
- Toàn bộ giải thích viết bằng tiếng Việt tự nhiên."""

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.4,
            "responseMimeType": "application/json",
        },
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = None
        for attempt in range(3):
            resp = await client.post(url, json=payload)
            if resp.status_code not in (503, 429):
                break
            await asyncio.sleep(2 * (attempt + 1))

        if resp.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"Lỗi gọi Gemini API ({resp.status_code}): {resp.text[:220]}",
            )
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        text = re.sub(r"^```json\s*|\s*```$", "", text.strip())
        return json.loads(text)


@app.get("/")
async def root():
    return {
        "status": "ok",
        "service": "GuitarSense Backend v5",
        "model": GEMINI_MODEL,
        "has_server_gemini_key": bool(os.getenv("GEMINI_API_KEY")),
    }


@app.get("/api/audio/{job_id}")
async def get_audio(job_id: str):
    if not re.match(r"^[a-zA-Z0-9_-]+$", job_id):
        raise HTTPException(status_code=400, detail="ID không hợp lệ")
    path = AUDIO_DIR / f"{job_id}.mp3"
    if not path.exists():
        raise HTTPException(status_code=404, detail="File âm thanh đã hết hạn hoặc không tồn tại")
    return FileResponse(str(path), media_type="audio/mpeg", filename=f"{job_id}.mp3")


@app.post("/api/analyze-url")
async def analyze_url(req: AnalyzeUrlRequest, request: Request):
    cleanup_old_audio()
    job_id = uuid.uuid4().hex[:12]
    try:
        dl = await asyncio.to_thread(download_audio_from_url, req.url.strip(), job_id)
        analysis = await asyncio.to_thread(analyze_audio_file, dl["path"])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Không thể trích xuất/phân tích link này: {str(e)}")

    api_key = (req.gemini_api_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    coach = None
    coach_error = None
    if api_key:
        try:
            detected_chords = [item["chord"] for item in analysis["timeline"]]
            coach = await call_gemini_guitar_coach(
                api_key=api_key,
                title=req.song_hint or dl["title"],
                uploader=dl["uploader"],
                detected_bpm=analysis["bpm"],
                detected_key=analysis["key"],
                detected_chords=detected_chords,
            )
        except Exception as ce:
            coach_error = str(ce)

    base_url = str(request.base_url).rstrip("/")
    return {
        "job_id": job_id,
        "title": dl["title"],
        "uploader": dl["uploader"],
        "audio_url": f"{base_url}/api/audio/{job_id}",
        "analysis": analysis,
        "coach": coach,
        "coach_error": coach_error,
    }


@app.post("/api/ai-coach")
async def ai_coach(req: AiCoachRequest):
    api_key = (req.gemini_api_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=400, detail="Thiếu Gemini API Key. Hãy nhập API Key trong phần Cài đặt của app hoặc trên Render.")
    coach = await call_gemini_guitar_coach(api_key=api_key, title=req.query.strip())
    return {"coach": coach}
