import os
import re
import gc
import glob
import json
import time
import uuid
import asyncio
from pathlib import Path
from urllib.parse import quote_plus, urlparse, parse_qs
from typing import Optional, List, Dict, Any

import httpx
import numpy as np
import librosa
import yt_dlp
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="GuitarSense Backend v9.2", version="9.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

AUDIO_DIR = Path("/tmp/guitarsense_audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
COOKIES_PATH = Path("/etc/secrets/cookies.txt")
MAX_CACHED_FILES = 12
MAX_AUDIO_SECONDS = 360

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

NOTES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
VALID_STEP_TOKENS = {"D", "U", "d", "u", "X", "B", "1", "2", "3", "4", "P", "-"}

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8",
}

PLAYING_KEYWORDS = [
    "điệu", "quạt", "rải", "capo", "bass", "3 2 1", "321", "3-2-1", "3 2 3",
    "xuống", "lên", "đập", "chuck", "bùm", "chát", "nhịp", "4/4", "6/8", "3/4",
    "ballad", "bolero", "disco", "slow", "valse", "fox", "rumba", "blues",
    "móc", "tỉa", "cách đánh", "tông", "tone", "bpm", "fingerstyle", "chuyển"
]


class AnalyzeUrlRequest(BaseModel):
    url: str
    gemini_api_key: Optional[str] = None
    song_hint: Optional[str] = None


class AiCoachRequest(BaseModel):
    query: str
    gemini_api_key: Optional[str] = None


class PatternImageRequest(BaseModel):
    image_base64: str
    mime_type: str = "image/jpeg"
    name_hint: Optional[str] = None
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


def normalize_youtube_url(url: str) -> Optional[str]:
    """Extract canonical https://www.youtube.com/watch?v=VIDEO_ID from any YouTube URL."""
    if not url:
        return None
    s = url.strip()
    if "youtube.com" not in s and "youtu.be" not in s:
        return None
    try:
        parsed = urlparse(s)
        host = (parsed.netloc or "").lower()
        vid = None
        if "youtu.be" in host:
            vid = parsed.path.strip("/").split("/")[0]
        elif "youtube.com" in host:
            if parsed.path.startswith("/shorts/") or parsed.path.startswith("/embed/") or parsed.path.startswith("/live/"):
                parts = [p for p in parsed.path.split("/") if p]
                if len(parts) >= 2:
                    vid = parts[1]
            else:
                qs = parse_qs(parsed.query)
                vid = (qs.get("v") or [None])[0]
        if vid and re.match(r"^[A-Za-z0-9_-]{8,15}$", vid):
            return f"https://www.youtube.com/watch?v={vid}"
    except Exception:
        pass
    return None


def _sanitize_steps(steps: Any, fallback: List[str]) -> List[str]:
    if not isinstance(steps, list) or len(steps) not in (6, 8, 16):
        return fallback
    cleaned = []
    for tok in steps:
        t = str(tok).strip()
        if t in VALID_STEP_TOKENS:
            cleaned.append(t)
        else:
            cleaned.append("-")
    return cleaned


def _clean_song_query(q: str) -> str:
    clean_q = re.sub(r"https?://\S+", "", q)
    clean_q = re.sub(
        r"\(.*?\)|\[.*?\]|official|mv|cover|acoustic|guitar|lyrics?|hướng dẫn|cách đánh|chơi đàn",
        "",
        clean_q,
        flags=re.I,
    ).strip()
    clean_q = re.sub(r"\s+", " ", clean_q)
    return clean_q or q.strip()


def _filter_guitar_comments(raw_texts: List[str], limit: int = 8) -> List[str]:
    scored = []
    seen = set()
    for txt in raw_texts:
        s = re.sub(r"\s+", " ", txt).strip()
        if len(s) < 12 or len(s) > 450:
            continue
        low = s.lower()
        if low in seen:
            continue
        score = sum(1 for kw in PLAYING_KEYWORDS if kw in low)
        if score > 0:
            seen.add(low)
            scored.append((score, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:limit]]


async def fetch_youtube_oembed(url: str) -> Optional[Dict[str, str]]:
    try:
        async with httpx.AsyncClient(headers=BROWSER_HEADERS, timeout=8.0) as client:
            r = await client.get(f"https://www.youtube.com/oembed?url={quote_plus(url)}&format=json")
            if r.status_code == 200:
                d = r.json()
                return {
                    "title": d.get("title") or "",
                    "uploader": d.get("author_name") or "",
                }
    except Exception:
        pass
    return None


# ==================== 1. HOPAMCHUAN & HOPAMVIET SCRAPER ====================

def _extract_comments_from_soup(soup: BeautifulSoup) -> List[str]:
    candidates = []
    selectors = [
        ".comment-content", ".comment-body", ".comment-text", ".comment-item",
        "#comments p", ".comments-list p", ".cmt-content", "div[class*='comment'] p",
        ".song-comment", ".user-comment", ".media-body"
    ]
    for sel in selectors:
        for el in soup.select(sel):
            txt = el.get_text(" ", strip=True)
            if txt:
                candidates.append(txt)
    return _filter_guitar_comments(candidates, limit=8)


def _extract_hopamchuan_page(html: str, url: str) -> Optional[Dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    title_el = soup.select_one("h1#song-title, h1.song-title, h1")
    title = title_el.get_text(" ", strip=True) if title_el else ""

    lyric_el = soup.select_one("#song-lyric .pre, #song-lyric, .song-lyric-note")
    if not lyric_el:
        return None

    lines = []
    chord_lines = lyric_el.select(".chord_lyric_line")
    if chord_lines:
        for ln in chord_lines:
            txt = ln.get_text("", strip=False).strip()
            if txt:
                lines.append(txt)
    else:
        raw = lyric_el.get_text("\n", strip=False)
        for ln in raw.splitlines():
            s = ln.strip()
            if s:
                lines.append(s)

    joined = "\n".join(lines)
    if "[" not in joined or "]" not in joined:
        return None

    rhythm_el = soup.select_one("#display-rhythm, .rhythm-name, a[href*='rhythm']")
    rhythm = rhythm_el.get_text(" ", strip=True) if rhythm_el else ""
    tone_match = re.search(r"\[([A-G][#b]?m?(?:7|maj7|sus[24]|add9)?)\]", joined)
    tone = tone_match.group(1) if tone_match else ""
    comments = _extract_comments_from_soup(soup)

    return {
        "source": "hopamchuan.com",
        "url": url,
        "title": title,
        "rhythm": rhythm,
        "tone": tone,
        "raw_lyrics": joined[:5500],
        "comments": comments,
    }


def _extract_hopamviet_page(html: str, url: str) -> Optional[Dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    title_el = soup.select_one("h1")
    title = title_el.get_text(" ", strip=True) if title_el else ""

    lyric_el = soup.select_one("#lyric, .lyric, div[id*='lyric']")
    if not lyric_el:
        return None

    for sp in lyric_el.select("span.hopamchuan, span.chord, a.chord"):
        c = sp.get_text(strip=True)
        if c and not c.startswith("["):
            sp.string = f"[{c}]"

    raw = lyric_el.get_text("\n", strip=False)
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    joined = "\n".join(lines)
    if "[" not in joined or "]" not in joined:
        return None

    rhythm = ""
    info_text = soup.get_text(" ", strip=True)
    m_rhy = re.search(r"Điệu:\s*([A-Za-z0-9\s/]+?)(?:\||•|\n|$)", info_text)
    if m_rhy:
        rhythm = m_rhy.group(1).strip()[:30]

    tone_match = re.search(r"\[([A-G][#b]?m?(?:7|maj7|sus[24]|add9)?)\]", joined)
    tone = tone_match.group(1) if tone_match else ""
    comments = _extract_comments_from_soup(soup)

    return {
        "source": "hopamviet.vn",
        "url": url,
        "title": title,
        "rhythm": rhythm,
        "tone": tone,
        "raw_lyrics": joined[:5500],
        "comments": comments,
    }


async def fetch_from_hopam_sources(query_or_url: str) -> Optional[Dict[str, Any]]:
    q = query_or_url.strip()
    if not q:
        return None

    async with httpx.AsyncClient(headers=BROWSER_HEADERS, follow_redirects=True, timeout=12.0) as client:
        if "hopamchuan.com" in q:
            try:
                r = await client.get(q)
                if r.status_code == 200:
                    return _extract_hopamchuan_page(r.text, str(r.url))
            except Exception:
                return None

        if "hopamviet.vn" in q:
            try:
                r = await client.get(q)
                if r.status_code == 200:
                    return _extract_hopamviet_page(r.text, str(r.url))
            except Exception:
                return None

        clean_q = _clean_song_query(q)
        try:
            sr = await client.get(f"https://hopamchuan.com/search?q={quote_plus(clean_q)}")
            if sr.status_code == 200:
                soup = BeautifulSoup(sr.text, "html.parser")
                a = soup.select_one("a.song-title[href*='/song/'], a[href*='hopamchuan.com/song/']")
                if a and a.get("href"):
                    song_url = a["href"]
                    if song_url.startswith("/"):
                        song_url = "https://hopamchuan.com" + song_url
                    pr = await client.get(song_url)
                    if pr.status_code == 200:
                        res = _extract_hopamchuan_page(pr.text, song_url)
                        if res:
                            return res
        except Exception:
            pass

        try:
            sr = await client.get(f"https://hopamviet.vn/chord/search.html?s={quote_plus(clean_q)}")
            if sr.status_code == 200:
                soup = BeautifulSoup(sr.text, "html.parser")
                a = soup.select_one("a[href*='/chord/song/']")
                if a and a.get("href"):
                    song_url = a["href"]
                    if song_url.startswith("/"):
                        song_url = "https://hopamviet.vn" + song_url
                    pr = await client.get(song_url)
                    if pr.status_code == 200:
                        res = _extract_hopamviet_page(pr.text, song_url)
                        if res:
                            return res
        except Exception:
            pass

    return None


# ==================== 2. YOUTUBE TUTORIAL SEARCH (METADATA BACKUP) ====================

def _search_youtube_tutorials_sync(song_name: str, max_videos: int = 3) -> List[Dict[str, Any]]:
    clean_name = _clean_song_query(song_name)
    if not clean_name:
        return []
    search_opts: Dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": True,
        "socket_timeout": 10,
    }
    if COOKIES_PATH.exists():
        search_opts["cookiefile"] = str(COOKIES_PATH)
    tutorials = []
    try:
        with yt_dlp.YoutubeDL(search_opts) as ydl:
            res = ydl.extract_info(f"ytsearch{max_videos}:hướng dẫn guitar {clean_name}", download=False)
            for entry in (res.get("entries") or [])[:max_videos]:
                vid_url = entry.get("url") or entry.get("webpage_url")
                if vid_url:
                    if not vid_url.startswith("http"):
                        vid_url = f"https://www.youtube.com/watch?v={vid_url}"
                    tutorials.append({
                        "title": entry.get("title") or "Video hướng dẫn Guitar",
                        "channel": entry.get("uploader") or entry.get("channel") or "YouTube",
                        "url": vid_url,
                        "description": "",
                        "transcript_snippet": "",
                    })
    except Exception:
        pass
    return tutorials


async def fetch_youtube_guitar_tutorials(song_name: str) -> List[Dict[str, Any]]:
    return await asyncio.to_thread(_search_youtube_tutorials_sync, song_name, 3)


# ==================== 3. GEMINI DIRECT YOUTUBE VIDEO ANALYZER (SEES ARROWS + HEARS GUITAR!) ====================

def _extract_json_from_text(text: str) -> Dict[str, Any]:
    cleaned = re.sub(r"^```json\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _build_16beat_prompt(
    title: str,
    uploader: str,
    hopam_data: Optional[Dict[str, Any]],
    yt_url: Optional[str],
    extra_note: str = "",
) -> str:
    hopam_block = ""
    if hopam_data:
        cmts = "\n".join(f"  + {c}" for c in (hopam_data.get("comments") or [])[:5])
        cmt_block = ("=== BÌNH LUẬN CỘNG ĐỒNG ===\n" + cmts) if cmts else ""
        hopam_block = (
            f"\n=== HỢP ÂM & LỜI GỐC TỪ {hopam_data['source']} ({hopam_data['url']}) ===\n"
            f"- Tên bài: {hopam_data.get('title') or title}\n"
            f"- Điệu ghi trên trang: {hopam_data.get('rhythm') or 'Không ghi'}\n"
            f"- Tông: {hopam_data.get('tone') or 'Không ghi'}\n"
            f"- Lời & Hợp âm gốc (BẮT BUỘC GIỮ NGUYÊN 100% HỢP ÂM `[Am]` ĐÚNG VỊ TRÍ CHỮ):\n"
            f'"""\n{hopam_data["raw_lyrics"][:4200]}\n"""\n'
            f"{cmt_block}\n"
        )

    if yt_url:
        video_instruction = (
            f"BẠN ĐANG XEM TRỰC TIẾP VIDEO YOUTUBE: {yt_url} (Tiêu đề: {title}, Kênh: {uploader}).\n"
            "NHIỆM VỤ QUAN TRỌNG NHẤT:\n"
            "1. QUAN SÁT KỸ MÀN HÌNH VIDEO để đọc chính xác **sơ đồ mũi tên điệu quạt chả / công thức rải dây** mà người dạy hiển thị trên khung hình "
            "(mũi tên đen TO = đánh nhấn mạnh `D`/`U`, mũi tên đỏ NHỎ hoặc đánh lướt nhẹ = ghost strum `d`/`u`, dấu X/đập = `X`, rải dây = `B`, `1`, `2`, `3`, `4`, `P`).\n"
            "2. NGHE KỸ TIẾNG ĐÀN VÀ LỜI GIẢNG trong video để lấy đúng **vị trí kẹp Capo**, **tốc độ BPM**, **cách rải Verse**, **cách quạt Điệp khúc** (kể cả biến tấu 16 phách móc kép!).\n"
            "3. KHÔNG ĐƯỢC rút gọn thành điệu 8 phách cơ bản nếu video dạy điệu 16 phách có lướt nhẹ (ghost strum)!\n"
            '   - Ví dụ điệu Ballad 16 phách có mũi tên đen to và đỏ nhỏ: `["D","u","d","u","D","u","d","U","d","U","D","u","D","u","D","U"]` (đúng 16 phần tử theo lưới `1 e & a | 2 e & a | 3 e & a | 4 e & a`).'
        )
    else:
        video_instruction = (
            f"Bài hát: {title} ({uploader or 'Không rõ ca sĩ'}). {extra_note}\n"
            "Hãy trích xuất cách đánh chi tiết thực tế (ưu tiên điệu 16 phách có quạt lướt nhẹ `d`/`u` cho đoạn Điệp khúc để nghe dày và cuốn như người đánh thật, kết hợp rải dây `B,3,2,3,1,3,2,3` cho Verse)."
        )

    src_label_default = f"Đọc trực tiếp Video YouTube ({uploader or 'YouTube'})"
    if hopam_data:
        src_label_default += f" + {hopam_data['source']}"

    return f"""Bạn là chuyên gia phân tích kỹ thuật Guitar đệm hát.
{video_instruction}
{hopam_block}

QUY ƯỚC KÝ HIỆU BẮT BUỘC cho mảng `steps` (độ dài PHẢI là 16 cho lưới móc kép 4/4, hoặc 8 cho 4/4 thường, hoặc 6 cho 3/4 và 6/8):
- `"D"` = Quạt xuống MẠNH (mũi tên to/nhấn, 6 dây)
- `"U"` = Quạt lên MẠNH (mũi tên to/nhấn, 4-5 dây)
- `"d"` = Quạt xuống NHẸ / lướt (mũi tên đỏ nhỏ, ghost strum 2-3 dây dưới)
- `"u"` = Quạt lên NHẸ / lướt (mũi tên đỏ nhỏ, ghost strum 2-3 dây dưới)
- `"X"` = Đập dây (Chuck / Palm mute slap)
- `"B"` = Dây Bass gốc
- `"1"`, `"2"`, `"3"`, `"4"` = Rải từng dây (1=dây e cao nhất, 2=B, 3=G, 4=D)
- `"P"` = Móc chập 3 dây dưới (1+2+3 cùng lúc)
- `"-"` = Nghỉ

Trả về DUY NHẤT một đối tượng JSON hợp lệ:
{{
  "song_title": "Tên bài hát - Ca sĩ",
  "chord_source": "{src_label_default}",
  "original_key": "Am",
  "recommended_capo": 0,
  "easy_key": "Am",
  "bpm": 78,
  "time_signature": "4/4",
  "difficulty": "Trung bình",
  "style": "Tên điệu chi tiết từ video (VD: Ballad 16 phách có lướt nhẹ)",
  "pattern_steps": ["D","u","d","u","D","u","d","U","d","U","D","u","D","u","D","U"],
  "chords_progression": ["Am", "F", "C", "G"],
  "playing_styles": [
    {{
      "name": "Kiểu 1 (Đoạn Verse - trích từ video)",
      "level": "Dễ",
      "best_for": "Verse / Mở bài",
      "formula_text": "Mô tả rõ công thức (VD: Rải B 3 2 3 1 3 2 3 hoặc Quạt nhẹ)",
      "steps": ["B","3","2","3","1","3","2","3"],
      "source_label": "{uploader or 'Video YouTube'}",
      "source_url": "{yt_url or ''}",
      "original_quote": "Mô tả ngắn chính xác những gì thấy/nghe trong video ở phút nào",
      "tip": "Mẹo tay phải cụ thể"
    }},
    {{
      "name": "Kiểu 2 (Đoạn Điệp khúc 16 phách - trích từ video)",
      "level": "Trung bình",
      "best_for": "Điệp khúc / Cao trào",
      "formula_text": "Mô tả rõ phách nhấn (to) và phách lướt (nhỏ)",
      "steps": ["D","u","d","u","D","u","d","U","d","U","D","u","D","u","D","U"],
      "source_label": "{uploader or 'Video YouTube'}",
      "source_url": "{yt_url or ''}",
      "original_quote": "Đọc từ sơ đồ mũi tên trên màn hình video",
      "tip": "Lắc cổ tay liên tục 16 phách, mũi tên đỏ chỉ lướt nhẹ 2-3 dây dưới"
    }}
  ],
  "lyrics_with_chords": [
    {{
      "section": "Verse 1",
      "style_hint": "Dùng Kiểu 1 từ video",
      "style_index": 0,
      "lines": ["[Am]Lời bài hát [F]ghép hợp âm chuẩn"]
    }},
    {{
      "section": "Điệp khúc (Chorus)",
      "style_hint": "Dùng Kiểu 2 (16 phách) từ video",
      "style_index": 1,
      "lines": ["[F]Lời điệp khúc [G]cao trào [Em]chuyển [Am]hợp âm"]
    }}
  ],
  "tips": ["Mẹo thực tế 1 trích từ video", "Mẹo 2"]
}}
Lưu ý: `style_index` là chỉ số (0, 1, 2...) trỏ thẳng vào đúng kiểu đánh trong mảng `playing_styles` ở trên để app tự phát đúng điệu trích từ video cho từng đoạn!"""


async def _call_gemini_with_youtube_video(
    gemini_key: str,
    yt_url: str,
    prompt: str,
) -> Dict[str, Any]:
    """Send YouTube URL directly to Gemini via fileData so Gemini SEES the arrow chart & HEARS the guitar!"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={gemini_key}"

    async def _post(use_metadata: bool):
        video_part: Dict[str, Any] = {
            "fileData": {
                "fileUri": yt_url,
            }
        }
        if use_metadata:
            video_part["videoMetadata"] = {
                "startOffset": "0s",
                "endOffset": "360s",
                "fps": 0.5,
            }
        payload = {
            "contents": [{"parts": [video_part, {"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.15,
                "responseMimeType": "application/json",
            },
        }
        async with httpx.AsyncClient(timeout=85.0) as client:
            resp = None
            for _ in range(2):
                resp = await client.post(url, json=payload)
                if resp.status_code != 503:
                    break
                await asyncio.sleep(2)
            return resp

    resp = await _post(use_metadata=True)
    if resp.status_code == 400:
        resp = await _post(use_metadata=False)

    if resp.status_code != 200:
        raise RuntimeError(f"Gemini Video {resp.status_code}: {resp.text[:180]}")

    data = resp.json()
    parts = data["candidates"][0]["content"]["parts"]
    full_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    return _extract_json_from_text(full_text)


async def _call_gemini_text_json(gemini_key: str, prompt: str) -> Dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={gemini_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.15, "responseMimeType": "application/json"},
    }
    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = None
        for _ in range(2):
            resp = await client.post(url, json=payload)
            if resp.status_code != 503:
                break
            await asyncio.sleep(2)
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini Text {resp.status_code}")
        data = resp.json()
        parts = data["candidates"][0]["content"]["parts"]
        full_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        return _extract_json_from_text(full_text)


async def _call_groq_json(groq_key: str, prompt: str) -> Dict[str, Any]:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
    payload = {
        "model": GROQ_MODEL,
        "temperature": 0.15,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Bạn là chuyên gia phân tích Guitar 16 phách. Luôn trả về DUY NHẤT JSON hợp lệ."},
            {"role": "user", "content": prompt},
        ],
    }
    async with httpx.AsyncClient(timeout=40.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"Groq {resp.status_code}")
        data = resp.json()
        return _extract_json_from_text(data["choices"][0]["message"]["content"])


# ==================== 4. ZERO-AI FALLBACK (WITH 16-BEAT BALLAD PRESET) ====================

def build_zero_ai_fallback(
    title: str,
    hopam_data: Optional[Dict[str, Any]],
    yt_tutorials: List[Dict[str, Any]],
    ai_error_note: str = "",
) -> Dict[str, Any]:
    raw_lyrics = (hopam_data or {}).get("raw_lyrics") or ""
    comments = (hopam_data or {}).get("comments") or []

    ballad_16 = ["D", "u", "d", "u", "D", "u", "d", "U", "d", "U", "D", "u", "D", "u", "D", "U"]
    pick_8 = ["B", "3", "2", "3", "1", "3", "2", "3"]

    sections = []
    all_chords = []
    if raw_lyrics:
        curr_lines = []
        sec_idx = 1
        for ln in raw_lyrics.splitlines():
            s = ln.strip()
            if not s:
                if curr_lines:
                    is_chorus = sec_idx % 2 == 0
                    sections.append({
                        "section": f"Đoạn {sec_idx}" + (" (Điệp khúc)" if is_chorus else " (Verse)"),
                        "style_hint": "Quạt Ballad 16 phách có lướt nhẹ" if is_chorus else "Rải dây nhẹ",
                        "style_index": 1 if is_chorus else 0,
                        "lines": curr_lines,
                    })
                    sec_idx += 1
                    curr_lines = []
                continue
            found = re.findall(r"\[([A-G][#b]?[^\]]*)\]", s)
            if found:
                all_chords.extend(c.strip() for c in found)
            curr_lines.append(s)
        if curr_lines:
            is_chorus = sec_idx % 2 == 0
            sections.append({
                "section": f"Đoạn {sec_idx}",
                "style_hint": "Quạt Ballad 16 phách có lướt nhẹ" if is_chorus else "Rải dây nhẹ",
                "style_index": 1 if is_chorus else 0,
                "lines": curr_lines,
            })

    key = (hopam_data or {}).get("tone") or (all_chords[0] if all_chords else "Am")
    return {
        "song_title": (hopam_data or {}).get("title") or title,
        "chord_source": ((hopam_data or {}).get("source") or "Chế độ trực tiếp") + " (Không cần AI)",
        "source_url": (hopam_data or {}).get("url", ""),
        "original_key": key,
        "recommended_capo": 0,
        "easy_key": key,
        "bpm": 78,
        "time_signature": "4/4",
        "difficulty": "Trung bình",
        "style": "Ballad 16 phách (Có lướt nhẹ)",
        "pattern_steps": ballad_16,
        "chords_progression": all_chords[:16] if all_chords else [key, "F", "C", "G"],
        "playing_styles": [
            {
                "name": "Kiểu 1: Rải dây nhẹ (Verse)",
                "level": "Dễ",
                "best_for": "Verse / Mở bài",
                "formula_text": "Bass - 3 - 2 - 3 - 1 - 3 - 2 - 3",
                "steps": pick_8,
                "source_label": (hopam_data or {}).get("source") or "Mẫu sẵn",
                "source_url": (hopam_data or {}).get("url", ""),
                "original_quote": comments[0][:180] if comments else "",
                "tip": "Rải đều tay cho đoạn mở đầu.",
            },
            {
                "name": "Kiểu 2: Ballad 16 phách lướt nhẹ (Điệp khúc)",
                "level": "Trung bình",
                "best_for": "Điệp khúc / Cao trào",
                "formula_text": "↓ ↑↓↑ ↓ ↑↓↑ ↓↑↓↑ ↓↑↓↑ (Nhấn đen to + lướt đỏ nhỏ)",
                "steps": ballad_16,
                "source_label": "Mẫu 16 phách chuẩn",
                "source_url": "",
                "original_quote": "",
                "tip": "Lắc cổ tay đều 16 phách, các mũi tên đỏ nhỏ chỉ lướt rất nhẹ 2-3 dây dưới.",
            },
        ],
        "lyrics_with_chords": sections,
        "reference_videos": [{"title": t["title"], "channel": t["channel"], "url": t["url"]} for t in yt_tutorials],
        "community_comments": comments,
        "tips": [
            f"Đã tự động chuyển chế độ trực tiếp ({ai_error_note})." if ai_error_note else "Bạn có thể bấm trực tiếp vào từng ô trong thanh 16 phách để tùy chỉnh theo ý thích."
        ],
    }


def _normalize_coach_output(result: Dict[str, Any], yt_tutorials: List[Dict[str, Any]], hopam_data: Optional[Dict[str, Any]], direct_yt_info: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    default_16 = ["D", "u", "d", "u", "D", "u", "d", "U", "d", "U", "D", "u", "D", "u", "D", "U"]
    result["pattern_steps"] = _sanitize_steps(result.get("pattern_steps"), default_16)
    styles = result.get("playing_styles") or []
    for st in styles:
        st["steps"] = _sanitize_steps(st.get("steps"), result["pattern_steps"])

    refs = [{"title": t["title"], "channel": t["channel"], "url": t["url"]} for t in yt_tutorials]
    if direct_yt_info and direct_yt_info.get("url"):
        if not any(r["url"] == direct_yt_info["url"] for r in refs):
            refs.insert(0, direct_yt_info)
    result["reference_videos"] = refs
    result["community_comments"] = (hopam_data or {}).get("comments") or []
    if hopam_data and not result.get("source_url"):
        result["source_url"] = hopam_data["url"]
    return result


# ==================== 5. MAIN ORCHESTRATOR ====================

async def analyze_with_direct_youtube_or_text(
    query_or_url: str,
    song_hint: Optional[str],
    client_gemini_key: Optional[str],
) -> Dict[str, Any]:
    gemini_key = (client_gemini_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    canonical_yt = normalize_youtube_url(query_or_url)
    title = (song_hint or query_or_url).strip()
    uploader = ""
    direct_yt_info = None

    if canonical_yt:
        oembed = await fetch_youtube_oembed(canonical_yt)
        if oembed and oembed.get("title"):
            title = (song_hint or oembed["title"]).strip()
            uploader = oembed.get("uploader") or "YouTube"
            direct_yt_info = {"title": oembed["title"], "channel": uploader, "url": canonical_yt}
        else:
            direct_yt_info = {"title": title, "channel": "YouTube", "url": canonical_yt}

    hopam_target = query_or_url if ("hopamchuan.com" in query_or_url or "hopamviet.vn" in query_or_url) else title
    hopam_data, yt_tutorials = await asyncio.gather(
        fetch_from_hopam_sources(hopam_target),
        fetch_youtube_guitar_tutorials(title) if not canonical_yt else asyncio.sleep(0, result=[]),
    )

    target_yt_for_vision = canonical_yt
    if not target_yt_for_vision and yt_tutorials:
        first_yt = normalize_youtube_url(yt_tutorials[0].get("url", ""))
        if first_yt:
            target_yt_for_vision = first_yt
            uploader = yt_tutorials[0].get("channel") or "YouTube"

    prompt = _build_16beat_prompt(
        title=(hopam_data or {}).get("title") or title,
        uploader=uploader,
        hopam_data=hopam_data,
        yt_url=target_yt_for_vision,
    )

    errors = []
    result = None

    # Step 3A: Direct YouTube Video Vision via Gemini fileData
    if gemini_key and target_yt_for_vision:
        try:
            result = await _call_gemini_with_youtube_video(gemini_key, target_yt_for_vision, prompt)
            if isinstance(result, dict):
                result["video_vision_used"] = True
                src_extra = f" + {hopam_data['source']}" if hopam_data else ""
                result["chord_source"] = f"👁️ Đọc trực tiếp Video YouTube ({uploader or 'YouTube'}){src_extra}"
        except Exception as e:
            errors.append(str(e))

    # Step 3B: Fallback to Groq or Gemini Text
    if result is None and groq_key:
        try:
            text_prompt = _build_16beat_prompt(
                title=(hopam_data or {}).get("title") or title,
                uploader=uploader,
                hopam_data=hopam_data,
                yt_url=None,
            )
            result = await _call_groq_json(groq_key, text_prompt)
        except Exception as e:
            errors.append(str(e))

    if result is None and gemini_key:
        try:
            text_prompt = _build_16beat_prompt(
                title=(hopam_data or {}).get("title") or title,
                uploader=uploader,
                hopam_data=hopam_data,
                yt_url=None,
            )
            result = await _call_gemini_text_json(gemini_key, text_prompt)
        except Exception as e:
            errors.append(str(e))

    # Step 3C: Zero-AI Fallback
    if result is None:
        result = build_zero_ai_fallback(
            title=(hopam_data or {}).get("title") or title,
            hopam_data=hopam_data,
            yt_tutorials=yt_tutorials,
            ai_error_note="; ".join(errors) if errors else "Chưa gắn API Key",
        )
        return _normalize_coach_output(result, yt_tutorials, hopam_data, direct_yt_info)

    if errors and isinstance(result, dict) and not result.get("video_vision_used"):
        result.setdefault("tips", []).insert(0, f"Lưu ý: Chế độ đọc hình video tạm bận ({errors[0][:80]}), đã tự chuyển sang phân tích văn bản & hợp âm chuẩn.")

    return _normalize_coach_output(result, yt_tutorials, hopam_data, direct_yt_info)


# ==================== 6. API ENDPOINTS ====================

@app.get("/")
async def root():
    return {
        "status": "ok",
        "service": "GuitarSense Backend v9.2 (Video Vision + Pattern Image Scanner + 16-Beat)",
        "gemini_model": GEMINI_MODEL,
        "groq_model": GROQ_MODEL,
        "has_server_gemini_key": bool(os.getenv("GEMINI_API_KEY")),
        "has_server_groq_key": bool(os.getenv("GROQ_API_KEY")),
        "has_youtube_cookies": COOKIES_PATH.exists(),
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
    url_str = req.url.strip()
    coach = await analyze_with_direct_youtube_or_text(
        query_or_url=url_str,
        song_hint=req.song_hint,
        client_gemini_key=req.gemini_api_key,
    )
    return {
        "job_id": None,
        "title": coach.get("song_title") or url_str,
        "uploader": "",
        "audio_url": None,
        "analysis": None,
        "coach": coach,
    }


@app.post("/api/ai-coach")
async def ai_coach(req: AiCoachRequest):
    coach = await analyze_with_direct_youtube_or_text(
        query_or_url=req.query.strip(),
        song_hint=None,
        client_gemini_key=req.gemini_api_key,
    )
    return {"coach": coach}


@app.post("/api/analyze-pattern-image")
async def analyze_pattern_image(req: PatternImageRequest):
    gemini_key = (req.gemini_api_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        raise HTTPException(status_code=400, detail="Thiếu Gemini API Key trên Render hoặc trong cài đặt app.")

    b64 = (req.image_base64 or "").strip()
    mime = (req.mime_type or "image/jpeg").strip()
    if b64.startswith("data:") and "," in b64:
        header, b64 = b64.split(",", 1)
        m_mime = re.search(r"data:([^;]+);", header)
        if m_mime:
            mime = m_mime.group(1)
    if len(b64) < 50:
        raise HTTPException(status_code=400, detail="Dữ liệu ảnh không hợp lệ.")

    hint_line = f"Ghi chú tên điệu từ người dùng: {req.name_hint.strip()}" if req.name_hint else ""
    prompt = f"""Bạn là chuyên gia đọc ký hiệu quạt chả và móc đập Guitar đệm hát Việt Nam.
Hãy quan sát thật kỹ hình ảnh sơ đồ mũi tên / công thức đánh guitar đính kèm và chuyển đổi CHÍNH XÁC từng phách sang mảng JSON.
{hint_line}

QUY ƯỚC KÝ HIỆU BẮT BUỘC cho mảng `steps`:
- `"D"` = Quạt xuống MẠNH (mũi tên đen to / nét đậm chỉ xuống, chữ X lớn)
- `"U"` = Quạt lên MẠNH (mũi tên đen to / nét đậm chỉ lên, chữ L lớn)
- `"d"` = Quạt xuống NHẸ / lướt (mũi tên đỏ nhỏ / màu nhạt / ghost strum chỉ xuống)
- `"u"` = Quạt lên NHẸ / lướt (mũi tên đỏ nhỏ / màu nhạt / ghost strum chỉ lên)
- `"X"` = Đập dây / Chặt dây / Chuck / Slap (dấu X, mũi tên có dấu X, chữ "Đập", "Chặt", "Chuck", "Slap")
- `"P"` = Móc dây / Chập 3 dây dưới cùng lúc (chữ "Móc", "Chập", "Móc 3 dây", ký hiệu móc dây)
- `"B"` = Gảy dây Bass gốc (chữ "B", "Bass", "Bùm")
- `"1"`, `"2"`, `"3"`, `"4"` = Rải từng dây đơn lẻ (1=dây e cao nhất, 2=B, 3=G, 4=D)
- `"-"` = Nghỉ / khoảng trống không chạm dây

QUY TẮC ĐỘ DÀI MẢNG `steps`:
- Nếu ảnh có 16 ký hiệu / lưới móc kép 4/4 (nhiều mũi tên đỏ nhỏ xen kẽ mũi tên đen to) -> trả về ĐÚNG 16 phần tử (`beats`: `["1","e","&","a","2","e","&","a","3","e","&","a","4","e","&","a"]`).
- Nếu ảnh là nhịp 4/4 thông thường (quạt cơ bản, móc đập 4/4, bolero, disco) -> trả về ĐÚNG 8 phần tử (`beats`: `["1","&","2","&","3","&","4","&"]`).
- Nếu ảnh là nhịp 3/4 hoặc 6/8 (Slow Rock, Valse) -> trả về ĐÚNG 6 phần tử (`beats`: `["1","2","3","4","5","6"]`).

Trả về DUY NHẤT một đối tượng JSON hợp lệ:
{{
  "name": "Tên điệu gọn đẹp (VD: Ballad 16 phách Hiển Râu, Móc đập Chill 4/4...)",
  "time_signature": "4/4",
  "bpm": 78,
  "steps": ["D","u","d","u","D","u","d","U","d","U","D","u","D","u","D","U"],
  "beats": ["1","e","&","a","2","e","&","a","3","e","&","a","4","e","&","a"],
  "formula_text": "Mô tả dễ hiểu bằng chữ (VD: Xuống lướt-lên-xuống-lên, nhấn đen to, đập phách 2 & 4...)",
  "tip": "Mẹo tay phải cụ thể theo hình (có lưu ý rõ chỗ móc/đập hoặc lướt nhẹ nếu có)",
  "examples": "Thể loại hoặc tên bài phù hợp (nếu thấy trong ảnh thì ghi đúng tên bài đó)",
  "chords": ["G", "D", "Em", "C"]
}}"""

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={gemini_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"inlineData": {"mimeType": mime, "data": b64}},
                    {"text": prompt},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = None
        for _ in range(2):
            resp = await client.post(url, json=payload)
            if resp.status_code != 503:
                break
            await asyncio.sleep(2)

    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Lỗi Gemini đọc ảnh ({resp.status_code}): {resp.text[:200]}",
        )

    data = resp.json()
    parts = data["candidates"][0]["content"]["parts"]
    full_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    result = _extract_json_from_text(full_text)

    default_16 = ["D", "u", "d", "u", "D", "u", "d", "U", "d", "U", "D", "u", "D", "u", "D", "U"]
    steps = _sanitize_steps(result.get("steps"), default_16)
    result["steps"] = steps
    if len(steps) == 16:
        result["beats"] = ["1", "e", "&", "a", "2", "e", "&", "a", "3", "e", "&", "a", "4", "e", "&", "a"]
        result["time_signature"] = "4/4"
    elif len(steps) == 6:
        result["beats"] = ["1", "2", "3", "4", "5", "6"]
        if result.get("time_signature") not in ("3/4", "6/8"):
            result["time_signature"] = "6/8"
    else:
        result["beats"] = ["1", "&", "2", "&", "3", "&", "4", "&"]
        result["time_signature"] = "4/4"

    result["bpm"] = max(45, min(160, int(result.get("bpm") or 78)))
    if not isinstance(result.get("chords"), list) or not result["chords"]:
        result["chords"] = ["G", "D", "Em", "C"]
    if req.name_hint and req.name_hint.strip():
        result["name"] = req.name_hint.strip()

    return {"pattern": result}
