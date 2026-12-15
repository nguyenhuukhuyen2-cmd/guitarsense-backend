import os
import re
import gc
import glob
import json
import time
import uuid
import asyncio
from pathlib import Path
from urllib.parse import quote_plus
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

app = FastAPI(title="GuitarSense Backend v8", version="8.0.0")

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


def _clean_song_query(q: str) -> str:
    clean_q = re.sub(r"https?://\S+", "", q)
    clean_q = re.sub(
        r"\(.*?\)|\[.*?\]|official|mv|cover|acoustic|guitar|lyrics?|hướng dẫn|cách đánh",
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
    """Public YouTube oEmbed endpoint never triggers bot-check on Render IPs."""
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


# ==================== 2. YOUTUBE TUTORIAL & TRANSCRIPT SCRAPER ====================

def _parse_vtt_to_text(vtt_text: str) -> str:
    lines = []
    seen = set()
    for ln in vtt_text.splitlines():
        s = ln.strip()
        if not s or s.startswith("WEBVTT") or s.startswith("Kind:") or s.startswith("Language:") or "-->" in s:
            continue
        s = re.sub(r"<[^>]+>", "", s).strip()
        if s and s not in seen:
            seen.add(s)
            lines.append(s)
    return " ".join(lines)


def _extract_relevant_transcript_snippet(full_text: str, max_chars: int = 1100) -> str:
    if len(full_text) <= max_chars:
        return full_text
    sentences = re.split(r"(?<=[.!?])\s+|\s{2,}", full_text)
    if len(sentences) < 3:
        chunks = [full_text[i : i + 200] for i in range(0, len(full_text), 200)]
    else:
        chunks = sentences

    selected = []
    opening = full_text[:350]
    selected.append(opening)
    total = len(opening)

    for ch in chunks:
        if ch in opening:
            continue
        low = ch.lower()
        if any(kw in low for kw in PLAYING_KEYWORDS):
            if total + len(ch) > max_chars:
                break
            selected.append(ch)
            total += len(ch)
    return " ... ".join(selected)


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

    video_urls = []
    try:
        with yt_dlp.YoutubeDL(search_opts) as ydl:
            res = ydl.extract_info(f"ytsearch{max_videos}:hướng dẫn guitar {clean_name}", download=False)
            for entry in (res.get("entries") or []):
                vid_url = entry.get("url") or entry.get("webpage_url")
                if vid_url:
                    if not vid_url.startswith("http"):
                        vid_url = f"https://www.youtube.com/watch?v={vid_url}"
                    video_urls.append(vid_url)
    except Exception:
        return []

    detail_opts: Dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "writesubtitles": False,
        "writeautomaticsub": False,
        "socket_timeout": 10,
    }
    if COOKIES_PATH.exists():
        detail_opts["cookiefile"] = str(COOKIES_PATH)

    tutorials = []
    for vurl in video_urls[:max_videos]:
        try:
            with yt_dlp.YoutubeDL(detail_opts) as ydl:
                info = ydl.extract_info(vurl, download=False)
                desc = (info.get("description") or "").strip()
                chapters = info.get("chapters") or []
                chap_str = ", ".join(c.get("title", "") for c in chapters[:8] if c.get("title"))

                sub_url = None
                for pool in (info.get("subtitles") or {}, info.get("automatic_captions") or {}):
                    for lang in ("vi", "vi-VN", "en"):
                        tracks = pool.get(lang)
                        if tracks:
                            for tr in tracks:
                                if tr.get("ext") in ("vtt", "srv1") and tr.get("url"):
                                    sub_url = tr["url"]
                                    break
                        if sub_url:
                            break
                    if sub_url:
                        break

                tutorials.append({
                    "title": info.get("title") or "Video hướng dẫn Guitar",
                    "channel": info.get("uploader") or info.get("channel") or "YouTube",
                    "url": info.get("webpage_url") or vurl,
                    "duration": info.get("duration") or 0,
                    "description": desc[:900],
                    "chapters": chap_str,
                    "sub_url": sub_url,
                    "transcript_snippet": "",
                })
        except Exception:
            continue

    return tutorials


async def fetch_youtube_guitar_tutorials(song_name: str) -> List[Dict[str, Any]]:
    tutorials = await asyncio.to_thread(_search_youtube_tutorials_sync, song_name, 3)
    if not tutorials:
        return []

    async with httpx.AsyncClient(headers=BROWSER_HEADERS, timeout=8.0) as client:
        for tut in tutorials[:2]:
            surl = tut.pop("sub_url", None)
            if not surl:
                continue
            try:
                r = await client.get(surl)
                if r.status_code == 200 and r.text:
                    plain = _parse_vtt_to_text(r.text)
                    tut["transcript_snippet"] = _extract_relevant_transcript_snippet(plain, 1000)
            except Exception:
                pass
        for tut in tutorials[2:]:
            tut.pop("sub_url", None)

    return tutorials


# ==================== 3. AUDIO DOWNLOAD & ANALYSIS ====================

def download_audio_from_url(url: str, job_id: str) -> Dict[str, Any]:
    out_tpl = str(AUDIO_DIR / f"{job_id}.%(ext)s")
    ydl_opts: Dict[str, Any] = {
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
    if COOKIES_PATH.exists():
        ydl_opts["cookiefile"] = str(COOKIES_PATH)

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

    return {"path": mp3_path, "title": title, "uploader": uploader, "duration": duration}


def analyze_audio_file(audio_path: Path) -> Dict[str, Any]:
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
        style, pattern = "Ballad 4/4", ["D", "-", "D", "U", "-", "U", "D", "U"]
    elif bpm < 105:
        style, pattern = "Pop Acoustic (Đập dây)", ["D", "-", "X", "U", "-", "U", "X", "U"]
    elif mean_onset > 1.35:
        style, pattern = "Disco / Upbeat 4/4", ["D", "U", "X", "U", "D", "U", "X", "U"]
    else:
        style, pattern = "Pop Rock 8 phách", ["D", "-", "D", "U", "D", "U", "D", "U"]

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


# ==================== 4. ZERO-AI FALLBACK BUILDER ====================

def _guess_pattern_from_text(text: str, default_bpm: int = 78):
    low = (text or "").lower()
    if "6/8" in low or "slow rock" in low or "slowrock" in low:
        return "Slow Rock 6/8", "6/8", 66, ["D", "D", "U", "D", "D", "U"], "pick_68", "strum_68"
    if "3/4" in low or "valse" in low or "waltz" in low:
        return "Valse 3/4", "3/4", 104, ["B", "-", "D", "U", "D", "U"], "valse_34", "valse_34"
    if "bolero" in low:
        return "Bolero 4/4", "4/4", 68, ["B", "-", "D", "U", "X", "U", "B", "U"], "bolero_strum", "bolero_strum"
    if "disco" in low:
        return "Disco 4/4", "4/4", 120, ["D", "U", "X", "U", "D", "U", "X", "U"], "pick_pinch", "disco"
    if "đập" in low or "chuck" in low:
        return "Ballad Đập dây (Chuck)", "4/4", default_bpm or 82, ["D", "-", "X", "U", "-", "U", "X", "U"], "pick_ballad", "strum_chuck"
    return "Ballad 4/4", "4/4", default_bpm or 78, ["D", "-", "D", "U", "-", "U", "D", "U"], "pick_ballad", "strum_ballad"


def build_zero_ai_fallback(
    title: str,
    detected_bpm: Optional[int],
    detected_key: Optional[str],
    hopam_data: Optional[Dict[str, Any]],
    yt_tutorials: List[Dict[str, Any]],
    ai_error_note: str = "",
) -> Dict[str, Any]:
    raw_lyrics = (hopam_data or {}).get("raw_lyrics") or ""
    rhythm_raw = (hopam_data or {}).get("rhythm") or ""
    comments = (hopam_data or {}).get("comments") or []

    combined_text = " ".join([
        rhythm_raw,
        " ".join(comments),
        " ".join((t.get("title", "") + " " + t.get("description", "")) for t in yt_tutorials),
    ])
    style_name, time_sig, est_bpm, main_steps, verse_key, chorus_key = _guess_pattern_from_text(combined_text, detected_bpm or 78)

    capo = 0
    m_capo = re.search(r"capo\s*(?:ngăn|fret)?\s*(\d)", combined_text, flags=re.I)
    if m_capo:
        capo = min(7, int(m_capo.group(1)))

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
                        "section": f"Đoạn {sec_idx}" + (" (Cao trào)" if is_chorus else " (Mở đầu/Verse)"),
                        "style_hint": f"Gợi ý: {'Quạt chả' if is_chorus else 'Rải dây nhẹ'} ({style_name})",
                        "recommended_style_key": chorus_key if is_chorus else verse_key,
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
                "style_hint": f"Gợi ý: {'Quạt chả' if is_chorus else 'Rải dây nhẹ'} ({style_name})",
                "recommended_style_key": chorus_key if is_chorus else verse_key,
                "lines": curr_lines,
            })

    key = (hopam_data or {}).get("tone") or (all_chords[0] if all_chords else None) or detected_key or "Am"
    chords_prog = all_chords[:16] if all_chords else [key, "F", "C", "G"]

    playing_styles = [
        {
            "name": "Kiểu 1: Rải dây nhẹ (Verse)",
            "level": "Dễ",
            "best_for": "Đoạn mở đầu / Phiên khúc",
            "formula_text": "Bass - 3 - 2 - 3 - 1 - 3 - 2 - 3" if time_sig == "4/4" else "Bass - 3 - 2 - 1 - 2 - 3",
            "steps": ["B", "3", "2", "3", "1", "3", "2", "3"] if time_sig == "4/4" else ["B", "3", "2", "1", "2", "3"],
            "source_label": (hopam_data or {}).get("source") or "Phối tự động",
            "source_url": (hopam_data or {}).get("url", ""),
            "original_quote": comments[0][:200] if comments else "",
            "tip": "Rải nhẹ đều tay trước khi vào điệp khúc.",
        },
        {
            "name": f"Kiểu 2: Quạt chả ({style_name})",
            "level": "Trung bình",
            "best_for": "Điệp khúc / Cao trào",
            "formula_text": f"{style_name} ({time_sig})",
            "steps": main_steps,
            "source_label": f"YouTube: {yt_tutorials[0]['channel']}" if yt_tutorials else "Phối tự động",
            "source_url": yt_tutorials[0]["url"] if yt_tutorials else "",
            "original_quote": (yt_tutorials[0].get("transcript_snippet") or yt_tutorials[0].get("title") or "")[:200] if yt_tutorials else "",
            "tip": "Chuyển sang quạt chả ở điệp khúc để tạo độ bùng nổ.",
        },
    ]

    src_parts = []
    if hopam_data:
        src_parts.append(hopam_data["source"])
    if yt_tutorials:
        src_parts.append(f"{len(yt_tutorials)} video YouTube")
    src_label = (" + ".join(src_parts) if src_parts else "Chế độ trực tiếp") + " (Không cần AI)"

    tips = []
    if ai_error_note:
        tips.append(f"AI đang tạm quá tải ({ai_error_note}), hệ thống đã tự chuyển sang chế độ lấy nguồn trực tiếp.")
    tips.append("Bấm nút '🎧 Nghe thử bản đàn ghép toàn bài' để nghe từng đoạn tự động chuyển từ rải dây sang quạt chả, và đổi kiểu đánh trực tiếp trên từng đoạn để so sánh!")

    return {
        "song_title": (hopam_data or {}).get("title") or title,
        "chord_source": src_label,
        "source_url": (hopam_data or {}).get("url", ""),
        "original_key": key,
        "recommended_capo": capo,
        "easy_key": key,
        "bpm": est_bpm,
        "time_signature": time_sig,
        "difficulty": "Trung bình",
        "style": style_name,
        "pattern_steps": main_steps,
        "chords_progression": chords_prog,
        "playing_styles": playing_styles,
        "lyrics_with_chords": sections,
        "reference_videos": [
            {"title": t["title"], "channel": t["channel"], "url": t["url"]}
            for t in yt_tutorials
        ],
        "community_comments": comments,
        "tips": tips,
    }


# ==================== 5. AI EXTRACTOR (GROQ FREE + GEMINI + ZERO-AI FALLBACK) ====================

def _extract_json_from_text(text: str) -> Dict[str, Any]:
    cleaned = re.sub(r"^```json\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise


async def _call_groq_json(groq_key: str, prompt: str) -> Dict[str, Any]:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
    payload = {
        "model": GROQ_MODEL,
        "temperature": 0.15,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Bạn là bộ máy trích xuất dữ liệu Guitar thực tế. Luôn trả về DUY NHẤT JSON hợp lệ."},
            {"role": "user", "content": prompt},
        ],
    }
    async with httpx.AsyncClient(timeout=40.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"Groq {resp.status_code}")
        data = resp.json()
        return _extract_json_from_text(data["choices"][0]["message"]["content"])


async def _call_gemini_json(gemini_key: str, prompt: str) -> Dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={gemini_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.15, "responseMimeType": "application/json"},
    }
    async with httpx.AsyncClient(timeout=40.0) as client:
        resp = None
        for _ in range(2):
            resp = await client.post(url, json=payload)
            if resp.status_code != 503:
                break
            await asyncio.sleep(2)
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini {resp.status_code}")
        data = resp.json()
        parts = data["candidates"][0]["content"]["parts"]
        full_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        return _extract_json_from_text(full_text)


async def extract_real_playing_guide(
    api_key: str,
    title: str,
    uploader: str = "",
    detected_bpm: Optional[int] = None,
    detected_key: Optional[str] = None,
    hopam_data: Optional[Dict[str, Any]] = None,
    yt_tutorials: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    yt_tutorials = yt_tutorials or []
    comments = (hopam_data or {}).get("comments") or []
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = (api_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()

    evidence_parts = []
    if hopam_data:
        evidence_parts.append(
            f"=== NGUỒN 1: HỢP ÂM & LỜI GỐC TỪ {hopam_data['source']} ({hopam_data['url']}) ===\n"
            f"- Tên bài: {hopam_data.get('title') or title}\n"
            f"- Điệu ghi trên trang: {hopam_data.get('rhythm') or 'Không ghi'}\n"
            f"- Tông: {hopam_data.get('tone') or detected_key or 'Không ghi'}\n"
            f"- Lời & Hợp âm gốc (GIỮ NGUYÊN 100%):\n\"\"\"\n{hopam_data['raw_lyrics'][:4200]}\n\"\"\""
        )
        if comments:
            cmt_block = "\n".join(f"  + {c}" for c in comments[:6])
            evidence_parts.append(f"=== NGUỒN 2: BÌNH LUẬN DẠY CÁCH ĐÁNH ===\n{cmt_block}")

    if yt_tutorials:
        yt_lines = []
        for idx, t in enumerate(yt_tutorials[:3], 1):
            yt_lines.append(
                f"[Video {idx}] Kênh: {t['channel']} | Tiêu đề: {t['title']} | Link: {t['url']}\n"
                f"  - Mô tả: {t['description'][:600] or 'Không có'}\n"
                f"  - Phụ đề giảng: {t['transcript_snippet'][:700] or 'Không có'}"
            )
        evidence_parts.append("=== NGUỒN 3: VIDEO HƯỚNG DẪN YOUTUBE ===\n" + "\n\n".join(yt_lines))

    evidence_text = "\n\n".join(evidence_parts) if evidence_parts else f"Bài hát: {title} ({uploader or 'Không rõ ca sĩ'})."

    prompt = f"""Trích xuất cách đánh Guitar thực tế từ nguồn bên dưới và gán đúng kiểu đánh cho TỪNG ĐOẠN bài hát (để app tự tạo bản phối tiếng đàn nghe thử toàn bài).
NGUYÊN TẮC:
- Ưu tiên trích nguyên văn cách đánh từ video YouTube & bình luận Hợp Âm Chuẩn bên dưới; ghi rõ `source_label`, `source_url`, `original_quote`.
- Nếu có lời & hợp âm gốc bên dưới, GIỮ NGUYÊN 100% hợp âm `[Am]` đúng vị trí chữ.
- Với MỖI đoạn trong `lyrics_with_chords`, chọn `recommended_style_key` phù hợp nhất trong danh sách mã sau:
  * "pick_ballad" (Rải Ballad 4/4: B-3-2-3-1-3-2-3 — hợp Verse nhẹ)
  * "pick_slow" (Rải chậm 4/4: B-3-2-1-2-3-2-3)
  * "pick_pinch" (Móc chập Acoustic: B-P-3-P-B-P-3-P — hợp Indie/Chill)
  * "strum_ballad" (Quạt Ballad 4/4: ↓-↓↑-↑↓↑ — hợp Điệp khúc)
  * "strum_chuck" (Quạt Đập dây Chuck: ↓-✕↑-↑✕↑ — hợp Điệp khúc hiện đại/Pop)
  * "strum_pop8" (Quạt Pop Rock 8 phách: ↓-↓↑↓↑↓↑)
  * "pick_68" (Rải Slow Rock 6/8: B-3-2-1-2-3)
  * "strum_68" (Quạt Slow Rock 6/8: ↓↓↑↓↓↑)
  * "valse_34" (Valse 3/4: B-↓↑↓↑)
  * "bolero_strum" (Bolero 4/4: B-↓↑✕↑B↑)
  * "disco" (Disco 4/4: ↓↑✕↑↓↑✕↑)

Trả về DUY NHẤT JSON hợp lệ:
{{
  "song_title": "Tên bài hát - Ca sĩ",
  "chord_source": "Các nguồn đã tổng hợp",
  "original_key": "Am",
  "recommended_capo": 0,
  "easy_key": "Am",
  "bpm": {detected_bpm or 78},
  "time_signature": "4/4",
  "difficulty": "Dễ / Trung bình / Khá",
  "style": "Tên điệu chính",
  "pattern_steps": ["D", "-", "D", "U", "-", "U", "D", "U"],
  "chords_progression": ["Am", "F", "C", "G"],
  "playing_styles": [
    {{
      "name": "Tên kiểu đánh theo nguồn",
      "level": "Dễ / Trung bình / Nâng cao",
      "best_for": "Verse / Điệp khúc",
      "formula_text": "Công thức cụ thể (VD: Bass-3-2-3-1-3-2-3 hoặc Xuống - Xuống Lên - Lên Xuống Lên)",
      "steps": ["B", "3", "2", "3", "1", "3", "2", "3"],
      "source_label": "Tên kênh YouTube hoặc Bình luận",
      "source_url": "Link nguồn",
      "original_quote": "Trích dẫn ngắn từ nguồn",
      "tip": "Mẹo kỹ thuật"
    }}
  ],
  "lyrics_with_chords": [
    {{
      "section": "Verse 1",
      "style_hint": "Rải dây nhẹ (Bass - 3 - 2 - 3 - 1 - 3 - 2 - 3)",
      "recommended_style_key": "pick_ballad",
      "lines": ["[Am]Lời bài hát [F]ghép hợp âm"]
    }},
    {{
      "section": "Điệp khúc (Chorus)",
      "style_hint": "Chuyển quạt chả Ballad",
      "recommended_style_key": "strum_ballad",
      "lines": ["[F]Lời điệp khúc [G]cao trào [Em]chuyển [Am]hợp âm"]
    }}
  ],
  "tips": ["Mẹo 1", "Mẹo 2"]
}}
Mảng `steps` CHỈ dùng: "D","U","X","B","1","2","3","4","P","-" (8 bước cho 4/4, 6 bước cho 3/4 hoặc 6/8).

DỮ LIỆU THỰC TẾ:
{evidence_text}"""

    errors = []
    result = None

    if groq_key:
        try:
            result = await _call_groq_json(groq_key, prompt)
        except Exception as e:
            errors.append(str(e))

    if result is None and gemini_key:
        try:
            result = await _call_gemini_json(gemini_key, prompt)
        except Exception as e:
            errors.append(str(e))

    if result is None:
        return build_zero_ai_fallback(
            title=title,
            detected_bpm=detected_bpm,
            detected_key=detected_key,
            hopam_data=hopam_data,
            yt_tutorials=yt_tutorials,
            ai_error_note=", ".join(errors) if errors else "Chưa gắn API Key",
        )

    result["reference_videos"] = [
        {"title": t["title"], "channel": t["channel"], "url": t["url"]}
        for t in yt_tutorials
    ]
    result["community_comments"] = comments
    if hopam_data:
        result["source_url"] = hopam_data["url"]
    return result


@app.get("/")
async def root():
    return {
        "status": "ok",
        "service": "GuitarSense Backend v8 (Section Arranger + oEmbed Fallback + Groq/Gemini)",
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
    api_key = (req.gemini_api_key or "").strip()

    # Direct HopAmChuan / HopAmViet URL
    if "hopamchuan.com" in url_str or "hopamviet.vn" in url_str:
        hopam_data = await fetch_from_hopam_sources(url_str)
        if not hopam_data:
            raise HTTPException(status_code=400, detail="Không lấy được nội dung từ link Hợp Âm này. Hãy dùng ô 'Dán trực tiếp' bên dưới.")
        yt_tutorials = await fetch_youtube_guitar_tutorials(hopam_data["title"])
        coach = await extract_real_playing_guide(
            api_key=api_key, title=hopam_data["title"], hopam_data=hopam_data, yt_tutorials=yt_tutorials
        )
        return {"job_id": None, "title": hopam_data["title"], "audio_url": None, "analysis": None, "coach": coach}

    # Try downloading audio; if YouTube blocks datacenter IP, gracefully fallback via oEmbed!
    job_id = uuid.uuid4().hex[:12]
    dl = None
    analysis = None
    audio_note = None
    try:
        dl = await asyncio.to_thread(download_audio_from_url, url_str, job_id)
        analysis = await asyncio.to_thread(analyze_audio_file, dl["path"])
    except Exception as e:
        oembed = await fetch_youtube_oembed(url_str)
        if oembed and (oembed.get("title") or req.song_hint):
            dl = {"title": oembed.get("title") or req.song_hint, "uploader": oembed.get("uploader") or ""}
            audio_note = "YouTube tạm chặn tải MP3 trên IP server — đã tự động lấy tên bài qua oEmbed để tạo bản phối tiếng đàn nghe thử!"
        elif req.song_hint:
            dl = {"title": req.song_hint, "uploader": ""}
            audio_note = "Không tải được MP3 từ link — đã dùng tên bài gợi ý để tạo bản phối tiếng đàn!"
        else:
            raise HTTPException(status_code=400, detail=f"Không thể trích xuất link này: {str(e)}")

    search_title = (req.song_hint or dl["title"]).strip()
    hopam_data, yt_tutorials = await asyncio.gather(
        fetch_from_hopam_sources(search_title),
        fetch_youtube_guitar_tutorials(search_title),
    )

    coach = await extract_real_playing_guide(
        api_key=api_key,
        title=search_title,
        uploader=dl.get("uploader", ""),
        detected_bpm=analysis["bpm"] if analysis else None,
        detected_key=analysis["key"] if analysis else None,
        hopam_data=hopam_data,
        yt_tutorials=yt_tutorials,
    )
    if audio_note and isinstance(coach, dict):
        coach.setdefault("tips", []).insert(0, audio_note)

    base_url = str(request.base_url).rstrip("/")
    return {
        "job_id": job_id if analysis else None,
        "title": dl["title"],
        "uploader": dl.get("uploader", ""),
        "audio_url": f"{base_url}/api/audio/{job_id}" if analysis else None,
        "analysis": analysis,
        "coach": coach,
    }


@app.post("/api/ai-coach")
async def ai_coach(req: AiCoachRequest):
    q = req.query.strip()
    # If user pasted a YouTube link into the AI Coach button, resolve title via oEmbed first!
    if "youtube.com" in q or "youtu.be" in q:
        oembed = await fetch_youtube_oembed(q)
        if oembed and oembed.get("title"):
            q = oembed["title"]

    hopam_data, yt_tutorials = await asyncio.gather(
        fetch_from_hopam_sources(q),
        fetch_youtube_guitar_tutorials(q),
    )
    coach = await extract_real_playing_guide(
        api_key=(req.gemini_api_key or "").strip(),
        title=(hopam_data or {}).get("title") or q,
        hopam_data=hopam_data,
        yt_tutorials=yt_tutorials,
    )
    return {"coach": coach}
