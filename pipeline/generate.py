import asyncio
import base64
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import edge_tts
import requests
import yaml
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
HISTORY_PATH = ROOT / "history.json"
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

FALLBACK_TOPICS = [
    "Open-Weight AI Models Now Run Locally on Everyday Laptops With Near-Frontier Reasoning",
    "Autonomous Coding Agents Are Rewriting How Software Teams Ship Production Code",
    "Multimodal Voice-to-Voice AI Enables Real-Time Translation With Human Emotion",
    "Humanoid Robots Powered by Vision-Language-Action Models Enter Factory Floors",
    "Next-Gen Silicon Photonic Chips Promise 10x Lower AI Inference Energy Cost",
]

AI_KEYWORDS = {
    "ai", "llm", "gpt", "gemini", "claude", "openai", "anthropic", "google",
    "nvidia", "robot", "model", "agent", "neural", "chip", "gpu", "quantum",
    "deepseek", "llama", "mistral", "voice", "video", "diffusion", "inference",
}


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def _load_history() -> list[str]:
    if HISTORY_PATH.exists():
        try:
            data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def _save_history(topics: list[str]) -> None:
    HISTORY_PATH.write_text(
        json.dumps(topics[-120:], ensure_ascii=False, indent=2), encoding="utf-8"
    )


def fetch_trending_ai_topic(history: list[str]) -> str:
    """Fetch top AI/Tech headline from Hacker News & Reddit (inspired by ShortsCreator/ContentOps)."""
    candidates: list[tuple[int, str]] = []
    try:
        ids = requests.get(
            "https://hacker-news.firebaseio.com/v0/topstories.json", timeout=10
        ).json()[:35]
        for sid in ids[:20]:
            item = requests.get(
                f"https://hacker-news.firebaseio.com/v0/item/{sid}.json", timeout=6
            ).json()
            title = (item or {}).get("title", "")
            score = int((item or {}).get("score", 0))
            words = set(re.findall(r"[a-z0-9]+", title.lower()))
            if title and (words & AI_KEYWORDS) and title not in history:
                candidates.append((score, title))
    except Exception as exc:
        print(f"[trends] HN fetch warning: {exc}")

    try:
        r = requests.get(
            "https://www.reddit.com/r/artificial/hot.json?limit=15",
            headers={"User-Agent": "ai-pulse-daily/1.0"},
            timeout=10,
        )
        if r.status_code == 200:
            for post in r.json().get("data", {}).get("children", []):
                d = post.get("data", {})
                title = d.get("title", "")
                score = int(d.get("score", 0))
                if title and not d.get("stickied") and title not in history:
                    candidates.append((score, title))
    except Exception as exc:
        print(f"[trends] Reddit fetch warning: {exc}")

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        chosen = candidates[0][1]
        print(f"[trends] Selected live trend: {chosen}")
        return chosen

    unused = [t for t in FALLBACK_TOPICS if t not in history]
    return unused[0] if unused else FALLBACK_TOPICS[len(history) % len(FALLBACK_TOPICS)]


def _discover_models(client: genai.Client) -> dict[str, list[str]]:
    text_m, tts_m, img_m = [], [], []
    try:
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "")
            actions = getattr(m, "supported_actions", []) or []
            if "generateContent" not in actions:
                continue
            low = name.lower()
            if "tts" in low:
                tts_m.append(name)
            elif "image" in low:
                img_m.append(name)
            elif "gemini" in low and "embedding" not in low:
                text_m.append(name)
    except Exception as exc:
        print(f"[discover] model list warning: {exc}")

    for fallback, target in [
        (["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.1-flash-lite"], text_m),
        (["gemini-3.8-flash-tts", "gemini-2.5-flash-preview-tts"], tts_m),
        (["gemini-3.1-flash-lite-image", "gemini-2.5-flash-image"], img_m),
    ]:
        for f in fallback:
            if f not in target:
                target.append(f)
    tts_m.sort(key=lambda x: (0 if "3.8" in x or "3." in x else 1, x))
    text_m.sort(key=lambda x: (0 if "3.8" in x or "3.7" in x else 1, x))
    return {"text": text_m, "tts": tts_m, "image": img_m}


def generate_news_script(
    client: genai.Client, text_models: list[str], topic: str
) -> dict:
    prompt = f"""You are a sharp, energetic AI & Tech news creator for viral 9:16 Reels/Shorts.
Breaking Topic / Trend: "{topic}"

Write an engaging, fast-paced 40-50 second breakdown in BOTH English (EN) and natural, fluent Turkish (TR).
Structure into 5 punchy scenes:
1. Scroll-stopping Hook
2. What just happened
3. Why it matters / technical breakthrough
4. Real-world impact for builders & users
5. Sharp closing question / CTA

Each scene must have:
- "narration": 1-2 crisp spoken sentences (no stage directions, no markdown).
- "image_prompt": vivid futuristic tech editorial visual prompt in English (no text).
- "hud_tag": 2-4 uppercase words for the top HUD badge (e.g. "BREAKING AI", "10X FASTER").

Return ONLY valid JSON:
{{
  "topic": "{topic}",
  "EN": {{
    "title": "YouTube/Reels viral title",
    "description": "2-sentence summary + hashtags",
    "cover_text": "3-4 WORD TECH HOOK",
    "scenes": [{{"narration": "...", "image_prompt": "...", "hud_tag": "..."}}]
  }},
  "TR": {{
    "title": "Türkçe viral başlık",
    "description": "2 cümlelik özet + etiketler",
    "cover_text": "3-4 KELİMELİK KAPAK",
    "scenes": [{{"narration": "...", "image_prompt": "...", "hud_tag": "..."}}]
  }}
}}"""
    last_err = None
    for model_name in text_models[:5]:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.8,
                ),
            )
            data = json.loads(resp.text)
            if "EN" in data and "TR" in data and len(data["EN"]["scenes"]) >= 4:
                print(f"[script] generated with {model_name}")
                return data
        except Exception as exc:
            last_err = exc
            print(f"[script] {model_name} failed: {exc}")
    raise RuntimeError(f"All text models failed: {last_err}")


def generate_scene_image(
    client: genai.Client, img_models: list[str], prompt: str, out_path: Path
) -> None:
    full_prompt = f"{prompt}, {CONFIG['visual']['style_suffix']}"
    cf_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    cf_tok = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()

    if cf_id and cf_tok:
        try:
            url = f"https://api.cloudflare.com/client/v4/accounts/{cf_id}/ai/run/@cf/black-forest-labs/flux-1-schnell"
            r = requests.post(
                url,
                headers={"Authorization": f"Bearer {cf_tok}"},
                json={"prompt": full_prompt, "steps": 6},
                timeout=60,
            )
            if r.status_code == 200:
                ct = r.headers.get("content-type", "")
                if "application/json" in ct:
                    b64 = r.json().get("result", {}).get("image")
                    if b64:
                        out_path.write_bytes(base64.b64decode(b64))
                        _fit_vertical(out_path)
                        return
                elif len(r.content) > 2000:
                    out_path.write_bytes(r.content)
                    _fit_vertical(out_path)
                    return
            else:
                print(f"[image] flux-1-schnell HTTP {r.status_code}: {r.text[:160]}")
        except Exception as exc:
            print(f"[image] flux-1-schnell err: {exc}")

    for model_name in img_models[:4]:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio="9:16"),
                ),
            )
            for part in resp.candidates[0].content.parts:
                if part.inline_data and part.inline_data.data:
                    out_path.write_bytes(part.inline_data.data)
                    _fit_vertical(out_path)
                    print(f"[image] generated via {model_name}")
                    return
        except Exception as exc:
            print(f"[image] {model_name} err: {exc}")

    raise RuntimeError(f"Image generation failed for prompt: {prompt[:60]}")


def _fit_vertical(img_path: Path) -> None:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        tw, th = CONFIG["video"]["width"], CONFIG["video"]["height"]
        src_ratio = im.width / im.height
        tgt_ratio = tw / th
        if src_ratio > tgt_ratio:
            new_w = int(im.height * tgt_ratio)
            left = (im.width - new_w) // 2
            im = im.crop((left, 0, left + new_w, im.height))
        else:
            new_h = int(im.width / tgt_ratio)
            top = (im.height - new_h) // 2
            im = im.crop((0, top, im.width, top + new_h))
        im = im.resize((tw, th), Image.Resampling.LANCZOS)
        im.save(img_path, quality=95)


def synthesize_voice(
    client: genai.Client, tts_models: list[str], text: str, lang: str, out_wav: Path
) -> float:
    voice_name = (
        CONFIG["tts"]["gemini_voice_en"]
        if lang == "EN"
        else CONFIG["tts"]["gemini_voice_tr"]
    )
    style_prefix = (
        "Read like a crisp, energetic, authoritative tech news anchor: "
        if lang == "EN"
        else "Enerjik, net ve modern bir teknoloji haber sunucusu gibi oku: "
    )
    raw_tmp = out_wav.with_suffix(".raw")
    wav_tmp = out_wav.with_suffix(".tmp.wav")

    for model_name in tts_models[:4]:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=f"{style_prefix}{text}",
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=voice_name
                            )
                        )
                    ),
                ),
            )
            audio_bytes = None
            for part in resp.candidates[0].content.parts:
                if part.inline_data and part.inline_data.data:
                    audio_bytes = part.inline_data.data
                    break
            if not audio_bytes or len(audio_bytes) < 1000:
                continue

            if audio_bytes[:4] == b"RIFF":
                wav_tmp.write_bytes(audio_bytes)
                in_args = ["-i", str(wav_tmp)]
            else:
                raw_tmp.write_bytes(audio_bytes)
                in_args = ["-f", "s16le", "-ar", "24000", "-ac", "1", "-i", str(raw_tmp)]

            _run(
                [
                    "ffmpeg", "-y", *in_args,
                    "-af", "silenceremove=start_periods=1:start_silence=0.04:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_silence=0.04:start_threshold=-45dB,areverse,afade=t=in:d=0.02,afade=t=out:d=0.04",
                    "-ar", "44100", "-ac", "2", str(out_wav),
                ]
            )
            dur = _probe_duration(out_wav)
            if dur > 0.5:
                print(f"[tts:{lang}] Gemini TTS ({model_name}) -> {dur:.2f}s")
                return dur
        except Exception as exc:
            print(f"[tts:{lang}] {model_name} err: {exc}")

    mp3_tmp = out_wav.with_suffix(".mp3")
    edge_voice = (
        CONFIG["tts"]["edge_voice_en"]
        if lang == "EN"
        else CONFIG["tts"]["edge_voice_tr"]
    )

    async def _edge():
        comm = edge_tts.Communicate(text, edge_voice, rate="+6%")
        await comm.save(str(mp3_tmp))

    asyncio.run(_edge())
    _run(["ffmpeg", "-y", "-i", str(mp3_tmp), "-ar", "44100", "-ac", "2", str(out_wav)])
    dur = _probe_duration(out_wav)
    print(f"[tts:{lang}] edge-tts fallback -> {dur:.2f}s")
    return dur


def _probe_duration(media_path: Path) -> float:
    res = _run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ]
    )
    return float(res.stdout.strip())


def _build_ass_subtitles(
    scenes: list[dict], durations: list[float], ass_path: Path
) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,54,&H00FFFFFF,&H00FFEB3B,&H00000000,&HA0000000,1,0,0,0,100,100,1,0,1,4,2,2,85,85,420,1
Style: HudTag,DejaVu Sans,42,&H00FFF200,&H00FFFFFF,&H00000000,&HB0101828,1,0,0,0,100,100,2,0,3,6,0,8,60,60,170,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    def fmt_ts(sec: float) -> str:
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = sec % 60
        return f"{h}:{m:02d}:{s:05.2f}"

    events = []
    t = 0.0
    for sc, dur in zip(scenes, durations):
        tag = sc.get("hud_tag", "").strip()
        if tag:
            events.append(
                f"Dialogue: 1,{fmt_ts(t)},{fmt_ts(t + dur)},HudTag,,0,0,0,,[ {tag} ]"
            )
        words = sc["narration"].split()
        chunks = [" ".join(words[i : i + 3]) for i in range(0, len(words), 3)] or [""]
        cdur = dur / len(chunks)
        for idx, ch in enumerate(chunks):
            cs = t + idx * cdur
            ce = t + (idx + 1) * cdur
            events.append(
                f"Dialogue: 0,{fmt_ts(cs)},{fmt_ts(ce)},Default,,0,0,0,,{ch}"
            )
        t += dur

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def _generate_tech_pulse_bed(total_dur: float, out_wav: Path) -> None:
    _run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"sine=frequency=110:duration={total_dur:.2f}",
            "-f", "lavfi", "-i", f"sine=frequency=220:duration={total_dur:.2f}",
            "-f", "lavfi", "-i", f"anoisesrc=color=white:duration={total_dur:.2f}:amplitude=0.015",
            "-filter_complex",
            "[0:a]volume=0.06[s1];[1:a]tremolo=f=4:d=0.6,volume=0.03[s2];[2:a]bandpass=f=1200:w=400,volume=0.35[n];[s1][s2][n]amix=inputs=3:duration=first,afade=t=in:d=0.8,afade=t=out:st="
            + f"{max(0.1, total_dur - 1.0):.2f}:d=1.0",
            "-ar", "44100", "-ac", "2", str(out_wav),
        ]
    )


def _audit_video(mp4_path: Path) -> dict:
    probe = _run(
        [
            "ffprobe", "-v", "error", "-show_format", "-show_streams",
            "-of", "json", str(mp4_path),
        ]
    )
    info = json.loads(probe.stdout)
    v_stream = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    a_stream = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if not v_stream or not a_stream:
        raise RuntimeError("QA FAILED: Missing video or audio stream")

    w, h = int(v_stream["width"]), int(v_stream["height"])
    if (w, h) != (1080, 1920):
        raise RuntimeError(f"QA FAILED: Expected 1080x1920, got {w}x{h}")

    bd = _run(
        [
            "ffmpeg", "-i", str(mp4_path),
            "-vf", "blackdetect=d=0.4:pix_th=0.08",
            "-an", "-f", "null", "-",
        ]
    )
    black_hits = len(re.findall(r"black_start:", bd.stderr))
    dur = float(info["format"]["duration"])
    qa = {
        "file": mp4_path.name,
        "resolution": f"{w}x{h}",
        "pix_fmt": v_stream.get("pix_fmt"),
        "duration_sec": round(dur, 2),
        "black_segments": black_hits,
        "passed": black_hits == 0 and dur >= 15.0,
    }
    print(f"[QA] {qa}")
    if not qa["passed"]:
        raise RuntimeError(f"QA FAILED for {mp4_path.name}: {qa}")
    return qa


def _make_cover(bg_img: Path, title_text: str, out_jpg: Path) -> None:
    with Image.open(bg_img) as im:
        im = im.convert("RGBA")
        overlay = Image.new("RGBA", im.size, (8, 12, 24, 120))
        im = Image.alpha_composite(im, overlay).convert("RGB")
        draw = ImageDraw.Draw(im)
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        font = ImageFont.truetype(font_path, 76) if Path(font_path).exists() else ImageFont.load_default()
        words = title_text.upper().split()
        lines = [" ".join(words[i : i + 3]) for i in range(0, len(words), 3)]
        y = 760
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            tw = bbox[2] - bbox[0]
            x = (1080 - tw) // 2
            draw.text((x + 4, y + 4), line, font=font, fill=(0, 0, 0))
            draw.text((x, y), line, font=font, fill=(0, 240, 255))
            y += 98
        im.save(out_jpg, quality=92)


def render_language(
    client: genai.Client,
    tts_models: list[str],
    lang: str,
    lang_data: dict,
    img_paths: list[Path],
) -> dict:
    work = OUTPUT_DIR / f"work_{lang}"
    work.mkdir(parents=True, exist_ok=True)
    scenes = lang_data["scenes"]
    fps = CONFIG["video"]["fps"]

    durations, voice_wavs, clip_mp4s = [], [], []
    for idx, (sc, img_p) in enumerate(zip(scenes, img_paths)):
        wav_p = work / f"voice_{idx}.wav"
        dur = synthesize_voice(client, tts_models, sc["narration"], lang, wav_p) + 0.25
        durations.append(dur)
        voice_wavs.append(wav_p)

        frames = max(30, int(dur * fps))
        clip_p = work / f"clip_{idx}.mp4"
        zoom_expr = (
            "min(zoom+0.0014,1.16)" if idx % 2 == 0 else "if(eq(on,1),1.16,max(zoom-0.0014,1.0))"
        )
        _run(
            [
                "ffmpeg", "-y", "-loop", "1", "-i", str(img_p),
                "-vf",
                f"scale=1280:-1,zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps={fps},eq=contrast=1.08:brightness=0.02:saturation=1.15",
                "-t", f"{dur:.3f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
                str(clip_p),
            ]
        )
        clip_mp4s.append(clip_p)

    v_list = work / "vlist.txt"
    v_list.write_text("\n".join(f"file '{p.resolve()}'" for p in clip_mp4s), encoding="utf-8")
    raw_video = work / "raw_video.mp4"
    _run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(v_list), "-c", "copy", str(raw_video)])

    padded_wavs = []
    for idx, (wav_p, dur) in enumerate(zip(voice_wavs, durations)):
        pw = work / f"pvoice_{idx}.wav"
        _run(["ffmpeg", "-y", "-i", str(wav_p), "-af", f"apad=whole_dur={dur:.3f}", str(pw)])
        padded_wavs.append(pw)
    a_list = work / "alist.txt"
    a_list.write_text("\n".join(f"file '{p.resolve()}'" for p in padded_wavs), encoding="utf-8")
    voice_full = work / "voice_full.wav"
    _run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(a_list), "-c", "copy", str(voice_full)])

    total_dur = sum(durations)
    bed_wav = work / "tech_bed.wav"
    _generate_tech_pulse_bed(total_dur, bed_wav)

    mixed_wav = work / "mixed.wav"
    _run(
        [
            "ffmpeg", "-y", "-i", str(bed_wav), "-i", str(voice_full),
            "-filter_complex",
            "[0:a][1:a]sidechaincompress=threshold=0.02:ratio=6:attack=15:release=200[ducked];[ducked][1:a]amix=inputs=2:duration=longest:weights=0.4 1.0,loudnorm=I=-14:TP=-1.0:LRA=11",
            str(mixed_wav),
        ]
    )

    ass_p = work / f"subs_{lang}.ass"
    _build_ass_subtitles(scenes, durations, ass_p)

    final_mp4 = OUTPUT_DIR / f"pulse_{lang}.mp4"
    _run(
        [
            "ffmpeg", "-y", "-i", str(raw_video), "-i", str(mixed_wav),
            "-vf", f"ass={ass_p.as_posix()}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            "-shortest", str(final_mp4),
        ]
    )

    cover_jpg = OUTPUT_DIR / f"cover_{lang}.jpg"
    _make_cover(img_paths[0], lang_data.get("cover_text", lang_data["title"]), cover_jpg)
    return _audit_video(final_mp4)


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        sys.exit("GEMINI_API_KEY is missing!")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=api_key)
    models = _discover_models(client)

    history = _load_history()
    custom_topic = os.environ.get("CUSTOM_TOPIC", "").strip()
    topic = custom_topic if custom_topic else fetch_trending_ai_topic(history)

    print(f"[main] Topic: {topic}")
    script = generate_news_script(client, models["text"], topic)

    img_dir = OUTPUT_DIR / "images"
    img_dir.mkdir(exist_ok=True)
    img_paths = []
    for idx, sc in enumerate(script["EN"]["scenes"]):
        p = img_dir / f"scene_{idx}.jpg"
        generate_scene_image(client, models["image"], sc["image_prompt"], p)
        img_paths.append(p)

    qa_en = render_language(client, models["tts"], "EN", script["EN"], img_paths)
    qa_tr = render_language(client, models["tts"], "TR", script["TR"], img_paths)

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "topic": topic,
        "EN": {
            "title": script["EN"]["title"],
            "description": script["EN"]["description"],
            "qa": qa_en,
        },
        "TR": {
            "title": script["TR"]["title"],
            "description": script["TR"]["description"],
            "qa": qa_tr,
        },
    }
    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    history.append(topic)
    _save_history(history)
    print("[main] DONE: EN + TR AI Pulse videos passed QA!")


if __name__ == "__main__":
    main()
