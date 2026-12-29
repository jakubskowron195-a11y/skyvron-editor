import json
import os
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont
from moviepy.editor import (
    AudioFileClip,
    ColorClip,
    CompositeVideoClip,
    ImageClip,
    VideoFileClip,
    concatenate_audioclips,
    concatenate_videoclips,
)

load_dotenv()

TARGET_W, TARGET_H = 1080, 1920
ASPECT = TARGET_W / TARGET_H

st.set_page_config(page_title="SkyVron AI | Reżyser E-commerce 9:16", page_icon="🎬", layout="wide")

def get_openai_client(user_key: str):
    api_key = user_key.strip() or os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY", None)
    if not api_key:
        return None
    try:
        from openai import OpenAI
        return OpenAI(api_key=api_key)
    except Exception:
        return None

def load_font(size: int):
    for font_name in ["arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"]:
        try:
            return ImageFont.truetype(font_name, size)
        except Exception:
            continue
    return ImageFont.load_default()

def create_caption_overlay(text: str, duration: float, position: str = "top") -> ImageClip:
    img = Image.new("RGBA", (TARGET_W, TARGET_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = load_font(58)

    words = text.strip().upper().split()
    lines, current = [], []
    for w in words:
        test = " ".join(current + [w])
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= TARGET_W - 160:
            current.append(w)
        else:
            if current:
                lines.append(" ".join(current))
            current = [w]
    if current:
        lines.append(" ".join(current))

    line_h = 74
    pad_y = 24
    box_h = len(lines) * line_h + pad_y * 2
    y_start = 240 if position == "top" else 1350

    draw.rounded_rectangle(
        [(65, y_start), (TARGET_W - 65, y_start + box_h)],
        radius=26,
        fill=(12, 12, 18, 220),
        outline=(255, 255, 255, 110),
        width=3,
    )

    for idx, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        tx = (TARGET_W - tw) // 2
        ty = y_start + pad_y + idx * line_h
        draw.text((tx, ty), line, font=font, fill=(255, 255, 255, 255))

    return ImageClip(np.array(img)).set_duration(duration)

def create_watermark_overlay(duration: float) -> ImageClip:
    img = Image.new("RGBA", (TARGET_W, TARGET_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = load_font(52)
    wm_text = "SkyVron AI • FREE SAMPLE"
    bbox = draw.textbbox((0, 0), wm_text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text(((TARGET_W - tw) // 2, TARGET_H // 2), wm_text, font=font, fill=(255, 255, 255, 120))
    return ImageClip(np.array(img)).set_duration(duration)

def fit_vertical(clip):
    w, h = clip.size
    if w / h > ASPECT:
        new_w = int(h * ASPECT)
        x1 = (w - new_w) // 2
        clip = clip.crop(x1=x1, x2=x1 + new_w)
    else:
        new_h = int(w / ASPECT)
        y1 = (h - new_h) // 2
        clip = clip.crop(y1=y1, y2=y1 + new_h)
    return clip.resize((TARGET_W, TARGET_H))

def apply_effect_and_caption(clip, duration: float, effect: str, caption: str):
    clip = clip.set_duration(duration)
    if effect == "zoom_in":
        clip = clip.resize(lambda t: 1.0 + 0.12 * (t / max(duration, 0.1)))
    elif effect == "zoom_out":
        clip = clip.resize(lambda t: 1.12 - 0.12 * (t / max(duration, 0.1)))

    layers = [clip.set_position("center")]
    if effect == "flash":
        flash_dur = min(0.18, duration / 2)
        flash = ColorClip(size=(TARGET_W, TARGET_H), color=(255, 255, 255)).set_duration(flash_dur).set_opacity(0.65)
        layers.append(flash)
    if caption and caption.strip():
        layers.append(create_caption_overlay(caption, duration, position="top"))

    out = CompositeVideoClip(layers, size=(TARGET_W, TARGET_H)).set_duration(duration)
    if effect == "fade":
        out = out.fadein(min(0.25, duration / 3))
    return out

def fetch_pixabay_videos(pixabay_key: str, query: str, tmpdir: str, count: int = 2) -> list:
    key = pixabay_key.strip() or os.getenv("PIXABAY_API_KEY") or st.secrets.get("PIXABAY_API_KEY", "")
    if not key or not query.strip():
        return []
    try:
        q = urllib.parse.quote(query.strip())
        base_url = "https://pixabay." + "com/api/videos/?key="
        url = f"{base_url}{key}&q={q}&per_page={max(3, count)}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
        downloaded = []
        for idx, hit in enumerate(data.get("hits", [])[:count]):
            videos = hit.get("videos", {})
            chosen = videos.get("medium") or videos.get("small") or videos.get("large")
            if chosen and chosen.get("url"):
                out_p = os.path.join(tmpdir, f"pixabay_{idx}.mp4")                                                                              
                v_req = urllib.request.Request(chosen["url"], headers={"User-Agent": "Mozilla/5.0"})
                open(out_p, "wb").write(urllib.request.urlopen(v_req, timeout=15).read())

                downloaded.append(out_p)
        return downloaded
    except Exception:
        return []

def loop_audio_to_duration(audio_clip, duration: float):
    if audio_clip.duration >= duration:
        return audio_clip.subclip(0, duration)
    repeats = int(duration // audio_clip.duration) + 1
    return concatenate_audioclips([audio_clip] * repeats).subclip(0, duration)

def ask_ai_director(client, media_info: list, user_prompt: str):
    fallback_plan = {
        "stock_query": "luxury product unboxing aesthetic",
        "timeline": [
            {
                "index": item["index"],
                "start": 0.0,
                "duration": min(2.3, item["max_duration"]),
                "effect": ["zoom_in", "flash", "zoom_out", "fade"][idx % 4],
                "caption": "STOP SCROLLING 🔥" if idx == 0 else ("GET YOURS TODAY ✨" if idx == len(media_info) - 1 else ""),
            }
            for idx, item in enumerate(media_info)
        ],
        "post_caption": "Upgrade your daily routine! Tap the link in bio to shop now. #ecommerce #tiktokmademebuyit #viral #shopnow",
    }

    if not client:
        return fallback_plan, False

    system_msg = (
        "You are an expert viral e-commerce TikTok/Reels video director. Given uploaded product photos/videos and the user's editing prompt, "
        "return ONLY valid JSON with keys: "
        "'stock_query' (2-3 simple English search keywords for Pixabay stock B-roll footage matching the product/niche), "
        "'timeline' (list of objects with: 'index' int, 'start' float, 'duration' float between 1.5 and 3.5, "
        "'effect' one of ['zoom_in', 'zoom_out', 'flash', 'fade', 'none'], 'caption' short punchy on-screen ad text max 5 words) "
        "and 'post_caption' (high-converting English e-commerce ad caption + 8 hashtags)."
    )
    user_msg = f"Uploaded media: {json.dumps(media_info)}\nUser editing prompt: {user_prompt or 'Create a high-converting dynamic e-commerce promo reel with zoom, flash effects and persuasive captions.'}"

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        )
        data = json.loads(resp.choices[0].message.content)
        if "timeline" in data and isinstance(data["timeline"], list) and len(data["timeline"]) > 0:
            return data, True
    except Exception:
        pass
    return fallback_plan, False

with st.sidebar:
    st.header("🔑 Klucze API (Mózg + Wideo)")
    openai_key_input = st.text_input("1. Klucz OpenAI API (sk-proj-...)", type="password", placeholder="sk-proj-...")
    pixabay_key_input = st.text_input("2. Klucz Pixabay API (darmowy B-roll)", type="password", placeholder="Wklej klucz Pixabay...")
    use_stock = st.checkbox("Doklej automatyczne klipy tła z Pixabay", value=True)
    sample_watermark = st.checkbox("Znak wodny (Darmowa próbka dla klienta)", value=False)

st.title("🎬 SkyVron AI — Reżyser Reklam E-commerce (9:16)")
st.write("Wrzuć zdjęcia produktu ze sklepu lub własne ujęcia, wpisz polecenie — AI samo dobierze cięcia, tła z Pixabay, efekty i napisy.")

col1, col2 = st.columns(2)
with col1:
    media_files = st.file_uploader(
        "1. Wrzuć zdjęcia produktu / ujęcia (opcjonalnie jeśli używasz Pixabay)",
        type=["mp4", "mov", "mkv", "webm", "jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )
with col2:
    music_file = st.file_uploader(
        "2. Muzyka w tle (opcjonalnie: mp3 / wav / m4a)",
        type=["mp3", "wav", "m4a", "aac"],
    )

director_prompt = st.text_area(
    "3. Napisz do AI, jaką reklamę ma zmontować (produkt, styl, efekty, napisy):",
    placeholder="np. Dynamiczna reklama dla sklepu z zegarkami, szybkie cięcia, przybliżenia, błyski i mocne napisy po angielsku zachęcające do zakupu.",
    height=90,
)

if st.button("🚀 Zmontuj reklamę wideo AI", type="primary"):
    if not media_files and not (use_stock and pixabay_key_input.strip()):
        st.warning("Wrzuć przynajmniej jedno zdjęcie/wideo lub wklej darmowy klucz Pixabay API!")
    else:
        client = get_openai_client(openai_key_input)
        with st.spinner("Reżyser AI układa scenariusz, pobiera ujęcia z Pixabay i montuje efekty..."):
            with tempfile.TemporaryDirectory() as tmpdir:
                saved_media = []
                media_metadata = []

                for idx, f in enumerate(media_files or []):
                    ext = Path(f.name).suffix.lower()
                    in_path = os.path.join(tmpdir, f"in_{idx}{ext}")
                    with open(in_path, "wb") as out_f:
                        out_f.write(f.read())

                    is_img = ext in [".jpg", ".jpeg", ".png", ".webp"]
                    max_dur = 2.6 if is_img else VideoFileClip(in_path).duration
                    saved_media.append({"index": idx, "path": in_path, "is_img": is_img, "max_duration": max_dur})
                    media_metadata.append({"index": idx, "filename": f.name, "type": "image" if is_img else "video", "max_duration": round(max_dur, 2)})

                plan, ai_used = ask_ai_director(client, media_metadata, director_prompt)

                if use_stock and pixabay_key_input.strip():
                    s_query = plan.get("stock_query") or director_prompt or "product commercial"
                    stock_paths = fetch_pixabay_videos(pixabay_key_input, s_query, tmpdir, count=2)
                    for p_path in stock_paths:
                        new_idx = len(saved_media)
                        v_dur = VideoFileClip(p_path).duration
                        saved_media.append({"index": new_idx, "path": p_path, "is_img": False, "max_duration": v_dur})
                        plan["timeline"].append({
                            "index": new_idx,
                            "start": 0.0,
                            "duration": min(2.2, v_dur),
                            "effect": "zoom_in",
                            "caption": "LIMITED STOCK 🔥",
                        })

                if ai_used:
                    st.info("🧠 Reżyser OpenAI ułożył indywidualny scenariusz montażu pod Twoje polecenie!")
                else:
                    st.warning("⚠️ Użyto trybu szablonowego (sprawdź, czy klucz OpenAI API ma aktywne środki).")

                final_clips = []
                for step in plan["timeline"]:
                    idx = int(step.get("index", 0))
                    if idx < 0 or idx >= len(saved_media):
                        continue
                    item = saved_media[idx]
                    dur = float(step.get("duration", 2.2))
                    effect = str(step.get("effect", "zoom_in"))
                    caption = str(step.get("caption", ""))

                    if item["is_img"]:
                        pil_img = Image.open(item["path"]).convert("RGB")
                        base = fit_vertical(ImageClip(np.array(pil_img)).set_duration(dur))
                    else:
                        v = VideoFileClip(item["path"])
                        start_t = max(0.0, min(float(step.get("start", 0.0)), max(0.0, v.duration - 0.5)))
                        end_t = min(v.duration, start_t + dur)
                        actual_dur = max(0.5, end_t - start_t)
                        base = fit_vertical(v.subclip(start_t, end_t))
                        dur = actual_dur

                    styled_clip = apply_effect_and_caption(base, dur, effect, caption)
                    final_clips.append(styled_clip)

                video_out = concatenate_videoclips(final_clips, method="compose")
                total_dur = video_out.duration

                if sample_watermark:
                    wm = create_watermark_overlay(total_dur)
                    video_out = CompositeVideoClip([video_out, wm], size=(TARGET_W, TARGET_H)).set_duration(total_dur)

                if music_file:
                    m_ext = Path(music_file.name).suffix.lower()
                    m_path = os.path.join(tmpdir, f"music{m_ext}")
                    with open(m_path, "wb") as mf:
                        mf.write(music_file.read())
                    bg_audio = loop_audio_to_duration(AudioFileClip(m_path), total_dur).volumex(0.35)
                    video_out = video_out.set_audio(bg_audio)

                out_mp4 = os.path.join(tmpdir, "skyvron_ecommerce_reel.mp4")
                video_out.write_videofile(
                    out_mp4,
                    fps=30,
                    codec="libx264",
                    audio_codec="aac",
                    preset="ultrafast",
                    threads=4,
                    logger=None,
                )

                with open(out_mp4, "rb") as vf:
                    video_bytes = vf.read()

                st.success("✅ Gotowe! Reklama e-commerce 9:16 wyrenderowana.")
                r1, r2 = st.columns(2)
                with r1:
                    st.video(video_bytes)
                    st.download_button("⬇️ Pobierz reklamę MP4", data=video_bytes, file_name="skyvron_ecommerce_reel.mp4", mime="video/mp4")
                with r2:
                    st.subheader("📋 Scenariusz zrealizowany przez AI")
                    st.json(plan["timeline"])
                    st.subheader("📝 Opis reklamowy + hashtagi")
                    st.text_area("Skopiuj opis:", value=plan.get("post_caption", ""), height=140)
