"""Edytor Shorts: sklejanie klipów, kadr 9:16, muzyka, opis i okładka (OpenAI)."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont

load_dotenv()

ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / "uploads"
OUTPUT = ROOT / "output"
UPLOADS.mkdir(exist_ok=True)
OUTPUT.mkdir(exist_ok=True)

TARGET_W, TARGET_H = 1080, 1920
ASPECT = 9 / 16
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o")
IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "dall-e-3")


def _safe_stem(name: str) -> str:
    stem = Path(name).stem
    cleaned = re.sub(r"[^\w\-]+", "_", stem, flags=re.UNICODE).strip("_")
    return cleaned[:60] or "shorts"


def crop_to_vertical(clip):
    """Środkowe wycięcie do 9:16, potem skalowanie do 1080×1920."""
    width, height = clip.size
    current = width / height
    if current > ASPECT:
        new_w = max(2, int(height * ASPECT) // 2 * 2)
        x1 = (width - new_w) // 2
        clip = clip.cropped(x1=x1, x2=x1 + new_w)
    elif current < ASPECT:
        new_h = max(2, int(width / ASPECT) // 2 * 2)
        y1 = (height - new_h) // 2
        clip = clip.cropped(y1=y1, y2=y1 + new_h)
    if clip.size != (TARGET_W, TARGET_H):
        clip = clip.resized((TARGET_W, TARGET_H))
    return clip


def loop_audio_to_duration(music, duration: float):
    from moviepy import concatenate_audioclips

    if music.duration >= duration:
        return music.subclipped(0, duration)
    copies = int(duration / music.duration) + 1
    looped = concatenate_audioclips([music] * copies)
    return looped.subclipped(0, duration)


def mix_background_music(video, music_path: Path, volume: float, keep_original: bool):
    from moviepy import AudioFileClip, CompositeAudioClip

    music = AudioFileClip(str(music_path)).with_volume_scaled(volume)
    music = loop_audio_to_duration(music, video.duration)
    original = video.audio
    if keep_original and original is not None:
        mixed = CompositeAudioClip([original.with_volume_scaled(1.0), music])
        video = video.with_audio(mixed)
    else:
        video = video.with_audio(music)
    return video, music, original


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def image_to_ken_burns_clip(img_path: Path, duration: float = 4.0):
    from PIL import ImageOps
    from moviepy import ImageClip

    clean_path = img_path.with_name(f"clean_{img_path.stem}.jpg")
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
        im.save(clean_path, "JPEG", quality=90)

    base = ImageClip(str(clean_path)).with_duration(duration)
    base = crop_to_vertical(base)
    zoomed = base.resized(lambda t: 1.0 + 0.12 * (t / duration))
    return zoomed.cropped(
        x_center=TARGET_W / 2,
        y_center=TARGET_H / 2,
        width=TARGET_W,
        height=TARGET_H,
    )


def assemble_vertical_video(
    video_paths: list[Path],
    music_path: Path | None,
    music_volume: float,
    keep_original: bool,
    output_path: Path,
) -> Path:
    from moviepy import VideoFileClip, concatenate_videoclips

    clips = []
    extras = []
    try:
        for path in video_paths:
            if path.suffix.lower() in IMAGE_EXTS:
                kb = image_to_ken_burns_clip(path, duration=4.0)
                extras.append(kb)
                clips.append(kb)
            else:
                raw = VideoFileClip(str(path))
                extras.append(raw)
                clips.append(crop_to_vertical(raw))

        joined = concatenate_videoclips(clips, method="compose")
        extras.append(joined)

        music_clip = None
        original_audio = None
        if music_path is not None:
            joined, music_clip, original_audio = mix_background_music(
                joined, music_path, music_volume, keep_original
            )
            extras.extend([c for c in (music_clip, original_audio) if c is not None])

        output_path.parent.mkdir(parents=True, exist_ok=True)
        has_audio = joined.audio is not None
        joined.write_videofile(
            str(output_path),
            codec="libx264",
            audio=has_audio,
            audio_codec="aac" if has_audio else None,
            fps=30,
            preset="medium",
            threads=4,
            logger=None,
            ffmpeg_params=["-loglevel", "quiet"],
        )
    finally:
        for clip in extras + clips:
            try:
                clip.close()
            except Exception:
                pass
    return output_path



def api_key_configured() -> bool:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return bool(key) and not key.startswith("sk-your-key")


def openai_client() -> OpenAI:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key_configured():
        raise RuntimeError(
            "Brak OPENAI_API_KEY. Skopiuj .env.example do .env i wklej klucz OpenAI."
        )
    return OpenAI(api_key=key)


UNIVERSAL_HASHTAGS = [
    "#shorts",
    "#youtubeshorts",
    "#reels",
    "#instagramreels",
    "#tiktok",
    "#viral",
    "#fyp",
    "#dlaciebie",
    "#wideo",
    "#9x16",
]


def universal_caption(topic: str, duration_sec: float) -> dict:
    """Gotowy opis publikacji, gdy OpenAI nie jest dostępne."""
    title = "Short gotowy do publikacji"
    theme = topic.strip()
    seconds = max(0, int(round(duration_sec)))
    length = f"{seconds} s" if seconds else "kilka sekund"
    lead = f"{theme}. " if theme else ""
    description = (
        f"{lead}Pionowy film ({length}) w kadrze 9:16, zmontowany z Twoich klipów. "
        "Dynamiczne ujęcie gotowe na YouTube Shorts, Instagram Reels i TikTok. "
        "Zostań do końca i napisz w komentarzu, który moment podobał Ci się najbardziej."
    )
    description = description[:400].rstrip()
    hashtags = list(UNIVERSAL_HASHTAGS)
    return {
        "title": title,
        "description": description,
        "hashtags": hashtags,
        "cover_prompt": "",
        "full_caption": f"{title}\n\n{description}\n\n" + " ".join(hashtags),
        "source": "universal",
    }


def resolve_caption(filenames: list[str], topic: str, duration_sec: float) -> dict:
    """Opis z OpenAI albo gotowy uniwersalny pakiet, bez przerywania montażu."""
    if not api_key_configured():
        return universal_caption(topic, duration_sec)
    try:
        client = openai_client()
        caption = generate_caption(client, filenames, topic, duration_sec)
        caption["source"] = "openai"
        return caption
    except Exception:
        return universal_caption(topic, duration_sec)


def generate_caption(client: OpenAI, filenames: list[str], topic: str, duration_sec: float) -> dict:
    context = topic.strip() or "krótki, energiczny film pionowy z wrzuconych klipów"
    prompt = (
        "Jesteś copywriterem shortów (TikTok, Reels, Shorts). "
        "Napisz po polsku chwytliwy pakiet publikacji.\n"
        f"Kontekst: {context}\n"
        f"Pliki źródłowe: {', '.join(filenames)}\n"
        f"Długość ok. {duration_sec:.1f} s, format 9:16.\n"
        "Zwróć WYŁĄCZNIE JSON: "
        '{"title": "...", "description": "...", "hashtags": ["#tag", ...], "cover_prompt": "..."} '
        "description max 400 znaków, 8–12 hashtagów, cover_prompt po angielsku pod okładkę 9:16."
    )
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.85,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Zwracasz tylko poprawny JSON."},
            {"role": "user", "content": prompt},
        ],
    )
    payload = json.loads(response.choices[0].message.content or "{}")
    title = str(payload.get("title", "Nowy Short")).strip()
    description = str(payload.get("description", "")).strip()
    hashtags = payload.get("hashtags") or []
    if isinstance(hashtags, str):
        hashtags = hashtags.split()
    hashtags = [str(tag).strip() for tag in hashtags if str(tag).strip()]
    cover_prompt = str(payload.get("cover_prompt", "")).strip()
    if not cover_prompt:
        cover_prompt = (
            f"Bold vertical 9:16 social media cover, cinematic still, {title}, "
            "high contrast, no readable text, photorealistic lighting"
        )
    return {
        "title": title,
        "description": description,
        "hashtags": hashtags,
        "cover_prompt": cover_prompt,
        "full_caption": f"{title}\n\n{description}\n\n" + " ".join(hashtags),
    }


def generate_cover(client: OpenAI, prompt: str, output_path: Path) -> Path:
    result = client.images.generate(
        model=IMAGE_MODEL,
        prompt=prompt[:3900],
        size="1024x1792",
        n=1,
        quality="standard",
    )
    item = result.data[0]
    b64 = getattr(item, "b64_json", None)
    url = getattr(item, "url", None)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if b64:
        import base64

        output_path.write_bytes(base64.b64decode(b64))
    elif url:
        urllib.request.urlretrieve(url, output_path)
    else:
        raise RuntimeError("API obrazów nie zwróciło url ani b64_json.")
    return output_path


def fallback_cover(title: str, output_path: Path) -> Path:
    img = Image.new("RGB", (TARGET_W, TARGET_H), (18, 18, 24))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, TARGET_H * 2 // 3, TARGET_W, TARGET_H], fill=(88, 28, 135))
    try:
        font = ImageFont.truetype("arial.ttf", 72)
    except OSError:
        font = ImageFont.load_default()
    text = title[:80]
    bbox = draw.multiline_textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.multiline_text(
        ((TARGET_W - tw) / 2, (TARGET_H - th) / 2),
        text,
        font=font,
        fill=(255, 255, 255),
        align="center",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, "PNG")
    return output_path


def probe_duration(path: Path) -> float:
    from moviepy import VideoFileClip

    clip = VideoFileClip(str(path))
    try:
        return float(clip.duration or 0)
    finally:
        clip.close()


st.set_page_config(page_title="Edytor Shorts AI", page_icon="🎬", layout="wide")
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; max-width: 1180px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Edytor Shorts AI")
st.caption(
    "Sklej klipy, dociąć do pionu 9:16, podłóż muzykę i wygeneruj opis oraz okładkę przez OpenAI."
)

with st.sidebar:
    st.subheader("Ustawienia")
    topic = st.text_input("Temat / kontekst (opcjonalnie)", placeholder="np. vlog z weekendowej wycieczki")
    keep_original = st.checkbox("Zostaw oryginalny dźwięk z klipów", value=True)
    music_volume = st.slider("Głośność muzyki", 0.0, 1.0, 0.22, 0.01)
    st.markdown("---")
    if api_key_configured():
        st.caption("Klucz OpenAI jest w `.env`. Opis i okładka mogą iść przez API.")
    else:
        st.caption(
            "Montaż 9:16 i pobieranie MP4 działają lokalnie. "
            "Opis i hashtagi to gotowy tekst uniwersalny."
        )

videos = st.file_uploader(
    "Klipy wideo lub zdjęcia (kolejność sklejania = kolejność wrzucenia)",
    type=["mp4", "mov", "mkv", "webm", "jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)

music_file = st.file_uploader(
    "Muzyka w tle (mp3 / wav / m4a)",
    type=["mp3", "wav", "m4a", "aac"],
    accept_multiple_files=False,
)

run = st.button("Zmontuj film i wygeneruj opis + okładkę", type="primary", disabled=not videos)

if run:
    saved_videos: list[Path] = []
    for index, uploaded in enumerate(videos, start=1):
        dest = UPLOADS / f"{index:02d}_{uploaded.name}"
        dest.write_bytes(uploaded.getbuffer())
        saved_videos.append(dest)

    music_path = None
    if music_file is not None:
        music_path = UPLOADS / music_file.name
        music_path.write_bytes(music_file.getbuffer())

    stem = _safe_stem(saved_videos[0].name)
    video_out = OUTPUT / f"{stem}_9x16.mp4"
    cover_out = OUTPUT / f"{stem}_cover.png"
    caption_out = OUTPUT / f"{stem}_opis.txt"

        progress = st.progress(0, text="AI analizuje polecenie i montuje 9:16...")
    try:
        import re
        from PIL import ImageDraw, ImageFont

        m_cap = re.search(r"(?:napis|text|tytuł|title|hook)\s*:\s*(.+)", topic or "", flags=re.IGNORECASE)
        overlay_text = m_cap.group(1).strip().upper() if m_cap else ""

        assemble_vertical_video(
            saved_videos,
            music_path,
            music_volume,
            keep_original,
            video_out,
        )

        if overlay_text:
            from moviepy import VideoFileClip, ImageClip, CompositeVideoClip
            v_clip = VideoFileClip(str(video_out))
            ov_img = Image.new("RGBA", (v_clip.w, v_clip.h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(ov_img)
            try:
                fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 58)
            except Exception:
                fnt = ImageFont.load_default()
            bbox = draw.textbbox((0, 0), overlay_text[:28], font=fnt)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx, ty = (v_clip.w - tw) // 2, 220
            draw.rounded_rectangle([tx - 24, ty - 14, tx + tw + 24, ty + th + 18], radius=18, fill=(0, 0, 0, 200))
            draw.text((tx, ty), overlay_text[:28], font=fnt, fill=(255, 255, 255, 255))
            ov_path = video_out.with_name("overlay_txt.png")
            ov_img.save(ov_path, "PNG")
            final_c = CompositeVideoClip([v_clip, ImageClip(str(ov_path)).with_duration(v_clip.duration)])
            tmp_out = video_out.with_name("tmp_captioned.mp4")
            final_c.write_videofile(str(tmp_out), fps=30, codec="libx264", audio_codec="aac", preset="ultrafast", logger=None)
            v_clip.close()
            final_c.close()
            tmp_out.replace(video_out)

        duration = probe_duration(video_out)
    except Exception as exc:
        progress.empty()
        st.error(f"Montaż filmu nie powiódł się: {exc}")
    else:
        progress.progress(55, text="Przygotowanie opisu i hashtagów…")
        caption = resolve_caption(
            [p.name for p in saved_videos],
            topic,
            duration,
        )
        caption_out.write_text(caption["full_caption"], encoding="utf-8")

        if caption["source"] == "openai":
            progress.progress(75, text="Generowanie okładki (OpenAI Images)…")
            try:
                generate_cover(openai_client(), caption["cover_prompt"], cover_out)
            except Exception:
                fallback_cover(caption["title"], cover_out)
                st.warning("Okładka z API nie wyszła — użyto grafiki zastępczej.")
        else:
            progress.progress(75, text="Okładka lokalna…")
            fallback_cover(caption["title"], cover_out)

        progress.progress(100, text="Gotowe.")
        st.session_state["result"] = {
            "video": str(video_out),
            "cover": str(cover_out),
            "caption": caption,
            "caption_path": str(caption_out),
        }

result = st.session_state.get("result")
if result:
    st.success("Montaż zakończony.")
    col_v, col_c = st.columns([1, 1], gap="large")
    with col_v:
        st.subheader("Film 9:16")
        st.video(result["video"])
        st.download_button(
            "Pobierz MP4",
            data=Path(result["video"]).read_bytes(),
            file_name=Path(result["video"]).name,
            mime="video/mp4",
        )
    with col_c:
        st.subheader("Okładka")
        st.image(result["cover"], width="stretch")
        st.download_button(
            "Pobierz okładkę PNG",
            data=Path(result["cover"]).read_bytes(),
            file_name=Path(result["cover"]).name,
            mime="image/png",
        )

    caption = result["caption"]
    if caption.get("source") == "universal":
        st.subheader("Uniwersalny opis i hashtagi")
    else:
        st.subheader("Chwytliwy opis")
    st.markdown(f"**{caption['title']}**")
    st.write(caption["description"])
    if caption["hashtags"]:
        st.write(" ".join(caption["hashtags"]))
    st.text_area("Do skopiowania", caption["full_caption"], height=180)
    st.download_button(
        "Pobierz opis TXT",
        data=caption["full_caption"],
        file_name=Path(result["caption_path"]).name,
        mime="text/plain",
    )
import logging
import os

import streamlit as st
from openai import OpenAI, APIError, AuthenticationError, RateLimitError

# =========================================================
# KONFIGURACJA
# =========================================================

st.set_page_config(
    page_title="ShortsEditorAI | AI Video Studio",
    page_icon="🎯",
    layout="wide",
)

logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger("shortseditorai")

st.markdown("""
<style>
.stApp {
    background: #0e1117;
    color: #f0f3f6;
}
[data-testid="stSidebar"] {
    background: #161b22;
}
.stButton > button {
    width: 100%;
    background: #238636;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 700;
    min-height: 44px;
}
.stButton > button:hover {
    background: #2ea043;
    color: white;
}
.price-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 14px;
    padding: 24px;
    min-height: 180px;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# PANEL BOCZNY — API
# =========================================================

st.sidebar.title("🎯 ShortsEditorAI")
st.sidebar.caption("AI Video Studio | BYOK")

st.sidebar.subheader("🔑 Konfiguracja OpenAI")

# Najpierw sprawdzamy zmienną środowiskową,
# następnie opcjonalnie Streamlit Secrets.
saved_key = os.environ.get("OPENAI_API_KEY", "")

if not saved_key:
    try:
        saved_key = st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        saved_key = ""

openai_key = st.sidebar.text_input(
    "Klucz OpenAI API",
    value=saved_key,
    type="password",
    placeholder="sk-...",
    help="Klucz jest używany do wywołań API w tej sesji.",
)

model = st.sidebar.selectbox(
    "Model AI",
    ["gpt-4o-mini", "gpt-4.1-mini"],
    index=0,
)

st.sidebar.caption(
    "Koszt zależy od modelu, cen API i liczby tokenów."
)

# =========================================================
# NAGŁÓWEK
# =========================================================

st.title("🎯 ShortsEditorAI")
st.subheader("Inteligentny generator reklamowych Shorts")
st.write(
    "Generuj pomysły, hooki, scenariusze, ujęcia i wezwania "
    "do działania dla produktów e-commerce."
)

st.divider()

# =========================================================
# FORMULARZ GENERATORA
# =========================================================

st.header("💡 Generator pomysłów AI")

with st.form("shorts_generator_form"):
    product_name = st.text_input(
        "Nazwa produktu *",
        placeholder="np. Waterproof Backpack",
    )

    target_audience = st.text_input(
        "Grupa docelowa",
        placeholder="np. klienci e-commerce w USA",
    )

    product_benefits = st.text_area(
        "Cechy produktu",
        placeholder=(
            "Wpisz znane cechy produktu, jego zalety "
            "i informacje potwierdzone przez producenta."
        ),
        height=100,
    )

    video_style = st.selectbox(
        "Styl filmu",
        [
            "UGC — naturalna prezentacja",
            "Premium — kinowa prezentacja",
            "Problem i rozwiązanie",
            "Porównanie produktów",
            "Storytelling",
        ],
    )

    platform = st.selectbox(
        "Platforma",
        ["YouTube Shorts", "TikTok", "Instagram Reels"],
    )

    duration = st.selectbox(
        "Długość filmu",
        ["15 sekund", "30 sekund", "45 sekund", "60 sekund"],
        index=1,
    )

    submitted = st.form_submit_button(
        "🚀 Wygeneruj 3 strategie AI",
        type="primary",
    )

# =========================================================
# WYWOŁANIE OPENAI API
# =========================================================

if submitted:
    if not product_name.strip():
        st.error("Wpisz nazwę produktu.")
        st.stop()

    if not openai_key.strip():
        st.error(
            "Brakuje klucza API. Wpisz go w panelu po lewej stronie."
        )
        st.stop()

    try:
        client = OpenAI(
            api_key=openai_key.strip(),
            timeout=60.0,
            max_retries=2,
        )

        system_prompt = """
Jesteś ekspertem od kreatywnych reklam wideo dla e-commerce.
Tworzysz konkretne scenariusze krótkich filmów reklamowych.

Pisz po polsku, ale hooki, lektora i CTA przygotuj po angielsku,
jeśli odbiorcami są klienci w USA.

Zasady:
- Przygotuj dokładnie 3 różne koncepcje.
- Nie wymyślaj opinii klientów, statystyk, wyników testów
  ani niepotwierdzonych właściwości produktu.
- Jeśli brakuje informacji, zaproponuj ujęcie do sprawdzenia,
  zamiast przedstawiać nieznane fakty jako prawdę.
- Nie obiecuj wiralowego zasięgu ani wyników sprzedaży.
- Dopasuj pomysł do platformy, długości filmu i stylu.
- Podziel każdy scenariusz na ujęcia z czasem trwania.
- Pisz konkretnie, aby montażysta mógł wykonać projekt.
"""

        user_prompt = f"""
PRODUKT: {product_name}
GRUPA DOCELOWA: {target_audience or "Klienci e-commerce w USA"}
POTWIERDZONE CECHY: {product_benefits or "Nie podano"}
STYL: {video_style}
PLATFORMA: {platform}
DŁUGOŚĆ: {duration}

Dla każdej z 3 koncepcji podaj:

1. Nazwę i główny pomysł.
2. Hook po angielsku na pierwsze 1–3 sekundy.
3. Scenariusz ujęcie po ujęciu z przedziałami czasowymi.
4. Opis obrazu, ruchu kamery i montażu.
5. Pełny tekst lektora po angielsku.
6. Napisy ekranowe po angielsku.
7. CTA po angielsku.
8. Listę potrzebnych materiałów wideo.
9. Sugestię muzyki i efektów dźwiękowych.
10. Jedną alternatywną wersję hooka.

Nie twierdź, że film został zmontowany.
Zwróć czytelny wynik z nagłówkami Markdown.
"""

        with st.spinner(
            "AI analizuje produkt i tworzy 3 scenariusze..."
        ):
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                temperature=0.8,
                max_tokens=3000,
            )

        output_text = response.choices[0].message.content

        if not output_text or not output_text.strip():
            st.error("AI nie zwróciło tekstu. Spróbuj ponownie.")
            st.stop()

        # Zachowujemy wynik między kolejnymi odświeżeniami.
        st.session_state["shorts_ai_output"] = output_text
        st.session_state["shorts_ai_product"] = product_name.strip()

        st.success("Gotowe! AI wygenerowało scenariusze.")

    except AuthenticationError:
        st.error(
            "Klucz API jest nieprawidłowy lub nie został zaakceptowany. "
            "Sprawdź go na platform.openai.com."
        )

    except RateLimitError:
        st.error(
            "Przekroczono limit API lub zabrakło dostępnego budżetu. "
            "Sprawdź limity i rozliczenia konta OpenAI."
        )

    except APIError:
        logger.exception("Błąd API OpenAI")
        st.error(
            "OpenAI zwróciło błąd. Spróbuj ponownie później "
            "lub sprawdź dostępność modelu."
        )

    except Exception:
        logger.exception("Nieoczekiwany błąd generatora")
        st.error(
            "Wystąpił nieoczekiwany błąd. Sprawdź konfigurację "
            "i logi aplikacji."
        )

# =========================================================
# WYNIKI I POBIERANIE
# =========================================================

if st.session_state.get("shorts_ai_output"):
    st.divider()
    st.header("📋 Wygenerowane strategie")

    st.caption(
        "Produkt: "
        + st.session_state.get("shorts_ai_product", "")
    )

    st.markdown(st.session_state["shorts_ai_output"])

    st.download_button(
        label="⬇️ Pobierz scenariusze TXT",
        data=st.session_state["shorts_ai_output"],
        file_name="shortseditorai_scenariusze.txt",
        mime="text/plain",
    )

# =========================================================
# PODGLĄD PAKIETÓW
# =========================================================

st.divider()
st.header("💎 Pakiety licencyjne")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="price-card">
        <h3>🎒 CREATOR</h3>
        <h2>$15 / miesiąc</h2>
        <p>Dla niezależnych twórców.</p>
        <p>Generowanie scenariuszy AI.</p>
        <p>Eksport tekstowy.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="price-card">
        <h3>🏢 EMPIRE</h3>
        <h2>$45 / miesiąc</h2>
        <p>Dla zespołów i firm.</p>
        <p>Pakiet dla zastosowań B2B.</p>
        <p>Integracje wideo jako kolejny etap.</p>
    </div>
    """, unsafe_allow_html=True)

st.caption(
    "Ceny są podglądem interfejsu. Kod nie pobiera płatności "
    "i nie aktywuje automatycznie subskrypcji."
)
