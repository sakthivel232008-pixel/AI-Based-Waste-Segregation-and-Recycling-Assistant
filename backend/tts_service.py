"""
Neural Text-to-Speech (TTS) service for Tamil (ta-IN) and English (en-IN) using edge-tts.
Gives crisp, natural bilingual voice output even on systems without local Tamil speech packs.
Falls back cleanly to browser Web Speech API if offline or unreachable.
"""
import io

VOICE_MAP = {
    "ta": "ta-IN-PallaviNeural",
    "en": "en-IN-NeerjaNeural",
}


async def synthesize_speech_mp3(text: str, language: str = "en") -> bytes:
    import edge_tts

    lang = "ta" if language.lower().startswith("ta") else "en"
    voice = VOICE_MAP[lang]
    clean_text = (text or "").strip()[:1200]
    if not clean_text:
        raise ValueError("Empty text for speech synthesis")

    communicate = edge_tts.Communicate(text=clean_text, voice=voice)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    audio_bytes = buf.getvalue()
    if not audio_bytes:
        raise RuntimeError("TTS returned empty audio stream")
    return audio_bytes
