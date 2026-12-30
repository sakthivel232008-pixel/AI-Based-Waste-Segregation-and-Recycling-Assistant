"""
Optional Google Gemini multimodal integration (using official google-genai SDK).

The application works 100% end-to-end WITHOUT an API key using the local YOLO +
MobileNetV3 engine. When the user adds GEMINI_API_KEY in `.env` (or enters it in
the Settings drawer), this module unlocks:
1. Deep visual verification of every waste image (detects subtle grease stains,
   food residue inside containers, mixed multi-layer packaging, exact item names!)
2. Rich bilingual (Tamil + English) AI Waste Assistant chat grounded in the latest scan.
"""
import json
import re
from typing import Dict, Any, List, Optional
from PIL import Image

from backend.config import get_gemini_api_key, get_gemini_model, GEMINI_MODEL_FALLBACKS


def is_gemini_configured(override_key: Optional[str] = None) -> bool:
    key = (override_key or "").strip() or get_gemini_api_key()
    return len(key) >= 15 and not key.startswith("YOUR_")


def _get_client(override_key: Optional[str] = None):
    from google import genai
    key = (override_key or "").strip() or get_gemini_api_key()
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured. Add it to .env in the project root.")
    return genai.Client(api_key=key)


def _generate_with_fallback(client, contents, config=None):
    preferred = get_gemini_model()
    candidates = [preferred] + [m for m in GEMINI_MODEL_FALLBACKS if m != preferred]
    last_err = None
    for model_name in candidates:
        try:
            kwargs = {"model": model_name, "contents": contents}
            if config is not None:
                kwargs["config"] = config
            resp = client.models.generate_content(**kwargs)
            return resp.text or "", model_name
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def analyze_with_gemini_vision(
    image: Image.Image,
    local_result: Dict[str, Any],
    mode: str = "household",
    override_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Ask Gemini Vision to inspect the actual waste image for subtle food/grease
    contamination, exact real-world items, and bilingual disposal instructions.
    Returns parsed dict or None if key is not configured or call fails.
    """
    if not is_gemini_configured(override_key):
        return None

    client = _get_client(override_key)
    local_items_brief = [
        {
            "id": i["id"],
            "local_label": i["label_en"],
            "bin": i["bin_short_en"],
            "local_food_contamination_flag": i["contaminated"],
        }
        for i in local_result.get("items", [])
    ]

    prompt = f"""
You are EcoSort AI, a waste segregation specialist helping a {mode} user in India follow SWM Rules 2016 (Green=Wet/Organic, Blue=Dry/Recyclable, Red=Hazardous/E-Waste, Black=Reject/Non-recyclable, Purple=Textile/Reuse).

Our local object detector found these items in the image:
{json.dumps(local_items_brief, ensure_ascii=False)}

Carefully inspect the ACTUAL image (do not invent items you cannot see!). Respond ONLY with valid JSON matching this exact schema:
{{
  "scene_summary_en": "Concise 1-2 sentence honest summary of what waste items are visible and their exact recycling readiness.",
  "scene_summary_ta": "அதே சுருக்கத்தின் இயல்பான தமிழ் மொழிபெயர்ப்பு (natural Tamil).",
  "food_contamination_detected": true,
  "contamination_explanation_en": "Explain specifically if any food scraps, grease, oil, or liquid residue contaminate recyclable packaging (e.g., pizza box grease, leftover sauce in plastic cup), and tell the user whether to rinse/dry or tear off the oily half. Say 'No obvious food contamination visible' if clean.",
  "contamination_explanation_ta": "உணவுக் கழிவு / எண்ணெய் கறை பற்றிய தெளிவான தமிழ் விளக்கம் மற்றும் சுத்தம் செய்யும் வழிமுறை.",
  "missed_or_refined_items": [
    {{
      "item_en": "Specific item name (e.g. 'Greasy pizza box', 'Half-full PET water bottle')",
      "item_ta": "தமிழ் பெயர்",
      "bin_color": "Green | Blue | Red | Black | Reuse",
      "needs_cleaning": false,
      "action_en": "Exact concise step for what to do with this item.",
      "action_ta": "இதை என்ன செய்ய வேண்டும் என்ற தெளிவான தமிழ் வழிமுறை."
    }}
  ],
  "upcycle_or_reduce_tip_en": "One practical idea to reuse, upcycle, or avoid this waste next time.",
  "upcycle_or_reduce_tip_ta": "ஒரு நடைமுறை மறுபயன்பாட்டு / கழிவு குறைப்பு யோசனை தமிழில்."
}}
"""
    try:
        text, used_model = _generate_with_fallback(client, [image.convert("RGB"), prompt])
        cleaned = text.strip()
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            return {"raw_text": cleaned, "model": used_model}
        parsed = json.loads(m.group(0))
        parsed["model"] = used_model
        return parsed
    except Exception as e:
        return {"error": str(e)}


def chat_bilingual(
    message: str,
    language: str = "en",
    mode: str = "household",
    scan_context: Optional[Dict[str, Any]] = None,
    override_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Answer voice or text questions in Tamil or English!
    Uses Gemini when GEMINI_API_KEY is configured; otherwise gives an honest,
    structured local knowledge-base response so the voice assistant ALWAYS works.
    """
    lang = "ta" if language.lower().startswith("ta") else "en"

    if is_gemini_configured(override_key):
        try:
            client = _get_client(override_key)
            ctx_str = ""
            if scan_context and scan_context.get("items"):
                ctx_str = json.dumps(
                    [
                        {
                            "item": i.get("label_en"),
                            "bin": i.get("bin_en"),
                            "contaminated": i.get("contaminated"),
                            "alert": i.get("contamination_alert_en"),
                        }
                        for i in scan_context["items"]
                    ],
                    ensure_ascii=False,
                )

            lang_rule = (
                "Respond ONLY in clear, polite, everyday Tamil (தமிழ்). Keep sentences concise so it sounds great spoken aloud."
                if lang == "ta"
                else "Respond in clear, friendly, practical English. Keep sentences concise so it sounds great spoken aloud."
            )
            system_prompt = (
                f"You are EcoSort AI, a helpful voice waste-segregation assistant for {mode}s in India "
                f"(SWM Rules 2016: Green=Wet/Organic, Blue=Dry/Recyclable, Red=Hazardous/E-Waste, Black=Reject). "
                f"{lang_rule}\n"
                f"Never hallucinate recycling capabilities; when food/oil contaminates paper/cardboard, advise tearing off the clean part for Blue and composting the oily part in Green. When food residue is on plastic/glass/metal, advise rinsing and drying before Blue bin.\n"
                + (f"Latest scanned waste items in this session: {ctx_str}\n" if ctx_str else "")
                + f"\nUser question: {message}"
            )
            reply, used_model = _generate_with_fallback(client, system_prompt)
            return {
                "reply": reply.strip(),
                "language": lang,
                "source": f"gemini ({used_model})",
                "gemini_active": True,
            }
        except Exception as e:
            fallback = _local_bilingual_reply(message, lang, mode, scan_context)
            fallback["note"] = f"Gemini fallback triggered: {e}"
            return fallback

    return _local_bilingual_reply(message, lang, mode, scan_context)


def _local_bilingual_reply(
    message: str,
    lang: str,
    mode: str,
    scan_context: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministic, truthful offline bilingual assistant grounded in our SWM 2016 knowledge base."""
    q = message.lower()
    items = (scan_context or {}).get("items", [])

    # Check if user asks about the latest scan
    if any(k in q for k in ["scan", "image", "photo", "this", "what did", "detect", "இப்போது", "படம்", "கண்டறி", "என்ன", "இது"]):
        if items:
            if lang == "ta":
                lines = []
                for i in items[:5]:
                    warn = " (உணவுக் கறை உள்ளது — முதலில் கழுவி உலர்த்தவும்!)" if i.get("contaminated") else ""
                    lines.append(f"{i.get('label_ta')} → {i.get('bin_short_ta')}{warn}")
                reply = "இப்போது கண்டறியப்பட்ட கழிவுகள்: " + ". ".join(lines) + "."
            else:
                lines = []
                for i in items[:5]:
                    warn = " (Food residue detected — rinse/clean first!)" if i.get("contaminated") else ""
                    lines.append(f"{i.get('label_en')} goes in the {i.get('bin_short_en')} bin{warn}")
                reply = "From your latest scan: " + ". ".join(lines) + "."
            return {"reply": reply, "language": lang, "source": "local-knowledge-base", "gemini_active": False}

    # Keyword routing for common recycling & contamination questions (EN + Tamil keywords)
    from backend.knowledge_base import get_item_guidance

    keyword_map = [
        (["pizza", "greasy", "oil", "பீட்சா", "எண்ணெய்"], "cardboard", True),
        (["food", "clean", "rinse", "wash", "dirty", "உணவு", "கழுவ", "சுத்தம்", "கறை"], "plastic", True),
        (["battery", "cell", "e-waste", "ewaste", "பேட்டரி", "மின்கலம்", "மின்"], "battery", False),
        (["plastic", "bottle", "wrapper", "பிளாஸ்டிக்", "பாட்டில்"], "plastic", False),
        (["glass", "jar", "கண்ணாடி", "ஜாடி"], "glass", False),
        (["metal", "can", "tin", "aluminum", "உலோகம்", "டின்"], "metal", False),
        (["paper", "newspaper", "receipt", "காகிதம்", "செய்தித்தாள்"], "paper", False),
        (["cardboard", "box", "carton", "அட்டை"], "cardboard", False),
        (["compost", "wet", "organic", "peel", "veg", "உரம்", "மக்கக்கூடிய", "ஈர", "தோல்"], "biological", False),
        (["cloth", "shirt", "fabric", "துணி", "ஆடை"], "clothes", False),
        (["shoe", "slipper", "footwear", "காலணி", "ஷூ", "செருப்பு"], "shoes", False),
    ]

    for kws, cls_name, force_contam in keyword_map:
        if any(k in q for k in kws):
            g = get_item_guidance(cls_name, contaminated=force_contam, mode=mode)
            if lang == "ta":
                alert = (g["contamination_alert_ta"] + " ") if g["contamination_alert_ta"] else ""
                reply = f"{g['label_ta']}: {g['bin_ta']}. {alert}{g['what_to_do_ta'][0]} {g['mode_tip_ta']}"
            else:
                alert = (g["contamination_alert_en"] + " ") if g["contamination_alert_en"] else ""
                reply = f"{g['label_en']}: {g['bin_en']}. {alert}{g['what_to_do_en'][0]} {g['mode_tip_en']}"
            return {"reply": reply, "language": lang, "source": "local-knowledge-base", "gemini_active": False}

    # General segregation overview
    if lang == "ta":
        reply = (
            "மூன்று முக்கிய குப்பைத்தொட்டிகள்: பச்சை = ஈர / உணவுக் கழிவு (உரம்), "
            "நீலம் = சுத்தமான உலர் / மறுசுழற்சி கழிவு (பிளாஸ்டிக், காகிதம், உலோகம், கண்ணாடி), "
            "சிவப்பு = பேட்டரி போன்ற ஆபத்தான மற்றும் மின்-கழிவு. "
            "மறுசுழற்சிப் பொருட்களில் உணவுக் கறை இருந்தால் முதலில் கழுவி உலர்த்தவும்! "
            "விரிவான AI பதில்களுக்கு .env கோப்பில் GEMINI_API_KEY சேர்க்கவும்."
        )
    else:
        reply = (
            "Quick guide: Green Bin = Wet/food waste (compost). Blue Bin = Clean & dry recyclables "
            "(plastic, paper, cardboard, metal, glass). Red Bin = Batteries & hazardous/e-waste. "
            "If food or oil touches a recyclable item, rinse and dry it first — or tear off oily paper/cardboard for the Green bin! "
            "Add your GEMINI_API_KEY in `.env` for full conversational AI answers."
        )
    return {"reply": reply, "language": lang, "source": "local-knowledge-base", "gemini_active": False}
