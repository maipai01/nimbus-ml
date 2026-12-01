"""AI service (criterion 7.2): Google Gemini vision model returns structured JSON advice.

Token / quota savers (free tier, meant to run all day):
  - flash-lite models first (fastest, no thinking tokens), several fallbacks
  - mediaResolution LOW: the image costs ~70 tokens instead of ~1,100
  - small JPEG (512 px, q70), compact prompt, compact sensor JSON (no nulls), maxOutputTokens cap
  - thinkingLevel "minimal" on Gemini 3.x; retried without it if a model rejects the option
  - a model that answers 429 (quota) is skipped for a cool-down period instead of being retried
  - how often the AI is called at all is budgeted by the backend (see nimbus-backend decision.py)
"""
import base64
import json
import logging
import re
import time

import cv2
import numpy as np
import requests

from . import config

log = logging.getLogger("ai")

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "rain_risk": {"type": "INTEGER", "description": "0-100 chance of rain here within 60 min"},
        "eta_minutes": {"type": "INTEGER", "nullable": True, "description": "minutes until rain, null if none"},
        "action": {"type": "STRING", "enum": ["close", "keep_open", "wait"]},
        "laundry_visible": {"type": "BOOLEAN"},
        "reason_th": {"type": "STRING", "description": "short reason, Thai, <= 80 chars"},
        "line_message_th": {"type": "STRING", "description": "friendly Thai notification, <= 100 chars"},
    },
    "required": ["rain_risk", "eta_minutes", "action", "laundry_visible", "reason_th", "line_message_th"],
}

PROMPT = ("Smart balcony drying rack in Bangkok: a servo folds it under the eaves (action close) or unfolds it "
          "into the sun (action open). Fixed camera pointed at the sky (top {sky}% of the image is sky; the "
          "laundry is not in view, set laundry_visible false). CV: {cv}. "
          "Sensors: {sensors}. Rule risk: {rule}/100. Estimate rain here within 60 min. Prefer folding early "
          "over wet laundry; if the image is dark/unclear trust sensors. Thai text fields (say ราวตากผ้า, not หลังคา).")

_cooldown: dict[str, float] = {}  # model -> unix time until which it is skipped (quota)
_usage = {"calls": 0, "prompt_tokens": 0, "total_tokens": 0}


def enabled() -> bool:
    return bool(config.GEMINI_API_KEY)


def _compact(d: dict) -> str:
    return json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in (d or {}).items()
                       if v is not None and k not in ("model", "laundry_count")}, separators=(",", ":"))


def shrink_jpeg(jpeg_or_img, width: int = 512, quality: int = 70) -> bytes:
    img = jpeg_or_img
    if isinstance(jpeg_or_img, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(jpeg_or_img, np.uint8), cv2.IMREAD_COLOR)
    if img.shape[1] > width:
        img = cv2.resize(img, (width, int(width * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def advise(jpeg_bytes: bytes, cv: dict, sensors: dict, rule_risk) -> dict | None:
    if not enabled():
        return None
    for attempt in range(2):  # second round covers short network drops
        tried = False
        for model in config.GEMINI_MODELS:
            if _cooldown.get(model, 0) > time.time():
                continue
            tried = True
            result = _call(model, jpeg_bytes, cv, sensors, rule_risk)
            if result:
                return result
        if not tried:
            log.warning("all Gemini models are cooling down (quota) -> rules only")
            return None
        time.sleep(3)
    return None


def _call(model: str, jpeg_bytes: bytes, cv: dict, sensors: dict, rule_risk, thinking: bool = True) -> dict | None:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    gen = {"responseMimeType": "application/json", "responseSchema": SCHEMA, "temperature": 0.2,
           "maxOutputTokens": config.GEMINI_MAX_OUTPUT_TOKENS}
    if config.GEMINI_MEDIA_RES:
        gen["mediaResolution"] = f"MEDIA_RESOLUTION_{config.GEMINI_MEDIA_RES}"
    if thinking and model.startswith("gemini-3"):
        gen["thinkingConfig"] = {"thinkingLevel": "minimal"}
    elif thinking and model.startswith("gemini-2.5"):
        gen["thinkingConfig"] = {"thinkingBudget": 0}
    body = {"contents": [{"parts": [
        {"text": PROMPT.format(sky=int(config.SKY_ROI * 100), cv=_compact(cv), sensors=_compact(sensors),
                               rule=rule_risk if rule_risk is not None else "n/a")},
        {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg_bytes).decode()}},
    ]}], "generationConfig": gen}
    t0 = time.perf_counter()
    try:
        r = requests.post(url, headers={"x-goog-api-key": config.GEMINI_API_KEY}, json=body,
                          timeout=config.GEMINI_TIMEOUT_SEC)
        if r.status_code == 429:
            msg = r.text
            per_day = bool(re.search(r"PerDay|per day|daily", msg, re.I))
            wait = 6 * 3600 if per_day else config.GEMINI_COOLDOWN_SEC
            _cooldown[model] = time.time() + wait
            log.warning("gemini %s quota exceeded -> skip for %d min", model, wait // 60)
            return None
        if r.status_code == 400 and thinking and "thinking" in r.text.lower():
            return _call(model, jpeg_bytes, cv, sensors, rule_risk, thinking=False)
        if r.status_code != 200:
            log.warning("gemini %s HTTP %s: %s", model, r.status_code, r.text[:200].replace("\n", " "))
            if r.status_code == 404:
                _cooldown[model] = time.time() + 24 * 3600  # retired model
            return None
        js = r.json()
        parts = js["candidates"][0]["content"]["parts"]
        text = next(p["text"] for p in parts if "text" in p and not p.get("thought"))
        data = json.loads(text)
        data["rain_risk"] = max(0, min(100, int(data.get("rain_risk", 0))))
        data["model"] = model
        data["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        u = js.get("usageMetadata", {})
        data["tokens"] = {"prompt": u.get("promptTokenCount"), "output": u.get("candidatesTokenCount"),
                          "thinking": u.get("thoughtsTokenCount", 0), "total": u.get("totalTokenCount")}
        _usage["calls"] += 1
        _usage["total_tokens"] += u.get("totalTokenCount") or 0
        return data
    except (requests.RequestException, KeyError, IndexError, ValueError, StopIteration) as e:
        log.warning("gemini %s failed: %s", model, e)
        return None
