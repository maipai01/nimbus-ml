"""AI service (criterion 7.2): Google Gemini vision model returns structured JSON advice."""
import base64
import json
import logging
import time

import requests

from . import config

log = logging.getLogger("ai")

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "rain_risk": {"type": "INTEGER", "description": "0-100 chance that rain reaches this balcony within 60 minutes"},
        "eta_minutes": {"type": "INTEGER", "nullable": True, "description": "minutes until rain, null if not expected"},
        "action": {"type": "STRING", "enum": ["close", "keep_open", "wait"]},
        "laundry_visible": {"type": "BOOLEAN"},
        "reason_th": {"type": "STRING", "description": "short reason in Thai"},
        "line_message_th": {"type": "STRING", "description": "friendly Thai notification for the owner, <= 120 chars"},
    },
    "required": ["rain_risk", "eta_minutes", "action", "laundry_visible", "reason_th", "line_message_th"],
}

PROMPT = """You are the weather brain of "Nimbus Pro", a smart balcony roof that protects drying laundry in Bangkok.
The image is from a fixed camera: the TOP part ({sky_pct}%) shows the sky, the BOTTOM part shows the laundry rack.
The overlay tints light-blue = cloud and red = dark/rain cloud (computed by OpenCV).

Computer-vision result: {cv}
Local sensor summary (latest values and trends): {sensors}
Rule-based rain risk from the backend: {rule_risk}/100

Estimate the probability that it will rain on this balcony within the next 60 minutes and recommend an action.
Be conservative: closing the roof early is cheap, wet laundry is expensive. If the image is too dark or unclear,
rely more on the sensors. Answer ONLY with JSON that matches the schema. reason_th and line_message_th must be Thai."""


def enabled() -> bool:
    return bool(config.GEMINI_API_KEY)


def advise(jpeg_bytes: bytes, cv: dict, sensors: dict, rule_risk) -> dict | None:
    if not enabled():
        return None
    for attempt in range(2):  # second round covers short network drops
        for model in config.GEMINI_MODELS:
            result = _call(model, jpeg_bytes, cv, sensors, rule_risk)
            if result:
                return result
        time.sleep(3)
    return None


def _call(model: str, jpeg_bytes: bytes, cv: dict, sensors: dict, rule_risk) -> dict | None:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [{"parts": [
            {"text": PROMPT.format(sky_pct=int(config.SKY_ROI * 100), cv=json.dumps(cv), sensors=json.dumps(sensors),
                                   rule_risk=rule_risk)},
            {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg_bytes).decode()}},
        ]}],
        "generationConfig": {"responseMimeType": "application/json", "responseSchema": SCHEMA, "temperature": 0.2},
    }
    if model.startswith("gemini-2.5-flash"):
        body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}  # faster, cheaper
    t0 = time.perf_counter()
    try:
        r = requests.post(url, headers={"x-goog-api-key": config.GEMINI_API_KEY}, json=body,
                          timeout=config.GEMINI_TIMEOUT_SEC)
        if r.status_code != 200:
            log.warning("gemini %s HTTP %s: %s", model, r.status_code, r.text[:200].replace("\n", " "))
            return None
        parts = r.json()["candidates"][0]["content"]["parts"]
        text = next(p["text"] for p in parts if "text" in p and not p.get("thought"))
        data = json.loads(text)
        data["rain_risk"] = max(0, min(100, int(data.get("rain_risk", 0))))
        data["model"] = model
        data["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return data
    except (requests.RequestException, KeyError, IndexError, ValueError, StopIteration) as e:
        log.warning("gemini %s failed: %s", model, e)
        return None
