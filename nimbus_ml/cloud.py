"""Cloud Analyzer (OpenCV) on the Sky ROI.

1. HSV pixel segmentation (OpenCV HSV: H 0-180, S/V 0-255) -> cloud cover %, dark cloud %, brightness:
     blue sky   : H 90-130, S > 50, V > 70
     cloud      : S < 60 and V >= 110          (white / light grey)
     dark cloud : S < 70 and 35 <= V < 110     (grey rain cloud, dark sky)
2. Label:
     night      : mean brightness < 0.12
     clear      : cloud < 15 % and blue sky > 40 %                       (rule)
     cloudy vs rain_cloud : RBF-SVM on colour + texture features (features.py), trained on the
                  public CCSN dataset (train_cloud.py). Falls back to the HSV rule if no model file.
"""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from . import features

MODEL_DIR = Path(__file__).parent / "models"
LABELS = ["clear", "cloudy", "rain_cloud", "night"]

_prev: dict[str, tuple[float, float]] = {}  # gateway -> (brightness, timestamp)


def _load_svm():
    xml, meta = MODEL_DIR / "cloud_svm.xml", MODEL_DIR / "cloud_svm.json"
    if not (xml.exists() and meta.exists()):
        return None, None
    return cv2.ml.SVM_load(str(xml)), json.loads(meta.read_text())


_svm, _meta = _load_svm()
MODEL_NAME = "opencv-svm-v2" if _svm is not None else "opencv-hsv-v1"


def svm_rain_probability(img_bgr: np.ndarray, sky_frac: float) -> float | None:
    if _svm is None:
        return None
    x = (features.extract(img_bgr, sky_frac) - np.array(_meta["mean"], np.float32)) / np.array(_meta["std"], np.float32)
    _, raw = _svm.predict(x.reshape(1, -1).astype(np.float32), flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
    z = _meta["a"] * float(raw[0, 0]) + _meta["b"]
    return 1 / (1 + math.exp(-z))


def sky_roi(img: np.ndarray, frac: float) -> np.ndarray:
    h = img.shape[0]
    return img[: max(1, int(h * frac)), :]


def masks(roi_bgr: np.ndarray):
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue = (h >= 90) & (h <= 130) & (s > 50) & (v > 70)
    cloud = (s < 60) & (v >= 110) & ~blue
    dark = (s < 70) & (v >= 35) & (v < 110) & ~blue
    return blue, cloud, dark, v


def classify_rule(cloud_pct: float, dark_pct: float, brightness: float) -> tuple[str, float]:
    """v1 hand-set HSV rule (kept as fallback and as the 'before' baseline for evaluation)."""
    if brightness < 0.12:
        label = "night"
    elif dark_pct > 40:
        label = "rain_cloud"
    elif cloud_pct > 50:
        label = "cloudy"
    else:
        label = "clear"
    p = 0.05 + 0.9 * min(1.0, dark_pct / 60) + 0.1 * max(0.0, (cloud_pct - 50) / 50)
    if label == "night":
        p = min(p, 0.5)  # camera is unreliable at night
    return label, round(float(min(1.0, p)), 3)


def classify(img_bgr, sky_frac, cloud_pct, dark_pct, blue_pct, brightness, use_svm=True) -> tuple[str, float]:
    p_svm = svm_rain_probability(img_bgr, sky_frac) if use_svm else None
    if p_svm is None:
        return classify_rule(cloud_pct, dark_pct, brightness)
    if brightness < 0.12:
        return "night", round(min(p_svm, 0.5), 3)
    if cloud_pct < 15 and blue_pct > 40:
        return "clear", round(min(p_svm, 0.1), 3)
    return ("rain_cloud" if p_svm >= 0.5 else "cloudy"), round(p_svm, 3)


def analyze(img_bgr: np.ndarray, gateway_id: str = "", sky_frac: float = 0.5,
            use_svm: bool = True) -> tuple[dict, np.ndarray]:
    """Returns (result dict, dark-cloud mask for the sky ROI)."""
    roi = sky_roi(img_bgr, sky_frac)
    small = cv2.resize(roi, (320, max(1, int(320 * roi.shape[0] / roi.shape[1]))), interpolation=cv2.INTER_AREA)
    blue, cloud, dark, v = masks(small)
    total = float(blue.size)
    cloud_pct = 100.0 * (cloud.sum() + dark.sum()) / total
    dark_pct = 100.0 * dark.sum() / total
    brightness = float(v.mean() / 255.0)

    now = time.time()
    rate = None
    if gateway_id and gateway_id in _prev:
        pb, pt = _prev[gateway_id]
        minutes = max(1e-3, (now - pt) / 60)
        rate = round((brightness - pb) / minutes, 4)
    if gateway_id:
        _prev[gateway_id] = (brightness, now)

    blue_pct = 100.0 * blue.sum() / total
    label, p = classify(img_bgr, sky_frac, cloud_pct, dark_pct, blue_pct, brightness, use_svm)
    result = {"model": MODEL_NAME if use_svm else "opencv-hsv-v1", "cloud_cover_pct": round(cloud_pct, 1),
              "dark_cloud_pct": round(dark_pct, 1),
              "blue_sky_pct": round(blue_pct, 1), "sky_brightness": round(brightness, 3),
              "darkening_rate": rate, "weather_label": label, "rain_probability": p, "laundry_count": None}
    full_masks = {
        "cloud": cv2.resize(cloud.astype(np.uint8), (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST),
        "dark": cv2.resize(dark.astype(np.uint8), (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST),
    }
    return result, full_masks


def annotate(img_bgr: np.ndarray, result: dict, m: dict, sky_frac: float, ai: dict | None = None) -> np.ndarray:
    out = img_bgr.copy()
    h, w = out.shape[:2]
    roi_h = m["dark"].shape[0]
    overlay = out[:roi_h].copy()
    overlay[m["cloud"] > 0] = (255, 200, 120)   # light blue tint = cloud
    overlay[m["dark"] > 0] = (40, 40, 220)      # red tint = dark / rain cloud
    out[:roi_h] = cv2.addWeighted(overlay, 0.35, out[:roi_h], 0.65, 0)
    cv2.line(out, (0, roi_h), (w, roi_h), (0, 255, 255), 2)
    cv2.putText(out, "SKY ROI", (8, roi_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, "LAUNDRY ROI", (8, roi_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    lines = [f"{result['weather_label']}  p(rain)={result['rain_probability']:.2f}",
             f"cloud {result['cloud_cover_pct']:.0f}%  dark {result['dark_cloud_pct']:.0f}%  "
             f"bright {result['sky_brightness']:.2f}"]
    if ai:
        lines.append(f"AI risk {ai.get('rain_risk')}  action {ai.get('action')}  eta {ai.get('eta_minutes')}m")
    scale = max(0.5, w / 1280)
    y = int(28 * scale)
    for text in lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, 2)
        cv2.rectangle(out, (6, y - th - 6), (14 + tw, y + 6), (0, 0, 0), -1)
        cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (255, 255, 255), 2, cv2.LINE_AA)
        y += int(th + 16)
    return out
