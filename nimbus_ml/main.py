"""ML service: listens on nimbus/ml/+/request, runs CV + AI, publishes nimbus/ai/{gw}/inference."""
import json
import logging
import queue
import threading
import time

import cv2
import numpy as np
import paho.mqtt.client as mqtt
import requests

from . import ai, cloud, config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ml")

jobs: "queue.Queue[dict]" = queue.Queue(maxsize=20)


def process(client: mqtt.Client, req: dict):
    gw = req["gateway_id"]
    t_start = time.perf_counter()
    r = requests.get(req["image_url"], timeout=15)
    r.raise_for_status()
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("cannot decode image")

    t0 = time.perf_counter()
    cv, m = cloud.analyze(img, gw, config.SKY_ROI)
    t_cloud = (time.perf_counter() - t0) * 1000

    annotated = cloud.annotate(img, cv, m, config.SKY_ROI)
    advice = None
    t_ai = None
    skip_reason = None
    if not req.get("call_ai"):
        skip_reason = "budget"            # backend decided (daily budget / interval / no change)
    elif cv["weather_label"] == "night":
        skip_reason = "night"             # camera useless at night -> save quota, rules use sensors
    if skip_reason is None and ai.enabled():
        t1 = time.perf_counter()
        advice = ai.advise(ai.shrink_jpeg(img), cv, req.get("sensor_summary") or {}, req.get("rule_risk"))
        t_ai = (time.perf_counter() - t1) * 1000
        if advice:
            annotated = cloud.annotate(img, cv, m, config.SKY_ROI, advice)

    ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    uploaded = False
    try:
        u = requests.post(f"{config.BACKEND_URL}/api/images/{req['image_id']}/annotated",
                          headers={"X-Api-Key": config.DEVICE_API_KEY},
                          files={"file": ("annotated.jpg", jpg.tobytes(), "image/jpeg")}, timeout=15)
        uploaded = u.status_code == 200
    except requests.RequestException as e:
        log.warning("annotated upload failed: %s", e)

    latency = {"cloud": round(t_cloud, 1), "total": round((time.perf_counter() - t_start) * 1000, 1)}
    if t_ai is not None:
        latency["ai"] = round(t_ai, 1)
    msg = {"image_id": req["image_id"], "gateway_id": gw, "ts": time.time(), "cv": cv, "ai": advice,
           "ai_skipped": None if advice else (skip_reason or "failed"), "latency_ms": latency, "annotated": uploaded}
    client.publish(f"nimbus/ai/{gw}/inference", json.dumps(msg), qos=1)
    log.info("image %s -> %s cloud=%.0f%% dark=%.0f%% ai=%s (%.0f ms)", req["image_id"], cv["weather_label"],
             cv["cloud_cover_pct"], cv["dark_cloud_pct"], advice and advice.get("rain_risk"), latency["total"])


def worker(client: mqtt.Client):
    while True:
        req = jobs.get()
        try:
            process(client, req)
        except Exception:
            log.exception("failed to process request %s", req.get("image_id"))


def on_connect(client, userdata, flags, reason_code, properties=None):
    log.info("connected to broker (%s); gemini=%s", reason_code, "on" if ai.enabled() else "off")
    client.subscribe("nimbus/ml/+/request", qos=1)


def on_message(client, userdata, m):
    try:
        req = json.loads(m.payload)
        req.setdefault("gateway_id", m.topic.split("/")[2])
        jobs.put_nowait(req)
    except queue.Full:
        log.warning("queue full, dropping %s", m.topic)
    except ValueError:
        log.warning("bad json on %s", m.topic)


def main():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"nimbus-ml-{int(time.time())}")
    if config.MQTT_USERNAME:
        client.username_pw_set(config.MQTT_USERNAME, config.MQTT_PASSWORD)
    client.on_connect = on_connect
    client.on_message = on_message
    client.reconnect_delay_set(1, 30)
    threading.Thread(target=worker, args=(client,), daemon=True).start()
    while True:
        try:
            client.connect(config.MQTT_HOST, config.MQTT_PORT, keepalive=30)
            break
        except OSError as e:
            log.warning("broker not ready: %s", e)
            time.sleep(3)
    client.loop_forever()


if __name__ == "__main__":
    main()
