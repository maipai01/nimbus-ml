# Nimbus Pro — System Contract (MQTT + REST)

This file is the single source of truth shared by `nimbus-gateway`, `nimbus-backend`,
`nimbus-ml` and `nimbus-dashboard`. Copies live in every repo; edit here first.

`{gw}` = gateway id (default: MAC of the Pi without colons, e.g. `d83add123456`).
`{node}` = sensor node id (BLE MAC of the ESP32 without colons).
All timestamps are UNIX seconds (float allowed). All payloads are JSON.

## MQTT topics (8)

| # | Topic | Direction | Purpose |
|---|-------|-----------|---------|
| 1 | `nimbus/node/{node}/telemetry` | GW → BE | Environment data from an ESP32 Sensor Node (relayed by the gateway over BLE) |
| 2 | `nimbus/gateway/{gw}/sensors` | GW → BE | Sensors wired to the Pi: rain (MH-RD), roof angle + gust (MPU6050 I2C), reed (KY-021) |
| 3 | `nimbus/gateway/{gw}/status` | GW → BE | Online/offline presence (retained, also the MQTT Last-Will) |
| 4 | `nimbus/gateway/{gw}/event` | GW → BE | Safety / user events: `cover_blocked`, `cover_jammed`, `offline_close`, `laundry_start`, `laundry_stop` |
| 5 | `nimbus/gateway/{gw}/actuator` | BE → GW | Commands for cover (servo), LED, buzzer, camera |
| 6 | `nimbus/gateway/{gw}/ack` | GW → BE | Result of each actuator command |
| 7 | `nimbus/ml/{gw}/request` | BE → ML | "Analyze this image" + sensor summary + rule risk |
| 8 | `nimbus/ai/{gw}/inference` | ML → BE | Computer-vision result + AI-service (Gemini) advice |

### 1. `nimbus/node/{node}/telemetry`
```json
{"gateway_id":"d83add123456","node_id":"a0b1c2d3e4f5","ts":1764400000,
 "metrics":{"temperature":31.2,"humidity":68.0,"pressure":1008.4,"lux":5400,
            "dht22_temperature":31.6,"dht22_humidity":66.1}}
```
`temperature`/`humidity` come from the BME280 (primary); DHT22 values keep their own
metric names so the dashboard never shows a duplicate temperature.

### 2. `nimbus/gateway/{gw}/sensors`
```json
{"ts":1764400000,
 "metrics":{"rain":0,"cover_angle_deg":12.5,"gust_index":1.3,"cover_closed":0},
 "state":{"cover":"open"}}
```
`rain` 1 = wet. `cover_closed` 1 = reed closed. `gust_index` is relative (1.0 = calm baseline)
and omitted while the cover is moving or closed. `state.cover` ∈ `open|closed|moving|unknown`.

### 3. `nimbus/gateway/{gw}/status` (retained)
```json
{"online":true,"ts":1764400000,"ip":"192.168.1.50","version":"2.0.0"}
```

### 4. `nimbus/gateway/{gw}/event`
```json
{"ts":1764400000,"type":"cover_blocked","detail":{"angle":40.1,"target":5.0}}
```

### 5. `nimbus/gateway/{gw}/actuator`
```json
{"cmd_id":"c-1764400000-1","target":"cover","action":"safe_close","reason":"risk=78","ts":1764400000}
```
| target | actions |
|--------|---------|
| `cover` | `open`, `safe_close` |
| `led` | `safe`, `warn`, `danger`, `manual` (gateway renders with whatever LEDs it has) |
| `buzzer` | `beep`, `long` |
| `camera` | `capture` (take + upload a photo now) |

### 6. `nimbus/gateway/{gw}/ack`
```json
{"cmd_id":"c-1764400000-1","target":"cover","action":"safe_close","success":true,
 "detail":{"final_angle":3.2,"reed_closed":true},"ts":1764400010}
```

### 7. `nimbus/ml/{gw}/request`
```json
{"image_id":42,"gateway_id":"d83add123456","image_url":"http://backend:8000/api/images/42",
 "rule_risk":45,"call_ai":true,
 "sensor_summary":{"temperature":31.2,"humidity":86,"pressure":1007.9,"lux":1200,"rain":0,
                   "humidity_change_30m":6,"lux_change_10m_pct":-55,"pressure_change_1h":-1.1,
                   "laundry_active":true}}
```

### 8. `nimbus/ai/{gw}/inference`
```json
{"image_id":42,"gateway_id":"d83add123456","ts":1764400003,
 "cv":{"model":"opencv-hsv-v1","cloud_cover_pct":72.4,"dark_cloud_pct":45.0,
       "sky_brightness":0.41,"darkening_rate":-0.08,"weather_label":"rain_cloud",
       "rain_probability":0.7,"laundry_count":null},
 "ai":{"rain_risk":80,"eta_minutes":20,"action":"close","laundry_visible":true,
       "reason_th":"...","line_message_th":"...","model":"gemini-2.5-flash"},
 "latency_ms":{"cloud":18.2,"ai":2400.5,"total":2450.1},
 "annotated":true}
```
`ai` is `null` when the AI service was skipped or failed.

## REST API (backend, base `/api`)

| Method | Path | Used by |
|--------|------|---------|
| GET | `/health` | all |
| GET | `/gateways` | dashboard |
| GET | `/gateways/{gw}/overview` | dashboard (latest values, state, risk, inference, laundry) |
| GET | `/gateways/{gw}/history?metrics=temperature,humidity&range=6h` | dashboard (range: 1h, 6h, 24h, 7d; or `start`/`end` unix) |
| GET | `/gateways/{gw}/risk-history?range=6h` | dashboard (risk vs real rain) |
| GET | `/gateways/{gw}/timeline?limit=50` | dashboard (decisions + events) |
| GET | `/gateways/{gw}/images/latest` | dashboard |
| GET | `/images/{id}?annotated=1` | dashboard, ML |
| POST | `/images/upload` (multipart `file`, form `gateway_id`, header `X-Api-Key`) | gateway |
| POST | `/images/{id}/annotated` (multipart `file`, header `X-Api-Key`) | ML |
| POST | `/gateways/{gw}/mode` `{"mode":"auto"|"manual"}` | dashboard |
| POST | `/gateways/{gw}/cover` `{"action":"open"|"close"}` | dashboard |
| POST | `/gateways/{gw}/capture` | dashboard |
| POST | `/gateways/{gw}/laundry/start`, `/laundry/stop` | dashboard |
